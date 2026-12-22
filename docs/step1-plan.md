# Step 1: MuJoCo model Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Simulate the same cart-pole with generated equations and with MuJoCo, behind one interface.

**Architecture:** `CartPoleModel` generates its CasADi functions from the energy expressions, with cart acceleration as input. Two simulators share `reset`/`step`: one integrates those equations with RK4, one runs MuJoCo. The application loop only knows that interface.

**Tech Stack:** Python >= 3.11, SymPy, CasADi, MuJoCo 4.2, pytest

**Spec:** `docs/step1-design.md` (temporary, like this plan; both are deleted in Task 4)

## Global Constraints

- **Do not implement LQR**, linearization, gains or a `--controller` option. The owner writes these. Don't touch or commit `src/control/` or `src/invertedpen/config/`.
- SI units, radians. State `[x, theta, x_dot, theta_dot]`, `theta = 0` upright, clockwise positive (positive `theta` leans toward positive `x`), wrapped to [-pi, pi).
- Input: cart acceleration in m/s², shape `(1,)`.
- No friction, limits, noise, delay or config files.
- Defaults: 1.0 kg cart, uniform 0.2 kg, 0.5 m rod, gravity 9.81.
- Run everything from `invertedpen_v1`. `PY` below means `env -u PYTHONPATH /home/daniel/miniconda3/envs/invpen/bin/python`.
- Stage files by name, never `git add -A`. End commit messages with `Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>`.

## Review Focus

1. A controller returns NaN: raise an error. MuJoCo alone only warns and carries on. (Task 2, 3)
2. The run starts with a moving cart: the motor keeps that speed instead of braking to zero. (Task 3)
3. `--dt` is not a multiple of MuJoCo's 1 ms step: a clear error, not a silently different duration. (Task 3)
4. `--view` with the equations: a clear command-line error. (Task 4)
5. The viewer is closed mid-run: the run still finishes and is saved. (Task 4)

---

### Task 1: Generated equations and angle sign

**Files:**
- Modify: `src/invertedpen/models/cartpole.py`, `src/invertedpen/cli.py`, `src/invertedpen/animate_pendulum.py`
- Test: `tests/test_cartpole.py`, `tests/test_application.py`, `tests/test_animate_pendulum.py`

**Interfaces (produces):**
- `CartPoleParameters(cart_mass, pendulum_mass, pendulum_length, com_distance, inertia, gravity=9.81)`, frozen. `pendulum_length` is the full rod length, used for drawing. `inertia` is about the center of mass and may be 0. All others must be positive.
- `CartPoleParameters.uniform_rod(cart_mass, pendulum_mass, pendulum_length, gravity=9.81)`: `com_distance = L/2`, `inertia = m*L**2/12`.
- `CartPoleModel.dynamics(state, accel)`, `.force(state, accel)`, `.energy(state)`, `.output(state)`, `.normalize_state(state)`.

- [ ] **Step 1: Prepare the branch and install**

```bash
git switch -c step1-mujoco
git add AGENTS.md README.md NOTES.md CLAUDE.md docs/step1-design.md docs/step1-plan.md
git commit -m "reduce docs, add step 1 design and plan"   # also includes the staged deletions
PY -m pip install -e ".[dev]"                              # fixes the path after the folder move
PY -m pytest -q                                            # expect: 45 passed
```

- [ ] **Step 2: Write the failing tests**

In `tests/test_cartpole.py`, make `make_model()` use `CartPoleParameters.uniform_rod(1.0, 0.2, 0.5)`. Replace the two tests `test_euler_lagrange_derivation...` and `test_energy_is_constant...` with:

```python
def reference_accelerations(state, force, M=1.0, m=0.2, l=0.5, g=9.81):
    """v1's hand-written point-mass formulas, kept as an independent check."""
    _, theta, _, theta_dot = state
    s, c = np.sin(theta), np.cos(theta)
    det = m * l**2 * (M + m * s**2)
    rhs_x = force + m * l * s * theta_dot**2
    rhs_theta = m * g * l * s
    return np.array([
        (m * l**2 * rhs_x - m * l * c * rhs_theta) / det,
        ((M + m) * rhs_theta - m * l * c * rhs_x) / det,
    ])


def test_generated_equations_match_reference():
    model = CartPoleModel(CartPoleParameters(1.0, 0.2, 0.5, com_distance=0.5, inertia=0.0))
    rng = np.random.default_rng(0)
    for _ in range(50):
        state, accel = rng.uniform(-3, 3, 4), rng.uniform(-10, 10)
        force = float(model.force(state, accel))
        derivative = np.asarray(model.dynamics(state, accel)).ravel()
        np.testing.assert_allclose(derivative[:2], state[2:])
        np.testing.assert_allclose(derivative[2:], reference_accelerations(state, force), atol=1e-9)


def test_uniform_rod_falls_like_point_mass_at_two_thirds_length():
    derivative = np.asarray(make_model().dynamics([0, 0.3, 0, 0], 0)).ravel()
    np.testing.assert_allclose(derivative[3], 9.81 * np.sin(0.3) / (2 / 3 * 0.5))


def test_energy_rate_equals_cart_power():
    model = make_model()
    state, accel, eps = np.array([0.2, 0.4, 0.7, -0.3]), 1.5, 1e-6
    derivative = np.asarray(model.dynamics(state, accel)).ravel()
    rate = float(model.energy(state + eps * derivative) - model.energy(state - eps * derivative)) / (2 * eps)
    np.testing.assert_allclose(rate, float(model.force(state, accel)) * state[2], atol=1e-6)
```

In `tests/test_animate_pendulum.py`:

```python
def test_positive_angle_is_drawn_leaning_right():
    states = np.zeros((2, 4))
    states[:, 1] = 0.3
    animation = animate([0.0, 1.0], states, 0.5)
    animation._func(0)
    bob = next(p for p in animation._fig.axes[0].patches if isinstance(p, matplotlib.patches.Circle))
    assert bob.center[0] == pytest.approx(0.5 * np.sin(0.3))
    plt.close(animation._fig)
```

- [ ] **Step 3: Run them.** `PY -m pytest -q tests/test_cartpole.py tests/test_animate_pendulum.py`. Expect failures for the missing `uniform_rod`/`force` and a negative bob position.

- [ ] **Step 4: Implement in `models/cartpole.py`**

- Hand-written input is only `T`, `V`, `R = 0`, `Q = [force, 0]`. With `l = com_distance`, `T` gains the term `inertia * theta_dot**2 / 2`.
- Solve the two Euler-Lagrange residuals for `force` and `theta_ddot`, with `x_ddot` as the input (`sp.solve(..., dict=True)`).
- Convert with `sp.lambdify(args, expr, modules=[{"sin": ca.sin, "cos": ca.cos}, "math"])` called on CasADi SX symbols, then wrap in `ca.Function`. `energy` is the converted `T + V`.
- Delete the hand-written CasADi formulas and the duplicate numpy import.

- [ ] **Step 5: Update the users of the model**

- `cli.py`: `_make_default_model()` uses `uniform_rod(1.0, 0.2, 0.5)`, and the smoke test calls it. Input metadata: unit `m/s^2`, description `cart acceleration`.
- `animate_pendulum.py`: remove `PENDULUM_X_SIGN`, draw at `x + L * sin(theta)`, and correct the module docstring to clockwise.
- `tests/test_application.py`: build models with `uniform_rod`.

- [ ] **Step 6: Run all tests.** `PY -m pytest -q`. Expect all to pass.

- [ ] **Step 7: Commit** the changed files: `generate dynamics from energy, use acceleration input, fix mirrored animation`

---

### Task 2: Simulator interface

**Files:**
- Create: `src/invertedpen/simulators.py`
- Modify: `src/invertedpen/app/application.py`, `src/invertedpen/app/__init__.py`, `src/invertedpen/cli.py`
- Test: `tests/test_simulators.py` (new), `tests/test_application.py`

**Interfaces:**
- Consumes: `CartPoleModel` from Task 1.
- Produces:

```python
class Simulator(Protocol):
    state_size: int
    input_size: int
    def reset(self, state: np.ndarray) -> np.ndarray: ...            # returns the wrapped state
    def step(self, accel: np.ndarray, dt: float) -> np.ndarray: ...  # returns the wrapped state

class EquationSimulator:            # also has output(state) and energy(state), from the model
    def __init__(self, model: CartPoleModel) -> None: ...

SimulationApplication(simulator, config, controller=None, logger=None)
```

- [ ] **Step 1: Write the failing tests**

`tests/test_simulators.py`:

```python
def make_simulator():
    return EquationSimulator(CartPoleModel(CartPoleParameters.uniform_rod(1.0, 0.2, 0.5)))


def test_equation_simulator_moves_cart_with_commanded_acceleration():
    simulator = make_simulator()
    simulator.reset(np.zeros(4))
    for _ in range(100):
        state = simulator.step(np.array([2.0]), 0.01)
    np.testing.assert_allclose(state[[0, 2]], [1.0, 2.0])


def test_reset_wraps_angle():
    np.testing.assert_allclose(make_simulator().reset(np.array([0, 3 * np.pi, 0, 0])), [0, -np.pi, 0, 0])
```

`tests/test_application.py` (and wrap the existing models in `EquationSimulator`):

```python
def test_non_finite_command_is_rejected():
    application = make_application(steps=1)
    application.controller = lambda _state: np.array([np.nan])
    with pytest.raises(ValueError, match="finite"):
        application.run()
    assert application.state is ApplicationState.ERROR
```

- [ ] **Step 2: Run them.** `PY -m pytest -q tests/test_simulators.py tests/test_application.py`. Expect an import error for `invertedpen.simulators`.

- [ ] **Step 3: Implement**

- Move `_rk4_step` from `application.py` into `simulators.py`. `EquationSimulator` stores the current state and wraps the angle after each step.
- `SimulationApplication` calls `simulator.reset(...)` in its constructor and `simulator.step(control, dt)` in the loop. Keep the shape check before the reset. Raise `ValueError` if the command is not finite, before logging it.
- `Simulator` replaces `ContinuousPlant`, including in `app/__init__.py`. Optional `output` and `energy` are now looked up on the simulator.
- `cli.py` wraps the default model in `EquationSimulator`.

- [ ] **Step 4: Run all tests.** `PY -m pytest -q`. Expect all to pass.

- [ ] **Step 5: Commit** the changed files: `add simulator interface`

---

### Task 3: MuJoCo simulator

**Files:**
- Create: `src/invertedpen/models/cartpole.xml`, `src/invertedpen/mujoco_simulator.py`
- Modify: `pyproject.toml`
- Test: `tests/test_mujoco_simulator.py`

**Interfaces:**
- Consumes: `Simulator`, `EquationSimulator`, `CartPoleParameters`.
- Produces: `MujocoSimulator(parameters: CartPoleParameters)`, implementing `Simulator`, with public `model: mujoco.MjModel` and `data: mujoco.MjData`. No `output` or `energy`.

- [ ] **Step 1: Add the dependency.** Add `mujoco>=4.2` to `dependencies`, and `[tool.setuptools.package-data]` with `invertedpen = ["models/*.xml"]`. Run `PY -m pip install -e ".[dev]"`.

- [ ] **Step 2: Write the failing tests**

```python
PARAMETERS = CartPoleParameters.uniform_rod(1.0, 0.2, 0.5)


def test_accelerations_match_equations():
    equations, simulator = CartPoleModel(PARAMETERS), MujocoSimulator(PARAMETERS)
    model, data = simulator.model, simulator.data
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ACTUATION
    rng = np.random.default_rng(0)
    for _ in range(100):
        state, accel = rng.uniform(-3, 3, 4), rng.uniform(-10, 10)
        data.qpos[:], data.qvel[:] = state[:2], state[2:]
        data.qfrc_applied[0] = float(equations.force(state, accel))
        mujoco.mj_forward(model, data)
        expected = np.asarray(equations.dynamics(state, accel)).ravel()[2:]
        np.testing.assert_allclose(data.qacc, expected, atol=1e-6)


def test_same_commands_give_matching_motion():
    # Starts hanging: near upright, tiny differences grow quickly.
    start = np.array([0.0, np.pi, 0.3, 0.0])
    a, b = EquationSimulator(CartPoleModel(PARAMETERS)), MujocoSimulator(PARAMETERS)
    a.reset(start), b.reset(start)
    for k in range(100):
        accel = np.array([5 * np.sin(2 * np.pi * k * 0.01)])
        error = a.step(accel, 0.01) - b.step(accel, 0.01)
        error[1] = (error[1] + np.pi) % (2 * np.pi) - np.pi
        assert np.all(np.abs(error) < [0.005, 0.01, 0.02, 0.06])


def test_moving_cart_keeps_its_speed():
    simulator = MujocoSimulator(PARAMETERS)
    simulator.reset(np.array([0.0, np.pi, 0.5, 0.0]))
    for _ in range(50):
        state = simulator.step(np.zeros(1), 0.01)
    assert state[2] == pytest.approx(0.5, abs=0.02)


def test_reset_clears_previous_run():
    simulator = MujocoSimulator(PARAMETERS)
    start = np.array([0.0, 0.1, 0.0, 0.0])
    simulator.reset(start)
    first = simulator.step(np.ones(1), 0.01)
    simulator.reset(start)
    np.testing.assert_array_equal(simulator.step(np.ones(1), 0.01), first)


@pytest.mark.parametrize("dt", [0.0005, 0.0015])
def test_dt_must_be_multiple_of_mujoco_step(dt):
    simulator = MujocoSimulator(PARAMETERS)
    simulator.reset(np.zeros(4))
    with pytest.raises(ValueError, match="multiple"):
        simulator.step(np.zeros(1), dt)


def test_non_finite_command_is_rejected():
    simulator = MujocoSimulator(PARAMETERS)
    simulator.reset(np.zeros(4))
    with pytest.raises(ValueError, match="finite"):
        simulator.step(np.array([np.nan]), 0.01)
```

- [ ] **Step 3: Run them.** `PY -m pytest -q tests/test_mujoco_simulator.py`. Expect an import error for `invertedpen.mujoco_simulator`.

- [ ] **Step 4: Write `cartpole.xml`**, with a short comment per section, since the owner is learning MuJoCo. These settings are tested:

- `<option timestep="0.001" integrator="implicitfast"/>`
- Body `cart`: slide joint `slider`, axis `1 0 0`. Child body `pendulum`: hinge `hinge`, axis `0 1 0`, at the cart origin. No joint damping or friction.
- Both bodies have an explicit `<inertial>`, so geoms are only for display. All geoms have contacts off: rail, cart box, and a rod capsule named `rod` pointing up.
- `<velocity name="motor" joint="slider" kv="1000"/>`
- A light, and a camera `side` facing the plane: `pos="0 -2.5 0.2" xyaxes="1 0 0 0 0 1"`.

- [ ] **Step 5: Implement `mujoco_simulator.py`**

- Load the XML with `mujoco.MjSpec.from_file`, set gravity, masses, center of mass, inertias and rod length from `parameters`, then compile. Pendulum inertia is `(inertia, inertia, 1e-6)`. The cart's inertia doesn't matter; use 0.01 on each axis.
- `reset`: `mj_resetData`, set position and speed, set the target speed to `x_dot`, then `mj_forward`.
- `step`: for every 1 ms substep, `target_speed += accel * 0.001`, write it to `ctrl[0]`, then `mj_step`.
- Return the state with the angle wrapped. Leave `data.qpos` unwrapped.

- [ ] **Step 6: Run all tests.** `PY -m pytest -q`. Expect all to pass.

- [ ] **Step 7: Commit** the changed files: `add mujoco simulator`

---

### Task 4: Commands, viewer and docs

**Files:**
- Create: `src/invertedpen/viewer.py`
- Modify: `src/invertedpen/cli.py`, `src/invertedpen/app/application.py`, `AGENTS.md`, `README.md`, `NOTES.md`
- Delete: `docs/step1-design.md`, `docs/step1-plan.md`
- Test: `tests/test_cli.py`, `tests/test_viewer.py` (new)

**Interfaces:**
- Consumes: `MujocoSimulator`, `EquationSimulator`.
- Produces:
  - `simulate --plant equations|mujoco` (default `equations`) and `--view`
  - `SimulationApplication(..., on_step: Callable[[], None] | None = None)`, called after every step
  - `viewer.live_view(simulator: MujocoSimulator, dt: float)`, a context manager that yields the `on_step` function

- [ ] **Step 1: Write the failing tests**

`tests/test_cli.py`:

```python
@pytest.mark.parametrize("plant", ["equations", "mujoco"])
def test_simulate_runs_and_logs_each_plant(tmp_path, plant):
    assert main(["simulate", "--plant", plant, "--steps", "3", "--initial-theta", "0.1",
                 "--log-dir", str(tmp_path), "--no-plot"]) == 0
    metadata, arrays = load_run(next(tmp_path.iterdir()))
    assert metadata["configuration"]["plant"] == plant
    assert metadata["configuration"]["parameters"]["pendulum_length"] == 0.5
    assert arrays["state"].shape == (4, 4)


def test_view_requires_mujoco(capsys):
    with pytest.raises(SystemExit):
        main(["simulate", "--view", "--no-log"])
    assert "--plant mujoco" in capsys.readouterr().err
```

`tests/test_viewer.py`, with a fake window so no display is needed:

```python
def test_run_finishes_after_window_is_closed(monkeypatch):
    window = MagicMock()
    window.__enter__.return_value = window
    window.is_running.side_effect = [True] + [False] * 100
    monkeypatch.setattr(mujoco.viewer, "launch_passive", lambda *args, **kwargs: window)
    simulator = MujocoSimulator(CartPoleParameters.uniform_rod(1.0, 0.2, 0.5))
    with live_view(simulator, dt=0.01) as on_step:
        trajectory = SimulationApplication(simulator, SimulationConfig(steps=5), on_step=on_step).run()
    assert len(trajectory) == 6
    assert window.sync.call_count == 1
```

- [ ] **Step 2: Run them.** `PY -m pytest -q tests/test_cli.py tests/test_viewer.py`. Expect failures for the unknown `--plant` and missing `invertedpen.viewer`.

- [ ] **Step 3: Implement**

- `live_view` opens `mujoco.viewer.launch_passive` with the `side` camera. While the window is open, `on_step` calls `sync()` and sleeps to keep real time. Once it is closed, `on_step` returns immediately.
- After a run, keep the window open until the user closes it, and print `close the viewer window to continue`. Skip this if the run raised an error.
- `cli.py`: build the chosen simulator, log `"plant"` in the metadata, and call `parser.error("--view needs --plant mujoco")` where needed.

- [ ] **Step 4: Run all tests.** `PY -m pytest -q`. Expect all to pass.

- [ ] **Step 5: Try it for real**

```bash
PY -m invertedpen simulate --plant mujoco --initial-theta 0.1 --steps 300 --view --no-plot
```

Expect a window where the pendulum falls to the right while the cart holds still. If there is no display, say so and leave this to the owner.

- [ ] **Step 6: Update the docs, keeping them short**

- `AGENTS.md`: acceleration input, clockwise angle, new files, generated equations. Remove the known bug.
- `README.md`: `--plant`, `--view`, and what the project now simulates.
- `NOTES.md`: remove both "To fix" items and the note that the code uses force. Set "Now" to writing the LQR, with the target from the design. Note where it plugs in: any function `state -> np.array([accel])`, passed as `controller` to `SimulationApplication` in `cli._run_simulation`.
- Delete both step 1 documents.

- [ ] **Step 7: Commit** the changed files: `add plant selection and live viewer`
