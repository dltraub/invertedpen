# Nonlinear MPC Swing-up Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. **Task 2 steps marked (Daniel) are written by Daniel: stop there and wait.**

**Goal:** One nonlinear MPC swings the pendulum up and balances it on a limited track, in both simulators.

**Architecture:** A new `NMPC` class turns a state into a cart acceleration, like `LQR` does, so the loop stays controller-agnostic. It solves a multiple-shooting problem with `ca.Opti` and IPOPT at every control step, warm-started from the previous solution. The application loop enforces the real track limit for every controller; the MPC plans to stay 1 cm inside it.

**Tech Stack:** Python >= 3.11, CasADi (`Opti`, IPOPT), NumPy, pytest. No new dependencies.

**Spec:** Roadmap step 2 in `NOTES.md`, plus the decisions below.

## Global Constraints

- Success: from rest hanging down at `x = 0`, within 0.5° and 1 cm of upright by 5 s and until the run ends, never leaving the track, with both `equations` and `mujoco`.
- Track limit ±0.5 m by default, changed in one place: `--track-limit`.
- MPC throughout; no LQR handover.
- State `[x, theta, x_dot, theta_dot]`, `theta = 0` upright, wrapped to [-pi, pi). Input is cart acceleration, shape `(1,)`.
- `--controller` defaults to `lqr`; its weights and gain must not change.
- Simulation waits for the solver. No real-time work (that is step 5).
- Run tests with `env -u PYTHONPATH conda run -n invpen python -m pytest -q`.

## Review Focus

1. Hanging *exactly* at rest: must swing up, not return zero input (Task 2).
2. `theta` jumping between -pi and pi: the plan must stay continuous (Task 2).
3. A state outside the planned track range: must still return an input, not fail as infeasible (Task 2).
4. The solver does not converge: the run must stop with the solver's status, not apply a bad input (Task 2).
5. A track shorter than the default: `--track-limit 0.3` must still work (Task 4).

## Files

| File | Change |
|---|---|
| `src/invertedpen/app/application.py` | Stop a run that leaves the track |
| `src/invertedpen/control/NMPC.py` | New: the MPC |
| `src/invertedpen/cli.py` | `--track-limit`, `--controller`, `--horizon`, per-controller weights |
| `src/invertedpen/comparison.py` | Label MPC runs |
| `tests/test_application.py`, `tests/test_nmpc.py` (new), `tests/test_cli.py`, `tests/test_comparison.py` | Tests |
| `README.md`, `AGENTS.md`, `NOTES.md` | Short updates |

Work on a branch: `git switch -c control/mpc`.

---

### Task 1: Track limit (Claude)

**Files:** Modify `app/application.py`, `cli.py`. Test `tests/test_application.py`, `tests/test_cli.py`.

**Interfaces:**
- Produces: `SimulationConfig.track_limit: float = float("inf")`; `args.track_limit: float`, default 0.5; logged as `configuration.simulation.track_limit`.

This applies to LQR too, since the track is physical. LQR from 10° and 20° stays within 0.35 m. From 30° it diverges, and will now stop at the track end instead of running off to 97 m.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_application.py (also import SimulationLogger and load_run)
def test_leaving_the_track_stops_and_saves_the_run(tmp_path) -> None:
    simulator = EquationSimulator(
        CartPoleModel(CartPoleParameters.uniform_rod(1.0, 0.2, 0.5))
    )
    application = SimulationApplication(
        simulator,
        SimulationConfig(steps=100, track_limit=0.5),
        lambda _state: np.array([10.0]),
        logger=SimulationLogger(tmp_path),
    )
    with pytest.raises(RuntimeError, match="left the track"):
        application.run()

    assert application.state is ApplicationState.ERROR
    metadata, _ = load_run(next(tmp_path.iterdir()))
    assert metadata["status"] == "incomplete"


@pytest.mark.parametrize("limit", [0.0, -1.0, float("nan")])
def test_config_rejects_invalid_track_limit(limit) -> None:
    with pytest.raises(ValueError, match="track_limit"):
        SimulationConfig(track_limit=limit)


# tests/test_cli.py
@pytest.mark.parametrize(
    ("options", "limit"), [([], 0.5), (["--track-limit", "0.3"], 0.3)]
)
def test_simulate_logs_the_track_limit(tmp_path, options, limit) -> None:
    assert _simulate(tmp_path, *options)["simulation"]["track_limit"] == limit


def test_simulate_rejects_invalid_track_limit(capsys) -> None:
    with pytest.raises(SystemExit):
        main(["simulate", "--no-log", "--track-limit", "0"])
    assert "error: --track-limit" in capsys.readouterr().err
```

- [ ] **Step 2: Run them.** Expected: FAIL (no `track_limit`).
- [ ] **Step 3: Implement.** Validate as `max_accel` is validated. In `run()`, after appending the new state and calling `on_step`, raise `RuntimeError(f"cart left the track: x = {x:.3f} m, limit +/-{limit:g} m")` if `abs(x) > track_limit`. Do not check the initial state: `--steps 0` with `x = 1` must keep working. Add `--track-limit` next to `--max-accel` and pass it to `SimulationConfig` and the metadata.
- [ ] **Step 4: Run the full suite.** Expected: PASS.
- [ ] **Step 5: Commit** `add track limit`.

---

### Task 2: The MPC (Daniel writes the class, Claude the tests)

**Files:** Create `control/NMPC.py`, `tests/test_nmpc.py`.

**Interfaces:**
- Consumes: `CartPoleModel.dynamics(state, accel)`, which accepts CasADi symbols.
- Produces:

```python
class NMPC:
    def __init__(
        self,
        model: CartPoleModel,
        Q: np.ndarray,              # (4, 4), diagonal
        R: np.ndarray,              # (1, 1)
        max_accel: float,           # m/s^2
        track_limit: float,         # m, the real limit
        horizon: int = 50,          # number of MPC steps, N
        step: float = 0.02,         # length of one MPC step in s, h
        max_iterations: int = 500,
    ) -> None: ...

    predicted_states: np.ndarray | None  # (4, N + 1) after a solve
    predicted_inputs: np.ndarray | None  # (1, N) after a solve

    def do_MPC(self, state: np.ndarray) -> np.ndarray: ...  # shape (1,)
```

**The problem to solve at each control step**, with `X` (4 x N+1), `U` (1 x N), slack `s` (1 x N) and the measured state as an `opti.parameter`:

```
stage(x, u) = q_x x^2 + q_theta 2(1 - cos theta) + q_xd x_dot^2 + q_thd theta_dot^2 + r u^2

minimize    sum_k h * stage(X_k, U_k)  +  10 * stage(X_N, 0)  +  1000 * sum_k s_k
subject to  X_0 = measured state
            X_{k+1} = RK4(X_k, U_k, h)
            |U_k| <= max_accel
            |x_{k+1}| <= track_limit - 0.01 + s_k,   s_k >= 0
```

Why it looks like this:
- `2(1 - cos theta)` equals `theta^2` near upright, so weights mean the same as in LQR, but it doesn't care about full turns.
- The track limit is **soft**. With a hard limit, 5 solves failed on a ±0.3 m track because tiny model errors made the problem infeasible. The slack costs so much that it is only used when unavoidable.
- `h = 0.02` is longer than the 0.01 s control step. That gives a 1 s horizon with only 50 steps; re-solving every 0.01 s is fine.

- [ ] **Step 1 (Claude): Write the failing tests**

```python
# tests/test_nmpc.py
import numpy as np
import pytest

from invertedpen.control.NMPC import NMPC
from invertedpen.models.cartpole import CartPoleModel, CartPoleParameters
from invertedpen.simulators import EquationSimulator

MODEL = CartPoleModel(CartPoleParameters.uniform_rod(1.0, 0.2, 0.5))
HANGING = np.array([0.0, -np.pi, 0.0, 0.0])


def make_mpc(**options) -> NMPC:
    return NMPC(
        MODEL,
        Q=np.diag([5.0, 10.0, 0.1, 0.1]),
        R=np.array([[0.01]]),
        max_accel=10.0,
        track_limit=0.5,
        **options,
    )


def test_upright_at_rest_needs_no_input() -> None:
    accel = make_mpc().do_MPC(np.zeros(4))

    assert accel.shape == (1,)
    np.testing.assert_allclose(accel, 0, atol=1e-4)


def test_mirrored_states_get_mirrored_inputs() -> None:
    state = np.array([0.02, 0.03, 0.0, 0.0])

    np.testing.assert_allclose(
        make_mpc().do_MPC(state), -make_mpc().do_MPC(-state), atol=1e-4
    )


def test_hanging_at_rest_starts_a_swing_up_within_the_limits() -> None:
    mpc = make_mpc()
    accel = mpc.do_MPC(HANGING)

    assert abs(accel[0]) > 1
    assert np.abs(mpc.predicted_inputs).max() <= 10 + 1e-6
    assert np.abs(mpc.predicted_states[0]).max() <= 0.49 + 1e-6
    assert abs(mpc.predicted_states[1, -1]) < 0.5


def test_prediction_follows_the_model() -> None:
    mpc = make_mpc()
    mpc.do_MPC(HANGING)
    simulator = EquationSimulator(MODEL)
    simulator.reset(HANGING)

    for k in range(50):
        error = simulator.step(mpc.predicted_inputs[:, k], 0.02)
        error = error - mpc.predicted_states[:, k + 1]
        error[1] = (error[1] + np.pi) % (2 * np.pi) - np.pi
        np.testing.assert_allclose(error, 0, atol=1e-5)


def test_prediction_stays_continuous_when_the_angle_wraps() -> None:
    mpc = make_mpc()
    mpc.do_MPC(np.array([0.0, -np.pi + 0.01, 0.0, -1.0]))
    before = mpc.predicted_states[1, 1]
    mpc.do_MPC(np.array([0.0, np.pi - 0.01, 0.0, -1.0]))

    assert abs(mpc.predicted_states[1, 0] - before) < 0.1


def test_state_outside_the_track_is_planned_back_inside() -> None:
    mpc = make_mpc()
    accel = mpc.do_MPC(np.array([0.6, 0.0, 0.0, 0.0]))

    assert np.isfinite(accel).all()
    assert abs(mpc.predicted_states[0, -1]) < 0.49


def test_solver_failure_is_raised() -> None:
    with pytest.raises(RuntimeError, match="Maximum_Iterations_Exceeded"):
        make_mpc(max_iterations=1).do_MPC(HANGING)
```

- [ ] **Step 2 (Claude): Run them.** Expected: FAIL, `No module named 'invertedpen.control.NMPC'`. Then hand over.
- [ ] **Step 3 (Daniel): Build the problem once, in `__init__`.** Only the parameter value and initial guess change per call. Suggested order: dynamics constraints, cost, input limit, soft track limit.
  - Solver: `opti.solver("ipopt", {"expand": True, "print_time": False}, {"print_level": 0, "sb": "yes", "max_iter": max_iterations})`. `expand` makes it much faster.
  - `test_upright...`, `test_mirrored...` and `test_solver_failure...` should pass once a basic `do_MPC` calls `opti.solve()`, which already raises with the solver status. Don't catch it.
- [ ] **Step 4 (Daniel): Add the first guess.** Use the measured state in every column, but let `theta` go linearly from its measured value to 0, with zero inputs. With a constant guess, hanging at rest is a stationary point and IPOPT returns "do nothing".
- [ ] **Step 5 (Daniel): Add the warm start.** Store the solution in `predicted_*` and use it as the next guess; no time shift needed. Before solving, add the multiple of 2π to the measured `theta` that brings it closest to `predicted_states[1, 0]`.
- [ ] **Step 6: Run** `pytest tests/test_nmpc.py -q`. Expected: 7 passed. If `test_prediction_follows_the_model` fails, look at RK4 first.
- [ ] **Step 7: Commit** `add nonlinear mpc`.

---

### Task 3: Command line and comparison (Claude)

**Files:** Modify `cli.py`, `comparison.py`. Test `tests/test_cli.py`, `tests/test_comparison.py`.

**Interfaces:**
- Consumes: `NMPC(...)`, `do_MPC`, `args.track_limit`.
- Produces: `--controller {lqr,mpc}` (default `lqr`), `--horizon N` (default 50). Logged as `configuration.controller = "mpc"` and `configuration.mpc = {"Q", "R", "horizon", "step"}`; MPC runs have no `lqr` entry.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_cli.py
def test_simulate_logs_the_mpc_settings(tmp_path) -> None:
    configuration = _simulate(tmp_path, "--controller", "mpc", "--horizon", "30")

    assert configuration["controller"] == "mpc"
    assert configuration["mpc"] == {
        "Q": [5.0, 10.0, 0.1, 0.1], "R": 0.01, "horizon": 30, "step": 0.02
    }
    assert "lqr" not in configuration


def test_weight_options_also_set_the_mpc_weights(tmp_path) -> None:
    options = ["--controller", "mpc", "--q", "1", "2", "3", "4", "--r", "0.5"]
    mpc = _simulate(tmp_path, *options)["mpc"]

    assert mpc["Q"] == [1.0, 2.0, 3.0, 4.0]
    assert mpc["R"] == 0.5


def test_simulate_rejects_an_invalid_horizon(capsys) -> None:
    with pytest.raises(SystemExit):
        main(["simulate", "--no-log", "--controller", "mpc", "--horizon", "0"])
    assert "error: --horizon" in capsys.readouterr().err


# tests/test_comparison.py (also import weights_label)
@pytest.mark.parametrize("controller", ["lqr", "mpc"])
def test_weights_label_names_the_controller(controller) -> None:
    metadata = {"configuration": {controller: {"Q": [5, 10, 0.1, 0.1], "R": 0.01}}}

    assert weights_label(metadata) == f"{controller} Q=(5, 10, 0.1, 0.1) R=0.01"
```

- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.**
  - `--q` and `--r` default to `None`, and `main` fills them in per controller before validating: LQR `[7, 0, 0, 0]`, `0.01` (unchanged); MPC `[5, 10, 0.1, 0.1]`, `0.01`. State both defaults in the help text.
  - Build only the selected controller. Pass the MPC `max_accel`, `track_limit`, `horizon` and `step=max(0.02, args.dt)`, so an input is never held longer than planned.
  - `weights_label` uses whichever of `lqr` or `mpc` was logged, prefixed with its name; otherwise still `not logged`.
- [ ] **Step 4: Run the full suite.** Expected: PASS, including the existing LQR default tests.
- [ ] **Step 5: Commit** `add mpc to the command line and comparison`.

---

### Task 4: Swing-up acceptance and docs (Claude)

**Files:** Test `tests/test_cli.py`. Modify `README.md`, `AGENTS.md`, `NOTES.md`.

- [ ] **Step 1: Write the acceptance test** (about 3 s per case)

```python
# tests/test_cli.py (also import run_metrics)
@pytest.mark.parametrize("plant", ["equations", "mujoco"])
@pytest.mark.parametrize("track_limit", [0.5, 0.3])
def test_mpc_swings_up_and_balances(tmp_path, plant, track_limit) -> None:
    arguments = [
        "simulate", "--controller", "mpc", "--plant", plant, "--steps", "600",
        "--initial-theta", str(np.pi), "--track-limit", str(track_limit),
    ]  # fmt: skip
    assert main([*arguments, "--log-dir", str(tmp_path), "--no-plot"]) == 0

    metrics = run_metrics(load_run(next(tmp_path.iterdir()))[1])
    assert metrics["settling_time"] is not None
    assert metrics["settling_time"] <= 5
    assert metrics["peak_x"] <= track_limit
```

- [ ] **Step 2: Run it.** Expected: 4 passed. The prototype settled in about 2.1 s at ±0.5 m and 2.7 s at ±0.3 m, in both simulators. Much slower points to the warm start or cost in Task 2; don't loosen the test.
- [ ] **Step 3: Watch it:** `invertedpen simulate --controller mpc --plant mujoco --view --steps 600 --initial-theta 3.14159 --tag swingup`
- [ ] **Step 4: Update the docs.** README: the command above, `--controller`, `--horizon`, `--track-limit`, and that a shorter track may need retuning. AGENTS: one line for `control/NMPC.py`, and fix the outdated claim that `src/control/` is a placeholder. NOTES: mark steps 1 and 2 done, and replace the framework question with the decision (`ca.Opti` now; revisit acados for hardware if solve times are a problem).
- [ ] **Step 5: Run the full suite.** Expected: PASS.
- [ ] **Step 6: Commit** `test mpc swing-up and update docs`. Delete this plan once merged, as with step 1.

## Known limits

- A slack weight of 100, as first planned, let the MPC leave the track from about 0.5 rad. The final review found this; it is now 1000.
- Prototype solves took about 5 ms typically and up to 22 ms from hanging at ±0.5 m (46 ms from 2 rad), so some already exceed the 10 ms control step. That doesn't matter in simulation but will in step 5.
