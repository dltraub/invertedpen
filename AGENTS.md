# Agent guide

Simulation and control of a planar inverted pendulum on a cart, to be transferred
to real hardware. `README.md` covers usage; `NOTES.md` is the owner's notes and roadmap.

## Working rules

- Work on the current roadmap step only. Don't build for later steps.
- Ask before significant architecture changes or when a requirement is ambiguous.
- Don't modify unrelated files.
- New features need tests. Run the full suite before calling a task done.
- Keep docs to `AGENTS.md`, `README.md` and `NOTES.md`, and keep them short.

## Commands

Conda env `invpen`, Python >= 3.11. Clear `PYTHONPATH`: it points at ROS, whose
pytest plugins break test collection.

```bash
env -u PYTHONPATH conda run -n invpen python -m pip install -e ".[dev]"
env -u PYTHONPATH conda run -n invpen python -m pytest -q
```

## Conventions

- SI units, radians. State `[x, theta, x_dot, theta_dot]`, positive `x` right.
- `theta = 0` is upright and clockwise is positive, so positive `theta` leans toward
  positive `x`. Wrapped to [-pi, pi).
- Input is the cart acceleration in m/s^2, shape `(1,)`, held between control steps.
- `input[k]` acts over `[time[k], time[k+1])`; the final sample repeats the last input.

## Code

Paths are relative to `src/invertedpen/`.

`cli.py` (parsing, wiring) -> `app/application.py` (loop) -> logger -> offline plots.

- `app/application.py`: the loop. Depends on the `Simulator` protocol (`reset`, `step`),
  never on a concrete one. A controller is a callable `state -> accel`.
- `sim/simulators.py`: the protocol and `EquationSimulator` (fixed-step RK4).
- `sim/mujoco_simulator.py`, `models/cartpole.xml`: the MuJoCo version. A stiff speed-controlled
  motor follows the integrated acceleration command. 1 ms physics step.
- `models/cartpole.py`: frictionless model. Write only the energies and forces by hand;
  the CasADi functions are generated from them. `CartPoleParameters` feeds both simulators.
- `control/LQR.py`, `control/NMPC.py`: the controllers. `NMPC` solves a multiple-shooting
  problem with `ca.Opti` and IPOPT at every step, warm-started from its last plan. Its track
  limit is soft; `app/application.py` enforces the real one.
- `sim/viewer.py`: live MuJoCo window.
- `sim/simulation_logging.py`: `log(step, **signals)`, `finalize()`, `load_run()`.
  Every sample needs the same signals and shapes. Failed runs are saved as `incomplete`.
- `plotting/`: `plotting.py`, `comparison.py` and `animate_pendulum.py` read logged runs only,
  no model imports. `comparison.py` holds the tuning metrics and the `compare` table.
- New entry points are CLI subcommands, not standalone scripts.
- `config/config.yml` holds the default settings, `config/config.py` loads and checks them.
  A new setting goes in both and in the repo's `tests/config.yml`, which keeps tests
  independent of tuning.
