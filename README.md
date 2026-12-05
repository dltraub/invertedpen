# invertedpen

Simulation and control experiments for an inverted pendulum on a cart. The
plant is derived from an energy description (Euler–Lagrange in SymPy) and
simulated numerically with CasADi. The long-term goal is to test controllers
(LQR, swing-up, MPC) in simulation before building and running the system on
real hardware.

## Installation

Requires Python ≥ 3.11. The project uses the `invpen` conda environment:

```bash
conda activate invpen
python -m pip install -e ".[dev]"
```

Dependencies: `casadi`, `numpy`, `sympy`, `matplotlib` (`pytest` for dev).

## Usage

Both `invertedpen …` and `python -m invertedpen …` call the same CLI.

```bash
invertedpen smoke-test                       # check the install

invertedpen simulate --steps 500 --dt 0.01 --initial-theta 0.1 --tag test
invertedpen plot     [--tag test]            # plot a saved run (latest by default)
invertedpen animate  [--tag test] [--camera fixed|follow] [--fps 30] [--speed 1.0]
```

`simulate` options:

| Option | Meaning |
|---|---|
| `--steps`, `--dt` | number of steps and step size in s (default 100, 0.01) |
| `--initial-state X TH XD THD` | full initial state |
| `--initial-x`, `--initial-theta`, `--initial-x-dot`, `--initial-theta-dot` | set single components (override `--initial-state`) |
| `--tag`, `--log-dir` | run name and output directory (default `artifacts/runs`) |
| `--no-log` | don't save the run |
| `--no-plot`, `--separate-windows` | skip plots, or one window per signal |

Each logged run is written to
`artifacts/runs/<UTC timestamp>_<tag>_<id>/` with `trajectory.npz` (signals)
and `metadata.json` (configuration, units, git commit, package versions,
status). Failed runs are still saved, marked `incomplete`.

## Conventions

- State `x = [x, θ, ẋ, θ̇]`, generalized coordinates `q = [x, θ]`, input `u = [F]`
- `θ = 0` is upright, positive θ is counter-clockwise, positive x is to the right
- θ is wrapped to (−π, π] during simulation; plots show it unwrapped in degrees
- Logged input is zero-order hold: `input[k]` acts over `[time[k], time[k+1])`

## Testing

```bash
python -m pytest -q
```

If `PYTHONPATH` points at a ROS installation, its pytest plugins break test
collection. Run with it cleared:
`env -u PYTHONPATH conda run -n invpen python -m pytest -q`.

## Project structure

```
src/invertedpen/
  cli.py                  argument parsing and wiring
  app/                    simulation loop (RK4, state machine INIT → BALANCE → STOP / ERROR)
  models/cartpole.py      energy-based cart-pole model, generic Euler–Lagrange derivation
  simulation_logging.py   run logger and load_run()
  plotting.py             offline state plots from saved runs
  animate_pendulum.py     offline animation from saved runs
tests/                    unit tests
docs/                     requirements, architecture, decisions
```

`AGENTS.md` holds the full project spec and modeling approach.

## Current state

Working:
- Frictionless cart-pole model with energy-based derivation
- Fixed-step RK4 simulation with a zero-input controller
- Run logging with provenance, plus plotting and animation of saved runs
- Unit tests for model, application, logging, CLI, plotting and animation

Not yet implemented:
- Controllers: linearization about upright and discrete LQR come next, then
  swing-up (iLQR), MPC and a state estimator. `src/control/` contains only
  empty placeholders.
- Config files: `src/invertedpen/config/params.yml` is empty; parameters are
  hardcoded (m_cart = 1.0 kg, m_pend = 0.2 kg, l = 0.5 m).
- Friction, actuator model, sensor noise and delay, separate integration step
  from control period, hardware interface.
