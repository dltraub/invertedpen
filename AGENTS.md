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

- SI units, radians. State `[x, theta, x_dot, theta_dot]`, positive `x` right,
  `theta = 0` upright, wrapped to [-pi, pi).
- Input is currently a horizontal force in N, held constant between control steps.
- `input[k]` acts over `[time[k], time[k+1])`; the final sample repeats the last input.
- **Known bug:** the dynamics treat clockwise `theta` as positive, but the animation
  draws counter-clockwise as positive, so it shows the pendulum mirrored.

## Code

`cli.py` (parsing, wiring) -> `app/application.py` (loop) -> logger -> offline plots.

- `app/application.py`: fixed-step RK4 loop. Depends on the `ContinuousPlant`
  protocol, never on a concrete model. A controller is a callable `state -> input`.
  `output` and `energy` are optional on a plant.
- `models/cartpole.py`: point-mass pendulum, no friction. The CasADi dynamics are
  hand-written, not generated from the SymPy derivation, so change both together.
- `simulation_logging.py`: `log(step, **signals)`, `finalize()`, `load_run()`.
  Every sample needs the same signals and shapes. Failed runs are saved as `incomplete`.
- `plotting.py`, `animate_pendulum.py`: read logged runs only, no model imports.
- New entry points are CLI subcommands, not standalone scripts.
- Default parameters are hardcoded in `cli.py`. `src/control/` and
  `config/params.yml` are placeholders.
