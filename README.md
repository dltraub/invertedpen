# invertedpen

Simulation and control of an inverted pendulum on a cart.

It currently simulates a frictionless cart-pole without a controller, and logs,
plots and animates the runs.

## Install

```bash
conda activate invpen          # Python >= 3.11
python -m pip install -e ".[dev]"
```

## Use

```bash
invertedpen smoke-test                                        # check the install
invertedpen simulate --steps 500 --initial-theta 0.1 --tag test
invertedpen plot --tag test                                   # default: latest run
invertedpen animate --tag test --camera follow --speed 0.5
```

Add `--help` to a command for all options. Useful for `simulate`: `--dt`,
`--initial-state X THETA X_DOT THETA_DOT`, `--no-log`, `--no-plot`.

Runs are saved to `artifacts/runs/<time>_<tag>_<id>/`: `trajectory.npz` holds the
signals, `metadata.json` the settings and versions.

Units are SI and angles are radians (plots use degrees). `theta = 0` is upright.

## Test

```bash
env -u PYTHONPATH python -m pytest -q    # a ROS PYTHONPATH breaks pytest
```
