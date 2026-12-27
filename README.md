# invertedpen

Simulation and control of an inverted pendulum on a cart.

It balances a frictionless cart-pole with LQR, or swings it up and balances it on a limited
track with nonlinear MPC. The plant is simulated either with equations derived from its
energy or with MuJoCo. Runs are logged and can be plotted
and animated.

## Install

```bash
conda activate invpen          # Python >= 3.11
python -m pip install -e ".[dev]"
```

## Use

```bash
invertedpen smoke-test                                        # check the install
invertedpen simulate --steps 500 --initial-theta 0.1 --tag test
invertedpen simulate --plant mujoco --view --steps 500 --initial-theta 0.1
invertedpen simulate --controller mpc --plant mujoco --view --steps 600 --initial-theta 3.14159 --tag swingup
invertedpen plot --tag test                                   # default: latest run
invertedpen simulate --initial-theta 0.1745 --steps 1000 --q 50 5 1 0 --r 1 --tag tune
invertedpen compare --tag tune --last 3                       # table and overlaid plots
invertedpen animate --tag test --camera follow --speed 0.5
```

All defaults (time step, steps, track limit, weights, MPC horizon, pendulum, ...) are in
`src/invertedpen/config/config.yml`; command-line options override them for one run.

Add `--help` to a command for all options. Useful for `simulate`: `--dt`,
`--initial-state X THETA X_DOT THETA_DOT`, `--no-log`, `--no-plot`.

`--plant` picks the simulator, `equations` (default) or `mujoco`. `--view` opens the live
MuJoCo viewer; close its window to continue. MuJoCo needs `--dt` in multiples of 0.001.

`--controller` picks `lqr` (default) or `mpc`. `--horizon` sets the number of MPC prediction
steps.

`--q X THETA X_DOT THETA_DOT` and `--r` set the weights of the chosen controller, which are
saved with the run. `compare` reports settling time as the time to stay within 1 cm and
0.5° of upright. `--max-accel` and `--max-speed` limit the cart
acceleration and speed for every controller; the MPC also plans within them.
A run stops with an error if the cart gets further than `--track-limit` from
the center. The MPC plans within this limit; a shorter track may need other weights.

To not save runs by default, set `log: false` in the config; `--log` and `--no-log` override
it for one run. Plots are only shown for saved runs.

Runs are saved to `artifacts/runs/<time>_<tag>_<id>/`: `trajectory.npz` holds the
signals, `metadata.json` the settings and versions.

Units are SI and angles are radians (plots use degrees). `theta = 0` is upright and
clockwise is positive. The input is the cart acceleration.

## Test

```bash
env -u PYTHONPATH python -m pytest -q    # a ROS PYTHONPATH breaks pytest
```
