# Step 1: MuJoCo model

Temporary working document. Delete it when step 1 is done.

## Goal

My equations and MuJoCo simulate the same pendulum behind one interface, ready for
the LQR controller, which I write myself. MPC, RL and the hardware use it later.

**Done when** both models give the same accelerations at random states, and the same
cart acceleration commands produce closely matching motion in both simulators.

**Target for my LQR afterwards:** from rest at 10° either way, within 0.5° and 1 cm of
upright within 5 s, in both simulators. (A throwaway test in MuJoCo took 2.8 s.)

**Not included:** LQR, swing-up, MPC, RL, track or motor limits, friction, sensor noise,
delay, config files, hardware.

## Approaches considered

1. **Evolve v1, with both simulators behind one interface. Chosen:** keeps logging,
   plots and tests.
2. Fresh v2: cleaner start, but repeats the setup for a similar result.
3. MuJoCo only: quickest to RL, but loses the equations that MPC needs.

## Design

### 1. Equations (`models/cartpole.py`)

- Write only `T`, `V`, `R` and `Q` by hand. SymPy derives and solves the equations,
  and the result is converted to CasADi once, when the model is created.
- The input becomes cart acceleration in m/s², replacing force.
- Two generated functions: `dynamics(state, accel)`, and `force(state, accel)`, the
  force needed to move the cart that way (used in tests, later for sizing the motor).
- `energy` comes from `T + V`. `output` still returns the state.
- The pendulum gets a center-of-mass distance and an inertia instead of being a point
  mass, with a helper that computes both for a uniform rod.
- Default: 1.0 kg cart and a uniform 0.2 kg, 0.5 m rod.

### 2. MuJoCo model (`models/cartpole.xml`)

- One sliding joint and one hinge, so it is planar by construction.
- The XML holds the structure. Masses, lengths and inertia are filled in from the same
  Python parameters as the equations, so the two can't drift apart.
- Acceleration command: add it up into a target speed, which a stiff simulated motor
  follows, much like a stepper.
- MuJoCo steps at 1 ms, the controller at 10 ms.

### 3. Shared interface

```python
simulator.reset(state)
state = simulator.step(accel, dt)
```

One implementation wraps the equations (existing RK4), the other wraps MuJoCo. The
loop, logger and controllers don't know which one is running.

### 4. Angle sign

Clockwise becomes the documented positive direction: positive `theta` leans toward
positive `x`. The dynamics already work this way and it matches MuJoCo's hinge, so only
the animation's sign changes. Old runs then also display correctly.

### 5. Commands

```bash
python -m invertedpen simulate --plant mujoco --initial-theta 0.17 --view
```

- `--plant equations|mujoco` (default `equations`)
- `--view` opens MuJoCo's live viewer (MuJoCo only)
- Plots and animation work for both.

There is no controller option yet, so the cart holds still while the pendulum falls. In v1 the cart
could roll freely.

## Tests

- **Generated vs. old equations:** apply the generated `force` to the old hand-written
  formulas (kept in the test only, point-mass case). The accelerations must match.
- **Energy:** its rate of change equals cart force times cart speed.
- **MuJoCo vs. equations:** at random states, apply the generated `force` in MuJoCo with
  the motor off. Both accelerations must match to about 1e-6.
- **Motor:** the simulated cart follows an acceleration command closely.
- **Same commands, both simulators:** the motions match closely over 1 s.
- **Animation:** a positive angle is drawn leaning right.

## New dependencies

`mujoco`, added to `pyproject.toml`.
