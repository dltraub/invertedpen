# Development notes

**Goal:** swing up and balance a real pendulum with both MPC and RL, and learn
MuJoCo along the way.

## Roadmap

1. **Now:** MuJoCo model, checked against my equations, balanced with LQR
2. MPC swing-up in simulation, with limited track
3. RL swing-up in the same simulation
4. Build hardware, measure friction and delay, balance with LQR
5. MPC on hardware, then RL

## Decisions

- Evolve v1 instead of restarting.
- MuJoCo plays the real world; my equations are the model inside LQR and MPC.
- All controllers share one interface: measurements in, cart acceleration out
  (suits a stepper). The code still uses force.

## To fix

- Pendulum is mirrored in the animation (angle sign differs from the dynamics).
- Equations assume a point mass. For a uniform rod, use 2/3 of its length.

## Hardware ideas

- NEMA17 stepper, TMC2209 driver, GT2 belt, linear rail; AS5600 or ~600 PPR encoder.
- PC runs the controller, Arduino handles I/O over USB.
- Needs end stops, software limits and a kill switch.
