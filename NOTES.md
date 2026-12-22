# Development notes

**Goal:** swing up and balance a real pendulum with both MPC and RL, and learn
MuJoCo along the way.

## Roadmap

1. **Now:** LQR balancing, written by me. The MuJoCo model is done.
   - Target: from rest at 10° either way, within 0.5° and 1 cm of upright within 5 s, in
     both simulators.
   - A controller is any function `state -> np.array([accel])`. Pass it as `controller` to
     `SimulationApplication` in `cli._run_simulation`, and change `"controller"` in the
     metadata there so that plots include the input.
2. MPC swing-up in simulation, with limited track
3. RL swing-up in the same simulation
4. Build hardware, measure friction and delay, balance with LQR
5. MPC on hardware, then RL

## Decisions

- Evolve v1 instead of restarting.
- MuJoCo plays the real world; my equations are the model inside LQR and MPC.
- All controllers share one interface: measurements in, cart acceleration out (suits a
  stepper).

## Hardware ideas

- NEMA17 stepper, TMC2209 driver, GT2 belt, linear rail; AS5600 or ~600 PPR encoder.
- PC runs the controller, Arduino handles I/O over USB.
- Needs end stops, software limits and a kill switch.
