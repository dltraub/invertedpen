# Development notes

**Goal:** swing up and balance a real pendulum with both MPC and RL, and learn
MuJoCo along the way.

## Roadmap

1. **Done:** LQR balancing, written by me, and the MuJoCo model.
   - Target: from rest at 10° either way, within 0.5° and 1 cm of upright within 5 s, in
     both simulators.
   - A controller is any function `state -> np.array([accel])`. Add new ones in
     `cli._make_controller`.
2. **Done:** MPC swing-up in simulation, with limited track (±0.5 m)
   - Target: from hanging at rest, within 0.5° and 1 cm of upright within 5 s, in both
     simulators.
3. **Next:** RL swing-up in the same simulation
4. Build hardware, measure friction and delay, balance with LQR
5. MPC on hardware, then RL

## Decisions

- Evolve v1 instead of restarting.
- MuJoCo plays the real world; my equations are the model inside LQR and MPC.
- MPC uses `ca.Opti` with IPOPT. Revisit acados for the hardware if solve times (about 5 ms,
  with peaks above the 10 ms control step) are a problem.
- All controllers share one interface: measurements in, cart acceleration out (suits a
  stepper).

## LQR weights

Initial guesses, from Bryson's rule (the values in `src/invertedpen/config/config.yml` are now the
last tuning below):
`weight = 1 / (acceptable max)^2`, in SI units and radians.

| Signal | Acceptable max | Weight |
|---|---|---|
| x | 0.25 m | 16 |
| theta | 10° = 0.1745 rad | 32.8 |
| x_dot | 0.5 m/s | 4 |
| theta_dot | 4π = 12.57 rad/s | 0.00633 |
| input (R) | 10 m/s² | 0.01 |

The maxima are preferences, not limits: LQR does not enforce them.

I tuned this for bettler settling time and lower inputs to [50.0, 35.0, 4.0, 0.01], [0.1]
Even lower settling time and max input was reached with [7, 0, 0, 0] [0.01]

## MPC

50 steps of 0.02 s (1 s ahead), re-solved every 0.01 s. Measured on 2026-12-27 with the
weights in the config, from rest at x = 0 (MuJoCo; the equations differ by at most 0.03 s
and 4 mm):

| Start angle | Track | Settling time | Furthest x |
|---|---|---|---|
| 180° (hanging) | ±0.5 m | 2.1 s | 0.33 m |
| 180° (hanging) | ±0.3 m | 2.8 s | 0.29 m |
| 29° | ±0.5 m | 2.1 s | 0.19 m |
| 10° | ±0.5 m | 1.6 s | 0.13 m |

Solve time on my laptop (i7-11800H): about 5 ms typically, up to 25 ms during the swing-up,
and 40-90 ms for the first solve, which has no previous plan to start from. From hanging,
7-13% of the solves take longer than the 10 ms control step, so this is not real-time yet.

- Keep `horizon * step` near 1 s. With 0.5 s the cart uses almost the whole track.
- With `max_accel` 5 it never swings up at horizon 50; horizon 75 works.
- Slowest useful swing-up (MuJoCo sweep, 2026-12-27): `max_speed` 1.0, `max_accel` 6,
  `horizon` 75. Settles in 2.8 s, uses 0.25 m and needs 10.5 N without cart friction. At
  horizon 50 it does not swing up below about 1.2 m/s. Solves are slower: 8 ms typically, up
  to 41 ms, 27% above 10 ms.
- Hinge friction the MPC does not know about (0.002 N m s/rad) can push the cart to or off
  the track end, so add the measured friction to the model.
- All MPC numbers above are for the old pendulum (1 kg cart, 0.2 kg and 0.5 m rod) and
  `slack_weight` 1000. With the planned one (0.5 kg, 0.1 kg, 0.4 m), `max_speed` 1.0,
  `max_accel` 6 and `horizon` 75 settle in 2.8 s, use 0.25 m and need 5.3 N. LQR from 10°
  settles as fast with up to 40 ms of delay, barely copes with 50 ms and fails at 60 ms.
- A 0.2 m rod also works, but falls faster: LQR barely copes with 40 ms and fails at 50 ms.
- `slack_weight` 1000 let the 0.4 m pendulum leave a ±0.3 m track from 29°; 3000 was enough,
  now 10000. Raise it further if running into walls is still a problem.

## Hardware ideas

- NEMA17 stepper, TMC2209 driver, GT2 belt, linear rail; AS5600 or ~600 PPR encoder.
- PC runs the controller, Arduino handles I/O over USB.
- Needs end stops, software limits and a kill switch.

## Hardware requirements

For the planned pendulum (0.5 kg cart, 0.1 kg and 0.4 m rod) and the slow swing-up
(`max_speed` 1.0, `max_accel` 6, `horizon` 75).

- Cart: 15 N at 1.2 m/s (18 W). The simulation needs 5-7 N; the rest covers friction and
  rotor inertia.
- Motor: NEMA17, about 48 mm long, no gearbox, 1.5-2 A or more, about 3 mH or less. At least
  0.19 Nm at 900 rpm on its torque curve, at the voltage used. Ignore the holding torque.
  Candidate: 17HS19-1684S, estimated 0.20 Nm at 900 rpm and 24 V; check its own curve.
- Pulley: GT2, 40 teeth, bore to fit the motor shaft.
- Driver and supply: DM542T (20-50 V) with a 36 V, 3 A mains supply. The TMC2209 only takes
  about 28 V.
- Rail: about 1.2 m for ±0.5 m of travel, more than 0.4 m above the table.
- Delay from measurement to motion: at most 20 ms for MPC, 40 ms for LQR.

Conversions, with force in N, torque in Nm, speed in m/s and 2 mm belt pitch (GT2):

| Wanted | Formula | 40 teeth |
|---|---|---|
| Travel per turn | teeth * 0.002 m | 0.08 m |
| Pulley radius | teeth * 0.002 / (2 pi) | 0.0127 m |
| Torque | force * radius | force * 0.0127 |
| Motor speed in rpm | speed * 60 / travel per turn | speed * 750 |
| Cart mass effect | extra force = extra mass * accel | same |
| Power in W | force * speed = torque * rpm * 2 pi / 60 | same |

1 Nm = 100 Ncm.
