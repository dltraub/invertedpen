"""Cart-pole simulated by the MuJoCo physics engine."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from ..models.cartpole import CartPoleParameters

MODEL_PATH = Path(__file__).parent.parent / "models" / "cartpole.xml"
INSTABILITY_WARNINGS = (
    mujoco.mjtWarning.mjWARN_BADQPOS,
    mujoco.mjtWarning.mjWARN_BADQVEL,
    mujoco.mjtWarning.mjWARN_BADQACC,
)


class MujocoSimulator:
    """Simulate ``models/cartpole.xml`` with the given physical parameters."""

    state_size = 4
    input_size = 1

    def __init__(self, parameters: CartPoleParameters) -> None:
        self.model = _build_model(parameters)
        self.data = mujoco.MjData(self.model)
        self._target_speed = 0.0

    def reset(self, state: np.ndarray) -> np.ndarray:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = state[:2]
        self.data.qvel[:] = state[2:]
        self._target_speed = float(state[2])
        mujoco.mj_forward(self.model, self.data)
        return self._read_state()

    def step(self, accel: np.ndarray, dt: float) -> np.ndarray:
        command = float(np.asarray(accel, dtype=float).item())
        if not np.isfinite(command):
            raise ValueError(f"accel must be finite, got {command}")
        timestep = self.model.opt.timestep
        substeps = round(dt / timestep)
        if substeps < 1 or not np.isclose(substeps * timestep, dt):
            raise ValueError(
                f"dt must be a multiple of MuJoCo's {timestep:g} s step, got {dt:g}"
            )
        # The motor follows a speed, so turn the acceleration into a moving
        # speed target, as a stepper driver does.
        for _ in range(substeps):
            self._target_speed += command * timestep
            self.data.ctrl[0] = self._target_speed
            mujoco.mj_step(self.model, self.data)
            self._check_stability()
        return self._read_state()

    def _check_stability(self) -> None:
        # When a run diverges, MuJoCo only warns and resets to an upright pendulum
        # at rest, which would look like perfect balancing.
        if any(self.data.warning[kind].number for kind in INSTABILITY_WARNINGS):
            raise RuntimeError(
                "MuJoCo simulation became unstable; check the controller's signs and gains"
            )

    def _read_state(self) -> np.ndarray:
        state = np.concatenate([self.data.qpos, self.data.qvel])
        state[1] = (state[1] + np.pi) % (2 * np.pi) - np.pi
        return state


def _build_model(parameters: CartPoleParameters) -> mujoco.MjModel:
    """Load the XML and fill in the physical parameters."""

    spec = mujoco.MjSpec.from_file(str(MODEL_PATH))
    spec.option.gravity = [0, 0, -parameters.gravity]
    spec.body("cart").mass = parameters.cart_mass
    pendulum = spec.body("pendulum")
    pendulum.mass = parameters.pendulum_mass
    pendulum.ipos = [0, 0, parameters.com_distance]
    pendulum.inertia = [parameters.inertia, parameters.inertia, 1e-6]
    spec.geom("rod").fromto = [0, 0, 0, 0, 0, parameters.pendulum_length]
    return spec.compile()
