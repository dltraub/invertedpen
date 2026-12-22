"""Live MuJoCo window that follows a running simulation."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import mujoco
import mujoco.viewer

from .mujoco_simulator import MujocoSimulator


@contextmanager
def live_view(simulator: MujocoSimulator, dt: float) -> Iterator[Callable[[], None]]:
    """Open a window and yield a function to call after every simulation step.

    That function redraws the scene and keeps the run at real-time speed. If the
    window is closed, the run carries on at full speed. After the run, the window
    stays open until it is closed.
    """

    with mujoco.viewer.launch_passive(simulator.model, simulator.data) as window:
        window.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        window.cam.fixedcamid = simulator.model.camera("side").id
        next_step = time.monotonic()

        def on_step() -> None:
            nonlocal next_step
            if not window.is_running():
                return
            window.sync()
            next_step += dt
            time.sleep(max(0.0, next_step - time.monotonic()))

        yield on_step

        if window.is_running():
            print("close the viewer window to continue", flush=True)
        while window.is_running():
            time.sleep(0.05)
