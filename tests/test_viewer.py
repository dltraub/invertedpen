from unittest.mock import MagicMock

import mujoco.viewer

from invertedpen.app import SimulationApplication, SimulationConfig
from invertedpen.models.cartpole import CartPoleParameters
from invertedpen.sim.mujoco_simulator import MujocoSimulator
from invertedpen.sim.viewer import live_view


def test_run_finishes_after_window_is_closed(monkeypatch) -> None:
    # A fake window, so that no display is needed.
    window = MagicMock()
    window.__enter__.return_value = window
    window.is_running.side_effect = [True] + [False] * 100
    monkeypatch.setattr(mujoco.viewer, "launch_passive", lambda *a, **k: window)
    simulator = MujocoSimulator(CartPoleParameters.uniform_rod(1.0, 0.2, 0.5))

    with live_view(simulator, dt=0.01) as on_step:
        trajectory = SimulationApplication(
            simulator, SimulationConfig(steps=5), on_step=on_step
        ).run()

    assert len(trajectory) == 6
    assert window.sync.call_count == 1
