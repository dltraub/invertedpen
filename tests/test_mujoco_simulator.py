import mujoco
import numpy as np
import pytest

from invertedpen.models.cartpole import CartPoleModel, CartPoleParameters
from invertedpen.sim.mujoco_simulator import MujocoSimulator
from invertedpen.sim.simulators import EquationSimulator

PARAMETERS = CartPoleParameters.uniform_rod(1.0, 0.2, 0.5)


def test_accelerations_match_equations() -> None:
    equations, simulator = CartPoleModel(PARAMETERS), MujocoSimulator(PARAMETERS)
    model, data = simulator.model, simulator.data
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ACTUATION
    rng = np.random.default_rng(0)
    for _ in range(100):
        state, accel = rng.uniform(-3, 3, 4), rng.uniform(-10, 10)
        data.qpos[:], data.qvel[:] = state[:2], state[2:]
        data.qfrc_applied[0] = float(equations.force(state, accel))
        mujoco.mj_forward(model, data)
        expected = np.asarray(equations.dynamics(state, accel)).ravel()[2:]
        np.testing.assert_allclose(data.qacc, expected, atol=1e-6)


def test_same_commands_give_matching_motion() -> None:
    # Starts hanging: near upright, tiny differences grow quickly.
    start = np.array([0.0, np.pi, 0.3, 0.0])
    equations = EquationSimulator(CartPoleModel(PARAMETERS))
    simulator = MujocoSimulator(PARAMETERS)
    equations.reset(start)
    simulator.reset(start)
    for k in range(100):
        accel = np.array([5 * np.sin(2 * np.pi * k * 0.01)])
        error = equations.step(accel, 0.01) - simulator.step(accel, 0.01)
        error[1] = (error[1] + np.pi) % (2 * np.pi) - np.pi
        assert np.all(np.abs(error) < [0.005, 0.01, 0.02, 0.06])


def test_moving_cart_keeps_its_speed() -> None:
    simulator = MujocoSimulator(PARAMETERS)
    simulator.reset(np.array([0.0, np.pi, 0.5, 0.0]))
    for _ in range(50):
        state = simulator.step(np.zeros(1), 0.01)
    assert state[2] == pytest.approx(0.5, abs=0.02)


def test_reset_clears_previous_run() -> None:
    simulator = MujocoSimulator(PARAMETERS)
    start = np.array([0.0, 0.1, 0.0, 0.0])
    simulator.reset(start)
    first = simulator.step(np.ones(1), 0.01)
    simulator.reset(start)
    np.testing.assert_array_equal(simulator.step(np.ones(1), 0.01), first)


@pytest.mark.parametrize("dt", [0.0005, 0.0015])
def test_dt_must_be_multiple_of_mujoco_step(dt: float) -> None:
    simulator = MujocoSimulator(PARAMETERS)
    simulator.reset(np.zeros(4))
    with pytest.raises(ValueError, match="multiple"):
        simulator.step(np.zeros(1), dt)


def test_non_finite_command_is_rejected() -> None:
    simulator = MujocoSimulator(PARAMETERS)
    simulator.reset(np.zeros(4))
    with pytest.raises(ValueError, match="finite"):
        simulator.step(np.array([np.nan]), 0.01)


def test_unstable_simulation_raises_instead_of_resetting(tmp_path, monkeypatch) -> None:
    # On its own, MuJoCo resets a diverging run to an upright pendulum at rest.
    monkeypatch.chdir(tmp_path)  # MuJoCo writes its warning log here
    simulator = MujocoSimulator(PARAMETERS)
    simulator.reset(np.array([0.0, 0.1, 0.0, 0.0]))
    with pytest.raises(RuntimeError, match="unstable"):
        for _ in range(20):
            simulator.step(np.array([1e8]), 0.01)
