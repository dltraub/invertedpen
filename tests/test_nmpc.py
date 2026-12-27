import numpy as np
import pytest

from invertedpen.control.NMPC import NMPC
from invertedpen.models.cartpole import CartPoleModel, CartPoleParameters
from invertedpen.sim.simulators import EquationSimulator

MODEL = CartPoleModel(CartPoleParameters.uniform_rod(1.0, 0.2, 0.5))
HANGING = np.array([0.0, -np.pi, 0.0, 0.0])


def make_mpc(**options) -> NMPC:
    settings = {
        "max_accel": 10.0,
        "max_speed": 3.0,
        "track_limit": 0.5,
        "horizon": 50,
        "step": 0.02,
        "terminal_factor": 10.0,
        "track_margin": 0.01,
        "slack_weight": 1000.0,
        "max_iterations": 500,
    }
    return NMPC(
        MODEL,
        Q=np.diag([5.0, 10.0, 0.1, 0.1]),
        R=np.array([[0.01]]),
        **{**settings, **options},
    )


def test_upright_at_rest_needs_no_input() -> None:
    accel = make_mpc().do_MPC(np.zeros(4))

    assert accel.shape == (1,)
    np.testing.assert_allclose(accel, 0, atol=1e-4)


def test_mirrored_states_get_mirrored_inputs() -> None:
    state = np.array([0.02, 0.03, 0.0, 0.0])

    np.testing.assert_allclose(
        make_mpc().do_MPC(state), -make_mpc().do_MPC(-state), atol=1e-4
    )


def test_hanging_at_rest_starts_a_swing_up_within_the_limits() -> None:
    mpc = make_mpc()
    accel = mpc.do_MPC(HANGING)

    assert abs(accel[0]) > 1
    assert np.abs(mpc.predicted_inputs).max() <= 10 + 1e-6
    assert np.abs(mpc.predicted_states[0]).max() <= 0.49 + 1e-6
    assert abs(mpc.predicted_states[1, -1]) < 0.5


def test_prediction_follows_the_model() -> None:
    mpc = make_mpc()
    mpc.do_MPC(HANGING)
    simulator = EquationSimulator(MODEL)
    simulator.reset(HANGING)

    for k in range(50):
        error = simulator.step(mpc.predicted_inputs[:, k], 0.02)
        error = error - mpc.predicted_states[:, k + 1]
        error[1] = (error[1] + np.pi) % (2 * np.pi) - np.pi
        np.testing.assert_allclose(error, 0, atol=1e-5)


def test_prediction_stays_continuous_when_the_angle_wraps() -> None:
    mpc = make_mpc()
    mpc.do_MPC(np.array([0.0, -np.pi + 0.01, 0.0, -1.0]))
    before = mpc.predicted_states[1, 1]
    mpc.do_MPC(np.array([0.0, np.pi - 0.01, 0.0, -1.0]))

    assert abs(mpc.predicted_states[1, 0] - before) < 0.1


def test_state_outside_the_track_is_planned_back_inside() -> None:
    mpc = make_mpc()
    accel = mpc.do_MPC(np.array([0.6, 0.0, 0.0, 0.0]))

    assert np.isfinite(accel).all()
    assert abs(mpc.predicted_states[0, -1]) < 0.49


def test_swing_up_is_planned_within_the_speed_limit() -> None:
    fast, slow = make_mpc(), make_mpc(max_speed=1.5)
    fast.do_MPC(HANGING)
    slow.do_MPC(HANGING)

    assert np.abs(fast.predicted_states[2]).max() > 1.6
    assert np.abs(slow.predicted_states[2]).max() <= 1.5 + 1e-4


def test_cart_above_the_speed_limit_is_planned_back_below_it() -> None:
    mpc = make_mpc(max_speed=1.0)
    accel = mpc.do_MPC(np.array([0.0, 0.0, 1.2, 0.0]))

    assert accel[0] < 0
    assert abs(mpc.predicted_states[2, -1]) <= 1.0


def test_solver_failure_is_raised() -> None:
    with pytest.raises(RuntimeError, match="Maximum_Iterations_Exceeded"):
        make_mpc(max_iterations=1).do_MPC(HANGING)


@pytest.mark.parametrize(
    "options", [{"horizon": 1}, {"track_limit": np.inf}, {"max_accel": np.inf}, {"max_speed": np.inf}]
)
def test_extreme_settings_still_give_an_input(options) -> None:
    accel = make_mpc(**options).do_MPC(np.array([0.0, 0.05, 0.0, 0.0]))

    assert accel.shape == (1,)
    assert np.isfinite(accel).all()
