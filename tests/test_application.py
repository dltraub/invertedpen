import numpy as np
import pytest

from invertedpen.app import (
    ApplicationState,
    SimulationApplication,
    SimulationConfig,
    StateMachineError,
)
from invertedpen.models.cartpole import CartPoleModel, CartPoleParameters
from invertedpen.sim.simulation_logging import SimulationLogger, load_run
from invertedpen.sim.simulators import EquationSimulator


def make_application(steps: int = 2) -> SimulationApplication:
    simulator = EquationSimulator(
        CartPoleModel(CartPoleParameters.uniform_rod(1.0, 0.2, 0.5))
    )
    return SimulationApplication(simulator, SimulationConfig(steps=steps))


def test_run_transitions_through_balance_to_stop() -> None:
    application = make_application(steps=2)

    trajectory = application.run()

    assert application.state is ApplicationState.STOP
    assert trajectory.shape == (3, 4)
    np.testing.assert_allclose(trajectory, np.zeros((3, 4)))


def test_run_is_bounded_by_configured_step_count() -> None:
    application = make_application(steps=0)

    trajectory = application.run()

    assert trajectory.shape == (1, 4)


def test_initial_and_recorded_states_use_normalized_theta() -> None:
    simulator = EquationSimulator(
        CartPoleModel(CartPoleParameters.uniform_rod(1.0, 0.2, 0.5))
    )
    application = SimulationApplication(
        simulator,
        SimulationConfig(initial_state=np.array([0.0, 3 * np.pi, 0.0, 0.0]), steps=1),
    )

    trajectory = application.run()

    assert np.all((-np.pi <= trajectory[:, 1]) & (trajectory[:, 1] < np.pi))


def test_invalid_transition_is_rejected() -> None:
    application = make_application()

    with pytest.raises(StateMachineError):
        application.transition_to(ApplicationState.STOP)


def test_controller_is_called_once_per_step() -> None:
    calls = []
    application = make_application(steps=3)
    application.controller = lambda state: calls.append(state.copy()) or np.zeros(1)

    application.run()

    assert len(calls) == 3


def test_run_enters_error_state_when_a_step_fails() -> None:
    application = make_application(steps=1)

    def failing_controller(_state: np.ndarray) -> np.ndarray:
        raise RuntimeError("controller failure")

    application.controller = failing_controller

    with pytest.raises(RuntimeError, match="controller failure"):
        application.run()

    assert application.state is ApplicationState.ERROR


def test_non_finite_command_is_rejected() -> None:
    application = make_application(steps=1)
    application.controller = lambda _state: np.array([np.nan])

    with pytest.raises(ValueError, match="finite"):
        application.run()

    assert application.state is ApplicationState.ERROR


def test_run_logs_common_samples_and_final_held_input(tmp_path) -> None:
    from invertedpen.sim.simulation_logging import SimulationLogger, load_run

    logger = SimulationLogger(tmp_path, tag="application")
    application = make_application(steps=2)
    application.logger = logger
    application.controller = lambda _state: np.array([2.0])

    application.run()

    _, arrays = load_run(logger.run_path)
    assert arrays["time"].shape == (3,)
    assert arrays["state"].shape == (3, 4)
    np.testing.assert_allclose(arrays["input"], [[2.0], [2.0], [2.0]])


def test_failure_on_first_step_reports_the_real_error(tmp_path) -> None:
    from invertedpen.sim.simulation_logging import SimulationLogger

    application = make_application(steps=1)
    application.logger = SimulationLogger(tmp_path, tag="application")
    application.controller = lambda _state: np.array([np.nan])

    with pytest.raises(ValueError, match="controller output must be finite"):
        application.run()


@pytest.mark.parametrize(("command", "applied"), [(50.0, 10.0), (-50.0, -10.0)])
def test_acceleration_is_clipped_before_it_is_applied(command, applied) -> None:
    simulator = EquationSimulator(
        CartPoleModel(CartPoleParameters.uniform_rod(1.0, 0.2, 0.5))
    )
    application = SimulationApplication(
        simulator,
        SimulationConfig(steps=1, dt=0.01, max_accel=10.0),
        lambda _state: np.array([command]),
    )

    trajectory = application.run()

    assert trajectory[-1, 2] == pytest.approx(applied * 0.01)


@pytest.mark.parametrize("max_accel", [0.0, -1.0, float("nan")])
def test_non_positive_acceleration_limit_is_rejected(max_accel) -> None:
    with pytest.raises(ValueError, match="max_accel"):
        SimulationConfig(max_accel=max_accel)


def run_constant_accel(accel: float, speed: float, **limits) -> np.ndarray:
    simulator = EquationSimulator(
        CartPoleModel(CartPoleParameters.uniform_rod(1.0, 0.2, 0.5))
    )
    config = SimulationConfig(
        initial_state=np.array([0.0, 0.0, speed, 0.0]), dt=0.01, **limits
    )
    return SimulationApplication(
        simulator, config, lambda _state: np.array([accel])
    ).run()[:, 2]


@pytest.mark.parametrize("direction", [1, -1])
def test_acceleration_is_trimmed_at_the_speed_limit(direction) -> None:
    speed = run_constant_accel(direction * 10.0, 0.0, steps=5, max_speed=0.25)

    np.testing.assert_allclose(
        speed, direction * np.array([0, 0.1, 0.2, 0.25, 0.25, 0.25]), atol=1e-12
    )


def test_cart_at_the_speed_limit_can_still_brake() -> None:
    speed = run_constant_accel(-10.0, 0.25, steps=1, max_speed=0.25)

    assert speed[-1] == pytest.approx(0.15)


def test_slowing_down_to_the_speed_limit_respects_the_acceleration_limit() -> None:
    speed = run_constant_accel(0.0, 1.0, steps=1, max_speed=0.5, max_accel=10.0)

    assert speed[-1] == pytest.approx(0.9)


@pytest.mark.parametrize("max_speed", [0.0, -1.0, float("nan")])
def test_non_positive_speed_limit_is_rejected(max_speed) -> None:
    with pytest.raises(ValueError, match="max_speed"):
        SimulationConfig(max_speed=max_speed)


def test_leaving_the_track_stops_and_saves_the_run(tmp_path) -> None:
    simulator = EquationSimulator(
        CartPoleModel(CartPoleParameters.uniform_rod(1.0, 0.2, 0.5))
    )
    application = SimulationApplication(
        simulator,
        SimulationConfig(steps=100, track_limit=0.5),
        lambda _state: np.array([10.0]),
        logger=SimulationLogger(tmp_path),
    )
    with pytest.raises(RuntimeError, match="left the track"):
        application.run()

    assert application.state is ApplicationState.ERROR
    metadata, _ = load_run(next(tmp_path.iterdir()))
    assert metadata["status"] == "incomplete"


@pytest.mark.parametrize("limit", [0.0, -1.0, float("nan")])
def test_config_rejects_invalid_track_limit(limit) -> None:
    with pytest.raises(ValueError, match="track_limit"):
        SimulationConfig(track_limit=limit)
