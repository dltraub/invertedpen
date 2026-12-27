import numpy as np
import pytest

from invertedpen.plotting.comparison import comparison_table, run_metrics, weights_label
from invertedpen.sim.simulation_logging import SimulationLogger


def make_arrays(x, theta_deg, x_dot=None, accel=None):
    count = len(x)
    state = np.zeros((count, 4))
    state[:, 0] = x
    state[:, 1] = np.deg2rad(theta_deg)
    state[:, 2] = np.zeros(count) if x_dot is None else x_dot
    accel = np.zeros(count) if accel is None else accel
    return {
        "time": np.arange(count) * 0.1,
        "state": state,
        "input": np.reshape(accel, (count, 1)),
    }


def test_metrics_report_absolute_peaks() -> None:
    metrics = run_metrics(
        make_arrays([0, -0.3, 0.2], [0, 0, 0], [0.1, -0.6, 0.2], [2, -4, 1])
    )

    assert metrics["peak_x"] == pytest.approx(0.3)
    assert metrics["peak_speed"] == pytest.approx(0.6)
    assert metrics["peak_input"] == pytest.approx(4)


def test_settling_time_starts_after_the_last_violation() -> None:
    # Inside at sample 1, outside again at 2 (cart), inside for good from 3.
    arrays = make_arrays([0, 0, 0.02, 0.005, 0], [10, 0.1, 0.1, 0.4, 0])

    assert run_metrics(arrays)["settling_time"] == pytest.approx(0.3)


def test_settling_time_is_none_when_the_run_ends_outside() -> None:
    arrays = make_arrays([0, 0, 0], [0, 0, 0.6])

    assert run_metrics(arrays)["settling_time"] is None


def test_table_handles_runs_without_logged_weights(tmp_path) -> None:
    logger = SimulationLogger(
        tmp_path, tag="old", signal_metadata={"input": {"unit": "N"}}
    )
    logger.log(0, time=0.0, state=np.array([1.0, 0, 0, 0]), input=np.array([3.0]))
    table = comparison_table([logger.finalize()])

    assert "old" in table
    assert "not logged" in table
    assert "never" in table
    assert "3.00 N" in table


@pytest.mark.parametrize("controller", ["lqr", "mpc"])
def test_weights_label_names_the_controller(controller) -> None:
    metadata = {"configuration": {controller: {"Q": [5, 10, 0.1, 0.1], "R": 0.01}}}

    assert weights_label(metadata) == f"{controller} Q=(5, 10, 0.1, 0.1) R=0.01"
