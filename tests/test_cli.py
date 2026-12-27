import argparse
import subprocess
import sys

import numpy as np
import pytest

from invertedpen.plotting.comparison import run_metrics
from invertedpen.sim.simulation_logging import SimulationLogger, load_run

from invertedpen.config import config
from invertedpen.cli import _build_initial_state, main

SHIPPED_PATH = config.CONFIG_PATH


def test_cli_help_without_command(capsys) -> None:
    assert main([]) == 0
    output = capsys.readouterr().out
    assert "usage:" in output
    assert "--initial-state" in output
    assert "--initial-theta-dot" in output


def test_cli_smoke_test(capsys) -> None:
    assert main(["smoke-test"]) == 0
    assert "cart-pole ready" in capsys.readouterr().out


def test_cli_simulate(capsys) -> None:
    assert main(["simulate", "--steps", "3", "--no-log"]) == 0
    output = capsys.readouterr().out
    assert "simulation complete; steps=3" in output


def test_cli_simulate_no_plot_skips_plotting(tmp_path, monkeypatch) -> None:
    from invertedpen.plotting import plotting

    calls = []
    monkeypatch.setattr(plotting, "plot_run", lambda path: calls.append(path))

    assert (
        main(
            [
                "simulate",
                "--steps",
                "1",
                "--log-dir",
                str(tmp_path),
                "--no-plot",
            ]
        )
        == 0
    )

    assert calls == []


def test_cli_simulate_plots_new_log_by_default(tmp_path, monkeypatch) -> None:
    from invertedpen.plotting import plotting

    calls = []
    monkeypatch.setattr(
        plotting, "plot_run", lambda path, separate_windows=False: calls.append(
            (path, separate_windows)
        )
    )

    assert (
        main(
            [
                "simulate",
                "--steps",
                "1",
                "--log-dir",
                str(tmp_path),
            ]
        )
        == 0
    )

    assert len(calls) == 1
    assert calls[0][0].parent == tmp_path
    assert calls[0][0].joinpath("trajectory.npz").is_file()
    assert calls[0][1] is False


def test_cli_separate_windows_is_forwarded_to_plotting(tmp_path, monkeypatch) -> None:
    from invertedpen.plotting import plotting

    calls = []
    monkeypatch.setattr(
        plotting, "plot_run", lambda path, separate_windows=False: calls.append(
            separate_windows
        )
    )

    assert (
        main(
            [
                "simulate",
                "--steps",
                "1",
                "--log-dir",
                str(tmp_path),
                "--separate-windows",
            ]
        )
        == 0
    )

    assert calls == [True]


def test_full_initial_state_option(capsys) -> None:
    assert main(
        [
            "simulate",
            "--steps",
            "0",
            "--no-log",
            "--initial-state",
            "1",
            "2",
            "3",
            "4",
        ]
    ) == 0

    assert "final_state=[1. 2. 3. 4.]" in capsys.readouterr().out


def test_individual_initial_state_options_leave_other_values_at_zero(capsys) -> None:
    assert (
        main(["simulate", "--steps", "0", "--no-log", "--initial-theta", "0.25"])
        == 0
    )

    assert "final_state=[0.   0.25 0.   0.  ]" in capsys.readouterr().out


def test_individual_initial_state_options_override_full_state() -> None:
    args = argparse.Namespace(
        initial_state=[1.0, 2.0, 3.0, 4.0],
        initial_x=None,
        initial_theta=20.0,
        initial_x_dot=None,
        initial_theta_dot=None,
    )

    np.testing.assert_allclose(_build_initial_state(args), [1.0, 20.0, 3.0, 4.0])


def test_module_entry_point() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "invertedpen", "smoke-test"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "cart-pole ready" in result.stdout


def test_cli_animate_selects_latest_run_by_tag(tmp_path, monkeypatch, capsys) -> None:
    logger = SimulationLogger(
        tmp_path,
        tag="demo",
        metadata={"parameters": {"pendulum_length": 0.5}},
    )
    for step in range(2):
        logger.log(
            step,
            time=float(step),
            state=np.zeros(4),
        )
    logger.finalize()

    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda: None)
    assert main(["animate", "--tag", "demo", "--log-dir", str(tmp_path)]) == 0
    assert "animating run=" in capsys.readouterr().out


def _write_test_run(root, tag: str) -> None:
    logger = SimulationLogger(root, tag=tag)
    logger.log(0, time=0.0, state=np.zeros(4))
    logger.finalize()


def test_cli_plot_selects_most_recent_run(tmp_path, monkeypatch, capsys) -> None:
    _write_test_run(tmp_path, "older")
    _write_test_run(tmp_path, "newer")
    calls = []

    from invertedpen.plotting import plotting

    monkeypatch.setattr(
        plotting,
        "plot_run",
        lambda path, separate_windows=False: calls.append(
            (path, separate_windows)
        ),
    )

    assert main(["plot", "--log-dir", str(tmp_path)]) == 0

    assert "_newer_" in calls[0][0].name
    assert calls[0][1] is False
    assert "plotted run=" in capsys.readouterr().out


def test_cli_plot_selects_run_by_tag_and_forwards_window_option(
    tmp_path, monkeypatch
) -> None:
    _write_test_run(tmp_path, "demo")
    _write_test_run(tmp_path, "other")
    calls = []

    from invertedpen.plotting import plotting

    monkeypatch.setattr(
        plotting,
        "plot_run",
        lambda path, separate_windows=False: calls.append(
            (path, separate_windows)
        ),
    )

    assert (
        main(
            [
                "plot",
                "--tag",
                "demo",
                "--log-dir",
                str(tmp_path),
                "--separate-windows",
            ]
        )
        == 0
    )

    assert "_demo_" in calls[0][0].name
    assert calls[0][1] is True


def test_cli_plot_reports_missing_run(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="no simulation runs found"):
        main(["plot", "--log-dir", str(tmp_path)])


@pytest.mark.parametrize("plant", ["equations", "mujoco"])
def test_simulate_runs_and_logs_each_plant(tmp_path, plant) -> None:
    arguments = ["simulate", "--plant", plant, "--steps", "3", "--initial-theta", "0.1"]
    assert main([*arguments, "--log-dir", str(tmp_path), "--no-plot"]) == 0

    metadata, arrays = load_run(next(tmp_path.iterdir()))
    assert metadata["configuration"]["plant"] == plant
    assert metadata["configuration"]["parameters"]["pendulum_length"] == 0.5
    assert arrays["state"].shape == (4, 4)


def test_view_requires_mujoco(capsys) -> None:
    with pytest.raises(SystemExit):
        main(["simulate", "--view", "--no-log"])
    assert "--plant mujoco" in capsys.readouterr().err


def _simulate(root, *options: str) -> dict:
    before = set(root.iterdir())
    arguments = ["simulate", "--steps", "3", "--initial-theta", "0.1", "--no-plot"]
    assert main([*arguments, "--log-dir", str(root), *options]) == 0
    (run_path,) = set(root.iterdir()) - before
    return load_run(run_path)[0]["configuration"]


def test_simulate_logs_default_lqr_weights_and_gain(tmp_path) -> None:
    lqr = _simulate(tmp_path)["lqr"]

    assert lqr["Q"] == [7.0, 0.0, 0.0, 0.0]
    assert lqr["R"] == 0.01
    assert np.shape(lqr["K"]) == (4,)


def test_simulate_weight_options_change_the_controller(tmp_path) -> None:
    default = _simulate(tmp_path)["lqr"]
    tuned = _simulate(tmp_path, "--q", "50", "6", "2", "1", "--r", "0.5")["lqr"]

    assert tuned["Q"] == [50.0, 6.0, 2.0, 1.0]
    assert tuned["R"] == 0.5
    assert not np.allclose(tuned["K"], default["K"])


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--q", "5", "-1", "1", "0"], "--q"),
        (["--q", "nan", "5", "1", "0"], "--q"),
        (["--q", "0", "5", "1", "0"], "--q"),
        (["--r", "0"], "--r"),
        (["--r", "inf"], "--r"),
    ],
)
def test_simulate_rejects_invalid_weights(options, message, capsys) -> None:
    with pytest.raises(SystemExit):
        main(["simulate", "--steps", "1", "--no-log", *options])
    assert f"error: {message}" in capsys.readouterr().err


def test_compare_prints_the_last_runs_oldest_first(tmp_path, capsys) -> None:
    for weight in ("7", "8", "9"):
        _simulate(tmp_path, "--q", weight, "5", "1", "0")
    capsys.readouterr()

    arguments = ["compare", "--last", "2", "--no-plot"]
    assert main([*arguments, "--log-dir", str(tmp_path)]) == 0

    output = capsys.readouterr().out
    assert "7, 5, 1, 0" not in output
    assert output.index("8, 5, 1, 0") < output.index("9, 5, 1, 0")


def test_compare_filters_by_tag(tmp_path, capsys) -> None:
    _simulate(tmp_path, "--tag", "keep", "--r", "2")
    _simulate(tmp_path, "--tag", "skip", "--r", "3")
    capsys.readouterr()

    arguments = ["compare", "--tag", "keep", "--no-plot"]
    assert main([*arguments, "--log-dir", str(tmp_path)]) == 0

    output = capsys.readouterr().out
    assert "keep" in output
    assert "skip" not in output


def test_compare_plots_the_selected_runs(tmp_path, monkeypatch) -> None:
    from invertedpen.plotting import plotting

    _simulate(tmp_path)
    _simulate(tmp_path)
    calls = []
    monkeypatch.setattr(plotting, "plot_comparison", calls.append)

    assert main(["compare", "--log-dir", str(tmp_path)]) == 0

    assert set(calls[0]) == set(tmp_path.iterdir())


def test_compare_rejects_a_non_positive_count(capsys) -> None:
    with pytest.raises(SystemExit):
        main(["compare", "--last", "0"])
    assert "error: --last" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("options", "limit"), [([], 10.0), (["--max-accel", "3"], 3.0)]
)
def test_simulate_clips_and_logs_the_acceleration(tmp_path, options, limit) -> None:
    arguments = ["simulate", "--steps", "3", "--initial-theta", "0.5", "--no-plot"]
    assert main([*arguments, "--log-dir", str(tmp_path), *options]) == 0

    metadata, arrays = load_run(next(tmp_path.iterdir()))
    assert np.abs(arrays["input"]).max() == limit
    assert metadata["configuration"]["simulation"]["max_accel"] == limit


def test_simulate_rejects_invalid_acceleration_limit(capsys) -> None:
    with pytest.raises(SystemExit):
        main(["simulate", "--no-log", "--max-accel", "0"])
    assert "error: --max-accel" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("options", "limit"), [([], 0.5), (["--track-limit", "0.3"], 0.3)]
)
def test_simulate_logs_the_track_limit(tmp_path, options, limit) -> None:
    assert _simulate(tmp_path, *options)["simulation"]["track_limit"] == limit


@pytest.mark.parametrize(
    ("options", "limit"), [([], 3.0), (["--max-speed", "0.1"], 0.1)]
)
def test_simulate_limits_and_logs_the_speed(tmp_path, options, limit) -> None:
    configuration = _simulate(tmp_path, "--initial-theta", "0.1", *options)
    _, arrays = load_run(next(tmp_path.iterdir()))

    assert configuration["simulation"]["max_speed"] == limit
    assert np.abs(arrays["state"][:, 2]).max() <= limit + 1e-9


def test_simulate_rejects_invalid_speed_limit(capsys) -> None:
    with pytest.raises(SystemExit):
        main(["simulate", "--no-log", "--max-speed", "0"])
    assert "error: --max-speed" in capsys.readouterr().err


def test_simulate_rejects_invalid_track_limit(capsys) -> None:
    with pytest.raises(SystemExit):
        main(["simulate", "--no-log", "--track-limit", "0"])
    assert "error: --track-limit" in capsys.readouterr().err


def test_simulate_logs_the_mpc_settings(tmp_path) -> None:
    configuration = _simulate(tmp_path, "--controller", "mpc", "--horizon", "30")

    assert configuration["controller"] == "mpc"
    assert configuration["mpc"]["Q"] == [5.0, 10.0, 0.1, 0.1]
    assert configuration["mpc"]["R"] == 0.01
    assert configuration["mpc"]["horizon"] == 30
    assert configuration["mpc"]["step"] == 0.02
    assert "lqr" not in configuration


def test_weight_options_also_set_the_mpc_weights(tmp_path) -> None:
    options = ["--controller", "mpc", "--q", "1", "2", "3", "4", "--r", "0.5"]
    mpc = _simulate(tmp_path, *options)["mpc"]

    assert mpc["Q"] == [1.0, 2.0, 3.0, 4.0]
    assert mpc["R"] == 0.5


def test_simulate_rejects_an_invalid_horizon(capsys) -> None:
    with pytest.raises(SystemExit):
        main(["simulate", "--no-log", "--controller", "mpc", "--horizon", "0"])
    assert "error: --horizon" in capsys.readouterr().err


@pytest.mark.parametrize("plant", ["equations", "mujoco"])
@pytest.mark.parametrize(
    ("start_angle", "track_limit"),
    # From 0.5 rad, a cheap track violation tempts the MPC off the track.
    [(np.pi, 0.5), (np.pi, 0.3), (0.5, 0.5), (0.5, 0.3)],
)
def test_mpc_swings_up_and_balances(
    tmp_path, monkeypatch, plant, start_angle, track_limit
) -> None:
    # Unlike the other tests, this one checks the tuning in the real config.yml.
    monkeypatch.setattr(config, "CONFIG_PATH", SHIPPED_PATH)
    arguments = [
        "simulate", "--controller", "mpc", "--plant", plant, "--steps", "600",
        "--initial-theta", str(start_angle), "--track-limit", str(track_limit),
    ]  # fmt: skip
    assert main([*arguments, "--log-dir", str(tmp_path), "--no-plot"]) == 0

    metrics = run_metrics(load_run(next(tmp_path.iterdir()))[1])
    assert metrics["settling_time"] is not None
    assert metrics["settling_time"] <= 5
    assert metrics["peak_x"] <= track_limit
