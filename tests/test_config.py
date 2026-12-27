import numpy as np
import pytest

from invertedpen.config import config
from invertedpen.cli import main
from invertedpen.sim.simulation_logging import load_run

SHIPPED_PATH = config.CONFIG_PATH


@pytest.fixture
def edit_config(tmp_path, monkeypatch):
    """Return a function that replaces text in the config that is used."""

    def edit(old: str, new: str) -> None:
        text = config.CONFIG_PATH.read_text(encoding="utf-8")
        assert old in text
        path = tmp_path / "config.yml"
        path.write_text(text.replace(old, new, 1), encoding="utf-8")
        monkeypatch.setattr(config, "CONFIG_PATH", path)

    return edit


def simulate(tmp_path, *options: str) -> tuple[dict, dict]:
    log_dir = tmp_path / "runs"
    assert main(["simulate", "--no-plot", "--log-dir", str(log_dir), *options]) == 0
    metadata, arrays = load_run(next(log_dir.iterdir()))
    return metadata["configuration"], arrays


def test_shipped_config_is_valid() -> None:
    assert config.load_config(SHIPPED_PATH).simulation.dt > 0


def test_simulation_settings_come_from_the_config(tmp_path, edit_config) -> None:
    edit_config("plant: equations", "plant: mujoco")
    edit_config("dt: 0.01 ", "dt: 0.02 ")
    edit_config("steps: 100", "steps: 4")
    edit_config("[0.0, 0.0, 0.0, 0.0]", "[0.1, 0.2, 0.0, 0.0]")
    edit_config("max_accel: 10.0", "max_accel: 3")
    edit_config("max_speed: 3.0", "max_speed: 2")
    edit_config("track_limit: 0.5", "track_limit: 0.4")
    edit_config("pendulum_length: 0.5", "pendulum_length: 0.8")
    configuration, arrays = simulate(tmp_path)

    assert configuration["plant"] == "mujoco"
    assert configuration["simulation"] == {
        "dt": 0.02, "steps": 4, "max_accel": 3.0, "max_speed": 2.0, "track_limit": 0.4
    }  # fmt: skip
    assert configuration["parameters"]["pendulum_length"] == 0.8
    np.testing.assert_allclose(arrays["state"][0], [0.1, 0.2, 0, 0])
    assert len(arrays["time"]) == 5


def test_control_settings_come_from_the_config(tmp_path, edit_config) -> None:
    edit_config("controller: lqr", "controller: mpc")
    edit_config("[5.0, 10.0, 0.1, 0.1]", "[1, 2, 3, 4]")
    edit_config("horizon: 50", "horizon: 20")
    edit_config("step: 0.02", "step: 0.03")
    edit_config("slack_weight: 1000.0", "slack_weight: 1e4")
    configuration, _ = simulate(tmp_path, "--steps", "2")

    assert configuration["controller"] == "mpc"
    assert configuration["mpc"] == {
        "Q": [1.0, 2.0, 3.0, 4.0],
        "R": 0.01,
        "horizon": 20,
        "step": 0.03,
        "terminal_factor": 10.0,
        "track_margin": 0.01,
        "slack_weight": 10000.0,
        "max_iterations": 500,
    }


def test_command_line_overrides_the_config(tmp_path, edit_config) -> None:
    edit_config("steps: 100", "steps: 4")
    _, arrays = simulate(tmp_path, "--steps", "2")

    assert len(arrays["time"]) == 3


def test_log_dir_comes_from_the_config(tmp_path, edit_config, capsys) -> None:
    edit_config("artifacts/runs", str(tmp_path / "elsewhere"))
    assert main(["simulate", "--steps", "1", "--no-plot"]) == 0
    assert main(["compare", "--no-plot"]) == 0

    assert (tmp_path / "elsewhere").is_dir()


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("max_accel:", "max_acel:", "simulation.max_acel"),
        ("    horizon: 50", "", "control.mpc.horizon is missing"),
        ("steps: 100", "steps: 1.5", "simulation.steps"),
        ("steps: 100", "steps: yes", "simulation.steps"),
        ("log: true", "log: 1", "simulation.log must be true or false"),
        ("dt: 0.01 ", "dt: fast ", "simulation.dt"),
        ("[7.0, 0.0, 0.0, 0.0]", "[7.0, 0.0]", "control.lqr.q"),
        ("controller: lqr", "controller: pid", "control.controller"),
        ("  lqr:", "  lqr: 3\n  other:", "control.other"),
        ("simulation:", "simulation: [", "config.yml"),
    ],
)
def test_mistakes_in_the_config_are_named(old, new, message, edit_config) -> None:
    edit_config(old, new)

    with pytest.raises(SystemExit, match=message.replace(".", r"\.")):
        main(["smoke-test"])


def test_invalid_values_are_rejected_like_options(edit_config, capsys) -> None:
    edit_config("track_limit: 0.5", "track_limit: -1")
    with pytest.raises(SystemExit):
        main(["simulate", "--no-log"])

    assert "--track-limit must be positive" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("setting", "options", "saved"),
    [
        ("true", [], True),
        ("false", [], False),
        ("true", ["--no-log"], False),
        ("false", ["--log"], True),
    ],
)
def test_logging_default_can_be_overridden(
    tmp_path, edit_config, setting, options, saved
) -> None:
    edit_config("log: true", f"log: {setting}")
    log_dir = tmp_path / "runs"
    arguments = ["simulate", "--steps", "1", "--no-plot", "--log-dir", str(log_dir)]
    assert main([*arguments, *options]) == 0

    assert log_dir.exists() == saved
