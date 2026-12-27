"""Default settings, read from ``config.yml``.

The classes below list the allowed settings; the values live only in the file.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any, Literal, get_args, get_origin, get_type_hints

import yaml

CONFIG_PATH = Path(__file__).parent / "config.yml"

StateVector = tuple[float, float, float, float]


class ConfigError(ValueError):
    """The config file has a missing, unknown or invalid setting."""


@dataclass(frozen=True)
class PendulumConfig:
    cart_mass: float
    pendulum_mass: float
    pendulum_length: float
    gravity: float


@dataclass(frozen=True)
class SimulationSettings:
    plant: Literal["equations", "mujoco"]
    dt: float
    steps: int
    initial_state: StateVector
    max_accel: float
    max_speed: float
    track_limit: float
    log: bool
    log_dir: str
    pendulum: PendulumConfig


@dataclass(frozen=True)
class LqrConfig:
    q: StateVector
    r: float


@dataclass(frozen=True)
class MpcConfig:
    q: StateVector
    r: float
    horizon: int
    step: float
    terminal_factor: float
    track_margin: float
    slack_weight: float
    max_iterations: int

    def __post_init__(self) -> None:
        for name in ("step", "slack_weight", "max_iterations"):
            if not getattr(self, name) > 0:
                raise ConfigError(f"control.mpc.{name} must be positive")
        for name in ("terminal_factor", "track_margin"):
            if not getattr(self, name) >= 0:
                raise ConfigError(f"control.mpc.{name} must not be negative")


@dataclass(frozen=True)
class ControlConfig:
    controller: Literal["lqr", "mpc"]
    lqr: LqrConfig
    mpc: MpcConfig


@dataclass(frozen=True)
class Config:
    simulation: SimulationSettings
    control: ControlConfig


def load_config(path: Path | None = None) -> Config:
    """Read the settings and check their names and types."""

    path = CONFIG_PATH if path is None else path
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return _convert(Config, data, "")
    except (OSError, yaml.YAMLError, ConfigError) as error:
        raise ConfigError(f"{path}: {error}") from error


def _convert(kind: Any, value: Any, name: str) -> Any:
    if is_dataclass(kind):
        if not isinstance(value, dict):
            raise ConfigError(f"{name or 'the file'} must be a section of settings")
        prefix = f"{name}." if name else ""
        names = [field.name for field in fields(kind)]
        for key in value:
            if key not in names:
                raise ConfigError(f"{prefix}{key} is not a known setting")
        for key in names:
            if key not in value:
                raise ConfigError(f"{prefix}{key} is missing")
        types = get_type_hints(kind)
        return kind(
            **{key: _convert(types[key], value[key], prefix + key) for key in names}
        )
    if get_origin(kind) is Literal:
        if value not in get_args(kind):
            raise ConfigError(
                f"{name} must be one of {', '.join(get_args(kind))}, got {value!r}"
            )
        return value
    if get_origin(kind) is tuple:
        size = len(get_args(kind))
        if not isinstance(value, list) or len(value) != size:
            raise ConfigError(f"{name} must be a list of {size} numbers, got {value!r}")
        return tuple(_convert(float, item, name) for item in value)
    if kind is float and not isinstance(value, bool):
        # YAML reads numbers like 1e-3 as text, so convert text as well.
        try:
            return float(value)
        except (TypeError, ValueError):
            pass
    elif type(value) is kind:
        return value
    expected = {
        float: "a number", int: "a whole number", str: "text", bool: "true or false"
    }[kind]  # fmt: skip
    raise ConfigError(f"{name} must be {expected}, got {value!r}")
