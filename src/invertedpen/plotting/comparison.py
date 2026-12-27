"""Performance numbers for persisted runs, to compare controller tunings."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..sim.simulation_logging import load_run

# The balancing target from NOTES.md.
POSITION_TOLERANCE = 0.01
ANGLE_TOLERANCE = np.deg2rad(0.5)


def run_metrics(arrays: Mapping[str, np.ndarray]) -> dict[str, float | None]:
    """Return absolute peaks and the settling time, in SI units.

    The settling time is when the cart and pendulum enter the tolerances for good,
    or None if the run ends outside them.
    """
    time, state = arrays["time"], arrays["state"]
    outside = np.flatnonzero(
        (np.abs(state[:, 0]) > POSITION_TOLERANCE)
        | (np.abs(state[:, 1]) > ANGLE_TOLERANCE)
    )
    first_settled = outside[-1] + 1 if outside.size else 0
    return {
        "settling_time": (
            float(time[first_settled]) if first_settled < len(time) else None
        ),
        "peak_x": float(np.abs(state[:, 0]).max()),
        "peak_speed": float(np.abs(state[:, 2]).max()),
        "peak_input": (
            float(np.abs(arrays["input"]).max()) if "input" in arrays else None
        ),
    }


def weights_label(metadata: Mapping[str, Any]) -> str:
    """Describe a run's controller weights, which older runs did not log."""
    configuration = metadata.get("configuration", {})
    for controller in ("lqr", "mpc"):
        if controller in configuration:
            settings = configuration[controller]
            weights = ", ".join(f"{weight:g}" for weight in settings["Q"])
            return f"{controller} Q=({weights}) R={settings['R']:g}"
    return "not logged"


def comparison_table(run_paths: Sequence[Path]) -> str:
    """Return a text table with one numbered row per run."""
    rows = [
        (
            "#", "tag", "plant", "start angle", "weights",
            "settling", "peak x", "peak speed", "peak input",
        )
    ]  # fmt: skip
    for number, run_path in enumerate(run_paths, start=1):
        metadata, arrays = load_run(run_path)
        metrics = run_metrics(arrays)
        settling, peak_input = metrics["settling_time"], metrics["peak_input"]
        unit = metadata["signals"].get("input", {}).get("unit", "")
        rows.append(
            (
                str(number),
                metadata["tag"],
                metadata["configuration"].get("plant", "unknown"),
                f"{np.rad2deg(arrays['state'][0, 1]):.1f} deg",
                weights_label(metadata),
                "never" if settling is None else f"{settling:.2f} s",
                f"{metrics['peak_x']:.3f} m",
                f"{metrics['peak_speed']:.2f} m/s",
                "-" if peak_input is None else f"{peak_input:.2f} {unit}".rstrip(),
            )
        )
    widths = [max(map(len, column)) for column in zip(*rows)]
    return "\n".join(
        "  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip()
        for row in rows
    )
