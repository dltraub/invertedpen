"""Deterministic simulation application orchestration."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .state_machine import ApplicationState, StateMachineError
from ..sim.simulation_logging import SimulationLogger
from ..sim.simulators import Simulator

Controller = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class SimulationConfig:
    """Bounds and timing for one deterministic simulation run."""

    initial_state: np.ndarray = field(
        default_factory=lambda: np.zeros(4, dtype=float)
    )
    dt: float = 0.01
    steps: int = 100
    max_accel: float = float("inf")
    max_speed: float = float("inf")
    track_limit: float = float("inf")

    def __post_init__(self) -> None:
        if self.dt <= 0:
            raise ValueError(f"dt must be positive, got {self.dt!r}")
        if self.steps < 0:
            raise ValueError(f"steps must be non-negative, got {self.steps!r}")
        if not self.max_accel > 0:
            raise ValueError(f"max_accel must be positive, got {self.max_accel!r}")
        if not self.max_speed > 0:
            raise ValueError(f"max_speed must be positive, got {self.max_speed!r}")
        if not self.track_limit > 0:
            raise ValueError(
                f"track_limit must be positive, got {self.track_limit!r}"
            )


class SimulationApplication:
    """Coordinate a simulator, controller, and deterministic simulation loop."""

    def __init__(
        self,
        simulator: Simulator,
        config: SimulationConfig,
        controller: Controller | None = None,
        logger: SimulationLogger | None = None,
        on_step: Callable[[], None] | None = None,
    ) -> None:
        self.simulator = simulator
        self.config = config
        initial_state = np.asarray(config.initial_state, dtype=float)
        if initial_state.shape != (simulator.state_size,):
            raise ValueError(
                f"initial_state must have shape ({simulator.state_size},), "
                f"got {initial_state.shape}"
            )
        self.current_state = simulator.reset(initial_state)
        self.controller = controller or (
            lambda _state: np.zeros(simulator.input_size, dtype=float)
        )
        self.state = ApplicationState.INIT
        self.trajectory: list[np.ndarray] = []
        self.logger = logger
        self.on_step = on_step

    def transition_to(self, target: ApplicationState) -> None:
        allowed = {
            ApplicationState.INIT: {ApplicationState.BALANCE, ApplicationState.ERROR},
            ApplicationState.BALANCE: {ApplicationState.STOP, ApplicationState.ERROR},
            ApplicationState.STOP: set(),
            ApplicationState.ERROR: set(),
        }
        if target not in allowed[self.state]:
            raise StateMachineError(
                f"cannot transition from {self.state.name} to {target.name}"
            )
        self.state = target

    def run(self) -> np.ndarray:
        """Run the configured number of steps and return the state trajectory."""

        if self.state is not ApplicationState.INIT:
            raise StateMachineError("a simulation can only be run from INIT")
        self.trajectory = [self.current_state.copy()]
        # The motor is told a speed: the sum of all applied accelerations.
        speed_command = float(self.current_state[2])
        try:
            self.transition_to(ApplicationState.BALANCE)
            for step in range(self.config.steps + 1):
                if step == self.config.steps:
                    if self.config.steps == 0:
                        control = np.zeros(self.simulator.input_size, dtype=float)
                    else:
                        control = previous_control
                    if self.logger is not None:
                        self._log_sample(step, control)
                    break
                control = np.asarray(
                    self.controller(self.current_state), dtype=float
                ).reshape(self.simulator.input_size)
                if not np.all(np.isfinite(control)):
                    raise ValueError(f"controller output must be finite, got {control}")
                control = self._limit_accel(control, speed_command)
                speed_command += float(control[0]) * self.config.dt
                if self.logger is not None:
                    self._log_sample(step, control)
                previous_control = control
                self.current_state = self.simulator.step(control, self.config.dt)
                self.trajectory.append(self.current_state.copy())
                if self.on_step is not None:
                    self.on_step()
                self._check_track()
            self.transition_to(ApplicationState.STOP)
            if self.logger is not None:
                self.logger.finalize()
        except Exception as exception:
            self.state = ApplicationState.ERROR
            if (
                self.logger is not None
                and self.logger.has_samples
                and self.logger.run_path is None
            ):
                self.logger.finalize(status="incomplete", error=exception)
            raise
        return np.asarray(self.trajectory)

    def _limit_accel(self, accel: np.ndarray, speed_command: float) -> np.ndarray:
        """Apply the motor limits, which are the same for every controller."""
        max_accel, max_speed = self.config.max_accel, self.config.max_speed
        accel = np.clip(
            accel,
            (-max_speed - speed_command) / self.config.dt,
            (max_speed - speed_command) / self.config.dt,
        )
        # Last, so that a cart above the speed limit brakes no harder than it can.
        return np.clip(accel, -max_accel, max_accel)

    def _check_track(self) -> None:
        position, limit = self.current_state[0], self.config.track_limit
        if abs(position) > limit:
            raise RuntimeError(
                f"cart left the track: x = {position:.3f} m, limit +/-{limit:g} m"
            )

    def _log_sample(self, step: int, control: np.ndarray) -> None:
        signals: dict[str, object] = {
            "time": step * self.config.dt,
            "state": self.current_state,
            "input": control,
        }
        output = getattr(self.simulator, "output", None)
        if output is not None:
            signals["output"] = output(self.current_state)
        energy = getattr(self.simulator, "energy", None)
        if energy is not None:
            signals["energy.total"] = energy(self.current_state)
        self.logger.log(step, **signals)
