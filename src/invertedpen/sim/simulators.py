"""Interface shared by all simulators, and the equation-based simulator."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

import numpy as np

from ..models.cartpole import CartPoleModel


class Simulator(Protocol):
    """What the application loop needs from a simulated or real cart-pole."""

    state_size: int
    input_size: int

    def reset(self, state: np.ndarray) -> np.ndarray:
        """Start from ``state`` and return it with the angle wrapped."""

    def step(self, accel: np.ndarray, dt: float) -> np.ndarray:
        """Hold a cart acceleration for ``dt`` seconds and return the new state."""


class EquationSimulator:
    """Integrate the cart-pole equations with fixed-step RK4."""

    def __init__(self, model: CartPoleModel) -> None:
        self.model = model
        self.state_size = model.state_size
        self.input_size = model.input_size
        self._state = np.zeros(model.state_size)

    def reset(self, state: np.ndarray) -> np.ndarray:
        self._state = self.model.normalize_state(state)
        return self._state.copy()

    def step(self, accel: np.ndarray, dt: float) -> np.ndarray:
        def derivative(state: np.ndarray) -> np.ndarray:
            return np.asarray(self.model.dynamics(state, accel), dtype=float).ravel()

        self._state = self.model.normalize_state(_rk4_step(derivative, self._state, dt))
        return self._state.copy()

    def output(self, state: np.ndarray) -> Any:
        return self.model.output(state)

    def energy(self, state: np.ndarray) -> Any:
        return self.model.energy(state)


def _rk4_step(
    derivative: Callable[[np.ndarray], np.ndarray], state: np.ndarray, dt: float
) -> np.ndarray:
    k1 = derivative(state)
    k2 = derivative(state + 0.5 * dt * k1)
    k3 = derivative(state + 0.5 * dt * k2)
    k4 = derivative(state + dt * k3)
    return state + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
