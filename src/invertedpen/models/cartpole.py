"""Cart-pole model with equations generated from its energy description."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import casadi as ca
import numpy as np
import sympy as sp


@dataclass(frozen=True)
class CartPoleParameters:
    """Physical parameters of a frictionless cart-pole.

    ``pendulum_length`` is the full length and only used for drawing.
    ``com_distance`` runs from the hinge to the pendulum's center of mass, and
    ``inertia`` is taken about that center of mass (0 for a point mass).
    """

    cart_mass: float
    pendulum_mass: float
    pendulum_length: float
    com_distance: float
    inertia: float
    gravity: float = 9.81

    def __post_init__(self) -> None:
        for name in (
            "cart_mass",
            "pendulum_mass",
            "pendulum_length",
            "com_distance",
            "gravity",
        ):
            value = getattr(self, name)
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value!r}")
        if self.inertia < 0:
            raise ValueError(f"inertia must not be negative, got {self.inertia!r}")

    @classmethod
    def uniform_rod(
        cls,
        cart_mass: float,
        pendulum_mass: float,
        pendulum_length: float,
        gravity: float = 9.81,
    ) -> CartPoleParameters:
        """Return parameters for a uniform rod hinged at its end."""

        return cls(
            cart_mass=cart_mass,
            pendulum_mass=pendulum_mass,
            pendulum_length=pendulum_length,
            com_distance=pendulum_length / 2,
            inertia=pendulum_mass * pendulum_length**2 / 12,
            gravity=gravity,
        )


def derive_euler_lagrange(
    kinetic_energy: sp.Expr,
    potential_energy: sp.Expr,
    dissipation: sp.Expr,
    generalized_forces: sp.Matrix,
    coordinates: sp.Matrix,
    velocities: sp.Matrix,
    accelerations: sp.Matrix,
) -> sp.Matrix:
    """Return Euler-Lagrange residuals for a supplied energy description.

    The returned vector is ``d/dt(dL/d(q_dot)) - dL/dq + dR/d(q_dot) - Q``.
    Time derivatives are expanded using the supplied coordinates, velocities,
    and accelerations, so the result is algebraic in the generalized
    accelerations.
    """

    lagrangian = kinetic_energy - potential_energy
    residuals = []
    for coordinate, velocity, acceleration, force in zip(
        coordinates, velocities, accelerations, generalized_forces
    ):
        momentum = sp.diff(lagrangian, velocity)
        total_derivative = sum(
            sp.diff(momentum, q) * q_dot
            + sp.diff(momentum, q_dot) * q_ddot
            for q, q_dot, q_ddot in zip(coordinates, velocities, accelerations)
        )
        residuals.append(
            total_derivative
            - sp.diff(lagrangian, coordinate)
            + sp.diff(dissipation, velocity)
            - force
        )
    return sp.Matrix(residuals)


class CartPoleModel:
    """Continuous-time cart-pole with cart acceleration as input.

    State ordering is ``[x, theta, x_dot, theta_dot]``. The angle is zero when
    the pendulum is upright and positive clockwise, so a positive angle leans
    toward positive ``x``.

    Only the energies, dissipation and generalized forces are written by hand.
    """

    state_size = 4
    input_size = 1
    output_size = 4

    def __init__(self, parameters: CartPoleParameters) -> None:
        self.parameters = parameters
        q = sp.Matrix(sp.symbols("x theta"))
        q_dot = sp.Matrix(sp.symbols("x_dot theta_dot"))
        q_ddot = sp.Matrix(sp.symbols("x_ddot theta_ddot"))
        force = sp.Symbol("force")

        m_cart = parameters.cart_mass
        m_pendulum = parameters.pendulum_mass
        length = parameters.com_distance
        _, theta = q
        x_dot, theta_dot = q_dot
        x_ddot, theta_ddot = q_ddot

        kinetic_energy = (
            (m_cart + m_pendulum) * x_dot**2 / 2
            + m_pendulum * length * sp.cos(theta) * x_dot * theta_dot
            + (m_pendulum * length**2 + parameters.inertia) * theta_dot**2 / 2
        )
        potential_energy = m_pendulum * parameters.gravity * length * sp.cos(theta)
        dissipation = sp.Integer(0)
        generalized_forces = sp.Matrix([force, 0])

        residuals = derive_euler_lagrange(
            kinetic_energy,
            potential_energy,
            dissipation,
            generalized_forces,
            q,
            q_dot,
            q_ddot,
        )
        # The cart acceleration is the input, so solve for what it causes: the
        # pendulum acceleration, and the cart force needed to produce it.
        solution = sp.solve(list(residuals), [force, theta_ddot], dict=True)[0]

        state = ca.SX.sym("state", self.state_size)
        accel = ca.SX.sym("accel", self.input_size)

        def to_casadi(expression: sp.Expr) -> ca.SX:
            function = sp.lambdify(
                [*q, *q_dot, x_ddot],
                expression,
                modules=[{"sin": ca.sin, "cos": ca.cos}, "math"],
            )
            return function(*ca.vertsplit(state), accel)

        self._dynamics = ca.Function(
            "cartpole_dynamics",
            [state, accel],
            [ca.vertcat(state[2], state[3], accel, to_casadi(solution[theta_ddot]))],
        )
        self._force = ca.Function(
            "cartpole_force", [state, accel], [to_casadi(solution[force])]
        )
        self._energy = ca.Function(
            "cartpole_energy", [state], [to_casadi(kinetic_energy + potential_energy)]
        )
        self._output = ca.Function("cartpole_output", [state], [state])

    def dynamics(self, state: Any, accel: Any) -> Any:
        """Return the state derivative for a cart acceleration in m/s^2."""

        return self._dynamics(state, accel)

    def force(self, state: Any, accel: Any) -> Any:
        """Return the horizontal cart force in N that produces ``accel``."""

        return self._force(state, accel)

    def normalize_state(self, state: Any) -> np.ndarray:
        """Wrap the pendulum angle into the interval ``[-pi, pi)``."""

        normalized = np.asarray(state, dtype=float).copy()
        normalized[1] = (normalized[1] + np.pi) % (2 * np.pi) - np.pi
        return normalized

    def output(self, state: Any) -> Any:
        """Evaluate the ideal full-state output ``y = h(x, p)``."""

        return self._output(state)

    def energy(self, state: Any) -> Any:
        """Evaluate total mechanical energy ``T + V``."""

        return self._energy(state)
