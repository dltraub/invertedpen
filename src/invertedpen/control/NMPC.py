import casadi as ca
import numpy as np

from ..models.cartpole import CartPoleModel


class NMPC:
    """Nonlinear MPC that swings up and balances on a limited track.

    Multiple shooting: the states are decision variables too, tied together by
    the RK4 constraints. The problem is built once and solved at every call.
    The tuning values are explained in ``config.yml``.
    """

    def __init__(
        self,
        model: CartPoleModel,
        Q: np.ndarray,
        R: np.ndarray,
        max_accel: float,
        max_speed: float,
        track_limit: float,
        horizon: int,
        step: float,
        terminal_factor: float,
        track_margin: float,
        slack_weight: float,
        max_iterations: int,
    ) -> None:
        self.model = model
        self.Q = Q
        self.R = R
        self.max_accel = max_accel
        self.max_speed = max_speed
        self.track_limit = track_limit
        self.horizon = horizon
        self.step = step
        self.terminal_factor = terminal_factor
        self.track_margin = track_margin
        self.slack_weight = slack_weight
        self.predicted_states: np.ndarray | None = None
        self.predicted_inputs: np.ndarray | None = None
        self._build_problem(max_iterations)

    def _build_problem(self, max_iterations: int) -> None:
        N = self.horizon
        opti = ca.Opti()
        X = opti.variable(self.model.state_size, N + 1)
        U = opti.variable(self.model.input_size, N)
        slack = opti.variable(2, N)
        x0 = opti.parameter(self.model.state_size)

        cost = self.terminal_factor * self._stage_cost(X[:, N], np.zeros(1))
        cost += self.slack_weight * ca.sum1(ca.sum2(slack))
        opti.subject_to(X[:, 0] == x0)
        for k in range(N):
            cost += self.step * self._stage_cost(X[:, k], U[:, k])
            opti.subject_to(X[:, k + 1] == self._rk4(X[:, k], U[:, k]))
        opti.minimize(cost)

        opti.subject_to(opti.bounded(-self.max_accel, U, self.max_accel))
        # The track and speed limits are soft: near a limit, small model errors
        # would make a hard one infeasible.
        opti.subject_to(ca.vec(slack) >= 0)
        limits = ((0, self.track_limit - self.track_margin), (2, self.max_speed))
        for row, (index, limit) in enumerate(limits):
            value, overshoot = ca.vec(X[index, 1:]), ca.vec(slack[row, :])
            if np.isfinite(limit):
                opti.subject_to(value <= limit + overshoot)
                opti.subject_to(value >= -limit - overshoot)

        opti.solver(
            "ipopt",
            {"expand": True, "print_time": False},
            {"print_level": 0, "sb": "yes", "max_iter": max_iterations},
        )
        self._opti, self._X, self._U, self._x0 = opti, X, U, x0

    def _stage_cost(self, x: ca.MX, u: ca.MX) -> ca.MX:
        # (2 sin(theta / 2))^2 = 2 (1 - cos(theta)): like theta^2 near upright,
        # but indifferent to full turns.
        error = ca.vertcat(x[0], 2 * ca.sin(x[1] / 2), x[2], x[3])
        return error.T @ self.Q @ error + u.T @ self.R @ u

    def _rk4(self, x: ca.MX, u: ca.MX) -> ca.MX:
        h, f = self.step, self.model.dynamics
        k1 = f(x, u)
        k2 = f(x + h / 2 * k1, u)
        k3 = f(x + h / 2 * k2, u)
        k4 = f(x + h * k3, u)
        return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    def _first_guess(self, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Turn the pendulum evenly to upright.

        Hanging still is a stationary point, so guessing a constant state there
        would make the solver do nothing.
        """
        states = np.tile(state[:, None], (1, self.horizon + 1))
        states[1] = np.linspace(state[1], 0, self.horizon + 1)
        return states, np.zeros((self.model.input_size, self.horizon))

    def do_MPC(self, state: np.ndarray) -> np.ndarray:
        """Solve for the best plan from ``state`` and return its first input.

        Raises RuntimeError with the solver status if the solver fails.
        """
        state = np.array(state, dtype=float)
        if self.predicted_states is None:
            states, inputs = self._first_guess(state)
        else:
            states, inputs = self.predicted_states, self.predicted_inputs
            # The measured angle is wrapped, so move it to the turn of the last plan.
            turns = np.round((states[1, 0] - state[1]) / (2 * np.pi))
            state[1] += 2 * np.pi * turns

        self._opti.set_value(self._x0, state)
        self._opti.set_initial(self._X, states)
        self._opti.set_initial(self._U, inputs)
        solution = self._opti.solve()

        self.predicted_states = solution.value(self._X)
        # CasADi returns a vector here, or a float for a horizon of 1.
        self.predicted_inputs = np.reshape(
            solution.value(self._U), (self.model.input_size, self.horizon)
        )
        return self.predicted_inputs[:, 0].copy()
