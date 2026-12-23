from scipy.linalg import solve, solve_discrete_are
import numpy as np
import casadi as ca

from ..models.cartpole import CartPoleModel



class LQR:
    """Compute LQR gain given linear dynamics and quadratic cost"""
    
    def __init__(
        self, 
        model: CartPoleModel,
        x_op: np.ndarray,
        u_op: np.ndarray,
        dt: float,
        Q: np.ndarray,
        R: np.ndarray,
    ) -> None:
        self.model = model
        self.x_op = x_op
        self.u_op = u_op
        self.dt = dt
        self.Q = Q
        self.R = R
        self.gain = self.computeLQRGain()

    def computeLQRGain(self) -> np.ndarray:
        x_sym = ca.SX.sym("x", self.model.state_size)
        u_sym = ca.SX.sym("u", self.model.input_size)
        x_dot = self.model.dynamics(x_sym, u_sym)

        dfdx = ca.jacobian(x_dot, x_sym)
        dfdu = ca.jacobian(x_dot, u_sym)

        linearize = ca.Function(
            "linearize", [x_sym, u_sym], [dfdx, dfdu], ["x", "u"], ["dfdx", "dfdu"]
        )

        A, B = linearize(self.x_op, self.u_op)
        A, B = np.asarray(A), np.asarray(B)

        # First-order Euler discretization
        Ad = np.eye(A.shape[0]) + A * self.dt
        Bd = B * self.dt

        S = solve_discrete_are(Ad, Bd, self.Q, self.R)
        K = solve(self.R + Bd.T @ S @ Bd, Bd.T @ S @ Ad)

        return K


    def do_LQR(self, state: np.ndarray) -> np.ndarray:
        return -self.gain @ (state - self.x_op) + self.u_op
