import numpy as np

from invertedpen.models.cartpole import CartPoleModel, CartPoleParameters
from invertedpen.sim.simulators import EquationSimulator


def make_simulator() -> EquationSimulator:
    return EquationSimulator(
        CartPoleModel(CartPoleParameters.uniform_rod(1.0, 0.2, 0.5))
    )


def test_equation_simulator_moves_cart_with_commanded_acceleration() -> None:
    simulator = make_simulator()
    simulator.reset(np.zeros(4))
    for _ in range(100):
        state = simulator.step(np.array([2.0]), 0.01)
    np.testing.assert_allclose(state[[0, 2]], [1.0, 2.0])


def test_reset_wraps_angle() -> None:
    state = make_simulator().reset(np.array([0, 3 * np.pi, 0, 0]))
    np.testing.assert_allclose(state, [0, -np.pi, 0, 0])
