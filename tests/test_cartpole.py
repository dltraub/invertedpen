import numpy as np
import pytest

from invertedpen.models.cartpole import CartPoleModel, CartPoleParameters


def make_model() -> CartPoleModel:
    return CartPoleModel(
        CartPoleParameters.uniform_rod(
            cart_mass=1.0,
            pendulum_mass=0.2,
            pendulum_length=0.5,
        )
    )


def test_parameters_reject_nonphysical_values() -> None:
    with np.testing.assert_raises(ValueError):
        CartPoleParameters.uniform_rod(0.0, 0.2, 0.5)


def test_upright_unforced_state_is_equilibrium() -> None:
    model = make_model()
    derivative = np.asarray(model.dynamics([0, 0, 0, 0], [0])).reshape(-1)
    np.testing.assert_allclose(derivative, np.zeros(4))


def test_output_is_full_state() -> None:
    model = make_model()
    state = np.array([0.1, -0.2, 0.3, -0.4])
    np.testing.assert_allclose(np.asarray(model.output(state)).reshape(-1), state)


@pytest.mark.parametrize(
    ("angle", "expected"),
    [
        (-3 * np.pi, -np.pi),
        (-np.pi, -np.pi),
        (np.pi, -np.pi),
        (3 * np.pi, -np.pi),
        (0.25, 0.25),
    ],
)
def test_normalize_state_wraps_theta_to_negative_pi_inclusive_interval(
    angle: float, expected: float
) -> None:
    model = make_model()
    state = np.array([1.0, angle, 2.0, 3.0])

    normalized = model.normalize_state(state)

    np.testing.assert_allclose(normalized, [1.0, expected, 2.0, 3.0])
    assert -np.pi <= normalized[1] < np.pi


def reference_accelerations(
    state: np.ndarray,
    force: float,
    M: float = 1.0,
    m: float = 0.2,
    l: float = 0.5,
    g: float = 9.81,
) -> np.ndarray:
    """v1's hand-written point-mass formulas, kept as an independent check."""
    _, theta, _, theta_dot = state
    s, c = np.sin(theta), np.cos(theta)
    det = m * l**2 * (M + m * s**2)
    rhs_x = force + m * l * s * theta_dot**2
    rhs_theta = m * g * l * s
    return np.array(
        [
            (m * l**2 * rhs_x - m * l * c * rhs_theta) / det,
            ((M + m) * rhs_theta - m * l * c * rhs_x) / det,
        ]
    )


def test_generated_equations_match_reference() -> None:
    model = CartPoleModel(
        CartPoleParameters(1.0, 0.2, 0.5, com_distance=0.5, inertia=0.0)
    )
    rng = np.random.default_rng(0)
    for _ in range(50):
        state, accel = rng.uniform(-3, 3, 4), rng.uniform(-10, 10)
        force = float(model.force(state, accel))
        derivative = np.asarray(model.dynamics(state, accel)).ravel()
        np.testing.assert_allclose(derivative[:2], state[2:])
        np.testing.assert_allclose(
            derivative[2:], reference_accelerations(state, force), atol=1e-9
        )


def test_uniform_rod_falls_like_point_mass_at_two_thirds_length() -> None:
    derivative = np.asarray(make_model().dynamics([0, 0.3, 0, 0], 0)).ravel()
    np.testing.assert_allclose(derivative[3], 9.81 * np.sin(0.3) / (2 / 3 * 0.5))


def test_energy_rate_equals_cart_power() -> None:
    model = make_model()
    state, accel, eps = np.array([0.2, 0.4, 0.7, -0.3]), 1.5, 1e-6
    derivative = np.asarray(model.dynamics(state, accel)).ravel()
    plus = float(model.energy(state + eps * derivative))
    minus = float(model.energy(state - eps * derivative))
    np.testing.assert_allclose(
        (plus - minus) / (2 * eps),
        float(model.force(state, accel)) * state[2],
        atol=1e-6,
    )
