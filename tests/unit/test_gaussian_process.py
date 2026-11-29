"""Tests for the Gaussian process of the hyperparameter search."""

import jax.numpy as jnp
import numpy as np

from surreax import gaussian_process as gp


def _kernel(points: jnp.ndarray, scale: float = 0.4) -> jnp.ndarray:
    return gp.matern_kernel(points, points, jnp.full(points.shape[1], scale), jnp.asarray(2.0))


def test_matern_kernel_is_symmetric_and_positive_definite() -> None:
    points = jnp.linspace(0.0, 1.0, 7)[:, None]
    matrix = _kernel(points)
    assert jnp.allclose(matrix, matrix.T, atol=1e-6)
    assert jnp.allclose(jnp.diag(matrix), 2.0, atol=1e-4)
    assert float(jnp.min(jnp.linalg.eigvalsh(matrix))) > -1e-5


def test_matern_kernel_decays_with_distance() -> None:
    origin = jnp.zeros((1, 1))
    near, far = jnp.full((1, 1), 0.1), jnp.full((1, 1), 0.9)
    lengths, variance = jnp.ones(1), jnp.asarray(1.0)
    assert float(gp.matern_kernel(origin, near, lengths, variance)[0, 0]) > float(
        gp.matern_kernel(origin, far, lengths, variance)[0, 0]
    )


def test_process_interpolates_observations_with_little_noise() -> None:
    points = jnp.linspace(0.0, 1.0, 8)[:, None]
    values = jnp.sin(6.0 * points[:, 0]) + 2.0
    process = gp.fit_gaussian_process(points, values, jnp.full(8, 1e-6))
    mean, deviation = gp.predict(process, points)
    assert jnp.allclose(mean, values, atol=0.05)
    assert float(jnp.max(deviation)) < 0.2


def test_process_is_less_certain_away_from_the_data() -> None:
    points = jnp.array([[0.1], [0.2], [0.3]])
    process = gp.fit_gaussian_process(points, jnp.array([1.0, 2.0, 1.5]), jnp.full(3, 1e-4))
    _, deviation = gp.predict(process, jnp.array([[0.2], [0.95]]))
    assert float(deviation[1]) > float(deviation[0])


def test_process_handles_constant_observations() -> None:
    points = jnp.linspace(0.0, 1.0, 4)[:, None]
    process = gp.fit_gaussian_process(points, jnp.full(4, 3.0), jnp.full(4, 1e-4))
    mean, _ = gp.predict(process, jnp.array([[0.5]]))
    assert abs(float(mean[0]) - 3.0) < 1e-3


def test_expected_improvement_matches_numerical_integration() -> None:
    mean, deviation, best = 1.2, 0.5, 1.0
    grid = np.linspace(mean - 8 * deviation, mean + 8 * deviation, 20001)
    density = np.exp(-0.5 * ((grid - mean) / deviation) ** 2) / (deviation * (2 * np.pi) ** 0.5)
    expected = np.trapezoid(np.maximum(best - grid, 0.0) * density, grid)
    result = gp.expected_improvement(
        jnp.asarray([mean]), jnp.asarray([deviation]), jnp.asarray(best)
    )
    assert abs(float(result[0]) - expected) < 1e-5


def test_expected_improvement_is_larger_for_a_lower_mean() -> None:
    result = gp.expected_improvement(
        jnp.asarray([0.5, 1.5]), jnp.asarray([0.3, 0.3]), jnp.asarray(1.0)
    )
    assert float(result[0]) > float(result[1]) > 0.0
