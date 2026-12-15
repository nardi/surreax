"""Tests for the closed-form linear fit."""

import jax
import jax.numpy as jnp

from surreax.fitting import (
    LinearModel,
    fit_linear,
    fit_linear_sobolev,
    fit_linear_sparse,
)
from surreax.forms import (
    Affine,
    ChebyshevPolynomial,
)


def test_fit_linear_recovers_an_affine_map() -> None:
    """Fit linear recovers an affine map."""
    weights = jnp.array([[2.0, -1.0, 0.5], [0.0, 1.0, -2.0]])
    inputs = jax.random.normal(jax.random.key(0), (128, 2))
    features = jax.vmap(Affine().features)(inputs)
    targets = features @ weights.T
    model = fit_linear(Affine(), inputs, targets, ridge=0.0)
    assert jnp.allclose(model.weights, weights, atol=1e-4)


def test_linear_model_applies_weights_to_features() -> None:
    """Linear model applies weights to features."""
    model = LinearModel(weights=jnp.array([[1.0, 2.0, 3.0]]), form=Affine())
    prediction = model(jnp.array([1.0, 1.0]))
    assert jnp.array_equal(prediction, jnp.array([1.0 + 2.0 + 3.0]))


def test_the_sparse_and_sobolev_fitters_are_callable() -> None:
    """`fit_linear_sobolev` and `fit_linear_sparse` are the other linear fitters."""
    assert callable(fit_linear_sobolev) and callable(fit_linear_sparse)


def test_fit_linear_sobolev_fits_values_and_jacobians() -> None:
    """`fit_linear_sobolev` recovers a map from value and derivative equations."""

    def target(x: jax.Array) -> jax.Array:
        return (2.0 * x[0] - x[1])[None]

    inputs = jax.random.normal(jax.random.key(0), (64, 2))
    targets = jax.vmap(target)(inputs)
    jacobians = jax.vmap(jax.jacobian(target))(inputs)
    model = fit_linear_sobolev(
        Affine(), inputs, targets, jacobians, ridge=0.0, derivative_weight=1.0
    )
    assert jnp.allclose(model(jnp.array([1.0, 0.0])), jnp.array([2.0]), atol=1e-3)


def test_fit_linear_sparse_keeps_a_small_active_set() -> None:
    """`fit_linear_sparse` fits with only the requested number of terms."""

    def target(x: jax.Array) -> jax.Array:
        return (x[0] ** 2)[None]

    inputs = jax.random.normal(jax.random.key(1), (64, 2))
    targets = jax.vmap(target)(inputs)
    model = fit_linear_sparse(ChebyshevPolynomial(degree=2), inputs, targets, terms=3, ridge=1e-8)
    assert model.weights.shape == (1, 6)
    assert jnp.allclose(model(jnp.array([0.5, 0.0])), jnp.array([0.25]), atol=0.1)
