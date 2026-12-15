"""Tests for the max-affine form and its fit."""

import jax
import jax.numpy as jnp
import pytest

import surreax as sx
from surreax.forms import max_affine
from surreax.forms.max_affine import (
    MaxAffine,
    MaxAffineForm,
    fit_max_affine,
)


def _convex_target(x: jax.Array) -> jax.Array:
    piece_a = 2 * x[0] - x[1] + 1.0
    piece_b = -x[0] + 3 * x[1] - 0.5
    piece_c = x[0] + x[1]
    return jnp.maximum(jnp.maximum(piece_a, piece_b), piece_c)[None]


def test_max_affine_model_takes_the_maximum_piece() -> None:
    """Max affine model takes the maximum piece."""
    model = MaxAffine(
        slopes=jnp.array([[[1.0, 0.0], [0.0, 1.0]]]),
        intercepts=jnp.array([[0.0, 0.5]]),
    )
    value = model(jnp.array([0.2, 0.9]))
    assert jnp.allclose(value, jnp.array([max(0.2, 0.9 + 0.5)]))


def test_alternating_fit_recovers_a_max_of_affine_functions() -> None:
    """Alternating fit recovers a max of affine functions."""
    domain = sx.box([-1.0, -1.0], [1.0, 1.0])
    form = MaxAffineForm(pieces=3, restarts=6, iterations=25)
    surrogate = sx.fit(_convex_target, domain, form, samples=400, seed=0)
    assert float(surrogate.report.value_max) < 1e-3
    assert surrogate.report.structure_cost == 3


def test_gradient_fit_also_recovers_the_target() -> None:
    """Gradient fit also recovers the target."""
    domain = sx.box([-1.0, -1.0], [1.0, 1.0])
    form = MaxAffineForm(pieces=3, restarts=3, method="gradient", steps=300)
    surrogate = sx.fit(_convex_target, domain, form, samples=400, seed=0)
    assert float(surrogate.report.value_mean) < 1e-2


@pytest.mark.slow
def test_fitted_max_affine_is_convex() -> None:
    """Fitted max affine is convex."""
    domain = sx.box([-1.0, -1.0], [1.0, 1.0])
    form = MaxAffineForm(pieces=4, restarts=4, iterations=20)
    surrogate = sx.fit(_convex_target, domain, form, samples=400, seed=0)

    left = jax.random.uniform(jax.random.key(1), (200, 2), minval=-1.0, maxval=1.0)
    right = jax.random.uniform(jax.random.key(2), (200, 2), minval=-1.0, maxval=1.0)
    midpoint = (left + right) / 2
    value_left = jax.vmap(surrogate)(left)[:, 0]
    value_right = jax.vmap(surrogate)(right)[:, 0]
    value_mid = jax.vmap(surrogate)(midpoint)[:, 0]
    # A convex function sits below the chord between any two points.
    assert jnp.all(value_mid <= 0.5 * (value_left + value_right) + 1e-4)


def test_max_affine_fit_is_deterministic_for_a_key() -> None:
    """Max affine fit is deterministic for a key."""
    inputs = jax.random.uniform(jax.random.key(0), (128, 2), minval=-1.0, maxval=1.0)
    targets = jax.vmap(_convex_target)(inputs)
    form = MaxAffineForm(pieces=3, restarts=4, iterations=15)
    first = fit_max_affine(form, inputs, targets, key=jax.random.key(7))
    second = fit_max_affine(form, inputs, targets, key=jax.random.key(7))
    assert jnp.allclose(first.slopes, second.slopes)


@pytest.mark.parametrize("pieces", [4, 8])
@pytest.mark.parametrize("outputs", [1, 4])
def test_more_pieces_than_an_affine_target_needs_do_not_hurt(pieces: int, outputs: int) -> None:
    # Every piece of an exact fit is the same plane, so the assignment by the
    # maximum is a near tie that empties and shrinks pieces.
    """More pieces than an affine target needs do not hurt."""
    matrix = jax.random.normal(jax.random.key(0), (outputs, 4))
    domain = sx.box([-1.0] * 4, [1.0] * 4)
    surrogate = sx.fit(
        lambda x: matrix @ x,
        domain,
        MaxAffineForm(pieces=pieces, restarts=4, iterations=20),
        samples=256,
        worst_case_starts=0,
    )
    assert float(surrogate.report.value_max) < 1e-2


def test_a_piece_without_samples_keeps_its_previous_plane() -> None:
    """A piece without samples keeps its previous plane."""
    inputs = jax.random.uniform(jax.random.key(1), (32, 2), minval=-1.0, maxval=1.0)
    augmented = max_affine._augment(inputs)
    target = inputs @ jnp.array([1.0, -2.0]) + 0.5
    prior = jnp.array([[0.5, 1.0, -2.0], [3.0, 4.0, 5.0], [-1.0, 0.0, 2.0]])
    assignment = jnp.zeros(32, dtype=jnp.int32)
    planes = max_affine._least_squares_pieces(augmented, target, assignment, 3, prior)
    assert jnp.allclose(planes[0], prior[0], atol=1e-3)
    assert jnp.allclose(planes[1:], prior[1:], atol=1e-3)
    # With a zero prior an empty piece falls to the zero plane.
    zeros = jnp.zeros((3, 3))
    unanchored = max_affine._least_squares_pieces(augmented, target, assignment, 3, zeros)
    assert jnp.allclose(unanchored[1:], 0.0, atol=1e-3)
