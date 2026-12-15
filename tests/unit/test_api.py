"""Tests for adaptive, error-driven sampling."""

from collections.abc import Callable
from typing import get_origin

import jax
import jax.numpy as jnp
import pytest

import surreax as sx
from surreax.api import (
    Target,
    fit,
    fit_adaptive,
    fit_constrained,
)
from surreax.completion import Constraint
from surreax.error_search import high_error_points
from surreax.forms import Affine


def _bump(x: jax.Array) -> jax.Array:
    return (jnp.exp(-8 * (x[0] ** 2 + x[1] ** 2)))[None]


@pytest.mark.slow
def test_adaptive_beats_a_fixed_sample_of_the_same_size() -> None:
    """Adaptive beats a fixed sample of the same size."""
    domain = sx.box([-1.0, -1.0], [1.0, 1.0])
    form = sx.ChebyshevPolynomial(degree=6)
    adaptive = fit_adaptive(
        _bump,
        domain,
        form,
        initial_samples=128,
        points_per_round=32,
        rounds=4,
        tolerance=1e-4,
        worst_case_steps=120,
        seed=0,
    )
    # A fixed sample of the same total budget: 128 initial plus 4 rounds of 32.
    fixed = fit(_bump, domain, form, samples=256, worst_case_steps=120, seed=0)
    assert float(adaptive.report.worst_case) < float(fixed.report.worst_case)


def test_adaptive_stops_early_on_an_easy_target() -> None:
    """Adaptive stops early on an easy target."""

    def affine(x: jax.Array) -> jax.Array:
        return (2 * x[0] - x[1] + 1.0)[None]

    domain = sx.box([-1.0, -1.0], [1.0, 1.0])
    # The affine form is exact, so the first fit already meets the tolerance.
    surrogate = fit_adaptive(
        affine, domain, sx.Affine(), initial_samples=64, rounds=5, tolerance=1e-3, seed=0
    )
    assert float(surrogate.report.worst_case) < 1e-3


def _convex(x: jax.Array) -> jax.Array:
    return jnp.maximum(2 * x[0] - x[1], x[0] + 2 * x[1])[None]


def test_warm_start_never_worsens_a_max_affine_refit() -> None:
    """Warm start never worsens a max affine refit."""
    domain = sx.box([-1.0, -1.0], [1.0, 1.0])
    form = sx.MaxAffineForm(pieces=3, restarts=4, iterations=15)
    previous = fit(_convex, domain, form, samples=256, worst_case_starts=0, seed=0)
    cold = fit(_convex, domain, form, samples=256, worst_case_starts=0, seed=0)
    # Same data and seed, so the warm start adds the previous fit as a candidate
    # and keeps the best, which cannot be worse than the cold fit.
    warm = fit(
        _convex, domain, form, samples=256, worst_case_starts=0, warm_start=previous, seed=0
    )
    assert float(warm.report.value_mean) <= float(cold.report.value_mean) + 1e-6


def test_warm_start_reuses_a_network_across_a_refit() -> None:
    """Warm start reuses a network across a refit."""
    domain = sx.box([-1.0, -1.0], [1.0, 1.0])
    form = sx.NetworkForm(width=16, depth=2, steps=300)
    previous = fit(_bump, domain, form, samples=256, worst_case_starts=0, seed=0)
    warm = fit(_bump, domain, form, samples=256, worst_case_starts=0, warm_start=previous, seed=0)
    assert isinstance(warm.model, sx.Network)
    assert jnp.isfinite(warm.report.value_mean)


@pytest.mark.slow
def test_adaptive_reuses_the_previous_fit_for_an_iterative_form() -> None:
    """Adaptive reuses the previous fit for an iterative form."""
    domain = sx.box([-1.0, -1.0], [1.0, 1.0])
    form = sx.DifferenceOfMaxAffineForm(pieces=2, restarts=3, steps=200)
    # A tolerance it will not meet, so the loop refits and passes the warm start.
    surrogate = fit_adaptive(
        _convex,
        domain,
        form,
        initial_samples=128,
        points_per_round=16,
        rounds=2,
        tolerance=0.0,
        worst_case_steps=80,
        seed=0,
    )
    assert jnp.isfinite(surrogate.report.worst_case)


def test_high_error_points_returns_the_requested_count_inside_the_domain() -> None:
    """High error points returns the requested count inside the domain."""
    domain = sx.box([-1.0, -1.0], [1.0, 1.0])
    surrogate = fit(_bump, domain, sx.ChebyshevPolynomial(degree=4), samples=128, seed=0)
    seeds = jax.random.uniform(jax.random.key(1), (16, 2), minval=-1.0, maxval=1.0)
    points = high_error_points(
        surrogate,
        _bump,
        domain,
        count=10,
        steps=80,
        learning_rate=0.05,
        key=jax.random.key(0),
        seed_points=seeds,
    )
    assert points.shape == (10, 2)
    lower, upper = domain.bounds()
    assert jnp.all(points >= lower)
    assert jnp.all(points <= upper)


def test_the_public_entry_points_are_usable() -> None:
    """The fit entry points are callable and `Target` is a callable type."""
    assert callable(fit) and callable(fit_adaptive) and callable(fit_constrained)
    assert get_origin(Target) is Callable


def test_fit_constrained_satisfies_the_constraint() -> None:
    """`fit_constrained` returns a surrogate whose dependent outputs satisfy the constraint."""

    def target(x: jax.Array) -> jax.Array:
        return jnp.stack([x[0], x[1], x[0] + x[1]])

    def balance(x: jax.Array, y: jax.Array) -> jax.Array:
        return (y[2] - y[0] - y[1])[None]

    domain = sx.box([-1.0, -1.0], [1.0, 1.0])
    surrogate = fit_constrained(
        target, domain, Constraint(balance, dependent=(2,)), Affine(), samples=64
    )
    point = jnp.array([0.3, -0.4])
    assert jnp.allclose(surrogate(point), target(point), atol=1e-3)
