"""Tests for the worst-case error search over the domain."""

import jax
import jax.numpy as jnp

import surreax as sx
from surreax.error_search import high_error_points, worst_case


def test_worst_case_is_near_zero_for_an_exact_fit() -> None:
    """Worst case is near zero for an exact fit."""
    coefficients = jnp.array([2.0, -1.0])

    def affine(x: jax.Array) -> jax.Array:
        return (coefficients @ x + 3.0)[None]

    domain = sx.box([-1.0, -1.0], [1.0, 1.0])
    surrogate = sx.fit(affine, domain, sx.Affine(), samples=128, seed=0)
    assert float(surrogate.report.worst_case) < 1e-4


def test_worst_case_is_at_least_the_held_out_maximum() -> None:
    """Worst case is at least the held out maximum."""

    def target(x: jax.Array) -> jax.Array:
        return (jnp.sin(3 * x[0]) * jnp.cos(3 * x[1]))[None]

    domain = sx.box([-1.0, -1.0], [1.0, 1.0])
    surrogate = sx.fit(target, domain, sx.ChebyshevPolynomial(degree=2), samples=128, seed=0)
    # A search over the domain cannot do worse than the held-out sample it contains.
    assert float(surrogate.report.worst_case) >= float(surrogate.report.value_max) - 1e-5


def test_worst_case_search_can_be_disabled() -> None:
    """Worst case search can be disabled."""

    def target(x: jax.Array) -> jax.Array:
        return (x[0] + x[1])[None]

    domain = sx.box([-1.0, -1.0], [1.0, 1.0])
    surrogate = sx.fit(target, domain, sx.Affine(), samples=64, worst_case_starts=0, seed=0)
    assert float(surrogate.report.worst_case) == 0.0


def test_worst_case_fills_random_starts_beyond_the_seeds() -> None:
    """Worst case fills random starts beyond the seeds."""

    def target(x: jax.Array) -> jax.Array:
        return (jnp.sin(3 * x[0]) * jnp.cos(3 * x[1]))[None]

    domain = sx.box([-1.0, -1.0], [1.0, 1.0])
    # More starts than held-out seed points, so the search fills the rest at random.
    surrogate = sx.fit(
        target,
        domain,
        sx.ChebyshevPolynomial(degree=2),
        samples=32,
        holdout=0.1,
        worst_case_starts=12,
        seed=0,
    )
    assert jnp.isfinite(surrogate.report.worst_case)
    assert float(surrogate.report.worst_case) >= float(surrogate.report.value_max) - 1e-5


def test_worst_case_point_lies_in_the_domain() -> None:
    """Worst case point lies in the domain."""

    def target(x: jax.Array) -> jax.Array:
        return (jnp.sin(3 * x[0]) * jnp.cos(3 * x[1]))[None]

    domain = sx.box([-1.0, -1.0], [1.0, 1.0])
    surrogate = sx.fit(target, domain, sx.ChebyshevPolynomial(degree=2), samples=128, seed=0)
    lower, upper = domain.bounds()
    point = surrogate.report.worst_case_point
    assert jnp.all(point >= lower)
    assert jnp.all(point <= upper)


def test_the_search_entry_points_are_callable() -> None:
    """`worst_case` and `high_error_points` are the search entry points."""
    assert callable(worst_case) and callable(high_error_points)


def test_high_error_points_climbs_from_each_seed() -> None:
    """`high_error_points` returns one climbed point per requested count."""

    def target(x: jax.Array) -> jax.Array:
        return (x[0] ** 2 + x[1] ** 2)[None]

    domain = sx.box([-1.0, -1.0], [1.0, 1.0])
    surrogate = sx.fit(target, domain, sx.ChebyshevPolynomial(degree=4), samples=128, seed=0)
    seeds = jax.random.uniform(jax.random.key(1), (8, 2), minval=-1.0, maxval=1.0)
    points = high_error_points(
        surrogate,
        target,
        domain,
        count=5,
        steps=40,
        learning_rate=0.05,
        key=jax.random.key(0),
        seed_points=seeds,
    )
    assert points.shape == (5, 2)
