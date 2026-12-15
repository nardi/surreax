"""Tests for exporting a piecewise linear surrogate as arrays."""

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

import surreax as sx
from surreax.export import (
    ConvexNetworkExport,
    DifferenceExport,
    GridExport,
    MaxAffineExport,
    ReluNetworkExport,
    export,
)


def _max_affine_value(export: MaxAffineExport, x: jax.Array) -> jax.Array:
    return jnp.max(jnp.einsum("kmd,d->km", export.slopes, x) + export.intercepts, axis=1)


def test_max_affine_export_matches_the_surrogate_in_original_coordinates() -> None:
    """Max affine export matches the surrogate in original coordinates."""

    def target(x: jax.Array) -> jax.Array:
        return jnp.maximum(2 * x[0] - x[1], x[0] + 2 * x[1])[None]

    domain = sx.box([-1.0, -1.0], [1.0, 1.0])
    surrogate = sx.fit(
        target, domain, sx.MaxAffineForm(pieces=2, restarts=6), samples=400, worst_case_starts=0
    )
    result = export(surrogate)
    assert isinstance(result, MaxAffineExport)
    points = jax.random.uniform(jax.random.key(1), (50, 2), minval=-1.0, maxval=1.0)
    by_hand = jax.vmap(lambda x: _max_affine_value(result, x))(points)
    assert jnp.allclose(by_hand, jax.vmap(surrogate)(points), atol=1e-4)


@pytest.mark.slow
def test_difference_export_matches_the_surrogate() -> None:
    """Difference export matches the surrogate."""

    def wave(x: jax.Array) -> jax.Array:
        return (jnp.maximum(2 * x[0] - x[1], x[0] + 2 * x[1]) - jnp.maximum(-x[0], x[1]))[None]

    domain = sx.box([-1.0, -1.0], [1.0, 1.0])
    surrogate = sx.fit(
        wave,
        domain,
        sx.DifferenceOfMaxAffineForm(pieces=2, restarts=4, steps=300),
        samples=400,
        worst_case_starts=0,
    )
    result = export(surrogate)
    assert isinstance(result, DifferenceExport)

    def by_hand(x: jax.Array) -> jax.Array:
        positive = jnp.max(
            jnp.einsum("kmd,d->km", result.positive_slopes, x) + result.positive_intercepts, axis=1
        )
        negative = jnp.max(
            jnp.einsum("kmd,d->km", result.negative_slopes, x) + result.negative_intercepts, axis=1
        )
        return positive - negative

    points = jax.random.uniform(jax.random.key(1), (50, 2), minval=-1.0, maxval=1.0)
    assert jnp.allclose(jax.vmap(by_hand)(points), jax.vmap(surrogate)(points), atol=1e-4)


def test_export_refuses_a_reduced_output_space() -> None:
    """Export refuses a reduced output space."""

    def target(x: jax.Array) -> jax.Array:
        return jnp.maximum(x[0], x[1]) * jnp.array([1.0, 2.0, 3.0])

    domain = sx.box([-1.0, -1.0], [1.0, 1.0])
    surrogate = sx.fit(
        target,
        domain,
        sx.MaxAffineForm(pieces=2, restarts=4),
        samples=400,
        worst_case_starts=0,
        reduce_outputs=sx.pca_outputs(rank=1),
    )
    with pytest.raises(ValueError, match="identity output reduction"):
        export(surrogate)


def test_export_refuses_a_form_without_pieces() -> None:
    """Export refuses a form without pieces."""

    def target(x: jax.Array) -> jax.Array:
        return (x[0] + x[1])[None]

    domain = sx.box([-1.0, -1.0], [1.0, 1.0])
    surrogate = sx.fit(target, domain, sx.Affine(), samples=128, worst_case_starts=0)
    with pytest.raises(TypeError, match="no array export"):
        export(surrogate)


def test_every_export_class_is_a_module() -> None:
    """Each export class is an Equinox module."""
    assert issubclass(MaxAffineExport, eqx.Module)
    assert issubclass(DifferenceExport, eqx.Module)
    assert issubclass(GridExport, eqx.Module)
    assert issubclass(ConvexNetworkExport, eqx.Module)
    assert issubclass(ReluNetworkExport, eqx.Module)
