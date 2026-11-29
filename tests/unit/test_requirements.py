"""Tests for the structure requirements of model selection."""

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from jaxtyping import Array, Float

import surreax as sx
from surreax.requirements import largest_within

_DOMAIN = sx.box([-1.0, -1.0], [1.0, 1.0])


class _OwnForm(eqx.Module):
    """A linear form that the library does not know."""

    def features(self, x: Float[Array, " d"]) -> Float[Array, " f"]:
        return jnp.concatenate([jnp.ones(1), x])


def _target(x: jax.Array) -> jax.Array:
    return jnp.array([jnp.maximum(x[0], x[1]) + 0.1 * x[0] ** 2, jnp.sin(x[0] + x[1])])


def test_requirements_need_a_limit() -> None:
    with pytest.raises(ValueError, match="at least one limit"):
        sx.Requirements()


def test_requirements_reject_a_cost_limit_below_one() -> None:
    with pytest.raises(ValueError, match="at least one"):
        sx.Requirements(max_cost=0)


def test_a_property_removes_the_forms_without_it() -> None:
    convex = sx.Requirements(convex=True)
    assert convex.allows_properties(sx.MaxAffineForm(pieces=3))
    assert convex.allows_properties(sx.ConvexNetworkForm(width=4))
    assert not convex.allows_properties(sx.DifferenceOfMaxAffineForm(pieces=3))
    smooth = sx.Requirements(smooth=True)
    assert smooth.allows_properties(sx.NetworkForm(width=4))
    assert not smooth.allows_properties(sx.ReluNetworkForm(width=4))
    exportable = sx.Requirements(exportable=True)
    assert exportable.allows_properties(sx.Grid(resolution=3))
    assert not exportable.allows_properties(sx.Affine())
    piecewise = sx.Requirements(piecewise_linear=True)
    assert piecewise.allows_properties(sx.ReluNetworkForm(width=4))
    assert not piecewise.allows_properties(sx.ChebyshevPolynomial(degree=2))


def test_a_form_of_unknown_kind_has_no_known_properties() -> None:
    assert sx.form_properties(_OwnForm()) is None
    assert not sx.Requirements(smooth=True).allows_properties(_OwnForm())


def test_cost_limit_compares_with_the_cost() -> None:
    requirements = sx.Requirements(max_cost=10)
    assert requirements.allows_cost(10)
    assert not requirements.allows_cost(11)
    assert sx.Requirements(smooth=True).allows_cost(10**9)


@pytest.mark.parametrize(
    "form",
    [
        sx.Affine(),
        sx.ChebyshevPolynomial(degree=3),
        sx.Grid(resolution=3),
        sx.MaxAffineForm(pieces=4),
        sx.DifferenceOfMaxAffineForm(pieces=3, iterations=5, steps=20),
        sx.NetworkForm(width=5, depth=2, steps=20),
        sx.NetworkForm(width=5, depth=1, steps=20),
        sx.ConvexNetworkForm(width=5, depth=2, steps=20, restarts=1),
        sx.ReluNetworkForm(width=5, depth=3, steps=20, restarts=1),
    ],
    ids=lambda form: type(form).__name__,
)
def test_form_cost_equals_the_structure_cost_of_a_fit(form: sx.Form) -> None:
    surrogate = sx.fit(_target, _DOMAIN, form, samples=64, worst_case_starts=0)
    assert sx.form_cost(form, 2, 2) == surrogate.report.structure_cost


def test_form_cost_reads_the_basis_of_a_form_of_unknown_kind() -> None:
    assert sx.form_cost(_OwnForm(), 3, 1) == 4


def test_largest_within_returns_the_end_without_a_limit() -> None:
    assert largest_within(lambda value: value, 2, 10, None) == 10
    assert largest_within(lambda value: value, 2, 10, 50) == 10


def test_largest_within_bisects_a_growing_cost() -> None:
    assert largest_within(lambda value: value**2, 2, 100, 50) == 7
    assert largest_within(lambda value: value**2, 2, 100, 4) == 2


def test_largest_within_reports_when_nothing_fits() -> None:
    assert largest_within(lambda value: value * 10, 4, 100, 5) == 3
