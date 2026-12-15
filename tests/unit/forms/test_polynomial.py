"""The Chebyshev basis and feature map of `ChebyshevPolynomial`."""

import jax.numpy as jnp
import pytest

from surreax.forms import polynomial
from surreax.forms.polynomial import ChebyshevPolynomial


@pytest.mark.parametrize(
    ("dimension", "degree", "expected"),
    [(1, 0, 1), (1, 3, 4), (2, 2, 6), (3, 2, 10)],
)
def test_exponent_count_matches_the_total_degree_basis(
    dimension: int, degree: int, expected: int
) -> None:
    """The basis size is the number of monomials of total degree at most `degree`."""
    assert len(polynomial._exponents(dimension, degree)) == expected


@pytest.mark.parametrize("degree", [0, 1, 4])
def test_chebyshev_table_follows_the_recurrence(degree: int) -> None:
    """Column `k` of the table holds `T_k(x)`."""
    x = jnp.array([0.5, -0.25])
    table = polynomial._chebyshev_table(x, degree)
    assert table.shape == (2, degree + 1)
    assert jnp.allclose(table[:, 0], 1.0)
    if degree >= 1:
        assert jnp.allclose(table[:, 1], x)
    if degree >= 2:
        assert jnp.allclose(table[:, 2], 2 * x**2 - 1)


def test_chebyshev_features_are_one_for_a_zero_degree_form() -> None:
    """A degree-zero form maps every input to the single feature one."""
    features = ChebyshevPolynomial(degree=0).features(jnp.array([0.3, 0.7]))
    assert jnp.array_equal(features, jnp.array([1.0]))


def test_chebyshev_feature_count_matches_the_basis_size() -> None:
    """The feature vector has one entry per basis monomial."""
    form = ChebyshevPolynomial(degree=3)
    features = form.features(jnp.array([0.1, -0.2]))
    assert features.shape == (len(polynomial._exponents(2, 3)),)
