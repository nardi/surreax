"""Tests for the candidates that model selection compares."""

import pytest

import surreax as sx
from surreax.search_space import (
    Dimension,
    linear_candidates,
    search_spaces,
    with_fidelity,
)


def _names(requirements: sx.Requirements, **overrides: int) -> list[str]:
    settings = {"max_degree": 4, "training_count": 200, **overrides}
    forms = linear_candidates(requirements, 2, 1, **settings)
    return [
        type(form).__name__ + str(getattr(form, "degree", getattr(form, "resolution", "")))
        for form in forms
    ]


def test_integer_dimension_gives_every_integer_the_same_share() -> None:
    dimension = Dimension("count", 2, 5, integer=True)
    assert dimension.decode(0.0) == 2.0
    assert dimension.decode(0.24) == 2.0
    assert dimension.decode(0.26) == 3.0
    assert dimension.decode(0.999) == 5.0
    assert dimension.decode(1.0) == 5.0


def test_real_dimension_is_linear_or_logarithmic() -> None:
    assert Dimension("rate", 1.0, 3.0).decode(0.5) == 2.0
    assert abs(Dimension("rate", 1.0, 100.0, logarithmic=True).decode(0.5) - 10.0) < 1e-9


def test_logarithmic_integer_dimension_rounds() -> None:
    dimension = Dimension("width", 4, 64, logarithmic=True, integer=True)
    assert dimension.decode(0.0) == 4.0
    assert dimension.decode(1.0) == 64.0
    assert dimension.decode(0.5) == 16.0


def test_fidelity_below_one_shortens_the_training() -> None:
    reduced = with_fidelity(sx.NetworkForm(width=8, steps=600), 1 / 3)
    assert isinstance(reduced, sx.NetworkForm)
    assert reduced.steps == 200
    assert reduced.width == 8
    convex = with_fidelity(sx.ConvexNetworkForm(width=8, steps=900, restarts=3), 1 / 3)
    assert isinstance(convex, sx.ConvexNetworkForm)
    assert (convex.steps, convex.restarts) == (300, 1)
    relu = with_fidelity(sx.ReluNetworkForm(width=8, steps=900, restarts=3), 1 / 3)
    assert isinstance(relu, sx.ReluNetworkForm)
    assert (relu.steps, relu.restarts) == (300, 1)
    affine = with_fidelity(sx.MaxAffineForm(pieces=4, iterations=30, steps=300), 0.5)
    assert isinstance(affine, sx.MaxAffineForm)
    assert (affine.iterations, affine.steps, affine.restarts) == (15, 150, 1)
    difference = with_fidelity(sx.DifferenceOfMaxAffineForm(pieces=4), 0.5)
    assert isinstance(difference, sx.DifferenceOfMaxAffineForm)
    assert difference.restarts == 1


def test_fidelity_never_cuts_below_a_floor() -> None:
    form = with_fidelity(sx.NetworkForm(width=8, steps=20), 0.01)
    assert isinstance(form, sx.NetworkForm)
    assert form.steps == 10


def test_full_fidelity_and_linear_forms_stay_as_they_are() -> None:
    network = sx.NetworkForm(width=8)
    assert with_fidelity(network, 1.0) is network
    polynomial = sx.ChebyshevPolynomial(degree=3)
    assert with_fidelity(polynomial, 0.5) is polynomial


def test_linear_candidates_start_with_the_affine_form() -> None:
    names = _names(sx.Requirements(smooth=True))
    assert names[:4] == [
        "Affine",
        "ChebyshevPolynomial2",
        "ChebyshevPolynomial3",
        "ChebyshevPolynomial4",
    ]
    assert not any(name.startswith("Grid") for name in names)


def test_linear_candidates_follow_the_requirements() -> None:
    names = _names(sx.Requirements(exportable=True))
    assert names
    assert all(name.startswith("Grid") for name in names)


def test_a_cost_limit_removes_the_affine_form_and_the_grid_but_not_the_polynomial() -> None:
    names = _names(sx.Requirements(max_cost=2))
    assert names == [f"ChebyshevPolynomial{degree}" for degree in (2, 3, 4)]


def test_the_grid_stops_at_half_the_training_points() -> None:
    names = _names(sx.Requirements(exportable=True), training_count=40)
    assert names == ["Grid2", "Grid3", "Grid4"]


def test_the_polynomial_stops_at_the_basis_limit() -> None:
    forms = linear_candidates(
        sx.Requirements(smooth=True), 12, 1, max_degree=8, training_count=10_000
    )
    degrees = [form.degree for form in forms if isinstance(form, sx.ChebyshevPolynomial)]
    assert degrees == [2, 3, 4]


def test_every_family_has_a_search_space_without_a_limit() -> None:
    families = [
        space.family
        for space in search_spaces(sx.Requirements(smooth=True, convex=False), 2, 1, (0.0,), 1e-8)
    ]
    assert families == ["network"]
    everything = search_spaces(sx.Requirements(max_cost=10**6), 2, 1, (0.0,), 1e-8)
    assert [space.family for space in everything] == [
        "max_affine",
        "difference_max_affine",
        "network",
        "convex_network",
        "relu_network",
    ]


def test_properties_choose_the_families() -> None:
    convex = search_spaces(sx.Requirements(convex=True), 2, 1, (0.0,), 1e-8)
    assert [space.family for space in convex] == ["max_affine", "convex_network"]
    exportable = search_spaces(sx.Requirements(exportable=True), 2, 1, (0.0,), 1e-8)
    assert [space.family for space in exportable] == [
        "max_affine",
        "difference_max_affine",
        "convex_network",
        "relu_network",
    ]


def test_a_cost_limit_shortens_the_dimensions_or_drops_the_family() -> None:
    spaces = search_spaces(sx.Requirements(max_cost=6), 2, 1, (0.0,), 1e-8)
    assert [space.family for space in spaces] == ["max_affine", "difference_max_affine"]
    pieces = {space.family: space.dimensions[0].high for space in spaces}
    assert pieces == {"max_affine": 6.0, "difference_max_affine": 3.0}
    assert search_spaces(sx.Requirements(max_cost=1), 2, 1, (0.0,), 1e-8) == []


def test_the_width_reaches_as_far_as_the_cost_limit_allows() -> None:
    (space,) = search_spaces(sx.Requirements(smooth=True, max_cost=100), 2, 1, (0.0,), 1e-8)
    width = space.dimensions[0].high
    assert sx.form_cost(sx.NetworkForm(width=int(width), depth=1), 2, 1) <= 100
    assert sx.form_cost(sx.NetworkForm(width=int(width) + 1, depth=1), 2, 1) > 100


@pytest.mark.parametrize(
    ("family", "expected"),
    [
        ("max_affine", sx.MaxAffineForm),
        ("difference_max_affine", sx.DifferenceOfMaxAffineForm),
        ("network", sx.NetworkForm),
        ("convex_network", sx.ConvexNetworkForm),
        ("relu_network", sx.ReluNetworkForm),
    ],
)
def test_a_search_space_builds_its_own_form(family: str, expected: type) -> None:
    space = next(
        space
        for space in search_spaces(sx.Requirements(max_cost=10**6), 2, 1, (0.0,), 1e-8)
        if space.family == family
    )
    candidate = space.build(space.decode([0.5] * len(space.dimensions)))
    assert isinstance(candidate.form, expected)
    assert candidate.derivative_weight == 0.0
    assert candidate.ridge == 1e-8
    assert candidate.sparse_terms is None


def test_several_derivative_weights_add_a_dimension_that_picks_one() -> None:
    weights = (0.0, 0.1, 1.0)
    (space,) = search_spaces(sx.Requirements(smooth=True), 2, 1, weights, 1e-8)
    assert space.dimensions[-1].name == "derivative_weight"
    last = [0.5] * (len(space.dimensions) - 1)
    assert space.build(space.decode([*last, 0.0])).derivative_weight == 0.0
    assert space.build(space.decode([*last, 0.99])).derivative_weight == 1.0
    (pieces,) = [
        s
        for s in search_spaces(sx.Requirements(convex=True), 2, 1, weights, 1e-8)
        if s.family == "max_affine"
    ]
    assert pieces.build(pieces.decode([0.5, 0.5, 0.4])).derivative_weight == 0.1
