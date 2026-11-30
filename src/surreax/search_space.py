"""The candidates that model selection compares.

A linear form has a short list of candidates, one per degree or resolution,
because selection scores all of them by a closed formula. An iterative form has
a search space, a few numeric dimensions that map to the unit cube. The search
space excludes every value that breaks the cost limit of the requirements.
"""

import dataclasses
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from surreax.forms import (
    Affine,
    ChebyshevPolynomial,
    ConvexNetworkForm,
    DifferenceOfMaxAffineForm,
    Form,
    Grid,
    MaxAffineForm,
    NetworkForm,
    ReluNetworkForm,
)
from surreax.forms.protocol import LinearForm
from surreax.requirements import Requirements, form_cost, largest_within

MAXIMUM_BASIS_TERMS = 2000
"""The largest number of basis terms that a linear candidate can have."""

_MAXIMUM_PIECES = 64
_WIDTH_RANGE = (4, 128)


@dataclass(frozen=True)
class Candidate:
    """A form together with the settings of its fit."""

    form: Form
    """The model form, with its hyperparameters."""

    ridge: float
    """The ridge penalty of a linear form."""

    derivative_weight: float
    """The weight of the derivative error in the fit loss, zero for a fit on values only."""

    sparse_terms: int | None
    """The number of basis terms that a sparse fit keeps, or None for a dense fit."""


@dataclass(frozen=True)
class Dimension:
    """One numeric hyperparameter, mapped from the unit interval."""

    name: str
    """The name of the hyperparameter."""

    low: float | int
    """The smallest value."""

    high: float | int
    """The largest value."""

    logarithmic: bool = False
    """Whether equal steps in the unit interval give equal ratios of the value."""

    integer: bool = False
    """Whether the value is rounded to an integer."""

    def decode(self, unit: float) -> float:
        """The value that the point `unit` in the unit interval stands for."""
        if self.integer and not self.logarithmic:
            # Every integer gets the same share of the interval, the end points included.
            return float(min(self.high, math.floor(self.low + unit * (self.high - self.low + 1))))
        if self.logarithmic:
            value = math.exp(
                math.log(self.low) + unit * (math.log(self.high) - math.log(self.low))
            )
        else:
            value = self.low + unit * (self.high - self.low)
        return float(round(value)) if self.integer else value


@dataclass(frozen=True)
class SearchSpace:
    """The hyperparameters of one iterative form family."""

    family: str
    """The name of the form family."""

    dimensions: tuple[Dimension, ...]
    """The hyperparameters that the search varies, in the order of the unit point."""

    build: Callable[[tuple[float, ...]], Candidate]
    """Makes a candidate from decoded values, one per dimension."""

    def decode(self, unit_point: Sequence[float]) -> tuple[float, ...]:
        """The hyperparameter values that a point of the unit cube stands for."""
        return tuple(
            dimension.decode(float(unit))
            for dimension, unit in zip(self.dimensions, unit_point, strict=True)
        )


def with_fidelity(form: Form, fidelity: float) -> Form:
    """The form with its training effort scaled by `fidelity`, at most one.

    A fidelity below one cuts the optimizer steps and uses one random start, so
    a trial is cheap and still ranks the settings in the right order.
    """
    if fidelity >= 1.0:
        return form
    match form:
        case MaxAffineForm() | DifferenceOfMaxAffineForm():
            return dataclasses.replace(
                form,
                iterations=max(2, round(form.iterations * fidelity)),
                steps=max(10, round(form.steps * fidelity)),
                restarts=1,
            )
        case ConvexNetworkForm() | ReluNetworkForm():
            return dataclasses.replace(
                form, steps=max(10, round(form.steps * fidelity)), restarts=1
            )
        case NetworkForm():
            return dataclasses.replace(form, steps=max(10, round(form.steps * fidelity)))
        case _:
            return form


def linear_candidates(
    requirements: Requirements,
    input_size: int,
    output_size: int,
    *,
    max_degree: int,
    training_count: int,
) -> list[LinearForm]:
    """The linear forms to compare, from the affine form up to the largest basis.

    A polynomial has every degree from two to `max_degree` and a grid every
    resolution from two. A form stops growing when its basis has more than
    `MAXIMUM_BASIS_TERMS` terms. A polynomial can have more terms than
    `max_cost` or half of `training_count`, because a sparse fit trims it. The
    affine form and the grid have no sparse fit, so their basis must fit in both.
    """
    dense_limit = min(MAXIMUM_BASIS_TERMS, training_count // 2)
    forms: list[LinearForm] = []

    def terms_of(form: LinearForm) -> int:
        return form_cost(form, input_size, output_size)

    affine = Affine()
    if requirements.allows_properties(affine) and requirements.allows_cost(terms_of(affine)):
        forms.append(affine)
    for degree in range(2, max_degree + 1):
        polynomial = ChebyshevPolynomial(degree=degree)
        if terms_of(polynomial) > MAXIMUM_BASIS_TERMS:
            break
        if requirements.allows_properties(polynomial):
            forms.append(polynomial)
    resolution = 2
    while terms_of(Grid(resolution=resolution)) <= dense_limit:
        grid = Grid(resolution=resolution)
        if requirements.allows_properties(grid) and requirements.allows_cost(terms_of(grid)):
            forms.append(grid)
        resolution += 1
    return forms


def _derivative_dimension(derivative_weights: Sequence[float]) -> tuple[Dimension, ...]:
    """The dimension that picks a derivative weight by index, or none for a single weight."""
    if len(derivative_weights) == 1:
        return ()
    return (Dimension("derivative_weight", 0, len(derivative_weights) - 1, integer=True),)


def _split_weight(
    values: tuple[float, ...], derivative_weights: Sequence[float]
) -> tuple[tuple[float, ...], float]:
    """Separate the hyperparameters from the derivative weight that the last value indexes."""
    if len(derivative_weights) == 1:
        return values, derivative_weights[0]
    return values[:-1], derivative_weights[int(values[-1])]


def search_spaces(
    requirements: Requirements,
    input_size: int,
    output_size: int,
    derivative_weights: Sequence[float],
    ridge: float,
) -> list[SearchSpace]:
    """The search spaces of the iterative forms that the requirements allow.

    The `ridge` value is stored in each candidate and has no effect on these
    forms. A dimension reaches no further than the cost limit allows. A form family
    that cannot fit even its smallest size inside the limit has no space.
    """
    limit = requirements.max_cost
    extra = _derivative_dimension(derivative_weights)
    spaces: list[SearchSpace] = []

    def candidate(form: Form, weight: float) -> Candidate:
        return Candidate(form=form, ridge=ridge, derivative_weight=weight, sparse_terms=None)

    def network_space(
        family: str,
        make: Callable[[int, int, float], Form],
        sample: Form,
        maximum_depth: int,
        rates: tuple[float, float],
    ) -> None:
        if not requirements.allows_properties(sample):
            return
        high = largest_within(
            lambda width: form_cost(make(width, 1, 0.01), input_size, output_size),
            _WIDTH_RANGE[0],
            _WIDTH_RANGE[1],
            limit,
        )
        if high < _WIDTH_RANGE[0]:
            return
        dimensions = (
            Dimension("width", _WIDTH_RANGE[0], high, logarithmic=True, integer=True),
            Dimension("depth", 1, maximum_depth, integer=True),
            Dimension("learning_rate", rates[0], rates[1], logarithmic=True),
            *extra,
        )

        def build(values: tuple[float, ...]) -> Candidate:
            (width, depth, rate), weight = _split_weight(values, derivative_weights)
            return candidate(make(int(width), int(depth), rate), weight)

        spaces.append(SearchSpace(family, dimensions, build))

    def piece_space(
        family: str,
        make: Callable[[int, float], Form],
        sample: Form,
        parts_per_piece: int,
        tune_rate: bool,
    ) -> None:
        if not requirements.allows_properties(sample):
            return
        high = largest_within(lambda pieces: parts_per_piece * pieces, 2, _MAXIMUM_PIECES, limit)
        if high < 2:
            return
        rate = (Dimension("learning_rate", 1e-3, 0.2, logarithmic=True),) if tune_rate else ()
        dimensions = (Dimension("pieces", 2, high, logarithmic=True, integer=True), *rate, *extra)

        def build(values: tuple[float, ...]) -> Candidate:
            settings, weight = _split_weight(values, derivative_weights)
            pieces = int(settings[0])
            # The alternating fit of the max-affine form does not read a learning rate.
            form = make(pieces, settings[1] if tune_rate else 0.05)
            return candidate(form, weight)

        spaces.append(SearchSpace(family, dimensions, build))

    piece_space(
        "max_affine",
        lambda pieces, rate: MaxAffineForm(pieces=pieces, learning_rate=rate),
        MaxAffineForm(pieces=2),
        1,
        tune_rate=False,
    )
    piece_space(
        "difference_max_affine",
        lambda pieces, rate: DifferenceOfMaxAffineForm(pieces=pieces, learning_rate=rate),
        DifferenceOfMaxAffineForm(pieces=2),
        2,
        tune_rate=True,
    )
    network_space(
        "network",
        lambda width, depth, rate: NetworkForm(width=width, depth=depth, learning_rate=rate),
        NetworkForm(width=4),
        4,
        (1e-3, 5e-2),
    )
    network_space(
        "convex_network",
        lambda width, depth, rate: ConvexNetworkForm(width=width, depth=depth, learning_rate=rate),
        ConvexNetworkForm(width=4),
        3,
        (3e-3, 0.1),
    )
    network_space(
        "relu_network",
        lambda width, depth, rate: ReluNetworkForm(width=width, depth=depth, learning_rate=rate),
        ReluNetworkForm(width=4),
        3,
        (1e-3, 5e-2),
    )
    return spaces
