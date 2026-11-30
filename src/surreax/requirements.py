"""Limits on the structure of a surrogate that model selection must respect.

A user of `select` states which properties the surrogate must have and how large
it may be. Selection then searches only the forms inside these limits and
minimizes the held-out error among them. The properties are declared per form
type in this module, so the rest of the library does not need to know them.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp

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


@dataclass(frozen=True)
class FormProperties:
    """The structural properties that a form guarantees for every fit."""

    convex: bool
    """Every fitted output is a convex function of the input."""

    piecewise_linear: bool
    """Every fitted output is a continuous piecewise linear function of the input."""

    smooth: bool
    """Every fitted output has a continuous derivative."""

    exportable: bool
    """`export` converts the fitted surrogate to arrays for a solver."""


def form_properties(form: Form) -> FormProperties | None:
    """The guaranteed properties of a form, or None for a form of unknown kind."""
    match form:
        case Affine():
            return FormProperties(
                convex=True, piecewise_linear=True, smooth=True, exportable=False
            )
        case ChebyshevPolynomial() | NetworkForm():
            return FormProperties(
                convex=False, piecewise_linear=False, smooth=True, exportable=False
            )
        case Grid():
            return FormProperties(
                convex=False, piecewise_linear=False, smooth=False, exportable=True
            )
        case MaxAffineForm() | ConvexNetworkForm():
            return FormProperties(
                convex=True, piecewise_linear=True, smooth=False, exportable=True
            )
        case DifferenceOfMaxAffineForm() | ReluNetworkForm():
            return FormProperties(
                convex=False, piecewise_linear=True, smooth=False, exportable=True
            )
        case _:
            return None


def _network_parameters(input_size: int, output_size: int, width: int, depth: int) -> int:
    """The weights and biases of a network with `depth` hidden layers of `width` units."""
    return (input_size + 1) * width + (depth - 1) * (width + 1) * width + (width + 1) * output_size


def form_cost(form: Form, input_size: int, output_size: int) -> int:
    """The structure cost that a fit of `form` has, known before the fit.

    This is the number of the following parts, by form. A linear form has one
    part per basis term. A max-affine form has one part per piece, and a
    difference of max-affine forms has two parts per piece. A network has one
    part per weight and bias. The sparse fit of a linear form can use fewer
    terms than this number.
    """
    match form:
        case ChebyshevPolynomial():
            # The count of exponent tuples of total degree at most `degree`, without listing them.
            return math.comb(input_size + form.degree, form.degree)
        case Grid():
            return form.resolution**input_size
        case LinearForm():
            features = jax.eval_shape(
                form.features, jax.ShapeDtypeStruct((input_size,), jnp.result_type(float))
            )
            return int(features.shape[0])
        case MaxAffineForm():
            return form.pieces
        case DifferenceOfMaxAffineForm():
            return 2 * form.pieces
        case NetworkForm() | ReluNetworkForm():
            return _network_parameters(input_size, output_size, form.width, form.depth)
        case ConvexNetworkForm():
            hidden = form.depth * form.width + output_size
            return (
                hidden * input_size
                + hidden
                + ((form.depth - 1) * form.width + output_size) * form.width
            )
        case _:
            raise TypeError(f"unsupported form: {type(form).__name__}")


@dataclass(frozen=True)
class Requirements:
    """The structure that a selected surrogate must have.

    A property that is set removes every form that does not guarantee it. The
    `max_cost` limit applies to the structure cost of the report, see
    `form_cost`. At least one limit must be set, because a search with no limit
    would always pick the largest form.
    """

    convex: bool = False
    """Require a convex surrogate, which a solver minimizes as a linear program."""

    piecewise_linear: bool = False
    """Require a continuous piecewise linear surrogate."""

    smooth: bool = False
    """Require a surrogate with a continuous derivative."""

    exportable: bool = False
    """Require a surrogate that `export` converts to arrays for a solver."""

    max_cost: int | None = None
    """The largest structure cost allowed, or None for no limit."""

    forms: tuple[Form, ...] | None = None
    """The forms to compare, or None to search every built-in form.

    Selection fits each of these forms as given and does not search their
    hyperparameters, except the ridge of a linear form. The properties above do
    not filter these forms, because the caller named them.
    """

    def __post_init__(self) -> None:
        """Reject a set of requirements that has no limit at all."""
        has_limit = (
            self.convex
            or self.piecewise_linear
            or self.smooth
            or self.exportable
            or self.max_cost is not None
            or self.forms is not None
        )
        if not has_limit:
            raise ValueError("Requirements must set at least one limit.")
        if self.max_cost is not None and self.max_cost < 1:
            raise ValueError("The `max_cost` limit must be at least one.")

    def allows_properties(self, form: Form) -> bool:
        """Whether a built-in form guarantees every property that is required."""
        properties = form_properties(form)
        if properties is None:
            return False
        return (
            (properties.convex or not self.convex)
            and (properties.piecewise_linear or not self.piecewise_linear)
            and (properties.smooth or not self.smooth)
            and (properties.exportable or not self.exportable)
        )

    def allows_cost(self, cost: int) -> bool:
        """Whether a structure cost is within `max_cost`."""
        return self.max_cost is None or cost <= self.max_cost


def largest_within(cost_of: Callable[[int], int], low: int, high: int, limit: int | None) -> int:
    """The largest integer in `[low, high]` whose cost is within `limit`, or `low - 1`.

    The cost must not decrease as the integer grows. The result is `low - 1`
    when even `low` costs more than the limit, which means no integer fits.
    """
    if limit is None or cost_of(high) <= limit:
        return high
    # Bisection keeps `low` as the largest known fit and `high` as the smallest known miss.
    if cost_of(low) > limit:
        return low - 1
    while high - low > 1:
        middle = (low + high) // 2
        if cost_of(middle) <= limit:
            low = middle
        else:
            high = middle
    return low
