"""The stages of `fit` that other modules reuse.

`prepare_data` evaluates the target on the training points and puts the points
and the outputs in the normalized reduced coordinates of the model. `fit_model`
fits one form on arrays in those coordinates. `fit` calls both once, and model
selection calls `fit_model` many times on subsets of the same prepared data.
"""

import functools
from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, PyTree

from surreax import normalize, reduction
from surreax.domain import Domain
from surreax.fitting import (
    LinearModel,
    fit_linear,
    fit_linear_sobolev,
    fit_linear_sparse,
)
from surreax.flatten import Unraveler, ravel, ravel_example
from surreax.forms import Form
from surreax.forms.difference_max_affine import (
    DifferenceOfMaxAffine,
    DifferenceOfMaxAffineForm,
    fit_difference_max_affine,
)
from surreax.forms.max_affine import MaxAffine, MaxAffineForm, fit_max_affine
from surreax.forms.network import Network, NetworkForm, fit_network, parameter_count
from surreax.forms.protocol import LinearForm
from surreax.forms.relu_network import (
    ConvexNetwork,
    ConvexNetworkForm,
    ReluNetwork,
    ReluNetworkForm,
    fit_convex_network,
    fit_relu_network,
)
from surreax.normalize import Normalizer
from surreax.reduction import LinearReduction

Target = Callable[[PyTree[Array]], PyTree[Array]]
"""A pure JAX function from one input pytree to a pytree of outputs."""

Model = LinearModel | MaxAffine | DifferenceOfMaxAffine | Network | ConvexNetwork | ReluNetwork
"""Every fitted model that a form can produce."""


@dataclass(frozen=True)
class PreparedData:
    """Training data in the normalized reduced coordinates of the model."""

    holdout_inputs: Float[Array, "m d"]
    """Flat inputs that the fit never reads, kept for the error report."""

    input_reduction: LinearReduction
    """Maps a flat input to the reduced input of the model."""

    input_normalizer: Normalizer
    """Maps a reduced input to the unit box."""

    output_reduction: LinearReduction
    """Maps a flat output to the reduced output of the model."""

    output_normalizer: Normalizer
    """Maps a reduced output to zero mean and unit variance."""

    output_unravel: Unraveler
    """Rebuilds the output pytree of the target from a flat output."""

    normalized_inputs: Float[Array, "n e"]
    """Training inputs after reduction and normalization."""

    normalized_outputs: Float[Array, "n k"]
    """Training outputs after reduction and normalization."""

    target_jacobians: Float[Array, "n k e"] | None
    """Jacobians of the normalized outputs, or None when no derivative is needed."""

    derivative_columns: tuple[int, ...] | None
    """The input coordinates that carry a derivative, or None when all of them do."""


def _flat_target(
    point: Float[Array, " d"], *, target: Target, domain: Domain
) -> Float[Array, " k"]:
    """The target evaluated at a flat input, flattened to a vector."""
    return ravel(target(domain.unravel(point)))


def _normalized_target(
    point: Float[Array, " d"],
    *,
    target: Target,
    domain: Domain,
    input_reduction: LinearReduction,
    input_normalizer: Normalizer,
    output_reduction: LinearReduction,
    output_normalizer: Normalizer,
) -> Float[Array, " k"]:
    """The target in the model's normalized reduced coordinates.

    Inverts the input transform to reach a real input, evaluates the target, and
    applies the output transform, so its Jacobian is the Jacobian the model
    fits against.
    """
    flat_input = input_reduction.inverse(input_normalizer.inverse(point))
    flat_output = ravel(target(domain.unravel(flat_input)))
    return output_normalizer.forward(output_reduction.forward(flat_output))


def prepare_data(
    target: Target,
    domain: Domain,
    inputs: Float[Array, "n d"],
    *,
    holdout: float,
    reduce_inputs: reduction.InputReducer | None,
    reduce_outputs: reduction.OutputReducer | None,
    with_jacobians: bool,
) -> PreparedData:
    """Evaluate the target on the training part of `inputs` and normalize the result.

    The last `holdout` fraction of `inputs` is set aside and never evaluated. The
    Jacobians of the normalized target are computed only when `with_jacobians`
    is true, because they cost one Jacobian per training point.
    """
    discrete = domain.discrete_mask
    holdout_count = max(1, round(inputs.shape[0] * holdout))
    train_inputs = inputs[:-holdout_count]
    holdout_inputs = inputs[-holdout_count:]

    def evaluate(point: Float[Array, " d"]) -> PyTree[Array]:
        return target(domain.unravel(point))

    train_outputs = jax.vmap(evaluate)(train_inputs)
    _, output_unravel = ravel_example(jax.tree.map(lambda leaf: leaf[0], train_outputs))
    flat_outputs = jax.vmap(ravel)(train_outputs)

    input_dimension = inputs.shape[1]
    output_dimension = flat_outputs.shape[1]

    # The derivative columns are the continuous coordinates in the model's input
    # space, or None when every coordinate is continuous.
    continuous_columns = tuple(int(i) for i in np.flatnonzero(~discrete))
    derivative_columns = continuous_columns if discrete.any() else None
    if reduce_inputs is None:
        input_reduction = reduction.identity(input_dimension)
    else:
        flat_target = functools.partial(_flat_target, target=target, domain=domain)
        train_jacobians = jax.vmap(jax.jacobian(flat_target))(train_inputs)
        if discrete.any():
            continuous = ~discrete
            built = reduce_inputs(train_inputs[:, continuous], train_jacobians[:, :, continuous])
            input_reduction = reduction.embed_continuous(built, discrete)
            derivative_columns = tuple(range(built.encode_matrix.shape[0]))
        else:
            input_reduction = reduce_inputs(train_inputs, train_jacobians)
    output_reduction = (
        reduction.identity(output_dimension)
        if reduce_outputs is None
        else reduce_outputs(flat_outputs)
    )

    encoded_inputs = jax.vmap(input_reduction.forward)(train_inputs)
    if reduce_inputs is None:
        # An identity reduction keeps the domain box, so map it to [-1, 1].
        lower, upper = domain.bounds()
        input_normalizer = normalize.from_bounds(lower, upper)
    else:
        # A reduced space has no box, so center and whiten from the samples.
        input_normalizer = normalize.from_moments(encoded_inputs)
    normalized_inputs = jax.vmap(input_normalizer.forward)(encoded_inputs)

    encoded_outputs = jax.vmap(output_reduction.forward)(flat_outputs)
    output_normalizer = normalize.from_moments(encoded_outputs)
    normalized_outputs = jax.vmap(output_normalizer.forward)(encoded_outputs)

    # The target Jacobian in the model's coordinates supervises the derivative,
    # shared by the linear Sobolev fit and the network fit.
    target_jacobians = None
    if with_jacobians:
        transform = functools.partial(
            _normalized_target,
            target=target,
            domain=domain,
            input_reduction=input_reduction,
            input_normalizer=input_normalizer,
            output_reduction=output_reduction,
            output_normalizer=output_normalizer,
        )
        target_jacobians = jax.vmap(jax.jacobian(transform))(normalized_inputs)

    return PreparedData(
        holdout_inputs=holdout_inputs,
        input_reduction=input_reduction,
        input_normalizer=input_normalizer,
        output_reduction=output_reduction,
        output_normalizer=output_normalizer,
        output_unravel=output_unravel,
        normalized_inputs=normalized_inputs,
        normalized_outputs=normalized_outputs,
        target_jacobians=target_jacobians,
        derivative_columns=derivative_columns,
    )


def fit_model(
    form: Form,
    normalized_inputs: Float[Array, "n e"],
    normalized_outputs: Float[Array, "n k"],
    *,
    target_jacobians: Float[Array, "n k e"] | None,
    derivative_columns: tuple[int, ...] | None,
    ridge: float,
    derivative_weight: float,
    sparse_terms: int | None,
    seed: int,
    previous: Model | None = None,
) -> tuple[Model, int]:
    """Fit one form to arrays in normalized coordinates.

    Returns the model and its structure cost. A `previous` model of the same
    kind seeds the iterative forms. The `ridge` and `sparse_terms` arguments
    apply to linear forms only, and the iterative forms read `seed` for their
    random starts.
    """
    match form:
        case LinearForm():
            if sparse_terms is not None:
                model = fit_linear_sparse(
                    form, normalized_inputs, normalized_outputs, terms=sparse_terms, ridge=ridge
                )
            elif target_jacobians is not None:
                model = fit_linear_sobolev(
                    form,
                    normalized_inputs,
                    normalized_outputs,
                    target_jacobians,
                    ridge=ridge,
                    derivative_weight=derivative_weight,
                    derivative_columns=derivative_columns,
                )
            else:
                model = fit_linear(form, normalized_inputs, normalized_outputs, ridge=ridge)
            # Count the basis terms the fit actually uses, which the sparse fit trims.
            structure_cost = int(jnp.sum(jnp.any(model.weights != 0, axis=0)))
        case MaxAffineForm():
            model = fit_max_affine(
                form,
                normalized_inputs,
                normalized_outputs,
                key=jax.random.key(seed),
                initial=previous if isinstance(previous, MaxAffine) else None,
            )
            structure_cost = model.slopes.shape[1]
        case DifferenceOfMaxAffineForm():
            model = fit_difference_max_affine(
                form,
                normalized_inputs,
                normalized_outputs,
                key=jax.random.key(seed),
                initial=previous if isinstance(previous, DifferenceOfMaxAffine) else None,
            )
            structure_cost = model.positive_slopes.shape[1] + model.negative_slopes.shape[1]
        case NetworkForm():
            model = fit_network(
                form,
                normalized_inputs,
                normalized_outputs,
                key=jax.random.key(seed),
                jacobians=target_jacobians,
                derivative_weight=derivative_weight,
                derivative_columns=derivative_columns,
                initial=previous if isinstance(previous, Network) else None,
            )
            structure_cost = parameter_count(model)
        case ConvexNetworkForm():
            model = fit_convex_network(
                form,
                normalized_inputs,
                normalized_outputs,
                key=jax.random.key(seed),
                jacobians=target_jacobians,
                derivative_weight=derivative_weight,
                derivative_columns=derivative_columns,
                initial=previous if isinstance(previous, ConvexNetwork) else None,
            )
            structure_cost = parameter_count(model)
        case ReluNetworkForm():
            model = fit_relu_network(
                form,
                normalized_inputs,
                normalized_outputs,
                key=jax.random.key(seed),
                jacobians=target_jacobians,
                derivative_weight=derivative_weight,
                derivative_columns=derivative_columns,
                initial=previous if isinstance(previous, ReluNetwork) else None,
            )
            structure_cost = parameter_count(model)
        case _:
            raise TypeError(f"unsupported form: {type(form).__name__}")
    return model, structure_cost
