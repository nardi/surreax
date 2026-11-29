"""The fit entry point that wires the pipeline stages together.

`fit` samples the domain, evaluates the target, fits the chosen form by one
linear solve in a normalized reduced space, and measures held-out error. It
returns a `FittedSurrogate` with the target's signature.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from surreax import reduction, sampling, strategy
from surreax.completion import CompletedSurrogate, Constraint, complete
from surreax.domain import Domain, coverage
from surreax.error_search import high_error_points, worst_case
from surreax.fitted import FittedSurrogate
from surreax.flatten import Unraveler, ravel
from surreax.forms import Form
from surreax.pipeline import Target, fit_model, prepare_data
from surreax.report import ErrorReport


@eqx.filter_jit
def _error_report(
    surrogate: FittedSurrogate,
    target: Target,
    inputs: Float[Array, "n d"],
    unravel: Unraveler,
    structure_cost: int,
    worst_case_value: Float[Array, ""],
    worst_case_point: Float[Array, " d"],
    continuous_columns: tuple[int, ...] | None,
) -> ErrorReport:
    """Measure value and derivative error against the target on held-out points.

    Both functions take a pytree input, so they are composed with `unravel` to
    run in the flat input space the held-out points live in. The derivative error
    reads only `continuous_columns` when given, since the target has no useful
    derivative in a discrete coordinate.
    """

    def flat_surrogate(point: Float[Array, " d"]) -> Float[Array, " k"]:
        return ravel(surrogate(unravel(point)))

    def flat_target(point: Float[Array, " d"]) -> Float[Array, " k"]:
        return ravel(target(unravel(point)))

    predicted = jax.vmap(flat_surrogate)(inputs)
    actual = jax.vmap(flat_target)(inputs)
    value_residual = jnp.linalg.norm(predicted - actual, axis=1)

    surrogate_jacobian = jax.vmap(jax.jacobian(flat_surrogate))(inputs)
    target_jacobian = jax.vmap(jax.jacobian(flat_target))(inputs)
    if continuous_columns is not None:
        columns = jnp.asarray(continuous_columns, dtype=int)
        surrogate_jacobian = surrogate_jacobian[:, :, columns]
        target_jacobian = target_jacobian[:, :, columns]
    sample_count = inputs.shape[0]
    jacobian_residual = jnp.linalg.norm(
        (surrogate_jacobian - target_jacobian).reshape(sample_count, -1), axis=1
    )

    def reconstruct(output: Float[Array, " k"]) -> Float[Array, " k"]:
        reduction = surrogate.output_reduction
        return reduction.inverse(reduction.forward(output))

    projection_residual = jnp.linalg.norm(actual - jax.vmap(reconstruct)(actual), axis=1)
    covered = jax.vmap(lambda point: coverage(surrogate.domain, point))(inputs)
    return ErrorReport(
        value_mean=jnp.mean(value_residual),
        value_max=jnp.max(value_residual),
        derivative_mean=jnp.mean(jacobian_residual),
        derivative_max=jnp.max(jacobian_residual),
        projection_mean=jnp.mean(projection_residual),
        projection_max=jnp.max(projection_residual),
        worst_case=worst_case_value,
        worst_case_point=worst_case_point,
        structure_cost=structure_cost,
        coverage_max=jnp.max(covered),
    )


def fit(
    target: Target,
    domain: Domain,
    form: Form | None = None,
    *,
    samples: int = 512,
    holdout: float = 0.2,
    ridge: float = 1e-8,
    derivative_weight: float = 0.0,
    sparse_terms: int | None = None,
    reduce_inputs: reduction.InputReducer | None = None,
    reduce_outputs: reduction.OutputReducer | None = None,
    worst_case_starts: int = 8,
    worst_case_steps: int = 200,
    worst_case_rate: float = 0.05,
    inputs: Float[Array, "n d"] | None = None,
    warm_start: FittedSurrogate | None = None,
    sampler: sampling.Sampler = "sobol",
    seed: int = 0,
) -> FittedSurrogate:
    """Fit a surrogate of `form` to `target` over `domain`.

    Samples the domain with a low-discrepancy sequence, holds out a fraction for
    the error report, and fits the form by one regularized linear solve. A
    positive `derivative_weight` turns on Sobolev training, which fits against
    the target Jacobian alongside its values. A `sparse_terms` budget fits a
    linear form by matching pursuit, keeping only that many basis terms. A
    `reduce_inputs` or `reduce_outputs` builder fits the model in a smaller
    space. The report's worst-case error is searched from `worst_case_starts`
    random points, and setting that to zero skips the search. Passing `inputs`
    fits on those flat points instead of sampling the domain, which is how
    adaptive sampling refits on a growing set. Leaving `form` out applies
    `strategy.recommend_fit`, which picks a form from the target's function kind,
    a polynomial degree from its jaxpr, and the reductions and sparse budget the
    target calls for. An explicit `reduce_inputs`, `reduce_outputs` or
    `sparse_terms` overrides the recommended one. `sampler` picks the sequence
    the samples follow.

    Discrete coordinates, from integer and categorical domain leaves, stay out of
    derivative supervision and the derivative error, and an input reduction acts
    on the continuous coordinates only and passes the discrete ones through.
    """
    if form is None:
        settings = strategy.recommend_fit(target, domain, samples=samples, seed=seed)
        form = settings.form
        reduce_inputs = reduce_inputs if reduce_inputs is not None else settings.reduce_inputs
        reduce_outputs = reduce_outputs if reduce_outputs is not None else settings.reduce_outputs
        sparse_terms = sparse_terms if sparse_terms is not None else settings.sparse_terms
    if inputs is None:
        inputs = sampling.sample(domain, samples, seed=seed, sampler=sampler)
    discrete = domain.discrete_mask
    data = prepare_data(
        target,
        domain,
        inputs,
        holdout=holdout,
        reduce_inputs=reduce_inputs,
        reduce_outputs=reduce_outputs,
        with_jacobians=derivative_weight > 0.0,
    )
    input_dimension = inputs.shape[1]
    continuous_columns = tuple(int(i) for i in np.flatnonzero(~discrete))

    # An iterative fit can reuse a previous model of the same kind as a start.
    previous = warm_start.model if warm_start is not None else None
    model, structure_cost = fit_model(
        form,
        data.normalized_inputs,
        data.normalized_outputs,
        target_jacobians=data.target_jacobians,
        derivative_columns=data.derivative_columns,
        ridge=ridge,
        derivative_weight=derivative_weight,
        sparse_terms=sparse_terms,
        seed=seed,
        previous=previous,
    )
    holdout_inputs = data.holdout_inputs

    surrogate = FittedSurrogate(
        input_reduction=data.input_reduction,
        input_normalizer=data.input_normalizer,
        model=model,
        output_normalizer=data.output_normalizer,
        output_reduction=data.output_reduction,
        output_unravel=data.output_unravel,
        domain=domain,
        report=ErrorReport(
            value_mean=jnp.asarray(0.0),
            value_max=jnp.asarray(0.0),
            derivative_mean=jnp.asarray(0.0),
            derivative_max=jnp.asarray(0.0),
            projection_mean=jnp.asarray(0.0),
            projection_max=jnp.asarray(0.0),
            worst_case=jnp.asarray(0.0),
            worst_case_point=jnp.zeros(input_dimension),
            structure_cost=structure_cost,
        ),
    )
    if worst_case_starts > 0:
        worst_case_value, worst_case_point = worst_case(
            surrogate,
            target,
            domain,
            starts=worst_case_starts,
            steps=worst_case_steps,
            learning_rate=worst_case_rate,
            key=jax.random.key(seed + 1),
            seed_points=holdout_inputs,
        )
    else:
        worst_case_value = jnp.asarray(0.0)
        worst_case_point = jnp.zeros(input_dimension)
    report = _error_report(
        surrogate,
        target,
        holdout_inputs,
        domain.unravel,
        structure_cost,
        worst_case_value,
        worst_case_point,
        continuous_columns if discrete.any() else None,
    )
    return eqx.tree_at(lambda s: s.report, surrogate, report)


def fit_adaptive(
    target: Target,
    domain: Domain,
    form: Form,
    *,
    initial_samples: int = 256,
    points_per_round: int = 32,
    rounds: int = 5,
    tolerance: float = 1e-3,
    holdout: float = 0.2,
    ridge: float = 1e-8,
    derivative_weight: float = 0.0,
    worst_case_starts: int = 8,
    worst_case_steps: int = 200,
    worst_case_rate: float = 0.05,
    sampler: sampling.Sampler = "sobol",
    seed: int = 0,
) -> FittedSurrogate:
    """Fit while adding samples where the surrogate is worst.

    Fits on an initial low-discrepancy sample, then repeats: locate the
    highest-error points with the domain search, add them to the sample, and
    refit. Stops when the worst-case error falls below `tolerance` or after
    `rounds`. Because the target is callable, the sample is not a fixed resource,
    so this spends points where the fit needs them.
    """
    inputs = sampling.sample(domain, initial_samples, seed=seed, sampler=sampler)
    surrogate = fit(
        target,
        domain,
        form,
        holdout=holdout,
        ridge=ridge,
        derivative_weight=derivative_weight,
        worst_case_starts=worst_case_starts,
        worst_case_steps=worst_case_steps,
        worst_case_rate=worst_case_rate,
        inputs=inputs,
        seed=seed,
    )
    for extra in range(rounds):
        if float(surrogate.report.worst_case) < tolerance:
            break
        new_points = high_error_points(
            surrogate,
            target,
            domain,
            count=points_per_round,
            steps=worst_case_steps,
            learning_rate=worst_case_rate,
            key=jax.random.key(seed + extra + 2),
            seed_points=inputs,
        )
        inputs = jnp.concatenate([inputs, new_points])
        surrogate = fit(
            target,
            domain,
            form,
            holdout=holdout,
            ridge=ridge,
            derivative_weight=derivative_weight,
            worst_case_starts=worst_case_starts,
            worst_case_steps=worst_case_steps,
            worst_case_rate=worst_case_rate,
            inputs=inputs,
            warm_start=surrogate,
            seed=seed,
        )
    return surrogate


def fit_constrained(
    target: Target,
    domain: Domain,
    constraint: Constraint,
    form: Form | None = None,
    *,
    samples: int = 512,
    holdout: float = 0.2,
    ridge: float = 1e-8,
    derivative_weight: float = 0.0,
    sampler: sampling.Sampler = "sobol",
    seed: int = 0,
) -> CompletedSurrogate:
    """Fit a surrogate that satisfies an equality constraint by construction.

    Fits every output with `fit`, then wraps the result so that the dependent
    outputs the constraint names are solved from it at call time, see
    `completion`. The fitted free outputs are unchanged, and the dependent ones
    satisfy the constraint to solver precision. The report measures the
    completed surrogate on the held-out points.
    """
    inputs = sampling.sample(domain, samples, seed=seed, sampler=sampler)
    base = fit(
        target,
        domain,
        form,
        holdout=holdout,
        ridge=ridge,
        derivative_weight=derivative_weight,
        inputs=inputs,
        seed=seed,
    )
    holdout_count = max(1, round(inputs.shape[0] * holdout))
    train_inputs, holdout_inputs = inputs[:-holdout_count], inputs[-holdout_count:]
    completed = complete(base, constraint, jax.vmap(domain.unravel)(train_inputs), base.report)

    def flat_completed(point: Float[Array, " d"]) -> Float[Array, " k"]:
        return ravel(completed(domain.unravel(point)))

    def flat_target(point: Float[Array, " d"]) -> Float[Array, " k"]:
        return ravel(target(domain.unravel(point)))

    value = jnp.linalg.norm(
        jax.vmap(flat_completed)(holdout_inputs) - jax.vmap(flat_target)(holdout_inputs), axis=1
    )
    continuous = jnp.asarray(np.flatnonzero(~domain.discrete_mask), dtype=int)
    slope = jax.vmap(jax.jacobian(flat_completed))(holdout_inputs)[:, :, continuous]
    true_slope = jax.vmap(jax.jacobian(flat_target))(holdout_inputs)[:, :, continuous]
    derivative = jnp.linalg.norm((slope - true_slope).reshape(holdout_inputs.shape[0], -1), axis=1)
    report = eqx.tree_at(
        lambda r: (r.value_mean, r.value_max, r.derivative_mean, r.derivative_max),
        base.report,
        (jnp.mean(value), jnp.max(value), jnp.mean(derivative), jnp.max(derivative)),
    )
    return eqx.tree_at(lambda s: s.report, completed, report)
