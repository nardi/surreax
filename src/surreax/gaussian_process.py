"""Gaussian process regression for the search over hyperparameters.

The process has a Matérn 5/2 kernel with one length scale per dimension. Its
inputs lie in the unit cube. Each observation can carry a known noise variance,
which the search takes from the spread of the cross-validation error. The
kernel parameters and one shared jitter term are set by maximum marginal
likelihood, with a weak prior that keeps the length scales in a usable range.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import optax
from jax.scipy.linalg import cho_solve, solve_triangular
from jax.scipy.stats import norm
from jaxtyping import Array, Float

_INITIAL_LENGTH_SCALE = 0.5
_INITIAL_JITTER = 1e-2
_MINIMUM_JITTER = 1e-6


@dataclass(frozen=True)
class GaussianProcess:
    """A Gaussian process fitted to standardized observations."""

    inputs: Float[Array, "n d"]
    """The observed points in the unit cube."""

    value_mean: Float[Array, ""]
    """Mean of the observed values, removed before the fit."""

    value_scale: Float[Array, ""]
    """Standard deviation of the observed values, divided out before the fit."""

    length_scales: Float[Array, " d"]
    """Length scale of the kernel along each dimension."""

    signal_variance: Float[Array, ""]
    """Prior variance of the standardized values."""

    cholesky: Float[Array, "n n"]
    """Lower Cholesky factor of the kernel matrix with the noise on its diagonal."""

    weights: Float[Array, " n"]
    """Solution of the kernel system for the standardized values."""


def matern_kernel(
    left: Float[Array, "a d"],
    right: Float[Array, "b d"],
    length_scales: Float[Array, " d"],
    signal_variance: Float[Array, ""],
) -> Float[Array, "a b"]:
    """The Matérn 5/2 kernel matrix between two sets of points."""
    difference = (left[:, None, :] - right[None, :, :]) / length_scales
    # The small constant keeps the derivative of the square root finite at zero distance.
    distance = jnp.sqrt(jnp.sum(difference**2, axis=-1) + 1e-12)
    scaled = jnp.sqrt(5.0) * distance
    return signal_variance * (1.0 + scaled + scaled**2 / 3.0) * jnp.exp(-scaled)


def _unpack(
    log_parameters: Float[Array, " p"], dimension: int
) -> tuple[Float[Array, " d"], Float[Array, ""], Float[Array, ""]]:
    """Split the log parameters into length scales, signal variance and jitter."""
    length_scales = jnp.exp(log_parameters[:dimension])
    signal_variance = jnp.exp(log_parameters[dimension])
    jitter = jnp.exp(log_parameters[dimension + 1]) + _MINIMUM_JITTER
    return length_scales, signal_variance, jitter


def _kernel_matrix(
    inputs: Float[Array, "n d"],
    log_parameters: Float[Array, " p"],
    fixed_noise: Float[Array, " n"],
) -> Float[Array, "n n"]:
    """The kernel matrix of the observations with their noise on the diagonal."""
    length_scales, signal_variance, jitter = _unpack(log_parameters, inputs.shape[1])
    kernel = matern_kernel(inputs, inputs, length_scales, signal_variance)
    return kernel + jnp.diag(fixed_noise + jitter)


def _negative_log_posterior(
    log_parameters: Float[Array, " p"],
    inputs: Float[Array, "n d"],
    values: Float[Array, " n"],
    fixed_noise: Float[Array, " n"],
) -> Float[Array, ""]:
    """The negative marginal likelihood plus the weak prior on the log parameters."""
    matrix = _kernel_matrix(inputs, log_parameters, fixed_noise)
    factor = jnp.linalg.cholesky(matrix)
    solved = cho_solve((factor, True), values)
    likelihood = 0.5 * values @ solved + jnp.sum(jnp.log(jnp.diag(factor)))
    dimension = inputs.shape[1]
    length_prior = 0.5 * jnp.sum(
        (log_parameters[:dimension] - jnp.log(_INITIAL_LENGTH_SCALE)) ** 2
    )
    variance_prior = 0.5 * log_parameters[dimension] ** 2
    jitter_prior = 0.5 * ((log_parameters[dimension + 1] - jnp.log(_INITIAL_JITTER)) / 2.0) ** 2
    return likelihood + length_prior + variance_prior + jitter_prior


def fit_gaussian_process(
    inputs: Float[Array, "n d"],
    values: Float[Array, " n"],
    noise_variances: Float[Array, " n"],
    *,
    steps: int = 150,
    learning_rate: float = 0.1,
) -> GaussianProcess:
    """Fit a Gaussian process to observed values with a known noise variance each.

    The values are standardized first, and `noise_variances` is divided by the
    squared value scale to match. The kernel parameters follow `steps` of Adam on
    the negative log posterior.
    """
    value_mean = jnp.mean(values)
    spread = jnp.std(values)
    value_scale = jnp.where(spread > 1e-12, spread, 1.0)
    standardized = (values - value_mean) / value_scale
    fixed_noise = noise_variances / value_scale**2
    dimension = inputs.shape[1]

    start = jnp.concatenate(
        [
            jnp.full(dimension, jnp.log(_INITIAL_LENGTH_SCALE)),
            jnp.zeros(1),
            jnp.log(jnp.asarray([_INITIAL_JITTER])),
        ]
    )
    optimizer = optax.adam(learning_rate)
    gradient = jax.grad(_negative_log_posterior)

    def step(
        state: tuple[Float[Array, " p"], optax.OptState], _: None
    ) -> tuple[tuple[Float[Array, " p"], optax.OptState], None]:
        parameters, optimizer_state = state
        updates, optimizer_state = optimizer.update(
            gradient(parameters, inputs, standardized, fixed_noise), optimizer_state
        )
        return (jnp.asarray(optax.apply_updates(parameters, updates)), optimizer_state), None

    (log_parameters, _), _ = jax.lax.scan(step, (start, optimizer.init(start)), None, length=steps)
    length_scales, signal_variance, _ = _unpack(log_parameters, dimension)
    factor = jnp.linalg.cholesky(_kernel_matrix(inputs, log_parameters, fixed_noise))
    return GaussianProcess(
        inputs=inputs,
        value_mean=value_mean,
        value_scale=value_scale,
        length_scales=length_scales,
        signal_variance=signal_variance,
        cholesky=factor,
        weights=cho_solve((factor, True), standardized),
    )


def predict(
    process: GaussianProcess, points: Float[Array, "m d"]
) -> tuple[Float[Array, " m"], Float[Array, " m"]]:
    """The posterior mean and standard deviation of the latent value at `points`.

    Both are in the units of the observed values. The standard deviation does not
    include the observation noise.
    """
    cross = matern_kernel(points, process.inputs, process.length_scales, process.signal_variance)
    mean = cross @ process.weights
    reduced = solve_triangular(process.cholesky, cross.T, lower=True)
    variance = process.signal_variance - jnp.sum(reduced**2, axis=0)
    standard_deviation = jnp.sqrt(jnp.clip(variance, 1e-12))
    return (
        process.value_mean + process.value_scale * mean,
        process.value_scale * standard_deviation,
    )


def expected_improvement(
    mean: Float[Array, " m"], standard_deviation: Float[Array, " m"], best: Float[Array, ""]
) -> Float[Array, " m"]:
    """The expected amount by which a point improves on `best` when minimizing."""
    normalized = (best - mean) / standard_deviation
    return (best - mean) * norm.cdf(normalized) + standard_deviation * norm.pdf(normalized)
