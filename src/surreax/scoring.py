"""Held-out scores of candidate fits.

Every score is a root mean square error in normalized outputs, so a score of one
is as large as the spread of the target. A score comes with a standard error that
reflects how much the error varies between the held-out units. A unit is one
fold or, for the leave-one-out formula, one point. The scores never read the
points that the final error report uses.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from surreax.fitting import _ridge_lstsq, pursuit_order
from surreax.forms import Form
from surreax.pipeline import PreparedData, fit_model


@dataclass(frozen=True)
class Score:
    """A held-out error and the uncertainty of the estimate."""

    value: float
    """Root mean square error in normalized outputs."""

    standard_error: float
    """Standard error of `value` over the held-out units."""


def pooled_score(unit_squared_errors: Float[Array, " u"]) -> Score:
    """Combine the mean squared error of each held-out unit into one score.

    The standard error follows from the spread of the units. It uses the
    first-order relation between the error of a mean square and of its root.
    """
    mean_square = float(jnp.mean(unit_squared_errors))
    value = mean_square**0.5
    spread = float(jnp.std(unit_squared_errors, ddof=1)) / unit_squared_errors.shape[0] ** 0.5
    return Score(value=value, standard_error=spread / (2.0 * max(value, 1e-12)))


def fold_indices(count: int, folds: int, seed: int) -> tuple[np.ndarray, ...]:
    """Split `count` points at random into `folds` sets of held-out indices."""
    order = np.random.default_rng(seed).permutation(count)
    return tuple(np.array_split(order, folds))


def _training_indices(count: int, validation: np.ndarray) -> np.ndarray:
    """The indices of all points that are not in the held-out set."""
    mask = np.ones(count, dtype=bool)
    mask[validation] = False
    return np.flatnonzero(mask)


def fold_score(
    form: Form,
    data: PreparedData,
    validation_sets: Sequence[np.ndarray],
    *,
    ridge: float,
    derivative_weight: float,
    sparse_terms: int | None,
    seed: int,
) -> Score:
    """The cross-validated score of one form, by a fit on each fold.

    Every fold trains on the points outside its held-out set and measures the
    error on the points inside it. Any form works, so this is the reference that
    the faster scores for linear forms must agree with.
    """
    count = data.normalized_inputs.shape[0]
    unit_errors = []
    for validation in validation_sets:
        training = _training_indices(count, validation)
        jacobians = None
        if derivative_weight > 0.0 and data.target_jacobians is not None:
            jacobians = data.target_jacobians[training]
        model, _ = fit_model(
            form,
            data.normalized_inputs[training],
            data.normalized_outputs[training],
            target_jacobians=jacobians,
            derivative_columns=data.derivative_columns,
            ridge=ridge,
            derivative_weight=derivative_weight,
            sparse_terms=sparse_terms,
            seed=seed,
        )
        predicted = jax.vmap(model)(data.normalized_inputs[validation])
        unit_errors.append(jnp.mean((predicted - data.normalized_outputs[validation]) ** 2))
    return pooled_score(jnp.stack(unit_errors))


def leave_one_out_scores(
    design: Float[Array, "n f"], targets: Float[Array, "n k"], ridges: Sequence[float]
) -> list[Score]:
    """The leave-one-out score of a ridge fit for each ridge, from one decomposition.

    A ridge fit is linear in its targets, so the error of a fit without point
    `i` is the residual of point `i` divided by one minus its leverage. One
    singular value decomposition of the design matrix gives the residuals and
    leverages for every ridge. The formula is exact for a dense fit, so it does
    not apply to a sparse fit or to a fit that supervises the derivative.
    """
    left, singular, _ = jnp.linalg.svd(design, full_matrices=False)
    projected = left.T @ targets
    scores = []
    for ridge in ridges:
        shrinkage = singular**2 / (singular**2 + ridge)
        residual = targets - left @ (shrinkage[:, None] * projected)
        leverage = jnp.sum(left**2 * shrinkage, axis=1)
        # A leverage near one means that the point decides its own fit, so the
        # clip keeps its leave-one-out residual finite.
        unit_errors = jnp.mean((residual / jnp.clip(1.0 - leverage, 1e-6)[:, None]) ** 2, axis=1)
        scores.append(pooled_score(unit_errors))
    return scores


def pursuit_scores(
    design: Float[Array, "n f"],
    targets: Float[Array, "n k"],
    validation_sets: Sequence[np.ndarray],
    budgets: Sequence[int],
    *,
    ridge: float,
) -> list[Score]:
    """The cross-validated score of a sparse fit for each term budget.

    Each fold runs one matching pursuit up to the largest budget. The first `b`
    terms of its order are the terms of a pursuit with budget `b`, so the smaller
    budgets cost one refit each.
    """
    count = design.shape[0]
    unit_errors = np.zeros((len(budgets), len(validation_sets)))
    for fold, validation in enumerate(validation_sets):
        training = _training_indices(count, validation)
        order = pursuit_order(design[training], targets[training], terms=max(budgets), ridge=ridge)
        for position, budget in enumerate(budgets):
            columns = jnp.array(order[:budget])
            weights = _ridge_lstsq(design[training][:, columns], targets[training], ridge)
            predicted = design[validation][:, columns] @ weights.T
            unit_errors[position, fold] = float(jnp.mean((predicted - targets[validation]) ** 2))
    return [pooled_score(jnp.asarray(row)) for row in unit_errors]
