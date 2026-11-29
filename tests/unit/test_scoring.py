"""Tests for the held-out scores of candidate fits."""

import jax
import jax.numpy as jnp
import numpy as np

import surreax as sx
from surreax.fitting import _ridge_lstsq, pursuit_order
from surreax.pipeline import PreparedData, prepare_data
from surreax.scoring import (
    fold_indices,
    fold_score,
    leave_one_out_scores,
    pooled_score,
    pursuit_scores,
)

_DOMAIN = sx.box([-1.0, -1.0], [1.0, 1.0])


def _target(x: jax.Array) -> jax.Array:
    return jnp.array([x[0] ** 3 - x[0] * x[1] + 0.5 * x[1] ** 2, jnp.sin(2.0 * x[1])])


def _data(samples: int = 128, with_jacobians: bool = False) -> PreparedData:
    inputs = sx.sampling.sample(_DOMAIN, samples, seed=0)
    return prepare_data(
        _target,
        _DOMAIN,
        inputs,
        holdout=0.2,
        reduce_inputs=None,
        reduce_outputs=None,
        with_jacobians=with_jacobians,
    )


def test_pooled_score_is_the_root_of_the_mean_square() -> None:
    score = pooled_score(jnp.array([1.0, 4.0, 4.0, 1.0]))
    assert abs(score.value - 2.5**0.5) < 1e-6
    assert score.standard_error > 0.0


def test_pooled_score_has_no_error_for_equal_units() -> None:
    score = pooled_score(jnp.full(5, 4.0))
    assert abs(score.value - 2.0) < 1e-6
    assert score.standard_error == 0.0


def test_fold_indices_partition_the_points() -> None:
    sets = fold_indices(23, 4, seed=1)
    combined = np.sort(np.concatenate(sets))
    assert len(sets) == 4
    assert np.array_equal(combined, np.arange(23))
    assert all(
        np.array_equal(a, b) for a, b in zip(sets, fold_indices(23, 4, seed=1), strict=True)
    )


def test_leave_one_out_matches_a_refit_without_each_point() -> None:
    key_inputs, key_noise = jax.random.split(jax.random.key(0))
    inputs = jax.random.uniform(key_inputs, (30, 2), minval=-1.0, maxval=1.0)
    targets = jnp.stack([inputs[:, 0] ** 2, inputs[:, 1]], axis=1)
    targets += 0.05 * jax.random.normal(key_noise, targets.shape)
    design = jax.vmap(sx.ChebyshevPolynomial(degree=3).features)(inputs)
    ridges = (1e-2, 1.0)
    scores = leave_one_out_scores(design, targets, ridges)
    for ridge, score in zip(ridges, scores, strict=True):
        squared = []
        for left_out in range(inputs.shape[0]):
            keep = np.arange(inputs.shape[0]) != left_out
            weights = _ridge_lstsq(design[keep], targets[keep], ridge)
            squared.append(jnp.mean((design[left_out] @ weights.T - targets[left_out]) ** 2))
        assert abs(score.value - float(jnp.mean(jnp.stack(squared))) ** 0.5) < 1e-3


def test_pursuit_order_prefix_is_the_active_set_of_a_smaller_budget() -> None:
    data = _data()
    design = jax.vmap(sx.ChebyshevPolynomial(degree=4).features)(data.normalized_inputs)
    full = pursuit_order(design, data.normalized_outputs, terms=6, ridge=1e-8)
    short = pursuit_order(design, data.normalized_outputs, terms=3, ridge=1e-8)
    assert full[:3] == short
    assert len(set(full)) == 6


def test_pursuit_scores_match_cross_validated_sparse_fits() -> None:
    data = _data()
    form = sx.ChebyshevPolynomial(degree=4)
    design = jax.vmap(form.features)(data.normalized_inputs)
    sets = fold_indices(design.shape[0], 3, seed=0)
    budgets = [2, 5]
    fast = pursuit_scores(design, data.normalized_outputs, sets, budgets, ridge=1e-8)
    for budget, score in zip(budgets, fast, strict=True):
        slow = fold_score(
            form, data, sets, ridge=1e-8, derivative_weight=0.0, sparse_terms=budget, seed=0
        )
        assert abs(score.value - slow.value) < 1e-4


def test_fold_score_with_a_derivative_weight_uses_the_jacobians() -> None:
    data = _data(with_jacobians=True)
    sets = fold_indices(data.normalized_inputs.shape[0], 3, seed=0)
    form = sx.ChebyshevPolynomial(degree=3)
    plain = fold_score(
        form, data, sets, ridge=1e-8, derivative_weight=0.0, sparse_terms=None, seed=0
    )
    weighted = fold_score(
        form, data, sets, ridge=1e-8, derivative_weight=1.0, sparse_terms=None, seed=0
    )
    assert 0.0 < plain.value < 1.0
    assert weighted.value != plain.value
