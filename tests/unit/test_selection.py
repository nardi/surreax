"""Tests for the selection of a form and its hyperparameters."""

import jax
import jax.numpy as jnp
import pytest

import surreax as sx
from surreax.pipeline import prepare_data
from surreax.scoring import Score, fold_indices
from surreax.search_space import Candidate, Dimension, SearchSpace
from surreax.selection import _budget_ladder, _choose_trial, _linear_trials, _search_trials

_DOMAIN = sx.box([-1.0, -1.0], [1.0, 1.0])


def _cubic(x: jax.Array) -> jax.Array:
    return jnp.array([x[0] ** 3 + x[0] * x[1]])


def _quadratic(x: jax.Array) -> jax.Array:
    return jnp.array([x[0] ** 2 - 2.0 * x[0] * x[1]])


def _wave(x: jax.Array) -> jax.Array:
    return jnp.array([jnp.sin(3.0 * x[0]) * x[1]])


def _trial(value: float, cost: int, fidelity: float = 1.0, error: float = 0.0) -> sx.Trial:
    candidate = Candidate(sx.Affine(), 1e-8, 0.0, None)
    return sx.Trial("Affine", candidate, Score(value, error), cost, fidelity)


def test_budget_ladder_has_powers_of_two_and_the_cap() -> None:
    assert _budget_ladder(10) == [1, 2, 4, 8, 10]
    assert _budget_ladder(8) == [1, 2, 4, 8]
    assert _budget_ladder(1) == [1]


def test_choose_trial_takes_the_lowest_error_of_the_full_trials() -> None:
    trials = [_trial(0.3, 3), _trial(0.1, 9, fidelity=0.5), _trial(0.2, 5)]
    assert _choose_trial(trials, one_standard_error=False).cost == 5


def test_choose_trial_can_take_the_cheapest_within_one_standard_error() -> None:
    trials = [_trial(0.10, 9, error=0.02), _trial(0.115, 4, error=0.02), _trial(0.2, 2)]
    assert _choose_trial(trials, one_standard_error=True).cost == 4


def test_choose_trial_needs_a_full_trial() -> None:
    with pytest.raises(ValueError, match="No form satisfies"):
        _choose_trial([_trial(0.1, 3, fidelity=0.5)], one_standard_error=False)


def test_pareto_front_keeps_the_trials_that_nothing_beats() -> None:
    trials = (_trial(0.5, 2), _trial(0.6, 3), _trial(0.3, 5), _trial(0.3, 8), _trial(0.1, 9))
    surrogate = sx.fit(_cubic, _DOMAIN, sx.Affine(), samples=32, worst_case_starts=0)
    selection = sx.Selection(surrogate=surrogate, best=trials[-1], trials=trials)
    assert [trial.cost for trial in selection.pareto_front()] == [2, 5, 9]


def _bowl(candidate: Candidate, fidelity: float) -> Score:
    """A smooth error surface with its minimum at (0.3, 0.7), read from two settings."""
    x, y = candidate.ridge, candidate.derivative_weight
    return Score(0.05 + (x - 0.3) ** 2 + (y - 0.7) ** 2 + 0.02 * (1.0 - fidelity), 0.001)


def _bowl_space() -> SearchSpace:
    return SearchSpace(
        "bowl",
        (Dimension("x", 0.0, 1.0), Dimension("y", 0.0, 1.0)),
        lambda values: Candidate(sx.Affine(), values[0], values[1], None),
    )


def test_search_runs_halving_and_then_the_process() -> None:
    trials = _search_trials(
        _bowl_space(),
        _bowl,
        lambda candidate: 1,
        sx.Requirements(smooth=True),
        share=8,
        seed=0,
    )
    cheap = [trial for trial in trials if trial.fidelity < 1.0]
    full = [trial for trial in trials if trial.fidelity == 1.0]
    assert len(cheap) == 12
    assert {trial.fidelity for trial in cheap} == {1 / 3}
    assert len(full) == 8
    keys = {(trial.candidate.ridge, trial.candidate.derivative_weight) for trial in full}
    assert len(keys) == 8
    assert min(trial.score.value for trial in full) < 0.08


def test_search_does_not_repeat_a_setting_of_a_small_integer_space() -> None:
    space = SearchSpace(
        "counts",
        (Dimension("count", 1, 4, integer=True),),
        lambda values: Candidate(sx.Affine(), values[0], 0.0, None),
    )
    trials = _search_trials(
        space,
        lambda candidate, fidelity: Score(abs(candidate.ridge - 3.0) + 0.1, 0.01),
        lambda candidate: 1,
        sx.Requirements(smooth=True),
        share=8,
        seed=0,
    )
    full = [trial.candidate.ridge for trial in trials if trial.fidelity == 1.0]
    assert sorted(full) == [1.0, 2.0, 3.0, 4.0]


def test_search_skips_candidates_over_the_cost_limit() -> None:
    trials = _search_trials(
        _bowl_space(),
        _bowl,
        lambda candidate: 1 if candidate.ridge < 0.5 else 99,
        sx.Requirements(max_cost=5),
        share=4,
        seed=0,
    )
    assert trials
    assert all(trial.candidate.ridge < 0.5 for trial in trials)


def test_search_evaluates_a_single_candidate_once() -> None:
    space = SearchSpace(
        "one",
        (Dimension("count", 2, 2, integer=True),),
        lambda values: Candidate(sx.Affine(), values[0], 0.0, None),
    )
    trials = _search_trials(
        space, _bowl, lambda candidate: 1, sx.Requirements(smooth=True), share=5, seed=0
    )
    assert [trial.fidelity for trial in trials] == [1.0]


@pytest.mark.parametrize(
    "arguments",
    [
        {"folds": 1},
        {"budget": 0},
        {"derivative_weights": ()},
        {"derivative_weights": (-1.0,)},
    ],
)
def test_select_rejects_invalid_settings(arguments: dict) -> None:
    with pytest.raises(ValueError, match=r"fold|budget|derivative"):
        sx.select(_cubic, _DOMAIN, sx.Requirements(smooth=True), samples=32, **arguments)


def test_select_compares_the_named_forms() -> None:
    forms = (sx.Affine(), sx.ChebyshevPolynomial(degree=2), sx.ChebyshevPolynomial(degree=3))
    result = sx.select(
        _cubic,
        _DOMAIN,
        sx.Requirements(forms=forms),
        samples=128,
        worst_case_starts=2,
        worst_case_steps=20,
    )
    assert result.best.candidate.form == sx.ChebyshevPolynomial(degree=3)
    assert len(result.trials) == 3
    assert float(result.surrogate.report.value_max) < 1e-3
    assert result.surrogate.report.structure_cost == 10


def test_select_can_prefer_the_cheaper_form_within_noise() -> None:
    forms = (sx.Affine(), sx.ChebyshevPolynomial(degree=2), sx.ChebyshevPolynomial(degree=3))
    result = sx.select(
        _quadratic,
        _DOMAIN,
        sx.Requirements(forms=forms),
        samples=128,
        one_standard_error=True,
        worst_case_starts=0,
    )
    assert result.best.candidate.form == sx.ChebyshevPolynomial(degree=2)


def test_select_trims_a_polynomial_under_a_cost_limit() -> None:
    requirements = sx.Requirements(smooth=True, max_cost=6)
    result = sx.select(_wave, _DOMAIN, requirements, samples=128, worst_case_starts=0)
    assert result.best.cost <= 6
    assert result.surrogate.report.structure_cost <= 6
    sparse = [trial for trial in result.trials if trial.candidate.sparse_terms is not None]
    assert sparse
    assert {trial.candidate.sparse_terms for trial in sparse} <= {1, 2, 4, 6}
    assert [trial.family for trial in result.trials if trial.family == "NetworkForm"] == []


def test_select_stops_the_degree_at_the_degree_of_a_polynomial_target() -> None:
    requirements = sx.Requirements(smooth=True, max_cost=100)
    result = sx.select(
        _cubic, _DOMAIN, requirements, samples=128, budget=1, max_degree=6, worst_case_starts=0
    )
    degrees = {
        trial.candidate.form.degree
        for trial in result.trials
        if isinstance(trial.candidate.form, sx.ChebyshevPolynomial)
    }
    assert max(degrees) == 3


def test_select_scores_the_derivative_weights_of_a_dense_fit() -> None:
    requirements = sx.Requirements(forms=(sx.ChebyshevPolynomial(degree=3),))
    result = sx.select(
        _cubic,
        _DOMAIN,
        requirements,
        samples=128,
        derivative_weights=(0.0, 1.0),
        worst_case_starts=0,
    )
    assert sorted(trial.candidate.derivative_weight for trial in result.trials) == [0.0, 1.0]


def test_select_fits_a_named_iterative_form_once_per_derivative_weight() -> None:
    form = sx.NetworkForm(width=4, steps=30)
    result = sx.select(
        _cubic,
        _DOMAIN,
        sx.Requirements(forms=(form,)),
        samples=64,
        folds=2,
        derivative_weights=(0.0, 0.5),
        worst_case_starts=0,
    )
    assert [trial.candidate.derivative_weight for trial in result.trials] == [0.0, 0.5]
    assert result.best.cost == sx.form_cost(form, 2, 1)


def test_select_reports_when_no_named_form_fits_the_cost_limit() -> None:
    requirements = sx.Requirements(forms=(sx.NetworkForm(width=8),), max_cost=5)
    with pytest.raises(ValueError, match="No form satisfies"):
        sx.select(_cubic, _DOMAIN, requirements, samples=64)


def test_a_linear_form_without_a_sparse_fit_has_no_trial_when_its_basis_is_too_large() -> None:
    inputs = sx.sampling.sample(_DOMAIN, 128, seed=0)
    data = prepare_data(
        _cubic,
        _DOMAIN,
        inputs,
        holdout=0.2,
        reduce_inputs=None,
        reduce_outputs=None,
        with_jacobians=False,
    )
    trials = _linear_trials(
        sx.Grid(resolution=10),
        data,
        fold_indices(data.normalized_inputs.shape[0], 3, 0),
        sx.Requirements(exportable=True),
        ridge=1e-8,
        derivative_weights=(0.0,),
        seed=0,
    )
    assert trials == []


def test_a_polynomial_has_no_trial_when_no_sparse_budget_fits() -> None:
    inputs = sx.sampling.sample(_DOMAIN, 4, seed=0)
    data = prepare_data(
        _cubic,
        _DOMAIN,
        inputs,
        holdout=0.5,
        reduce_inputs=None,
        reduce_outputs=None,
        with_jacobians=False,
    )
    trials = _linear_trials(
        sx.ChebyshevPolynomial(degree=3),
        data,
        fold_indices(data.normalized_inputs.shape[0], 2, 0),
        sx.Requirements(smooth=True),
        ridge=1e-8,
        derivative_weights=(0.0,),
        seed=0,
    )
    assert trials == []


def test_select_searches_a_piecewise_linear_family_inside_the_cost_limit() -> None:
    def kinked(x: jax.Array) -> jax.Array:
        return jnp.array([jnp.maximum(x[0] + x[1], 2.0 * x[0] - x[1])])

    requirements = sx.Requirements(piecewise_linear=True, max_cost=2)
    result = sx.select(kinked, _DOMAIN, requirements, samples=64, worst_case_starts=0)
    assert result.best.family == "max_affine"
    form = result.best.candidate.form
    assert isinstance(form, sx.MaxAffineForm)
    assert form.pieces == 2
    assert len(result.trials) == 1


def test_search_gives_the_same_trials_for_the_same_seed() -> None:
    def run() -> list[tuple[float, float, float]]:
        trials = _search_trials(
            _bowl_space(),
            _bowl,
            lambda candidate: 1,
            sx.Requirements(smooth=True),
            share=5,
            seed=3,
        )
        return [
            (trial.candidate.ridge, trial.candidate.derivative_weight, trial.fidelity)
            for trial in trials
        ]

    assert run() == run()


def test_prepared_data_leaves_the_last_points_for_the_report() -> None:
    inputs = sx.sampling.sample(_DOMAIN, 64, seed=0)
    data = prepare_data(
        _cubic,
        _DOMAIN,
        inputs,
        holdout=0.25,
        reduce_inputs=None,
        reduce_outputs=None,
        with_jacobians=False,
    )
    assert data.normalized_inputs.shape[0] == 48
    assert jnp.array_equal(data.holdout_inputs, inputs[48:])
