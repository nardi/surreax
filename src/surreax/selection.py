"""Selection of a form and its hyperparameters under structure requirements.

`select` compares candidate fits by their held-out error and returns the best
one that satisfies the requirements. The points that the final error report
reads are set aside first, so the search never sees them.

Linear forms need no search. A dense fit is scored for every ridge by the
leave-one-out formula, and a sparse fit is scored for every term budget from one
matching pursuit per fold. The iterative forms have hyperparameters that the
search explores in two phases. The first phase ranks many settings by a cheap
fit and keeps the best third, which is successive halving. The second phase
fits a Gaussian process to the scores of full fits and picks each next setting
by expected improvement.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from surreax import gaussian_process, sampling
from surreax.api import fit
from surreax.degree import polynomial_degrees
from surreax.domain import Domain
from surreax.fitted import FittedSurrogate
from surreax.forms import ChebyshevPolynomial, Form
from surreax.forms.protocol import LinearForm
from surreax.pipeline import PreparedData, Target, prepare_data
from surreax.reduction import InputReducer, OutputReducer
from surreax.requirements import Requirements, form_cost
from surreax.scoring import (
    Score,
    fold_indices,
    fold_score,
    leave_one_out_scores,
    pursuit_scores,
)
from surreax.search_space import (
    Candidate,
    SearchSpace,
    linear_candidates,
    search_spaces,
    with_fidelity,
)

_RIDGE_GRID = (1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1.0)
"""The ridge values that the leave-one-out formula compares."""

_POOL_SIZE = 1024
"""The number of Sobol points that the search of an iterative form draws from."""

_HALVING_FACTOR = 3
"""Each rung keeps one in this many settings and trains them this many times longer."""


@dataclass(frozen=True)
class Trial:
    """One candidate and its held-out score."""

    family: str
    """The name of the form family."""

    candidate: Candidate
    """The form and the settings of its fit."""

    score: Score
    """The held-out error of the candidate."""

    cost: int
    """The structure cost of the candidate, see `form_cost`."""

    fidelity: float
    """The share of the full training effort that the trial used, one for a full fit."""


@dataclass(frozen=True)
class Selection:
    """The result of `select`."""

    surrogate: FittedSurrogate
    """The best candidate, fitted again on all training points with its own error report."""

    best: Trial
    """The trial of the selected candidate."""

    trials: tuple[Trial, ...]
    """Every trial in the order it ran."""

    def pareto_front(self) -> tuple[Trial, ...]:
        """The full trials that no other full trial beats in both error and cost.

        The trials are in order of increasing cost, and the error decreases along
        the order.
        """
        full = sorted(
            (trial for trial in self.trials if trial.fidelity == 1.0),
            key=lambda trial: (trial.cost, trial.score.value),
        )
        front: list[Trial] = []
        for trial in full:
            if not front or trial.score.value < front[-1].score.value:
                front.append(trial)
        return tuple(front)


def _budget_ladder(cap: int) -> list[int]:
    """The term budgets of a sparse search, the powers of two up to `cap` and `cap`."""
    return sorted({2**power for power in range(cap.bit_length()) if 2**power <= cap} | {cap})


def _linear_trials(
    form: LinearForm,
    data: PreparedData,
    validation_sets: Sequence[np.ndarray],
    requirements: Requirements,
    *,
    ridge: float,
    derivative_weights: Sequence[float],
    seed: int,
) -> list[Trial]:
    """The trials of one linear form, dense when its basis is small and sparse otherwise.

    A dense fit is scored by leave-one-out when it uses values only, and by
    cross-validation when it supervises the derivative. A sparse fit uses values
    only, because the sparse solver has no derivative term. Only a polynomial
    has a sparse fit, so another linear form with a large basis has no trial.
    """
    inputs, outputs = data.normalized_inputs, data.normalized_outputs
    size = (inputs.shape[1], outputs.shape[1])
    terms = form_cost(form, *size)
    fold_training = inputs.shape[0] * (len(validation_sets) - 1) // len(validation_sets)
    dense_limit = fold_training // 2
    name = type(form).__name__
    trials: list[Trial] = []

    if terms <= dense_limit and requirements.allows_cost(terms):
        design = jax.vmap(form.features)(inputs)
        for weight in derivative_weights:
            if weight == 0.0:
                scores = leave_one_out_scores(design, outputs, _RIDGE_GRID)
                best = min(range(len(scores)), key=lambda index: scores[index].value)
                candidate = Candidate(form, _RIDGE_GRID[best], 0.0, None)
                trials.append(Trial(name, candidate, scores[best], terms, 1.0))
            else:
                score = fold_score(
                    form,
                    data,
                    validation_sets,
                    ridge=ridge,
                    derivative_weight=weight,
                    sparse_terms=None,
                    seed=seed,
                )
                candidate = Candidate(form, ridge, weight, None)
                trials.append(Trial(name, candidate, score, terms, 1.0))
        return trials

    if isinstance(form, ChebyshevPolynomial):
        cap = min(terms, dense_limit)
        if requirements.max_cost is not None:
            cap = min(cap, requirements.max_cost)
        if cap >= 1:
            design = jax.vmap(form.features)(inputs)
            budgets = _budget_ladder(cap)
            scores = pursuit_scores(design, outputs, validation_sets, budgets, ridge=ridge)
            for budget, score in zip(budgets, scores, strict=True):
                candidate = Candidate(form, ridge, 0.0, budget)
                trials.append(Trial(name, candidate, score, budget, 1.0))
    return trials


def _search_trials(
    space: SearchSpace,
    evaluate: Callable[[Candidate, float], Score],
    cost_of: Callable[[Candidate], int],
    requirements: Requirements,
    *,
    share: int,
    seed: int,
) -> list[Trial]:
    """Search one iterative form family with successive halving and then a Gaussian process.

    The search runs about `share` full fits. A third of the settings in the first
    rung survive to a full fit, and the remaining fits follow the Gaussian process.
    """
    pool_points = np.asarray(sampling.sobol_unit(_POOL_SIZE, len(space.dimensions), seed=seed))
    seen: set[tuple[float, ...]] = set()
    points: list[np.ndarray] = []
    candidates: list[Candidate] = []
    for point in pool_points:
        values = space.decode(point.tolist())
        candidate = space.build(values)
        if values in seen or not requirements.allows_cost(cost_of(candidate)):
            continue
        seen.add(values)
        points.append(point)
        candidates.append(candidate)

    trials: list[Trial] = []

    def run(index: int, fidelity: float) -> Trial:
        candidate = candidates[index]
        trial = Trial(
            space.family,
            candidate,
            evaluate(candidate, fidelity),
            cost_of(candidate),
            fidelity,
        )
        trials.append(trial)
        return trial

    survivors = max(3, share // 2)
    first_rung = list(range(min(len(candidates), _HALVING_FACTOR * survivors)))
    if len(first_rung) > survivors:
        rung = [run(index, 1.0 / _HALVING_FACTOR) for index in first_rung]
        order = sorted(range(len(rung)), key=lambda position: rung[position].score.value)
        full_indices = [first_rung[position] for position in order[:survivors]]
    else:
        full_indices = first_rung
    evaluated = {index: run(index, 1.0) for index in full_indices}

    # The Gaussian process models the logarithm of the error, so it stays positive.
    while len(evaluated) < share and len(evaluated) < len(candidates):
        open_indices = [index for index in range(len(candidates)) if index not in evaluated]
        chosen = _expected_improvement_choice(points, evaluated, open_indices)
        evaluated[chosen] = run(chosen, 1.0)
    return trials


def _expected_improvement_choice(
    points: Sequence[np.ndarray], evaluated: dict[int, Trial], open_indices: Sequence[int]
) -> int:
    """The open index with the largest expected improvement of the logarithm of the error."""
    observed = list(evaluated)
    values = jnp.log(jnp.asarray([max(evaluated[i].score.value, 1e-12) for i in observed]))
    # The relative standard error of a value is the standard error of its logarithm.
    noise = jnp.asarray(
        [
            (evaluated[i].score.standard_error / max(evaluated[i].score.value, 1e-12)) ** 2
            for i in observed
        ]
    )
    process = gaussian_process.fit_gaussian_process(
        jnp.asarray(np.stack([points[i] for i in observed])), values, noise
    )
    mean, deviation = gaussian_process.predict(
        process, jnp.asarray(np.stack([points[i] for i in open_indices]))
    )
    improvement = gaussian_process.expected_improvement(mean, deviation, jnp.min(values))
    return open_indices[int(jnp.argmax(improvement))]


def _choose_trial(trials: Sequence[Trial], one_standard_error: bool) -> Trial:
    """The full trial with the lowest error, or the cheapest one that is as good within noise."""
    full = [trial for trial in trials if trial.fidelity == 1.0]
    if not full:
        raise ValueError("No form satisfies the requirements.")
    best = min(full, key=lambda trial: trial.score.value)
    if one_standard_error:
        threshold = best.score.value + best.score.standard_error
        close = [trial for trial in full if trial.score.value <= threshold]
        best = min(close, key=lambda trial: (trial.cost, trial.score.value))
    return best


def select(
    target: Target,
    domain: Domain,
    requirements: Requirements,
    *,
    samples: int = 512,
    holdout: float = 0.2,
    budget: int = 40,
    folds: int = 4,
    ridge: float = 1e-8,
    derivative_weights: Sequence[float] = (0.0,),
    max_degree: int = 8,
    one_standard_error: bool = False,
    reduce_inputs: InputReducer | None = None,
    reduce_outputs: OutputReducer | None = None,
    worst_case_starts: int = 8,
    worst_case_steps: int = 200,
    worst_case_rate: float = 0.05,
    sampler: sampling.Sampler = "sobol",
    seed: int = 0,
) -> Selection:
    """Select the form and hyperparameters with the lowest held-out error.

    Every form that satisfies `requirements` competes, or the forms in
    `requirements.forms` when it is given. The score of a candidate is its error
    in normalized outputs, cross-validated on `folds` folds of the training
    points. The `holdout` fraction of the samples is set aside and only the
    final error report reads it.

    The search of each iterative form family runs `max(3, budget // families)`
    full fits, where `families` is the number of families that the requirements
    allow. The polynomial degree is searched up to `max_degree`, or up to the
    degree that the jaxpr of the target shows when that is lower. The
    `derivative_weights` are the weights of the Sobolev term that selection tries,
    and the score still reads value error only. When `one_standard_error` is
    true, selection returns the cheapest candidate whose error is within one
    standard error of the best, instead of the best one.

    The result holds the surrogate fitted again with the selected settings, and
    every trial, so the caller can read the trade between error and cost.
    """
    if folds < 2:
        raise ValueError("Selection needs at least two folds.")
    if budget < 1:
        raise ValueError("The budget must be at least one fit.")
    if not derivative_weights or min(derivative_weights) < 0.0:
        raise ValueError("The derivative weights must be a nonempty set of nonnegative numbers.")
    weights = tuple(sorted({float(weight) for weight in derivative_weights}))

    inputs = sampling.sample(domain, samples, seed=seed, sampler=sampler)
    data = prepare_data(
        target,
        domain,
        inputs,
        holdout=holdout,
        reduce_inputs=reduce_inputs,
        reduce_outputs=reduce_outputs,
        with_jacobians=max(weights) > 0.0,
    )
    input_size = data.normalized_inputs.shape[1]
    output_size = data.normalized_outputs.shape[1]
    validation_sets = fold_indices(data.normalized_inputs.shape[0], folds, seed)

    def cost_of(candidate: Candidate) -> int:
        return form_cost(candidate.form, input_size, output_size)

    def evaluate(candidate: Candidate, fidelity: float) -> Score:
        return fold_score(
            with_fidelity(candidate.form, fidelity),
            data,
            validation_sets,
            ridge=candidate.ridge,
            derivative_weight=candidate.derivative_weight,
            sparse_terms=None,
            seed=seed,
        )

    trials: list[Trial] = []
    if requirements.forms is not None:
        for form in requirements.forms:
            trials += _named_form_trials(
                form,
                data,
                validation_sets,
                requirements,
                ridge=ridge,
                derivative_weights=weights,
                cost_of=cost_of,
                evaluate=evaluate,
                seed=seed,
            )
    else:
        # A target that is a polynomial of known degree gains nothing above that degree.
        degrees = polynomial_degrees(target, domain)
        known = [degree for degree in degrees if degree is not None]
        if len(known) == len(degrees):
            max_degree = min(max_degree, max([2, *known]))
        for form in linear_candidates(
            requirements,
            input_size,
            output_size,
            max_degree=max_degree,
            training_count=data.normalized_inputs.shape[0],
        ):
            trials += _linear_trials(
                form,
                data,
                validation_sets,
                requirements,
                ridge=ridge,
                derivative_weights=weights,
                seed=seed,
            )
        spaces = search_spaces(requirements, input_size, output_size, weights, ridge)
        for number, space in enumerate(spaces):
            trials += _search_trials(
                space,
                evaluate,
                cost_of,
                requirements,
                share=max(3, budget // len(spaces)),
                seed=seed + number,
            )

    best = _choose_trial(trials, one_standard_error)
    surrogate = fit(
        target,
        domain,
        best.candidate.form,
        samples=samples,
        holdout=holdout,
        ridge=best.candidate.ridge,
        derivative_weight=best.candidate.derivative_weight,
        sparse_terms=best.candidate.sparse_terms,
        reduce_inputs=reduce_inputs,
        reduce_outputs=reduce_outputs,
        worst_case_starts=worst_case_starts,
        worst_case_steps=worst_case_steps,
        worst_case_rate=worst_case_rate,
        inputs=inputs,
        seed=seed,
    )
    return Selection(surrogate=surrogate, best=best, trials=tuple(trials))


def _named_form_trials(
    form: Form,
    data: PreparedData,
    validation_sets: Sequence[np.ndarray],
    requirements: Requirements,
    *,
    ridge: float,
    derivative_weights: Sequence[float],
    cost_of: Callable[[Candidate], int],
    evaluate: Callable[[Candidate, float], Score],
    seed: int,
) -> list[Trial]:
    """The trials of a form that the caller named, which has no hyperparameter search."""
    if isinstance(form, LinearForm):
        return _linear_trials(
            form,
            data,
            validation_sets,
            requirements,
            ridge=ridge,
            derivative_weights=derivative_weights,
            seed=seed,
        )
    trials: list[Trial] = []
    for weight in derivative_weights:
        candidate = Candidate(form, ridge, weight, None)
        cost = cost_of(candidate)
        if requirements.allows_cost(cost):
            trials.append(
                Trial(type(form).__name__, candidate, evaluate(candidate, 1.0), cost, 1.0)
            )
    return trials
