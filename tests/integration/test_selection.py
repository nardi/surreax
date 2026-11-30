"""Model selection on the physical test systems."""

import jax.numpy as jnp
import pytest

import surreax as sx
from tests import systems


def test_a_smooth_surrogate_of_the_projectile_stays_inside_the_cost_limit() -> None:
    domain = systems.projectile_domain()
    requirements = sx.Requirements(smooth=True, max_cost=12)
    selection = sx.select(
        systems.projectile_range, domain, requirements, samples=256, worst_case_starts=0
    )
    affine = sx.fit(
        systems.projectile_range, domain, sx.Affine(), samples=256, worst_case_starts=0
    )
    assert selection.surrogate.report.structure_cost <= 12
    assert selection.best.cost <= 12
    # A polynomial of twelve terms is far more accurate than the affine fit.
    assert float(selection.surrogate.report.value_mean) < float(affine.report.value_mean) / 5


def test_selection_accepts_a_structured_input() -> None:
    selection = sx.select(
        systems.oscillator_displacement,
        systems.oscillator_domain(),
        sx.Requirements(smooth=True, max_cost=10),
        samples=256,
        worst_case_starts=0,
    )
    state = systems.OscillatorState(
        mass=jnp.asarray(1.5), stiffness=jnp.asarray(10.0), damping=jnp.asarray(0.5)
    )
    assert selection.surrogate(state).shape == (1,)
    assert selection.surrogate.report.structure_cost <= 10


def test_a_larger_cost_limit_does_not_raise_the_error() -> None:
    domain = systems.projectile_domain()
    scores = []
    for limit in (4, 12):
        selection = sx.select(
            systems.projectile_range,
            domain,
            sx.Requirements(smooth=True, max_cost=limit),
            samples=256,
            worst_case_starts=0,
        )
        scores.append(selection.best.score.value)
    assert scores[1] <= scores[0]


@pytest.mark.slow
def test_an_exportable_surrogate_searches_every_solver_form() -> None:
    selection = sx.select(
        systems.projectile_range,
        systems.projectile_domain(),
        sx.Requirements(exportable=True, max_cost=24),
        samples=128,
        budget=3,
        folds=3,
        worst_case_starts=0,
    )
    families = {trial.family for trial in selection.trials}
    assert {"max_affine", "difference_max_affine", "convex_network", "relu_network"} <= families
    assert selection.surrogate.report.structure_cost <= 24
    # The selected surrogate exports to arrays, as the requirements promise.
    exported = sx.export(selection.surrogate)
    assert exported is not None
    front = selection.pareto_front()
    assert [trial.cost for trial in front] == sorted(trial.cost for trial in front)
    errors = [trial.score.value for trial in front]
    assert errors == sorted(errors, reverse=True)
