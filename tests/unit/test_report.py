"""The held-out error report of a fitted surrogate."""

import jax.numpy as jnp

from surreax.report import ErrorReport


def test_error_report_holds_each_error_source_in_its_own_field() -> None:
    """The report stores value, derivative, projection and worst-case errors apart."""
    report = ErrorReport(
        value_mean=jnp.asarray(0.1),
        value_max=jnp.asarray(0.2),
        derivative_mean=jnp.asarray(0.3),
        derivative_max=jnp.asarray(0.4),
        projection_mean=jnp.asarray(0.0),
        projection_max=jnp.asarray(0.0),
        worst_case=jnp.asarray(0.5),
        worst_case_point=jnp.array([0.5]),
        structure_cost=3,
    )
    assert float(report.worst_case) == 0.5
    assert report.structure_cost == 3
    assert report.worst_case_point.shape == (1,)
