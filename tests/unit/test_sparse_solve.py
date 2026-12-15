"""Sparse Newton solves and the residual sparsity pattern."""

from collections.abc import Callable
from typing import get_args, get_origin

import jax.numpy as jnp

from surreax.sparse_solve import LinearSolver, NewtonStep, residual_pattern
from surreax.stencil import StencilResidual


def test_linear_solver_names_the_three_solve_routes() -> None:
    """`LinearSolver` allows `sparse`, `matrix_free` and `dense`."""
    assert set(get_args(LinearSolver)) == {"sparse", "matrix_free", "dense"}


def test_newton_step_is_a_callable_type() -> None:
    """`NewtonStep` is the callable type of one Newton step."""
    assert get_origin(NewtonStep) is Callable


def test_residual_pattern_reads_a_stencil_residual_without_tracing() -> None:
    """A `StencilResidual` states its pattern, so `residual_pattern` returns one."""
    stencil = jnp.array([[0, 1], [1, 2], [2, 3], [3, 0]])
    residual = StencilResidual(stencil=stencil, entry=lambda x, i, w: w[0] - w[1] - x[0])
    pattern = residual_pattern(residual, jnp.array([0.5]), jnp.zeros(4))
    assert pattern is not None
    assert pattern.num_colors <= 4
