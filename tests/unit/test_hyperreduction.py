"""Hyper-reduction of a reduced-order solver to few residual entries."""

import jax.numpy as jnp

from surreax.domain import box
from surreax.hyperreduction import (
    HyperReducedSolver,
    LinearDecoder,
    hyper_reduce,
    recommend_hyper_reduction,
)
from surreax.implicit import LatentReport, ReducedSolver
from surreax.stencil import StencilResidual


def _stencil_residual() -> StencilResidual:
    stencil = jnp.array([[0, 1], [1, 2], [2, 3], [3, 0]])
    return StencilResidual(stencil=stencil, entry=lambda x, i, w: w[0] - w[1] - x[0])


def _solver() -> ReducedSolver:
    basis = jnp.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    report = LatentReport(
        min_conditioning=jnp.asarray(1.0),
        boundary_point=jnp.array([0.0]),
        multiple_roots=False,
    )
    return ReducedSolver(
        center=jnp.zeros(4),
        basis=basis,
        report=report,
        residual=_stencil_residual(),
        reduced_steps=3,
    )


def test_linear_decoder_maps_a_latent_to_the_full_state() -> None:
    """`decode` returns `center + basis @ z`."""
    decoder = LinearDecoder(center=jnp.ones(4), basis=jnp.eye(4, 2))
    assert jnp.allclose(decoder.decode(jnp.array([2.0, 3.0])), jnp.array([3.0, 4.0, 1.0, 1.0]))


def test_hyper_reduce_returns_a_hyper_reduced_solver() -> None:
    """`hyper_reduce` samples few residual entries and returns a `HyperReducedSolver`."""
    solver = _solver()
    reduced = hyper_reduce(
        solver, _stencil_residual(), box([-1.0], [1.0]), basis_size=2, samples=3, snapshots=8
    )
    assert isinstance(reduced, HyperReducedSolver)
    assert reduced.sampled.shape == (3,)
    assert reduced(jnp.array([0.5])).shape == (4,)


def test_recommend_hyper_reduction_returns_a_solver() -> None:
    """`recommend_hyper_reduction` returns a solver of one of the known kinds."""
    solver = _solver()
    recommended = recommend_hyper_reduction(
        solver, _stencil_residual(), box([-1.0], [1.0]), checks=4
    )
    assert isinstance(recommended, (ReducedSolver, HyperReducedSolver))
