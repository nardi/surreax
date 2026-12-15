"""Tests for the structural decomposition of the sensitivity."""

import jax
import jax.numpy as jnp

import surreax as sx
from surreax.structure import (
    Structure,
    analyze,
    coupling_matrix,
    prune_inputs,
)


def test_coupling_matrix_averages_absolute_jacobians() -> None:
    """Coupling matrix averages absolute jacobians."""
    jacobians = jnp.array([[[1.0, -2.0]], [[-3.0, 2.0]]])
    coupling = coupling_matrix(jacobians)
    assert jnp.allclose(coupling, jnp.array([[2.0, 2.0]]))


def test_pruning_drops_inputs_no_output_depends_on() -> None:
    """Pruning drops inputs no output depends on."""

    def target(x: jax.Array) -> jax.Array:
        # Depends on x0 and x2 only, of five inputs.
        return (2 * x[0] - x[2] ** 2)[None]

    domain = sx.box([-1.0] * 5, [1.0] * 5)
    surrogate = sx.fit(
        target,
        domain,
        sx.ChebyshevPolynomial(degree=2),
        samples=256,
        reduce_inputs=prune_inputs(),
        worst_case_starts=0,
    )
    assert surrogate.input_reduction.encode_matrix.shape == (2, 5)
    assert float(surrogate.report.value_max) < 1e-3


def test_pruning_keeps_every_input_when_all_are_used() -> None:
    """Pruning keeps every input when all are used."""

    def target(x: jax.Array) -> jax.Array:
        return (x[0] + x[1] + x[2])[None]

    domain = sx.box([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0])
    surrogate = sx.fit(
        target,
        domain,
        sx.Affine(),
        samples=128,
        reduce_inputs=prune_inputs(),
        worst_case_starts=0,
    )
    assert surrogate.input_reduction.encode_matrix.shape == (3, 3)


def test_analyze_splits_a_separable_target_into_blocks() -> None:
    """Analyze splits a separable target into blocks."""

    def separable(x: jax.Array) -> jax.Array:
        return jnp.array([x[0] + x[1], x[2] * x[3]])

    structure = analyze(separable, sx.box([-1.0] * 4, [1.0] * 4), samples=128)
    # Two independent blocks: outputs and their inputs are labeled apart.
    assert structure.input_block[0] == structure.input_block[1]
    assert structure.input_block[2] == structure.input_block[3]
    assert structure.input_block[0] != structure.input_block[2]
    assert structure.output_block[0] != structure.output_block[1]


def test_analyze_finds_one_block_for_a_coupled_target() -> None:
    """Analyze finds one block for a coupled target."""

    def coupled(x: jax.Array) -> jax.Array:
        return (x[0] * x[1] + x[2])[None]

    structure = analyze(coupled, sx.box([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]), samples=128)
    assert int(jnp.max(structure.input_block)) == 0


def test_analyze_returns_a_structure() -> None:
    """`analyze` returns a `Structure`."""

    def target(x: jax.Array) -> jax.Array:
        return (x[0] ** 2)[None]

    structure = analyze(target, sx.box([-1.0], [1.0]), samples=32)
    assert isinstance(structure, Structure)
