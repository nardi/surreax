"""A residual written entry by entry over a fixed stencil."""

import jax.numpy as jnp

from surreax.stencil import StencilResidual


def _stencil() -> StencilResidual:
    stencil = jnp.array([[0, 1], [1, 0]])
    return StencilResidual(stencil=stencil, entry=lambda x, i, w: w.sum() - x[i])


def test_call_evaluates_every_entry_from_its_stencil_row() -> None:
    """Entry `i` reads the unknown only at the indices in `stencil[i]`."""
    residual = _stencil()
    assert isinstance(residual, StencilResidual)
    x = jnp.array([1.0, 2.0])
    y = jnp.array([10.0, 20.0])
    assert jnp.allclose(residual(x, y), jnp.array([29.0, 28.0]))


def test_entries_evaluates_a_subset_of_rows() -> None:
    """`entries` evaluates only the requested rows."""
    residual = _stencil()
    x = jnp.array([1.0, 2.0])
    y = jnp.array([10.0, 20.0])
    out = residual.entries(x, jnp.array([1]), y[residual.stencil][1:])
    assert jnp.allclose(out, jnp.array([28.0]))
