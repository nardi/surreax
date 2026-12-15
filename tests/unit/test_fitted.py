"""The fitted surrogate keeps the target's signature."""

import jax.numpy as jnp

from surreax.api import fit
from surreax.domain import box
from surreax.fitted import FittedSurrogate
from surreax.forms import Affine


def test_fit_returns_a_fitted_surrogate_that_calls_like_the_target() -> None:
    """`fit` returns a `FittedSurrogate` that takes and returns the target's shapes."""

    def target(x: jnp.ndarray) -> jnp.ndarray:
        return (x[0] ** 2 + x[1] ** 2)[None]

    surrogate = fit(target, box([-1.0, -1.0], [1.0, 1.0]), Affine(), samples=64)
    assert isinstance(surrogate, FittedSurrogate)
    prediction = surrogate(jnp.array([0.5, 0.5]))
    assert prediction.shape == (1,)
