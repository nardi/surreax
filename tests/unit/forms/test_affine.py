"""How `Affine` builds its feature vector."""

import jax.numpy as jnp

from surreax.forms.affine import Affine
from surreax.forms.protocol import LinearForm


def test_affine_features_prepend_a_constant() -> None:
    """The feature vector starts with a one, followed by the input."""
    features = Affine().features(jnp.array([2.0, -3.0]))
    assert jnp.array_equal(features, jnp.array([1.0, 2.0, -3.0]))


def test_affine_satisfies_the_linear_form_protocol() -> None:
    """`Affine` is a `LinearForm`."""
    assert isinstance(Affine(), LinearForm)
