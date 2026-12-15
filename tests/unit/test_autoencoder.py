"""The autoencoder that learns a manifold for large-unknown targets."""

import equinox as eqx
import jax
import jax.numpy as jnp

from surreax.api import fit
from surreax.autoencoder import (
    Autoencoder,
    AutoencoderSolve,
    AutoencoderSolver,
    DecodedSurrogate,
    LatentGuess,
    least_squares_latent,
    train_autoencoder,
)
from surreax.domain import box
from surreax.forms import Affine


def _residual(x: jax.Array, y: jax.Array) -> jax.Array:
    return y - jnp.concatenate([x, x])


def _autoencoder(key: jax.Array) -> Autoencoder:
    return Autoencoder(
        center=jnp.zeros(4),
        linear_decoder=jnp.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]]),
        linear_encoder=jnp.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]),
        decoder=eqx.nn.MLP(2, 4, 8, 1, jnp.tanh, key=key),
        encoder=eqx.nn.MLP(4, 2, 8, 1, jnp.tanh, key=key),
        residual=_residual,
    )


def test_least_squares_latent_solves_a_linear_objective() -> None:
    """Gauss-Newton on a linear objective lands on the root."""
    latent = least_squares_latent(
        lambda model, x, z: z - x, None, jnp.array([2.0]), jnp.zeros(1), 5
    )
    assert jnp.allclose(latent, jnp.array([2.0]), atol=1e-4)


def test_autoencoder_decodes_and_encodes_between_latent_and_state() -> None:
    """`decode` maps a latent to the state and `encode` maps back."""
    autoencoder = _autoencoder(jax.random.key(0))
    assert isinstance(autoencoder, Autoencoder)
    state = autoencoder.decode(jnp.ones(2))
    assert state.shape == (4,)
    assert autoencoder.encode(state).shape == (2,)


def test_autoencoder_solve_holds_the_training_settings() -> None:
    """`AutoencoderSolve` stores the manifold and training sizes."""
    method = AutoencoderSolve(unknown_dimension=4, rank=2, steps=5, width=8, depth=1)
    assert method.unknown_dimension == 4
    assert method.rank == 2


def test_latent_guess_maps_an_input_to_a_starting_latent() -> None:
    """`LatentGuess` maps an input to a latent of the manifold rank."""
    guess = LatentGuess(
        center=jnp.zeros(2),
        scale=jnp.ones(2),
        network=eqx.nn.MLP(2, 2, 8, 1, jnp.tanh, key=jax.random.key(1)),
    )
    assert guess(jnp.ones(2)).shape == (2,)


def test_train_autoencoder_returns_a_callable_solver() -> None:
    """`train_autoencoder` trains and returns an `AutoencoderSolver`."""
    method = AutoencoderSolve(
        unknown_dimension=4, rank=2, steps=5, width=8, depth=1, batch=4, pretrain_steps=5
    )
    held_out = jax.random.uniform(jax.random.key(2), (8, 2), minval=-1.0, maxval=1.0)
    solver = train_autoencoder(
        _residual, box([-1.0, -1.0], [1.0, 1.0]), method, held_out=held_out, seed=0
    )
    assert isinstance(solver, AutoencoderSolver)
    assert solver(jnp.array([0.5, -0.5])).shape == (4,)


def test_decoded_surrogate_decodes_the_predicted_latent() -> None:
    """`DecodedSurrogate` decodes the latent map's output to the full state."""
    solver = AutoencoderSolver(
        autoencoder=_autoencoder(jax.random.key(3)),
        guess=LatentGuess(
            center=jnp.zeros(2),
            scale=jnp.ones(2),
            network=eqx.nn.MLP(2, 2, 8, 1, jnp.tanh, key=jax.random.key(4)),
        ),
        training_residual=jnp.asarray(0.1),
        consistency_error=jnp.asarray(0.1),
        reduced_steps=2,
    )
    latent_map = fit(
        lambda x: jnp.stack([x[0], x[1]]), box([-1.0, -1.0], [1.0, 1.0]), Affine(), samples=32
    )
    surrogate = DecodedSurrogate(latent_map=latent_map, solver=solver, report=latent_map.report)
    assert surrogate(jnp.array([0.5, 0.5])).shape == (4,)
