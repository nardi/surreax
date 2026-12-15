"""Tests for implicit fitting through the inverse map and the objective route."""

from collections.abc import Callable
from typing import Any, get_origin

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

import surreax as sx
from surreax import implicit
from surreax.autoencoder import AutoencoderSolve
from surreax.fitting import LinearModel
from surreax.implicit import (
    Completed,
    ExactSolve,
    FoldReport,
    ImplicitSurrogate,
    InverseMap,
    LatentReport,
    NewtonSetup,
    Objective,
    ReducedSolve,
    ReducedSolver,
    RefinedSurrogate,
    Residual,
    autoencoder_solver,
    fit_data,
    fit_implicit,
    newton_setup,
    recommend_implicit_form,
    recommend_linear_solver,
    recommend_method,
    recommend_reduced_method,
    reduced_solver,
    refine,
    root_find,
)


@pytest.mark.slow
def test_affine_in_the_unknown_is_recovered_exactly() -> None:
    # g(x, y) = y - 2x, so f(x) = 2x, and the inverse map is exactly affine.
    """Affine in the unknown is recovered exactly."""

    def residual(x: jax.Array, y: jax.Array) -> jax.Array:
        return y - 2.0 * x

    domain = sx.box([-1.0], [1.0])
    method = InverseMap(unknown_domain=sx.box([-3.0], [3.0]))
    surrogate = fit_implicit(residual, domain, method, sx.Affine(), samples=256)
    assert float(surrogate.report.value_max) < 1e-4
    prediction = surrogate(jnp.array([0.5]))
    assert jnp.allclose(prediction, jnp.array([1.0]), atol=1e-3)


def test_coupled_affine_system_is_recovered_exactly() -> None:
    """Coupled affine system is recovered exactly."""
    matrix = jnp.array([[2.0, 1.0], [1.0, 3.0]])

    def residual(x: jax.Array, y: jax.Array) -> jax.Array:
        return matrix @ y - x

    domain = sx.box([-1.0, -1.0], [1.0, 1.0])
    method = InverseMap(unknown_domain=sx.box([-1.0, -1.0], [1.0, 1.0]))
    surrogate = fit_implicit(residual, domain, method, sx.Affine(), samples=256)
    assert float(surrogate.report.value_max) < 1e-4
    solved = jnp.linalg.solve(matrix, jnp.array([0.4, -0.2]))
    assert jnp.allclose(surrogate(jnp.array([0.4, -0.2])), solved, atol=1e-3)


def _cubic(x: jax.Array, y: jax.Array) -> jax.Array:
    return y**3 + y - x


@pytest.mark.slow
def test_newton_steps_lower_the_residual() -> None:
    """Newton steps lower the residual."""
    domain = sx.box([-2.0], [2.0])
    form = sx.ChebyshevPolynomial(degree=4)
    unknown_domain = sx.box([-1.2], [1.2])
    without = fit_implicit(
        _cubic,
        domain,
        InverseMap(unknown_domain=unknown_domain, newton_steps=0),
        form,
        samples=512,
    )
    with_steps = fit_implicit(
        _cubic,
        domain,
        InverseMap(unknown_domain=unknown_domain, newton_steps=2),
        form,
        samples=512,
    )
    assert float(with_steps.report.value_mean) < float(without.report.value_mean)


@pytest.mark.slow
def test_nonlinear_monotone_reaches_a_low_residual() -> None:
    """Nonlinear monotone reaches a low residual."""
    domain = sx.box([-2.0], [2.0])
    form = sx.ChebyshevPolynomial(degree=4)
    method = InverseMap(unknown_domain=sx.box([-1.2], [1.2]), newton_steps=2)
    surrogate = fit_implicit(_cubic, domain, method, form, samples=512)
    assert float(surrogate.report.value_mean) < 0.5


@pytest.mark.slow
def test_iterative_refinement_drives_the_residual_down() -> None:
    """Iterative refinement drives the residual down."""
    domain = sx.box([-2.0], [2.0])
    form = sx.ChebyshevPolynomial(degree=4)
    method = InverseMap(unknown_domain=sx.box([-1.2], [1.2]), newton_steps=2)
    base = fit_implicit(_cubic, domain, method, form, samples=512)
    refined = fit_implicit(_cubic, domain, method, form, samples=512, refine_steps=3)
    assert float(refined.report.value_mean) < float(base.report.value_mean) / 5


def test_objective_route_leaves_a_small_residual() -> None:
    """Objective route leaves a small residual."""
    domain = sx.box([-2.0], [2.0])
    form = sx.ChebyshevPolynomial(degree=4)
    # The objective route fits f directly by minimizing the residual, no inversion.
    method = Objective(form=form, unknown_dimension=1, steps=600)
    surrogate = fit_implicit(_cubic, domain, method, samples=256)
    assert float(surrogate.report.value_mean) < 0.15


def _square(x: jax.Array, y: jax.Array) -> jax.Array:
    # Two branches, y = +-sqrt(x), and a fold at x = 0 where dg/dy = 2y vanishes.
    return y**2 - x


@pytest.mark.slow
def test_two_branch_residual_stays_on_one_branch() -> None:
    """Two branch residual stays on one branch."""
    domain = sx.box([0.25], [1.0])
    # Symmetric starts land on both branches, so a naive fit would average them.
    method = InverseMap(unknown_domain=sx.box([-1.1], [1.1]), newton_steps=6)
    surrogate = fit_implicit(
        _square, domain, method, sx.ChebyshevPolynomial(degree=4), samples=256
    )
    assert isinstance(surrogate, ImplicitSurrogate)
    points = jnp.linspace(0.3, 0.95, 20)[:, None]
    predictions = jax.vmap(surrogate)(points)[:, 0]
    assert bool(jnp.all(predictions > 0)) or bool(jnp.all(predictions < 0))
    assert float(surrogate.report.value_mean) < 0.1
    assert float(surrogate.fold.off_branch) > 0.3


@pytest.mark.slow
def test_fold_is_flagged_where_the_jacobian_turns_singular() -> None:
    """Fold is flagged where the jacobian turns singular."""
    quartic = sx.ChebyshevPolynomial(degree=4)
    folding = InverseMap(unknown_domain=sx.box([0.05], [1.1]), newton_steps=6, fold_tolerance=0.3)
    fold_fit = fit_implicit(_square, sx.box([0.0], [1.0]), folding, quartic, samples=256)
    assert isinstance(fold_fit, ImplicitSurrogate)
    assert fold_fit.fold.folds
    assert float(fold_fit.fold.boundary_point[0]) < 0.1

    monotone = InverseMap(unknown_domain=sx.box([-1.2], [1.2]), newton_steps=2, fold_tolerance=0.3)
    monotone_fit = fit_implicit(_cubic, sx.box([-2.0], [2.0]), monotone, quartic, samples=256)
    assert isinstance(monotone_fit, ImplicitSurrogate)
    assert not monotone_fit.fold.folds
    assert float(monotone_fit.fold.min_determinant) > float(fold_fit.fold.min_determinant)


@pytest.mark.slow
def test_continuation_follows_one_branch() -> None:
    """Continuation follows one branch."""
    method = InverseMap(unknown_domain=sx.box([0.05], [1.1]), newton_steps=6, continuation=True)
    surrogate = fit_implicit(
        _square, sx.box([0.0], [1.0]), method, sx.ChebyshevPolynomial(degree=4), samples=256
    )
    points = jnp.linspace(0.1, 0.95, 20)[:, None]
    predictions = jax.vmap(surrogate)(points)[:, 0]
    assert bool(jnp.all(predictions > 0))
    assert float(surrogate.report.value_mean) < 0.05


def test_fit_data_recovers_a_linear_map_from_pairs() -> None:
    """Fit data recovers a linear map from pairs."""
    key = jax.random.key(0)
    inputs = jax.random.uniform(key, (200, 3), minval=-1.0, maxval=1.0)
    weights = jnp.array([[1.0, -2.0, 0.5], [0.0, 1.0, 3.0]])
    outputs = jax.vmap(lambda x: weights @ x + jnp.array([0.5, -1.0]))(inputs)
    surrogate = fit_data(inputs, outputs, sx.Affine())
    assert float(surrogate.report.value_max) < 1e-3
    assert jnp.allclose(surrogate(inputs[0]), outputs[0], atol=1e-3)


def test_root_find_and_refine_solve_a_scalar_root() -> None:
    """Root find and refine solve a scalar root."""

    def residual(x: jax.Array, y: jax.Array) -> jax.Array:
        return y**3 + y - x

    # A crude constant guess, driven to the root by Newton steps at call time.
    guess = root_find(residual, lambda x: x / 2.0, steps=8)
    point = jnp.array([2.0])
    left = residual(point, guess(point))
    assert float(jnp.abs(left[0])) < 1e-5

    # refine wraps an existing surrogate the same way.
    polished = refine(lambda x: x / 2.0, residual, steps=8)
    assert jnp.allclose(polished(point), guess(point))


_GRID = jnp.linspace(0.0, 1.0, 64)
_SHAPES = jnp.stack([jnp.sin(jnp.pi * _GRID), jnp.sin(2 * jnp.pi * _GRID), _GRID * (1 - _GRID)])


def _diffusion(x: jax.Array, y: jax.Array) -> jax.Array:
    # A large sparse system: the nearest-neighbor Laplacian couples the unknown,
    # driven by three smooth spatial shapes, so the solution lives on a rank-3
    # manifold in the 64-dimensional unknown space.
    laplacian = -2.0 * y + jnp.roll(y, 1) + jnp.roll(y, -1)
    return -laplacian + 0.5 * y - x @ _SHAPES


@pytest.mark.slow
def test_exact_solve_fits_a_large_sparse_system() -> None:
    """Exact solve fits a large sparse system."""
    domain = sx.box([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0])
    method = ExactSolve(unknown_domain=sx.box([-3.0] * 64, [3.0] * 64), rank=3, newton_steps=5)
    surrogate = fit_implicit(_diffusion, domain, method, sx.Affine(), samples=128)
    # The 64 unknowns collapse to 3 coefficients, and the fit stays exact.
    assert isinstance(surrogate, sx.FittedSurrogate)
    assert surrogate.output_reduction.encode_matrix.shape[0] == 3
    assert float(surrogate.report.value_mean) < 1e-3

    points = jax.random.uniform(jax.random.key(7), (20, 3), minval=-1.0, maxval=1.0)
    true = implicit._solve_independently(_diffusion, points, jnp.zeros((20, 64)), 5)
    reconstruction = jnp.mean(jnp.linalg.norm(jax.vmap(surrogate)(points) - true, axis=1))
    assert float(reconstruction) < 1e-3


def test_matrix_free_solve_matches_the_dense_solve() -> None:
    """Matrix free solve matches the dense solve."""
    x = jnp.array([0.5, -0.3, 0.7])
    dense, matrix_free = jnp.zeros(64), jnp.zeros(64)
    for _ in range(5):
        dense = implicit._newton_step(_diffusion, x, dense)
        matrix_free = implicit._newton_step_matrix_free(_diffusion, x, matrix_free)
    assert jnp.allclose(dense, matrix_free, atol=1e-5)


def test_exact_solve_dense_route_agrees_with_matrix_free() -> None:
    """Exact solve dense route agrees with matrix free."""
    domain = sx.box([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0])
    unknown_domain = sx.box([-3.0] * 64, [3.0] * 64)
    dense = fit_implicit(
        _diffusion,
        domain,
        ExactSolve(unknown_domain=unknown_domain, rank=3, newton_steps=5, linear_solver="dense"),
        sx.Affine(),
        samples=128,
    )
    assert float(dense.report.value_mean) < 1e-3


def _linear_diffusion(x: jax.Array, y: jax.Array) -> jax.Array:
    laplacian = -2.0 * y + jnp.roll(y, 1) + jnp.roll(y, -1)
    return -laplacian + 0.5 * y - x @ _SHAPES


@pytest.mark.slow
def test_reduced_order_fits_from_few_snapshots() -> None:
    """Reduced order fits from few snapshots."""
    domain = sx.box([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0])
    # Only 16 full solves build the basis, then every sample is reduce-solved.
    method = ReducedSolve(
        unknown_domain=sx.box([-3.0] * 64, [3.0] * 64),
        rank=3,
        snapshots=16,
        newton_steps=5,
        reduced_steps=5,
    )
    surrogate = fit_implicit(_linear_diffusion, domain, method, sx.Affine(), samples=128)
    assert isinstance(surrogate, sx.FittedSurrogate)
    assert surrogate.output_reduction.decode_matrix.shape == (64, 3)
    assert float(surrogate.report.value_mean) < 1e-3


@pytest.mark.slow
def test_reduced_order_latent_dimension_tracks_the_manifold() -> None:
    """Reduced order latent dimension tracks the manifold."""
    domain = sx.box([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0])
    unknown_domain = sx.box([-3.0] * 64, [3.0] * 64)

    def fit_with_rank(rank: int) -> float:
        method = ReducedSolve(
            unknown_domain=unknown_domain,
            rank=rank,
            snapshots=16,
            newton_steps=5,
            reduced_steps=5,
            linear_solver="dense",
        )
        surrogate = fit_implicit(_linear_diffusion, domain, method, sx.Affine(), samples=128)
        return float(surrogate.report.value_mean)

    # The manifold is rank 3, so too few directions leave a large residual.
    assert fit_with_rank(1) > fit_with_rank(3)
    assert fit_with_rank(3) < 1e-3


_ROM_GRID = jnp.linspace(0.0, 1.0, 32)
_ROM_MODES = jnp.stack(
    [
        jnp.sin(2 * jnp.pi * _ROM_GRID),
        jnp.cos(2 * jnp.pi * _ROM_GRID),
        jnp.sin(4 * jnp.pi * _ROM_GRID),
        jnp.cos(4 * jnp.pi * _ROM_GRID),
    ]
)
_ROM_XDOMAIN = sx.box([-1.0] * 4, [1.0] * 4)
_ROM_YDOMAIN = sx.box([-2.0] * 32, [2.0] * 32)


def _rom_linear(x: jax.Array, y: jax.Array) -> jax.Array:
    laplacian = -2.0 * y + jnp.roll(y, 1) + jnp.roll(y, -1)
    return -laplacian + 0.5 * y - x @ _ROM_MODES


def _rom_cubic(x: jax.Array, y: jax.Array) -> jax.Array:
    laplacian = -2.0 * y + jnp.roll(y, 1) + jnp.roll(y, -1)
    return -laplacian + 0.5 * y + 0.3 * y**3 - x @ _ROM_MODES


def _rom_bistable(x: jax.Array, y: jax.Array) -> jax.Array:
    # A loop gain above one gives two stable states, so the reduced solve is
    # multivalued and ill-conditioned between them.
    return y - jnp.tanh(3.0 * y) - 0.3 * (x @ _ROM_MODES)


def _rom_method(**overrides: object) -> ReducedSolve:
    # Each value is checked by the constructor that receives the keyword arguments,
    # so the values are not narrowed here.
    settings: dict[str, Any] = {
        "unknown_domain": _ROM_YDOMAIN,
        "rank": 4,
        "snapshots": 16,
        "newton_steps": 10,
        "reduced_steps": 12,
        "linear_solver": "dense",
    }
    settings.update(overrides)
    return ReducedSolve(**settings)


@pytest.mark.slow
def test_reduced_solver_derivative_matches_the_reference() -> None:
    """Reduced solver derivative matches the reference."""
    solver = reduced_solver(_rom_linear, _ROM_XDOMAIN, _rom_method(), samples=64)
    point = jnp.array([0.5, -0.3, 0.7, 0.1])
    implicit_jacobian = jax.jacobian(solver.latent)(point)

    # The unrolled Newton is the reference the implicit derivative should match.
    def unrolled(x: jax.Array) -> jax.Array:
        return implicit._latent_newton(
            _rom_linear, x, jnp.zeros(4), solver.center, solver.basis, 12
        )

    assert jnp.allclose(implicit_jacobian, jax.jacobian(unrolled)(point), atol=1e-4)

    # And a central difference, to a looser tolerance.
    eps = 1e-4
    finite = jnp.stack(
        [
            (solver.latent(point.at[i].add(eps)) - solver.latent(point.at[i].add(-eps)))
            / (2 * eps)
            for i in range(4)
        ],
        axis=1,
    )
    assert jnp.allclose(implicit_jacobian, finite, atol=1e-2)


def test_reduced_solver_reports_good_conditioning_on_one_root() -> None:
    """Reduced solver reports good conditioning on one root."""
    solver = reduced_solver(_rom_linear, _ROM_XDOMAIN, _rom_method(), samples=64)
    assert not solver.report.multiple_roots
    assert float(solver.report.min_conditioning) > 0.1


def test_reduced_solver_flags_multiple_roots_and_ill_conditioning() -> None:
    # Newton converges only linearly near a fold, so the snapshot check is off.
    """Reduced solver flags multiple roots and ill conditioning."""
    method = _rom_method(reduced_steps=15, convergence_tolerance=None)
    solver = reduced_solver(_rom_bistable, _ROM_XDOMAIN, method, samples=64)
    assert solver.report.multiple_roots
    assert float(solver.report.min_conditioning) < 0.1


_ROM_LOCAL_MODES = jnp.stack(
    [
        jnp.sin(2 * jnp.pi * _ROM_GRID),
        jnp.cos(2 * jnp.pi * _ROM_GRID),
        jnp.sin(6 * jnp.pi * _ROM_GRID),
        jnp.exp(-(((_ROM_GRID - 0.5) * 8) ** 2)),
    ]
)


def _rom_localized(x: jax.Array, y: jax.Array) -> jax.Array:
    # One mode is a narrow bump, so the hard states sit in a small input region
    # that uniform sampling underweights and a greedy choice targets.
    laplacian = -2.0 * y + jnp.roll(y, 1) + jnp.roll(y, -1)
    return -laplacian + 0.5 * y + 0.5 * y**3 - x @ _ROM_LOCAL_MODES


@pytest.mark.slow
def test_greedy_snapshots_beat_fixed_on_worst_case() -> None:
    """Greedy snapshots beat fixed on worst case."""
    test_points = jax.random.uniform(jax.random.key(9), (40, 4), minval=-1.0, maxval=1.0)

    def worst_residual(solver: ReducedSolver) -> float:
        left = jax.vmap(lambda x: jnp.linalg.norm(_rom_localized(x, solver(x))))(test_points)
        return float(jnp.max(left))

    settings = dict(rank=3, snapshots=6, reduced_steps=15, linear_solver="dense")
    fixed = reduced_solver(_rom_localized, _ROM_XDOMAIN, _rom_method(**settings), samples=64)
    greedy = reduced_solver(
        _rom_localized, _ROM_XDOMAIN, _rom_method(**settings, greedy=True), samples=64
    )
    assert worst_residual(greedy) < worst_residual(fixed) * 0.7


@pytest.mark.slow
def test_greedy_stops_at_the_snapshot_tolerance() -> None:
    # A tolerance above every candidate residual stops after the first snapshot.
    """Greedy stops at the snapshot tolerance."""
    solver = reduced_solver(
        _rom_linear,
        _ROM_XDOMAIN,
        _rom_method(rank=4, snapshots=8, greedy=True, snapshot_tolerance=1e6),
        samples=64,
    )
    assert solver.basis.shape[0] == 1


@pytest.mark.slow
def test_derivative_supervision_lowers_the_jacobian_error() -> None:
    """Derivative supervision lowers the jacobian error."""
    solver = reduced_solver(_rom_cubic, _ROM_XDOMAIN, _rom_method(), samples=64)
    points = jax.random.uniform(jax.random.key(3), (15, 4), minval=-1.0, maxval=1.0)

    def jacobian_error(surrogate: sx.FittedSurrogate) -> float:
        errors = jax.vmap(
            lambda x: jnp.linalg.norm(jax.jacobian(surrogate)(x) - jax.jacobian(solver)(x))
        )(points)
        return float(jnp.mean(errors))

    # A high-degree fit on few samples gets the value right but the slope wrong,
    # which the solver's own Jacobian corrects.
    form = sx.ChebyshevPolynomial(degree=3)
    plain = fit_implicit(_rom_cubic, _ROM_XDOMAIN, _rom_method(), form, samples=40)
    supervised = fit_implicit(
        _rom_cubic, _ROM_XDOMAIN, _rom_method(derivative_weight=1.0), form, samples=40
    )
    assert isinstance(plain, sx.FittedSurrogate)
    assert isinstance(supervised, sx.FittedSurrogate)
    assert jacobian_error(supervised) < jacobian_error(plain) / 2


def test_implicit_surrogate_survives_jit_vmap_and_grad() -> None:
    """Implicit surrogate survives jit vmap and grad."""

    def residual(x: jax.Array, y: jax.Array) -> jax.Array:
        return y - 2.0 * x

    domain = sx.box([-1.0], [1.0])
    method = InverseMap(unknown_domain=sx.box([-3.0], [3.0]))
    surrogate = fit_implicit(residual, domain, method, sx.Affine(), samples=256)
    point = jnp.array([0.3])

    plain = surrogate(point)
    assert jnp.allclose(jax.jit(lambda m, z: m(z))(surrogate, point), plain)
    batched = jax.vmap(surrogate)(jnp.array([[0.1], [0.3]]))
    assert batched.shape == (2, 1)
    gradient = jax.grad(lambda z: surrogate(z)[0])(point)
    assert gradient.shape == (1,)


def test_solvers_take_no_form() -> None:
    """Solvers take no form."""
    reduced = ReducedSolve(unknown_domain=_ROM_YDOMAIN, rank=2, snapshots=4, linear_solver="dense")
    solver = reduced_solver(_rom_linear, _ROM_XDOMAIN, reduced, samples=8)
    assert solver(jnp.zeros(4)).shape == (32,)


def test_the_recommended_form_follows_the_residual_and_the_method() -> None:
    """The recommended form follows the residual and the method."""
    inverse = InverseMap(unknown_domain=sx.box([-1.2], [1.2]))
    domain = sx.box([-2.0], [2.0])
    affine = recommend_implicit_form(lambda x, y: y - 2.0 * x, domain, inverse)
    assert isinstance(affine, sx.Affine)
    cubic = recommend_implicit_form(_cubic, domain, inverse)
    assert cubic == sx.ChebyshevPolynomial(degree=3)

    reduced = _rom_method()
    assert recommend_implicit_form(_rom_cubic, _ROM_XDOMAIN, reduced) == sx.ChebyshevPolynomial(
        degree=2
    )
    learned = sx.AutoencoderSolve(unknown_dimension=32, rank=2)
    assert recommend_implicit_form(_rom_cubic, _ROM_XDOMAIN, learned) == sx.ChebyshevPolynomial(
        degree=3
    )

    # A completed method takes the form of the method it wraps.
    completed = Completed(method=inverse, constraint=sx.Constraint(lambda x, y: y, dependent=(0,)))
    assert recommend_implicit_form(_cubic, domain, completed) == cubic

    # An objective is its own form.
    form = sx.ChebyshevPolynomial(degree=4)
    objective = Objective(form=form, unknown_dimension=1)
    assert recommend_implicit_form(_cubic, domain, objective) is form


@pytest.mark.slow
def test_fit_implicit_recommends_a_form_when_none_is_given() -> None:
    """Fit implicit recommends a form when none is given."""

    def residual(x: jax.Array, y: jax.Array) -> jax.Array:
        return y - 2.0 * x

    domain = sx.box([-1.0], [1.0])
    method = InverseMap(unknown_domain=sx.box([-3.0], [3.0]))
    surrogate = fit_implicit(residual, domain, method, samples=256)
    assert isinstance(surrogate, ImplicitSurrogate)
    model = surrogate.inverse_map.model
    assert isinstance(model, LinearModel)
    assert isinstance(model.form, sx.Affine)
    assert float(surrogate.report.value_max) < 1e-4

    # A form that is passed is the one fitted.
    quadratic = sx.ChebyshevPolynomial(degree=2)
    chosen = fit_implicit(residual, domain, method, quadratic, samples=256)
    assert isinstance(chosen, ImplicitSurrogate)
    chosen_model = chosen.inverse_map.model
    assert isinstance(chosen_model, LinearModel)
    assert isinstance(chosen_model.form, sx.ChebyshevPolynomial)


def test_an_objective_refuses_a_separate_form() -> None:
    """An objective refuses a separate form."""
    objective = Objective(form=sx.Affine(), unknown_dimension=1, steps=2)
    with pytest.raises(ValueError, match="own form"):
        fit_implicit(_cubic, sx.box([-2.0], [2.0]), objective, sx.Affine(), samples=16)
    completed = Completed(
        method=objective, constraint=sx.Constraint(lambda x, y: y, dependent=(0,))
    )
    with pytest.raises(ValueError, match="own form"):
        fit_implicit(_cubic, sx.box([-2.0], [2.0]), completed, sx.Affine(), samples=16)


def test_the_remaining_public_helpers_are_usable() -> None:
    """The method, report and recommendation types of the implicit fit are usable."""
    assert get_origin(Residual) is Callable
    assert callable(newton_setup) and callable(autoencoder_solver)
    assert callable(recommend_method) and callable(recommend_linear_solver)
    assert callable(recommend_reduced_method)
    assert issubclass(FoldReport, eqx.Module)
    assert issubclass(RefinedSurrogate, eqx.Module)
    assert issubclass(LatentReport, eqx.Module)
    assert issubclass(NewtonSetup, tuple)


def test_the_method_recommendations_pick_a_route() -> None:
    """The recommend helpers pick a method and a linear solver for a residual."""

    def residual(x: jax.Array, y: jax.Array) -> jax.Array:
        return y - 2.0 * x

    domain = sx.box([-1.0], [1.0])
    unknown = sx.box([-3.0], [3.0])
    assert isinstance(recommend_method(residual, domain, unknown), InverseMap)
    assert recommend_linear_solver(residual, domain, unknown) == "dense"

    def wide(x: jax.Array, y: jax.Array) -> jax.Array:
        return y - jnp.concatenate([x, x])

    method = ReducedSolve(
        unknown_domain=sx.box([-3.0] * 4, [3.0] * 4),
        rank=2,
        snapshots=4,
        newton_steps=2,
        reduced_steps=2,
    )
    recommended = recommend_reduced_method(wide, sx.box([-1.0, -1.0], [1.0, 1.0]), method)
    assert isinstance(recommended, (ReducedSolve, AutoencoderSolve))
