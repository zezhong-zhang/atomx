"""Live finite-space CI states, signed probes and stale-state counterexamples."""

import math
from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

from atomx import CILevel, CILevelPopulation, CIStateAverage
from atomx.config.csf import enumerate_jj_orbital_space
from atomx.methods.ci import ci_solve
from atomx.numerics.bspline.basis import prepare_bspline_data
from atomx.numerics.bspline.dirac_assembly import build_dirac_matrices, solve_dirac
from atomx.numerics.bspline.knots import make_knots
from atomx.physics.csf.effective_one_body import CIEffectiveOneBody
from atomx.physics.csf.one_body import scalar_one_body_matrix
from atomx.physics.csf.radial_snapshot import CIRadialSnapshot
from atomx.physics.csf.state_view import AtomicStateView

GROUND = CILevel(0, 1)
EXCITED = CILevel(0, 1, 1)
TRIPLET = CILevel(2, 1)
MIXTURE = CILevelPopulation(((EXCITED, 1), (TRIPLET, 3)))


@pytest.fixture(scope="module")
def helium():
    ns, ks, Z = 35, 9, 2
    grid = prepare_bspline_data(make_knots(ns, ks, .005, 30), ns, ks)
    h, s = build_dirac_matrices(ns, -1, Z, grid)
    spectrum = solve_dirac(h, s, ns, -1)
    keys = ((1, -1), (2, -1))
    orbitals = {key: spectrum.get_orbital(i)[:2] for i, key in enumerate(keys)}
    args = (enumerate_jj_orbital_space(keys, 2), orbitals, keys, grid, Z, ns)
    return args, ci_solve(*args, retain_hamiltonian=True), spectrum


def probe(args, matrix, *, keys=None, **options):
    _, orbitals, basis, grid, Z, ns = args
    return CIEffectiveOneBody(
        basis if keys is None else keys, matrix, orbitals, grid, Z, ns,
        correlated_core={}, reference_identity="He-test", theory="radial scalar probe",
        energy_Ha=0.0, **options,
    )


@pytest.mark.parametrize("selection, columns, weights", [
    (GROUND, (0,), [1, 0, 0, 0]),
    (EXCITED, (2,), [0, 0, 1, 0]),
    (MIXTURE, (1, 2), [0, .75, .25, 0]),
])
def test_interleaved_roots_signed_scalar_and_dc_energy(helium, selection, columns, weights):
    args, result, _ = helium
    csfs, orbitals, keys, grid, Z, ns = args
    view = AtomicStateView.from_ci(result, selection, *args)
    assert view.selection == selection
    assert view.selected_columns == columns
    assert view.max_residual_Ha < 1e-11
    np.testing.assert_array_equal(view.level_weights, weights)
    np.testing.assert_array_equal(view.mixing_coefficients, result.mixing_coefficients)
    coefficients = result.mixing_coefficients
    rho = (coefficients * weights) @ coefficients.T
    assert np.linalg.eigvalsh(rho).min() > -1e-12
    assert np.trace(rho) == pytest.approx(1, abs=1e-12)
    counts = np.array([c.occupation_vector(keys) for c in csfs])
    np.testing.assert_allclose(list(view.occupations.values()), np.diag(rho) @ counts,
                               atol=1e-12, rtol=0)
    assert sum(view.occupations.values()) == pytest.approx(2, abs=1e-12)

    # Independent reduced-tensor lift instead of the determinant pair table.
    radial = np.array([[0., 1.], [1., 0.]])
    lifted = scalar_one_body_matrix(csfs, keys, radial)
    signed = np.trace(rho @ lifted)
    assert np.all(np.diag(lifted) == 0) and abs(signed) > .1
    assert view.one_body_expectation_Ha(probe(args, radial)) == pytest.approx(signed, abs=1e-11)
    # Nontrivial key permutation with unequal diagonals.
    radial += np.diag([.3, -.9])
    reversed_probe = probe(args, radial[::-1, ::-1], keys=keys[::-1])
    expected = np.trace(rho @ scalar_one_body_matrix(csfs, keys, radial))
    assert view.one_body_expectation_Ha(reversed_probe) == pytest.approx(expected, abs=1e-11)

    radial_snapshot = CIRadialSnapshot(orbitals, grid, Z, ns)
    evaluate = radial_snapshot.evaluator_for(orbitals, grid, Z, ns)
    reconstructed = math.fsum(w * evaluate(key) for key, w in view.dc_radial_weights.items())
    assert reconstructed == pytest.approx(view.energy_Ha, abs=1e-11)
    assert np.trace(rho @ result.hamiltonian_snapshot.matrix_Ha) == pytest.approx(view.energy_Ha, abs=1e-11)


def test_owned_arrays_and_full_signed_identity(helium):
    args, result, _ = helium
    local = replace(result, state_energies=result.state_energies.copy(),
                    mixing_coefficients=result.mixing_coefficients.copy())
    view = AtomicStateView.from_ci(local, GROUND, *args)
    assert view.hamiltonian_snapshot is result.hamiltonian_snapshot
    assert view.state_sha256 == AtomicStateView.from_ci(result, GROUND, *args).state_sha256
    assert view.state_sha256 != AtomicStateView.from_ci(result, EXCITED, *args).state_sha256
    for column in (3, 0):  # both unobserved and observed column phases belong to the snapshot
        local.mixing_coefficients[:, column] *= -1
        flipped = AtomicStateView.from_ci(local, GROUND, *args)
        assert flipped.state_sha256 != view.state_sha256
        assert flipped.dc_radial_weights == view.dc_radial_weights
    local.state_energies[:] = 0
    local.mixing_coefficients[:] = 0
    np.testing.assert_array_equal(view.state_energies, result.state_energies)
    np.testing.assert_array_equal(view.mixing_coefficients, result.mixing_coefficients)
    for array in (view.state_energies, view.mixing_coefficients, view.level_weights):
        with pytest.raises(ValueError):
            array.setflags(write=True)
    with pytest.raises(TypeError):
        view.occupations[1, -1] = 2
    with pytest.raises(TypeError):
        view.dc_radial_weights["h", 1, -1, 1] = 0
    with pytest.raises(FrozenInstanceError):
        view.energy_Ha = 0
    with pytest.raises(TypeError, match="from_ci"):
        AtomicStateView()


def test_degenerate_projected_one_electron_subspace(helium):
    args, _, spectrum = helium
    # A projected degeneracy, not a physical 1s/2s degeneracy. Mix 1s and
    # 3s so the Rayleigh energy matches 2s with a vanishing cross element.
    a, b, c = (spectrum.get_orbital(i) for i in range(3))
    t = (c[2] - b[2]) / (c[2] - a[2])
    mixed = tuple(np.sqrt(t) * x + np.sqrt(1-t) * y for x, y in zip(a[:2], c[:2], strict=True))
    keys = (*args[2], (4, -1))
    waves = {keys[0]: mixed, keys[1]: b[:2], keys[2]: spectrum.get_orbital(3)[:2]}
    one = (enumerate_jj_orbital_space(keys, 1), waves, keys, *args[3:])
    result = ci_solve(*one, retain_hamiltonian=True)
    assert np.ptp(result.state_energies[:2]) < 1e-10
    left, right = CILevel(1, 1), CILevel(1, 1, 1)
    # The distant 4s root can carry almost the whole population, but it
    # cannot make an ambiguously populated degenerate pair physical.
    tiny = CILevelPopulation(((left, 1e-17), (CILevel(1, 1, 2), 1)))
    for selection in (left, CILevelPopulation(((left, 1), (right, 2))), tiny):
        with pytest.raises(ValueError, match="degeneracy"):
            AtomicStateView.from_ci(result, selection, *one)
    equal = CILevelPopulation(((left, 1), (right, 1)))
    theta = .7
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    columns = result.mixing_coefficients.copy()
    columns[:, :2] = columns[:, :2] @ rotation
    rotated = replace(result, mixing_coefficients=columns)
    off_diagonal = probe(one, [[0., 1., 0.], [1., 0., 0.], [0., 0., 0.]])
    for ci in (result, rotated):
        view = AtomicStateView.from_ci(ci, equal, *one)
        np.testing.assert_allclose(list(view.occupations.values()), [.5, .5, 0.], atol=1e-12, rtol=0)
        assert view.one_body_expectation_Ha(off_diagonal) == pytest.approx(0., abs=1e-12)


def test_reject_unqualified_states_and_unobserved_eigenpair_drift(helium):
    args, result, _ = helium
    for selection in (0, True, "1s2", CIStateAverage()):
        with pytest.raises(TypeError, match="CILevel"):
            AtomicStateView.from_ci(result, selection, *args)
    with pytest.raises(ValueError, match="retained"):
        AtomicStateView.from_ci(ci_solve(*args), GROUND, *args)
    with pytest.raises(ValueError, match="outside"):
        AtomicStateView.from_ci(result, CILevel(0, 1, 4), *args)
    with pytest.raises(ValueError, match="underflow"):
        AtomicStateView.from_ci(result, CILevelPopulation(((GROUND, 1e-300), (EXCITED, 1e300))), *args)
    c, e = result.mixing_coefficients, result.state_energies
    leaking = c.copy()
    leaking[2, 0] = 1e-15  # Exact symmetry zero, below the numerical Gram tolerance.
    for mixing, energies, reason in (
        (c[:, :-1], e[:-1], "complete real"),
        (c.astype(complex), e, "complete real"),
        (c[:, [0, 1, 2, 2]], e, "orthonormal"),
        (leaking, e, "leakage"),
        (c, e + [0, 0, 0, 1e-5], "residual"),
        (c[:, [0, 1, 3, 2]], e, "residual"),
    ):
        invalid = replace(result, state_energies=energies, mixing_coefficients=mixing)
        with pytest.raises(ValueError, match=reason):
            AtomicStateView.from_ci(invalid, GROUND, *args)


def test_operator_and_basis_binding(helium):
    args, result, _ = helium
    csfs, orbitals, keys, *_ = args
    view = AtomicStateView.from_ci(result, GROUND, *args)
    changed = dict(orbitals)
    changed[keys[1]] = tuple(-component for component in orbitals[keys[1]])
    stale = (csfs, changed, *args[2:])
    for inputs in (stale, (csfs[::-1], *args[1:]), (csfs, orbitals, keys[::-1], *args[3:])):
        with pytest.raises(ValueError, match="mismatch"):
            AtomicStateView.from_ci(result, GROUND, *inputs)
    with pytest.raises(TypeError, match="CIEffectiveOneBody"):
        view.one_body_expectation_Ha(np.eye(2))
    with pytest.raises(ValueError, match="coverage"):
        view.one_body_expectation_Ha(probe(args, [[1.]], keys=keys[:1]))
    for operator in (probe(stale, np.eye(2)), probe(args, np.eye(2), nuclear_potential=lambda r: -3/r)):
        with pytest.raises(ValueError, match="binding mismatch"):
            view.one_body_expectation_Ha(operator)
    with pytest.raises(ValueError, match="operator/frequency mismatch"):
        AtomicStateView.from_ci(result, GROUND, *args, include_breit=True)
    breit = ci_solve(*args, retain_hamiltonian=True, include_breit=True)
    corrected = AtomicStateView.from_ci(breit, GROUND, *args, include_breit=True)
    assert corrected.state_sha256 != view.state_sha256
    assert corrected.hamiltonian_snapshot.hamiltonian_terms == ("dirac-coulomb", "static-breit")
    assert corrected.energy_Ha == pytest.approx(breit.ground_energy, abs=1e-11)


def test_tiny_population_and_radial_phase_covariance(helium):
    args, result, _ = helium
    csfs, orbitals, keys, *_ = args
    radial = np.array([[0., 1.], [1., 0.]])
    op = probe(args, radial)
    ground = AtomicStateView.from_ci(result, GROUND, *args)
    reference = ground.one_body_expectation_Ha(op)
    # The triplet has zero off-diagonal signal. A legacy density cutoff would
    # erase the entire contribution from the less populated root.
    population = CILevelPopulation(((GROUND, 1e-17), (TRIPLET, 1)))
    weak = AtomicStateView.from_ci(result, population, *args)
    assert weak.one_body_expectation_Ha(op) == pytest.approx(reference * 1e-17, abs=1e-30)
    changed = dict(orbitals)
    changed[keys[0]] = tuple(-component for component in orbitals[keys[0]])
    flipped = (csfs, changed, *args[2:])
    solved = ci_solve(*flipped, retain_hamiltonian=True)
    transformed = AtomicStateView.from_ci(solved, GROUND, *flipped)
    assert transformed.state_sha256 != ground.state_sha256
    assert transformed.one_body_expectation_Ha(probe(flipped, -radial)) == pytest.approx(reference, abs=1e-11)


def test_finite_frequency_ledger_binds_even_a_common_energy_shift(helium):
    args, _, spectrum = helium
    frequencies = {key: spectrum.get_orbital(i)[2] for i, key in enumerate(args[2])}
    options = dict(include_breit=True, breit_orbital_energies=frequencies)
    result = ci_solve(*args, retain_hamiltonian=True, **options)
    view = AtomicStateView.from_ci(result, GROUND, *args, **options)
    assert view.energy_Ha == pytest.approx(result.ground_energy, abs=1e-11)
    shifted = {key: value + 1 for key, value in frequencies.items()}
    with pytest.raises(ValueError, match="operator/frequency mismatch"):
        AtomicStateView.from_ci(result, GROUND, *args, include_breit=True,
                                breit_orbital_energies=shifted)
