"""Source-space retarded resolvent controls against direct linear solves."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import sparse
from scipy.sparse.linalg import LinearOperator

from atomx.embedding.band_bse import (
    bse_hamiltonian,
    exciton_epsilon2,
    exciton_epsilon2_resolvent,
)
from atomx.numerics.projected_resolvent import projected_resolvent


def _hermitian(seed=73, dimension=13):
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(dimension, dimension)) + 1j * rng.normal(
        size=(dimension, dimension)
    )
    return (raw + raw.conj().T) / 2


def _direct(matrix, sources, energies):
    identity = np.eye(matrix.shape[0], dtype=complex)
    return np.stack(
        [
            sources.conj().T @ np.linalg.solve(energy * identity - matrix, sources)
            for energy in energies
        ]
    )


def test_full_block_krylov_matches_direct_complex_multisource_response():
    matrix = _hermitian()
    rng = np.random.default_rng(74)
    sources = rng.normal(size=(matrix.shape[0], 3)) + 1j * rng.normal(
        size=(matrix.shape[0], 3)
    )
    sources[:, 2] = sources[:, 0] - 0.4j * sources[:, 1]
    energies = np.array([-1.7 + 0.13j, -0.2 + 0.08j, 1.1 + 0.2j])

    result = projected_resolvent(
        matrix, sources, energies, max_dimension=matrix.shape[0]
    )

    assert result.response.shape == (len(energies), 3, 3)
    assert result.source_rank == 2
    assert result.rigorous_error_bound
    assert_allclose(result.response, _direct(matrix, sources, energies), atol=2e-11)
    assert np.max(result.error_bound) < 2e-10


def test_truncated_projection_reports_bound_covering_direct_error():
    matrix = _hermitian(seed=81, dimension=24)
    rng = np.random.default_rng(82)
    sources = rng.normal(size=(24, 2)) + 1j * rng.normal(size=(24, 2))
    energies = np.array([-0.7 + 0.17j, 0.5 + 0.11j])

    result = projected_resolvent(matrix, sources, energies, max_dimension=4)
    direct = _direct(matrix, sources, energies)

    for actual, bound in zip(
        np.linalg.norm(result.response - direct, axis=(1, 2)),
        result.error_bound,
        strict=True,
    ):
        assert actual <= bound * (1 + 2e-12) + 2e-13
    assert result.projected_dimension <= 4


def test_nearly_hermitian_matrix_uses_defect_adjusted_residual_bound():
    defect = 1e-12
    matrix = np.array([[1.0, defect], [0.0, 1.0]], dtype=complex)
    sources = np.array([[1.0], [1.0]], dtype=complex) / np.sqrt(2.0)
    energies = np.array([1.0 + 2e-12j])

    result = projected_resolvent(matrix, sources, energies, max_dimension=1)
    direct = _direct(matrix, sources, energies)

    assert result.hermiticity_certified
    assert result.hermiticity_defect_bound is not None
    assert result.hermiticity_defect_bound > 0
    assert result.rigorous_error_bound
    assert np.linalg.norm(result.response - direct) <= result.error_bound[0]


def test_explicit_defect_larger_than_width_disables_finite_certificate():
    matrix = np.array([[1.0, 1e-12], [0.0, 1.0]], dtype=complex)
    sources = np.array([[1.0], [1.0]], dtype=complex)

    result = projected_resolvent(
        matrix,
        sources,
        np.array([1.0 + 1e-14j]),
        max_dimension=1,
    )

    assert not result.rigorous_error_bound
    assert np.isinf(result.error_bound[0])


def test_degenerate_operator_does_not_expand_roundoff_directions():
    matrix = 2.7 * np.eye(12, dtype=complex)
    sources = np.arange(24, dtype=float).reshape(12, 2) + 1j
    energies = np.array([2.2 + 0.1j, 3.1 + 0.2j])

    result = projected_resolvent(matrix, sources, energies, max_dimension=12)

    assert result.projected_dimension == result.source_rank
    assert_allclose(result.response, _direct(matrix, sources, energies), atol=2e-12)


def test_source_rotation_covariance_and_duplicate_channels():
    matrix = _hermitian(seed=91, dimension=16)
    rng = np.random.default_rng(92)
    sources = rng.normal(size=(16, 3)) + 1j * rng.normal(size=(16, 3))
    sources[:, 2] = 1j * sources[:, 0]
    unitary, _ = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))
    energies = np.array([-0.3 + 0.2j, 0.9 + 0.15j])

    first = projected_resolvent(matrix, sources, energies, max_dimension=16)
    rotated = projected_resolvent(matrix, sources @ unitary, energies, max_dimension=16)
    expected = unitary.conj().T @ first.response @ unitary

    assert first.source_rank == 2
    assert_allclose(rotated.response, expected, atol=3e-11, rtol=3e-11)


def test_band_bse_adapter_matches_direct_response_and_preserves_tensor():
    rng = np.random.default_rng(95)
    transition_energies = np.linspace(0.8, 2.1, 8)
    raw = rng.normal(size=(8, 8))
    exchange = (raw + raw.T) * 0.009
    hamiltonian = bse_hamiltonian(transition_energies, v_block=exchange)
    dipoles = rng.normal(size=(8, 3)) + 1j * rng.normal(size=(8, 3))
    omega = np.linspace(0.5, 2.5, 31)
    eta = 0.07
    pre = 1.8

    epsilon2, projected = exciton_epsilon2_resolvent(
        hamiltonian,
        dipoles,
        omega,
        eta,
        pre,
        max_dimension=8,
    )
    identity = np.eye(8, dtype=complex)
    direct = []
    for energy in omega:
        response = dipoles.conj().T @ np.linalg.solve(
            (energy + 1j * eta) * identity - hamiltonian, dipoles
        )
        direct.append(pre / (2j * np.pi) * (response.conj().T - response))
    direct = np.stack(direct)

    assert projected.rigorous_error_bound
    assert_allclose(epsilon2, direct, atol=3e-11, rtol=3e-11)
    assert_allclose(epsilon2, epsilon2.conj().transpose(0, 2, 1), atol=2e-11)
    eigenvalues, eigenvectors = np.linalg.eigh(hamiltonian)
    for polarization in range(3):
        scalar = exciton_epsilon2(
            eigenvalues,
            eigenvectors,
            transition_energies,
            dipoles[:, polarization],
            omega,
            eta,
            pre,
        )[0]
        assert_allclose(
            epsilon2[:, polarization, polarization].real,
            scalar,
            atol=3e-11,
            rtol=3e-11,
        )


def test_matrix_free_operator_is_checked_but_bound_is_marked_conditional():
    matrix = _hermitian(seed=101, dimension=10)
    operator = LinearOperator(
        matrix.shape,
        matvec=lambda vector: matrix @ vector,
        rmatvec=lambda vector: matrix.conj().T @ vector,
        dtype=complex,
    )
    sources = np.eye(10, dtype=complex)[:, :2]
    energies = np.array([0.1 + 0.2j])

    result = projected_resolvent(operator, sources, energies, max_dimension=10)

    assert not result.rigorous_error_bound
    assert_allclose(result.response, _direct(matrix, sources, energies), atol=2e-11)


def test_memory_budget_is_rejected_before_projection():
    matrix = _hermitian(seed=111, dimension=10)
    sources = np.eye(10, dtype=complex)[:, :2]
    with pytest.raises(MemoryError, match="estimate exceeds"):
        projected_resolvent(
            matrix,
            sources,
            np.array([0.2 + 0.1j]),
            max_dimension=10,
            max_memory_bytes=1,
        )


def _identity_view(n):
    return LinearOperator(
        (n, n),
        matvec=lambda x: x,
        rmatvec=lambda x: x,
        matmat=lambda x: x,
        rmatmat=lambda x: x,
        dtype=complex,
    )


def test_matrix_free_identity_can_return_the_input_view():
    b = np.eye(12, 2, dtype=complex)
    energy = np.array([1 + 0.5j, 2 + 1j])
    got = projected_resolvent(_identity_view(12), b, energy, max_dimension=8)
    assert_allclose(got.response, np.eye(2) / (energy[:, None, None] - 1), atol=1e-13)
    assert got.projected_dimension == 2
    assert energy.flags.writeable


def test_large_matrix_free_budget_never_requires_a_dense_operator():
    n = 48_003
    b = np.eye(n, 2, dtype=complex)
    got = projected_resolvent(
        _identity_view(n), b, [1 + 0.5j], max_dimension=8, max_memory_bytes=512 * 2**20
    )
    assert got.estimated_peak_bytes < 512 * 2**20
    assert_allclose(got.response[0], -2j * np.eye(2), atol=1e-13)


def test_input_energy_remains_writable():
    axis = np.array([1 + 0.5j])
    got = projected_resolvent(np.eye(4), np.eye(4, 2), axis, max_dimension=2)
    assert axis.flags.writeable
    axis[0] = 58j
    assert got.energies[0] == 1 + 0.5j


@pytest.mark.parametrize(
    "factory", [sparse.csr_array, sparse.lil_matrix, sparse.dok_matrix]
)
def test_sparse_inputs_retain_complex_phases(factory):
    h = _hermitian(dimension=6)
    b = np.eye(6, 2)
    energies = np.array([-0.1 + 0.25j, 1 + 0.2j])
    result = projected_resolvent(factory(h), b, energies, max_dimension=6)
    assert result.hermiticity_certified
    assert_allclose(result.response, _direct(h, b, energies), atol=1e-12)


def test_preflight_before_casting_the_sparse_operator(monkeypatch):
    matrix = sparse.eye(10, format="csr")

    def unexpected(*args, **kwargs):
        pytest.fail("converted operator before checking budget")

    monkeypatch.setattr(matrix, "astype", unexpected)
    with pytest.raises(MemoryError, match="estimate exceeds"):
        projected_resolvent(
            matrix, np.eye(10, 2), [1j], max_dimension=4, max_memory_bytes=1
        )


def test_residual_includes_projected_solve_error(monkeypatch):
    solve = np.linalg.solve
    monkeypatch.setattr(np.linalg, "solve", lambda a, b: 0.99 * solve(a, b))
    result = projected_resolvent(np.eye(4), np.eye(4, 2), [1 + 0.5j], max_dimension=2)
    assert_allclose(result.residual_norm[0], 0.01, atol=1e-14)
    assert_allclose(result.error_bound[0], 0.02, atol=1e-14)


@pytest.mark.parametrize(
    "matrix,sources,energies,max_dimension",
    [
        (np.eye(3), np.ones((3, 1)), np.array([0.5 + 0j]), 2),
        (np.eye(3), np.ones((3, 1)), np.array([0.5 - 0.1j]), 2),
        (np.diag([1.0, 2.0j]), np.ones((2, 1)), np.array([0.5 + 0.1j]), 2),
        (np.eye(3), np.ones((3, 1)), np.array([0.5 + 0.1j]), 4),
    ],
)
def test_invalid_operator_source_or_retarded_request_rejected(
    matrix, sources, energies, max_dimension
):
    with pytest.raises(ValueError):
        projected_resolvent(matrix, sources, energies, max_dimension=max_dimension)
