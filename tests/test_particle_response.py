"""Shifted spectator propagation in the original complex channel basis."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from scipy import sparse

from atomx.embedding.ligand_response import LigandResponse
from atomx.embedding.particle_response import ParticleResponse


def problem():
    rng = np.random.default_rng(1781)

    def draw(n, m):
        return rng.normal(size=(n, m)) + 1j * rng.normal(size=(n, m))

    sites = np.array([1.7, 1.7, 2.8])
    q = draw(4, 4)
    hq = np.kron(np.eye(len(sites)), q + q.conj().T) + np.diag(np.repeat(sites, 4))
    p, hop = draw(3, 3), draw(3, 12)
    h = np.block([[p + p.conj().T, hop], [hop.conj().T, hq]])
    return h, sites, draw(15, 3), draw(15, 7)


def test_complex_shifted_copies_against_full_inverse_and_dense_fold():
    h, sites, a, b = problem()
    a[:, 1] *= 1e-12
    a[:, 2] = 0
    prepared = ParticleResponse(sparse.csc_matrix(h), 3, sites)
    dense = LigandResponse(h, np.arange(3))
    for z in (0.02 + 0.16j, 2.3 + 0.37j, -1.2 + 0.04j):
        psi, bg, res = prepared(z, a)
        ref = np.linalg.inv(z * np.eye(15) - h) @ a
        assert res < 1e-11
        np.testing.assert_allclose(psi, ref, rtol=1e-11, atol=1e-26)
        np.testing.assert_allclose(
            b.conj().T @ psi, dense.response(z, a, b), atol=1e-12, rtol=1e-11
        )
        np.testing.assert_allclose(
            b.conj().T @ bg, dense.fold(z, a, b)[3], atol=1e-12, rtol=1e-11
        )
        assert not np.any(bg[:3]) and not np.any(psi[:, 2])
        assert abs(np.vdot(bg[:, 0], psi[:, 0] - bg[:, 0]).real) > 1e-3
        assert np.vdot(a, psi).imag < 0


def test_decoupled_and_degenerate_q_sources_survive():
    h = sparse.diags([-0.5, 2.0, 2.0, 3.0, 3.0])
    a = np.array([[0, 1j], [1, 0], [1j, 0], [0, 0], [1, 0]])
    psi, bg, _ = ParticleResponse(h, 1, [2, 3])(2 + 0.3j, a)
    expected = a / ((2 + 0.3j) - h.diagonal()[:, None])
    np.testing.assert_allclose(psi, expected, atol=1e-14)
    np.testing.assert_array_equal(psi[1:], bg[1:])
    assert np.linalg.norm(bg) > 1


def test_snapshot_does_not_alias_sparse_or_channel_buffers():
    h, sites, a, _ = problem()
    csr = sparse.csr_matrix(h)
    saved = a.copy()
    prepared = ParticleResponse(csr, 3, sites)
    before = prepared(2 + 0.2j, a)
    np.testing.assert_array_equal(a, saved)
    csr.data[:] = 0
    sites[:] = -1
    a[:] = 0
    for x, y in zip(before, prepared(2 + 0.2j, saved), strict=True):
        np.testing.assert_array_equal(x, y)
    with pytest.raises(FrozenInstanceError):
        prepared.keep = 4
    for x in (*prepared._csr, prepared._u, prepared.sites, prepared._hop):
        with pytest.raises(ValueError):
            x.setflags(write=True)


@pytest.mark.parametrize("i,j,v", [(3, 7, 1e-30j), (7, 8, 1e-12j), (13, 13, 1e-10)])
def test_rejects_cross_sector_coupling_inexact_copy_or_wrong_shift(i, j, v):
    h, sites, _, _ = problem()
    h[i, j] += v
    h[j, i] = h[i, j].conjugate()
    with pytest.raises(ValueError, match="copies"):
        ParticleResponse(sparse.csr_matrix(h), 3, sites)


def test_near_pole_checks_each_lifted_column_against_original_h():
    # A one-ulp diagonal assembly difference is normally harmless. At this
    # energy it invalidates the second column even though the first is exact
    # and the global absolute residual is much smaller than 1e-9.
    h = sparse.diags([0.0, 2.0, np.nextafter(2.0, 3.0)])
    prepared = ParticleResponse(h, 1, [2.0, 2.0])
    a = np.array([[1.0, 0], [0, 0], [0, 1.0e-14]])
    prepared(2 + 0.2j, a)
    with pytest.raises(ArithmeticError, match="lifted residual"):
        prepared(2 + 1e-9j, a)


def test_rejects_invalid_hamiltonians_partitions_and_memory_caps():
    h, sites, a, _ = problem()
    with pytest.raises(ValueError, match="sparse"):
        ParticleResponse(h, 3, sites)
    for p, s in [
        (True, sites),
        (0, sites),
        (15, sites),
        (4, sites),
        (3, []),
        (3, [[1]]),
        (3, [np.inf]),
        (3, [np.nan]),
        (3, [0]),
        (3, [1j]),
        (3, [-1]),
    ]:
        with pytest.raises(ValueError):
            ParticleResponse(sparse.csr_matrix(h), p, s)
    for cap in (None, 0, True, 1.1):
        with pytest.raises(ValueError, match="max_bytes"):
            ParticleResponse(sparse.csr_matrix(h), 3, sites, cap)
    with pytest.raises(MemoryError):
        ParticleResponse(sparse.eye(8820), 120, np.ones(10), max_bytes=2**20)
    prepared = ParticleResponse(sparse.csr_matrix(h), 3, sites, 2**17)
    with pytest.raises(MemoryError):
        prepared(0.2j, np.broadcast_to(a[:, 0:1], (len(a), 10000)))
    for value in (1j, np.nan, np.inf):
        h[0, 0] = value
        with pytest.raises(ValueError, match="Hermitian"):
            ParticleResponse(sparse.csr_matrix(h), 3, sites)


def test_invalid_retarded_frequency_or_channels():
    h, sites, a, _ = problem()
    prepared = ParticleResponse(sparse.csr_matrix(h), 3, sites)
    for z in (2, 2 - 1j, np.inf + 1j, np.nan + 1j, [1j]):
        with pytest.raises(ValueError, match="retarded"):
            prepared(z, a)
    for source in (a[:, 0], a[:-1], a[:, :0], a * np.nan, np.full(a.shape, np.inf)):
        with pytest.raises(ValueError):
            prepared(1j, source)
