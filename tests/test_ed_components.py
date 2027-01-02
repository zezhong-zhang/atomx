"""Full-dimensional ED, arbitrary phases and exact disconnected sectors."""

import numpy as np
import pytest

from atomx.embedding import ed_dmft as ed


def test_assembled_h_retains_all_connections_and_degenerate_projector():
    # Two equal blocks interleaved in determinant order. Pure imaginary
    # coupling much smaller than the integral threshold must still survive.
    h = np.diag([1.0, 1.0, -3.0, 1.0, 1.0, -2.0]).astype(complex)
    for i, j in ((0, 3), (1, 4)):
        h[i, j] = 0.125j
        h[j, i] = -0.125j
    h[2, 5] = 7e-17j
    h[5, 2] = -7e-17j
    e, u = ed._sector_eigh(h)
    w, v = np.linalg.eigh(h)
    np.testing.assert_allclose(e, w, atol=2e-15, rtol=1e-15)
    np.testing.assert_allclose(u.conj().T @ u, np.eye(6), atol=1e-15)
    for target in (0.875, 1.125):
        a = u[:, abs(e - target) < 1e-12]
        b = v[:, abs(w - target) < 1e-12]
        np.testing.assert_allclose(a @ a.conj().T, b @ b.conj().T, atol=2e-15)
    # Inspect connectivity separately from LAPACK's treatment of sub-ulp
    # perturbations of order-one eigenvalues.
    tiny = np.array([[0, 7e-17j, 0], [-7e-17j, 0, 0], [0, 0, 1]])
    w, v = ed._sector_eigh(tiny)
    np.testing.assert_allclose(w, [-7e-17, 7e-17, 1], rtol=1e-14, atol=0)
    np.testing.assert_allclose((v * w) @ v.conj().T, tiny, atol=1e-31)


@pytest.mark.parametrize("orb", [0, 2, 9])
@pytest.mark.parametrize("delta,apply", [(1, ed._apply_cdag), (-1, ed._apply_c)])
def test_signed_sparse_transfer(orb, delta, apply):
    states = [s for s in range(1024) if s.bit_count() == 2]
    shells = [s for s in range(1024) if s.bit_count() == 2 + delta]
    target = {s: k for k, s in enumerate(shells)}
    rng = np.random.default_rng(450)

    def columns(rows):
        a, b = rng.normal(size=(2, rows, 4))
        return a + 1j * b

    ui, uf = columns(len(states)), columns(len(shells))
    matrix = np.zeros((len(shells), len(states)))
    for j, s in enumerate(states):
        t = s ^ (1 << orb)
        if t in target:
            matrix[target[t], j] = (-1) ** (s & ((1 << orb) - 1)).bit_count()
    np.testing.assert_allclose(
        ed._sector_transfer(states, target, uf, ui, orb, apply),
        uf.conj().T @ matrix @ ui,
        atol=3e-14,
    )


def test_residue_and_charge_degeneracies():
    for x in (0.0, 5e-11, 0.5):
        p, r = ed._merge_lehmann(
            np.array([1.0, 1.0, -1.0]), np.array([x, 1 - x, 0]), 0.6
        )
        np.testing.assert_array_equal(p, [1.0])
        np.testing.assert_array_equal(r, [1.0])
    with pytest.raises(ValueError, match="every"):
        ed._merge_lehmann(np.array([1.0]), np.array([0.1]), 0.1)
    p, r = ed._merge_lehmann(
        np.array([0.0, 0.9e-9, 1.1e-9]), np.array([0.2, 0.2, 0.6]), 0.0
    )
    np.testing.assert_array_equal(p, [0.0, 1.1e-9])
    np.testing.assert_allclose(r, [0.4, 0.6])
    assert ed._grand_minima({17: -83.0, 18: -84.0, 16: -82.0 - 1e-13}, -1.0) == (
        17,
        18,
        16,
    )
    assert ed._grand_minima({17: -83.0, 18: -84.0, 16: -82.0 - 1e-8}, -1.0) == (16,)


def test_rotated_noninteracting_addition(monkeypatch):
    # Ten filled bath orbitals. The N=19 doublet adds either spin in orbital 0.
    original = ed._sector_eigh

    def rotated(h):
        e, v = original(h)
        if len(h) == 20:
            np.testing.assert_array_equal(e[:2], [-27.0, -27.0])
            v[:, :2] = v[:, :2] @ np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
        return e, v

    monkeypatch.setattr(ed, "_sector_eigh", rotated)
    eps = np.array([1.0, -1.0, -1.0, -1.0, -1.0])
    sol = ed.solve_ed(
        eps,
        np.full(5, -2.0),
        np.zeros(5),
        dict(F0=0.0, F2=0.0, F4=0.0),
        0.0,
        wtol=0.6,
        spins=(0, 1),
    )
    assert sol.tied_sectors == (18,)
    assert sol.n_d_imp == pytest.approx(8.0)
    np.testing.assert_allclose(sol.sigma_inf_s, 0.0, atol=1e-12)
    for (a, _), (p, r) in sol.poles_s.items():
        z = 0.3 + 0.1j
        np.testing.assert_allclose(
            (r / (z - p)).sum(), 1 / (z - eps[a]), atol=1e-12, rtol=0
        )
