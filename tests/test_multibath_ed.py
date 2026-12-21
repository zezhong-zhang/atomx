"""atomx.embedding.multibath_ed: nb = 1 reproduces ed_dmft.solve_ed; nb > 1 bath-pole cancellation
is exact for a d8 impurity with an occupied ligand bath; pole compression conserves moments."""
from __future__ import annotations

import numpy as np

from atomx.embedding import ed_dmft as ed
from atomx.embedding import multibath_ed as mb
from atomx.embedding.dmft import slater_from_UJ

MU = 0.0
EB = np.array([[-4.6, -4.5], [-5.2, -5.2], [-5.2, -5.2], [-4.6, -4.5], [-5.2, -5.2]])
VB = np.array([[2.2, 2.25], [1.2, 1.2], [1.2, 1.2], [2.2, 2.25], [1.2, 1.2]])


def _eps():
    eps = MU - 60.0 + np.array([0.4, 0.0, 0.0, 0.4, 0.0])
    return np.stack([eps - 0.05, eps + 0.05], 1)


def _sigma(sol, z):
    return {k: sol.sigma_inf_s[k] + (R[None] / (z[:, None] - zz[None])).sum(1) for k, (zz, R) in sol.sigma_poles_s.items()}


def test_single_bath_reproduces_solve_ed():
    sl = slater_from_UJ(8.0, 1.0)
    old = ed.solve_ed(_eps(), EB, VB, sl, MU, spins=(0, 1))
    new = mb.solve_multibath(_eps(), EB[None], VB[None], sl, MU, sigma_bin=0)
    assert new.N0 == old.N0
    assert abs(new.E0 - old.E0) < 1e-10
    assert abs(new.moment - old.moment) < 1e-8
    z = MU + np.linspace(-15, 15, 301) + 0.15j
    so, sn = _sigma(old, z), _sigma(new, z)
    for a in range(5):
        for s in (0, 1):
            assert np.abs(so[(a, s)] - sn[(a, s)]).max() < 1e-6 * np.abs(so[(a, s)]).max()


def test_multibath_cancellation_and_compression():
    sl = slater_from_UJ(8.0, 1.0)
    nb = 2
    eb = EB[None] + np.array([-0.8, 0.8])[:, None, None]
    vb = np.repeat(VB[None] / np.sqrt(nb), nb, 0)
    sol = mb.solve_multibath(_eps(), eb, vb, sl, MU, sigma_bin=0)
    assert 10 * nb + 8 == sol.N0
    assert sol.cancel_err < 1e-6
    z, R = sol.sigma_poles_s[(0, 0)]
    zc, Rc = mb.compress_poles(z, np.clip(R, 0, None), 0.02, mu=MU)
    assert len(zc) <= len(z)
    assert abs(Rc.sum() - np.clip(R, 0, None).sum()) < 1e-10
    assert abs((Rc * zc).sum() - (np.clip(R, 0, None) * z).sum()) < 1e-8


def test_project_bath_multi_reduces_to_single():
    poles = np.array([-6.0, -4.0, -2.5])
    wts = np.array([[1.0, 2.0, 0.5]] * 5)

    def delta(zz):
        return (wts[:, :, None] / (zz[None, None, :] - poles[None, :, None])).sum(1)

    e1, v1, c1 = ed.project_bath(delta, 0.0)
    e, v, c = mb.project_bath_multi(delta, 0.0, 1)
    assert np.allclose(e[0], e1) and np.allclose(v[0], v1) and np.allclose(c, c1)
    e3, v3, c3 = mb.project_bath_multi(delta, 0.0, 3)
    assert np.allclose((v3 ** 2).sum(0), v1 ** 2)                 # total weight conserved
    assert np.allclose((v3 ** 2 * e3).sum(0) / (v3 ** 2).sum(0), e1)   # and its centroid


def test_contour_lattice_matches_extended_hamiltonian():
    """ContourLattice (G on complex z, contour occupations) == extended-Hamiltonian diagonalisation."""
    from types import SimpleNamespace

    rng = np.random.default_rng(3)
    n, nk1 = 12, 2
    ks = np.stack(np.meshgrid(*[np.arange(nk1) / nk1] * 3, indexing="ij"), -1).reshape(-1, 3)
    R = [np.array(v) for v in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
    T = [rng.normal(size=(n, n)) * 0.3 for _ in R]
    H0 = rng.normal(size=(n, n))
    H0 = H0 + H0.T + np.diag(np.linspace(-6, 4, n))
    Hl = np.array([H0 + sum(np.exp(2j * np.pi * k @ r) * t + np.exp(-2j * np.pi * k @ r) * t.T for r, t in zip(R, T, strict=True))
                   for k in ks])
    Q, _ = np.linalg.qr(rng.normal(size=(n, 10)))
    WA, WB = Q[:, :5], Q[:, 5:]
    poles = {(a, s): (np.array([-8.0 + a, 5.0 + 0.3 * s]), np.array([0.4, 0.6 + 0.1 * a])) for a in range(5) for s in (0, 1)}
    sol = SimpleNamespace(sigma_inf_s=rng.normal(size=(5, 2)), sigma_poles_s=poles)
    edc = 0.5
    lat = mb.ContourLattice(Hl, WA, WB, sol, edc)
    z = np.linspace(-6, 6, 41) + 0.2j
    for s in (0, 1):
        E, wph, pA = mb._lattice_projections(Hl, WA, WB, sol, s, edc)
        tr, gA = lat.traces(z, s)
        g_ref = np.einsum("kan,knz->az", pA, 1 / (z[None, None] - E[:, :, None])) / len(Hl)
        t_ref = np.einsum("kn,knz->z", wph, 1 / (z[None, None] - E[:, :, None])) / len(Hl)
        assert np.abs(gA - g_ref).max() < 1e-10 and np.abs(tr - t_ref).max() < 1e-10
    Es = [mb._lattice_projections(Hl, WA, WB, sol, s, edc) for s in (0, 1)]
    allE = np.sort(np.concatenate([e[0].ravel() for e in Es]))
    gaps = np.diff(allE)
    i = int(np.argmax(gaps[len(gaps) // 4: 3 * len(gaps) // 4])) + len(gaps) // 4
    x = 0.5 * (allE[i] + allE[i + 1])
    n_ref = sum(float((w * (x > E)).sum()) for E, w, _ in Es) / len(Hl)
    N, _ = lat.occupation(x, allE[0] - 5.0, 400)
    assert abs(N - n_ref) < 1e-6
