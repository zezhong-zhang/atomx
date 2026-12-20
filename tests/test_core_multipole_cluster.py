"""Anchors for embedding.core_multipole_cluster (MP2: K pre-edge E1/E2 cluster).

K1  free-ion d^2 terms from d_coulomb_terms: 3F, 3P, 1G, 1D, 1S at the
    Condon-Shortley values with degeneracies 21, 9, 9, 5, 1.
K2  d^1 crystal field: O_h puts e above t2 by |10Dq|, T_d the reverse.
K3  T_d p-d mixing couples only d(t2) with 4p (e orbitals stay pure).
K4  time reversal: the XAS E1-E2 cross term vanishes after summing each
    degenerate intermediate group and the ground manifold, even in T_d.
K5  O_h parity: amplitudes with one E1 and one E2 photon reach only
    odd-parity finals (d^{N-1}4p), E2E2/E1E1 only even ones, so they never
    interfere in any |A_f|^2; in T_d they do.
"""
import itertools
import math

import numpy as np
import pytest

from atomx.embedding import core_multipole_cluster as cm
from atomx.embedding import retarded_photon as rp
from atomx.potentials.thomas_fermi import thomas_fermi_potential


def test_K1_free_ion_d2_terms():
    F2, F4 = 9.8, 6.1
    st = sorted(sum(1 << i for i in c) for c in itertools.combinations(range(2, 12), 2))
    E = np.linalg.eigvalsh(cm.two_body_matrix(st, cm.d_coulomb_terms(F2, F4)))
    f2, f4 = F2 / 49, F4 / 441
    ref = {"3F": (-8 * f2 - 9 * f4, 21), "3P": (7 * f2 - 84 * f4, 9),
           "1G": (4 * f2 + f4, 9), "1D": (-3 * f2 + 36 * f4, 5), "1S": (14 * f2 + 126 * f4, 1)}
    for e, deg in ref.values():
        assert np.sum(np.abs(E - e) < 1e-10) == deg
    assert len(E) == 45


@pytest.mark.parametrize("sym,tendq", [("Oh", -1.2), ("Td", 0.5)])
def test_K2_crystal_field_ordering(sym, tendq):
    c = cm.KEdgeCluster(n_d=1, F2=0, F4=0, zeta_d=0, tendq=tendq, symmetry=sym)
    h = c._h_one(False)[2:12, 2:12]
    e = np.linalg.eigvalsh(h)
    lo, hi = (e[:6], e[6:]) if tendq < 0 else (e[:4], e[4:])
    assert np.ptp(lo) < 1e-12 and np.ptp(hi) < 1e-12
    assert hi[0] - lo[0] == pytest.approx(abs(tendq), abs=1e-12)
    assert 4 * (e[:4].mean() if tendq > 0 else e[6:].mean()) + 6 * (
        e[4:].mean() if tendq > 0 else e[:6].mean()) == pytest.approx(0, abs=1e-12)


def test_K3_td_mixing_only_t2():
    c = cm.KEdgeCluster(n_d=1, F2=0, F4=0, zeta_d=0, tendq=0.5, v_pd=0.7)
    h = c._h_one(False)
    U = cm._real_d()
    hdp = np.array([[h[cm.so_index("d", m1, 0), cm.so_index("p", m2, 0)] for m2 in (-1, 0, 1)]
                    for m1 in range(-2, 3)])
    s2 = 1 / math.sqrt(2)
    Up = np.array([[s2, 1j * s2, 0], [0, 0, 1], [-s2, 1j * s2, 0]])  # columns px, py, pz
    real = U.conj().T @ hdp @ Up  # rows z2, xz, yz, x2-y2, xy
    assert np.abs(real[[0, 3]]).max() < 1e-12          # e orbitals uncoupled
    ref = np.zeros((3, 3))
    ref[0, 1] = ref[1, 0] = ref[2, 2] = 0.7            # xz-py, yz-px, xy-pz
    assert np.abs(np.abs(real[[1, 2, 4]]) - ref).max() < 1e-12


@pytest.fixture(scope="module")
def orbitals():
    grid = rp.log_grid(1e-7, 60.0, 6000)
    V = thomas_fermi_potential(29, 27.0, grid.r)
    s = rp.solve_central(V, grid, 0, 1)[0]
    d = rp.solve_central(V, grid, 2, 1)[0]
    p = rp.solve_central(V, grid, 1, 3)[2]
    return s, d, p, rp.photon_wavenumber_au(8979.0)


def _geom(k, th=0.37, ph=0.81, chi=0.3):
    kh = np.array([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)])
    e1 = np.cross(kh, [0, 0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(kh, e1)
    return k * kh, math.cos(chi) * e1 + math.sin(chi) * e2


def _groups(E, tol=1e-8):
    out, cur = [], [0]
    for i in range(1, len(E)):
        if E[i] - E[cur[-1]] < tol:
            cur.append(i)
        else:
            out.append(cur)
            cur = [i]
    out.append(cur)
    return out


def test_K4_xas_e1_e2_cross_term_vanishes(orbitals):
    s, d, p, k = orbitals
    c = cm.KEdgeCluster(n_d=9, tendq=0.5, v_pd=0.6, zeta_d=0.1, delta_p_core=2.0)
    kv, eps = _geom(k)
    td, _ = cm.photon_one_body(d, p, s, kv, eps, 1, shells=("d",))
    tp, _ = cm.photon_one_body(d, p, s, kv, eps, 1, shells=("p",))
    T2, T1 = c.transition(td), c.transition(tp)
    g = c.ground_manifold()
    _, Ei, _ = c.hamiltonian(True)
    worst, scale = 0.0, 0.0
    for G in _groups(Ei):
        cross = 2 * np.real(np.sum(np.conj(T1[np.ix_(G, g)]) * T2[np.ix_(G, g)]))
        scale = max(scale, np.sum(np.abs(T1[np.ix_(G, g)]) * np.abs(T2[np.ix_(G, g)])))
        worst = max(worst, abs(cross))
    assert scale > 1e-6       # both channels reach common intermediates
    assert worst < 1e-10 * scale


@pytest.mark.parametrize("sym,v", [("Oh", 0.0), ("Td", 0.6)])
def test_K5_mixed_parity_rixs(orbitals, sym, v):
    s, d, p, k = orbitals
    c = cm.KEdgeCluster(n_d=9, tendq=-1.0 if sym == "Oh" else 0.5, v_pd=v, zeta_d=0.1,
                        delta_p_core=2.0, symmetry=sym)
    kin, ein = _geom(k)
    kout, eout = _geom(k, th=1.6, ph=0.2, chi=1.1)
    T = {}
    for lab, sh in (("E2", ("d",)), ("E1", ("p",))):
        T[("in", lab)] = c.transition(cm.photon_one_body(d, p, s, kin, ein, 1, shells=sh)[0])
        T[("out", lab)] = c.transition(cm.photon_one_body(d, p, s, kout, eout, 1, shells=sh)[0])
    g = c.ground_manifold()[0]
    _, Ei, _ = c.hamiltonian(True)
    _, Eg, _ = c.hamiltonian(False)
    w = Ei[0] - Eg[0]
    A = {(a, b): cm.kh_amplitudes(c, T[("in", a)], T[("out", b)], w, 1.4, g)
         for a in ("E1", "E2") for b in ("E1", "E2")}
    pure = A[("E2", "E2")] + A[("E1", "E1")]
    mixed = A[("E1", "E2")] + A[("E2", "E1")]
    cross = np.abs(2 * np.real(np.conj(pure) * mixed))   # per final state
    scale = np.abs(pure).max() * np.abs(mixed).max()
    assert scale > 0
    if sym == "Oh":
        assert cross.max() < 1e-10 * scale
    else:
        assert cross.max() > 1e-4 * scale
