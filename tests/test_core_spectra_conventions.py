"""Angular-convention anchors for core_spectra (C6-C10, 2026-12-21).

Four convention bugs made the L2,3 branching ratio of every partly filled 3d
shell wrong while the original anchors C1-C5 still passed (they probe d^0, a
closed shell or line positions, where the errors cancel by sum rules):

C6  2p spin-orbit in the core bit order (m+1)+3s: [l.s, j_z] = 0, and a single
    hole in ANY cubic d orbital gives the statistical BR = 2/3 (was 0.50-0.83).
C7  p-d Coulomb (F2, G1, G3) gives a Hermitian many-body H (direct term lost
    q conservation: |H - H^+| ~ 0.7 F2pd).
C8  dipole lands on CUBIC d bits: z-polarised light (q = 0) cannot reach
    dx2-y2 or dxy (was writing spherical md onto cubic bits).
C9  one-hole d^9 with 3d SOC in an Oh field: BR equals an independent
    spherical-basis derivation (textbook Oh CF, Wigner 3j Gaunt + Clebsch-Gordan).
    Pins the cubic phase convention of the dipole against the d SOC.
C10 p^5 d^1 exchange: (a) the configuration-average energy with G^k only is
    5 x (-G1/15 - 3 G3/70) (Slater-Condon average per p-d pair, five pairs),
    and (b) exchange splits off only the singlet ^1L with L = k -- (b) needs
    the opposite-spin exchange processes, which were dropped.
"""

import math

import numpy as np
import pytest

from atomx.angular.wigner import wigner_3j
from atomx.embedding import core_spectra as cs
from atomx.embedding.ed_dmft import coulomb_cubic, interaction_table

NAMES = ["dz2", "dxz", "dyz", "dx2y2", "dxy"]
TABLE0 = interaction_table(coulomb_cubic({"F0": 0.0, "F2": 0.0, "F4": 0.0}))
EMPTY = (np.zeros((0, 2)), np.zeros((0, 2)), [])


def _sector(n_el, eps5, Wpd, zeta_p, zeta_d=0.0, table=TABLE0, window=(5, 6)):
    st, H = cs.build_core_sector_mb(n_el, eps5, *EMPTY, table, Wpd, zeta_p=zeta_p,
                                    zeta_d=zeta_d, eps_p=0.0, core_window=window,
                                    subtract_core_mf=False)
    return st, H


def _br_from_ground_manifold(st, H, split_at):
    """L3 fraction of the isotropic dipole intensity from the (degenerate)
    p^6 ground manifold; final states classified by E_f - E_g < split_at."""
    E, V = np.linalg.eigh(H)
    ns = cs.ND
    t = cs.dipole_tensor_mb(ns)
    nc = np.array([bin(s >> ns).count("1") for s in st])
    p6 = np.where((np.abs(V[nc == 6, :]) ** 2).sum(0) > 0.5)[0]
    man = p6[E[p6] - E[p6].min() < 1e-8]
    i3 = i2 = 0.0
    for q in (-1, 0, 1):
        O = cs._one_body_matrix(E, V, st, [(d, p, v) for (d, p, qq), v in t.items() if qq == q])
        for g in man:
            a = np.abs(O[:, g]) ** 2
            w = E - E[g]
            i3 += a[w < split_at].sum()
            i2 += a[w >= split_at].sum()
    return i3 / (i3 + i2)


# ------------------------------------------------------------------ C6
def test_C6a_core_soc_commutes_with_jz():
    soc = cs.core_soc_matrix(1.0)
    jz = np.diag([m + (0.5 if s == 0 else -0.5) for s in (0, 1) for m in (-1, 0, 1)])
    assert np.abs(soc @ jz - jz @ soc).max() < 1e-12
    ev = np.sort(np.linalg.eigvalsh(soc))
    assert np.allclose(ev, [-1, -1, 0.5, 0.5, 0.5, 0.5])  # j=1/2: -zeta, j=3/2: +zeta/2


@pytest.mark.parametrize("a", range(5))
def test_C6b_single_hole_statistical_br(a):
    eps = np.zeros(5)
    eps[a] = 5.0  # the d^9 hole sits in cubic orbital a
    st, H = _sector(15, eps, {}, zeta_p=10.0)
    # w = (d level filled, +5) - (2p level emptied): L3 (+zeta/2 = +5) -> 0, L2 (-zeta) -> 15
    br = _br_from_ground_manifold(st, H, split_at=7.5)
    assert br == pytest.approx(2.0 / 3.0, abs=1e-10), f"hole in {NAMES[a]}"


# ------------------------------------------------------------------ C7
@pytest.mark.parametrize("pd", [
    {"F0pd": 0.0, "F2pd": 1.0, "G1pd": 0.0, "G3pd": 0.0},
    {"F0pd": 0.0, "F2pd": 0.0, "G1pd": 1.0, "G3pd": 0.0},
    {"F0pd": 0.0, "F2pd": 0.0, "G1pd": 0.0, "G3pd": 1.0},
])
def test_C7_pd_coulomb_hermitian(pd):
    table = interaction_table(coulomb_cubic({"F0": 0.0, "F2": 10.0, "F4": 6.0}))
    st, H = _sector(8 + 6, np.zeros(5), cs.pd_coulomb(pd), zeta_p=5.0, table=table)
    assert np.abs(H - H.conj().T).max() < 1e-12


# ------------------------------------------------------------------ C8
def test_C8_z_polarised_dipole_selection_in_cubic_basis():
    t = cs.dipole_tensor()
    w = {NAMES[a]: sum(abs(v) ** 2 for (d, p, q), v in t.items() if q == 0 and d // 2 == a)
         for a in range(5)}
    assert w["dx2y2"] < 1e-14 and w["dxy"] < 1e-14
    assert w["dz2"] > 0.5 and w["dxz"] > 0.3 and w["dyz"] > 0.3
    # isotropic weight per cubic orbital is orbital independent (reduced matrix element)
    tot = [sum(abs(v) ** 2 for (d, p, q), v in t.items() if d // 2 == a) for a in range(5)]
    assert np.allclose(tot, tot[0])


# ------------------------------------------------------------------ C9
def _gaunt_c1(md, q, mp):
    """<2 md|C^1_q|1 mp> (Condon-Shortley), from Wigner 3j."""
    return ((-1) ** md * math.sqrt(5 * 3)
            * wigner_3j(4, 2, 2, 0, 0, 0) * wigner_3j(4, 2, 2, -2 * md, 2 * q, 2 * mp))


def _cg_half(mp, s2, j2, mj2):
    """<1 mp, 1/2 s2/2 | j2/2 mj2/2> from Wigner 3j."""
    return ((-1) ** ((2 - 1 + mj2) // 2) * math.sqrt(j2 + 1)
            * wigner_3j(2, 1, j2, 2 * mp, s2, -mj2))


def _one_hole_br_truth(dq, zeta):
    """Spherical basis (m, s), textbook Oh CF (4-fold z): diag 6/-4/Dq for
    |m| = 0/1/2 and <2|V|-2> = 5 Dq; zeta l.s with l+s- + l-s+ ladders.
    The hole occupies the highest electron level; BR = I(j=3/2)/I."""
    basis = [(m, s) for m in range(-2, 3) for s in (1, -1)]
    ix = {b: i for i, b in enumerate(basis)}
    h = np.zeros((10, 10), complex)
    cf = {0: 6, 1: -4, -1: -4, 2: 1, -2: 1}
    for (m, s), i in ix.items():
        h[i, i] += cf[m] * dq + zeta * m * s / 2
        if abs(m) == 2:
            h[ix[(-m, s)], i] += 5 * dq
        if s == 1 and m + 1 <= 2:
            h[ix[(m + 1, -1)], i] += zeta / 2 * math.sqrt(6 - m * (m + 1))
        if s == -1 and m - 1 >= -2:
            h[ix[(m - 1, 1)], i] += zeta / 2 * math.sqrt(6 - m * (m - 1))
    e, v = np.linalg.eigh(h)
    top = np.where(e > e.max() - 1e-9)[0]
    inten = {}
    for j2 in (3, 1):
        tot = 0.0
        for mj2 in range(-j2, j2 + 1, 2):
            for col in top:
                for q in (-1, 0, 1):
                    amp = 0j
                    for mp in (-1, 0, 1):
                        for s2 in (1, -1):
                            if 2 * mp + s2 != mj2:
                                continue
                            md = mp + q
                            if abs(md) > 2:
                                continue
                            amp += (np.conj(v[ix[(md, s2)], col]) * _gaunt_c1(md, q, mp)
                                    * _cg_half(mp, s2, j2, mj2))
                    tot += abs(amp) ** 2 / len(top)
        inten[j2] = tot
    return inten[3] / (inten[3] + inten[1])


@pytest.mark.parametrize("zeta", [0.0, 0.1, 0.175, 0.3])
def test_C9_one_hole_d9_br_matches_independent_derivation(zeta):
    dq = 0.15
    eps = np.array([0.6, -0.4, -0.4, 0.6, -0.4]) * 10 * dq
    st, H = _sector(15, eps, {}, zeta_p=12.0, zeta_d=zeta)
    br = _br_from_ground_manifold(st, H, split_at=4.0)
    truth = _one_hole_br_truth(dq, zeta)
    assert br == pytest.approx(truth, abs=1e-8)
    if zeta > 0:
        assert br > 2.0 / 3.0  # eg hole + d SOC enhances L3 (van der Laan)


# ------------------------------------------------------------------ C10
@pytest.mark.parametrize("G1,G3", [(1.0, 0.0), (0.0, 1.0), (4.1, 2.35)])
def test_C10_p5d1_exchange_average_energy(G1, G3):
    pd = {"F0pd": 0.0, "F2pd": 0.0, "G1pd": G1, "G3pd": G3}
    st, H = _sector(6, np.zeros(5), cs.pd_coulomb(pd), zeta_p=0.0, window=(5, 5))
    ev = np.linalg.eigvalsh(H)
    assert len(ev) == 60
    assert ev.mean() == pytest.approx(5.0 * (-G1 / 15.0 - 3.0 * G3 / 70.0), abs=1e-10)


@pytest.mark.parametrize("k,L_deg", [(1, 3), (3, 7)])
def test_C10b_particle_hole_exchange_only_in_singlet_L_eq_k(k, L_deg):
    """p^5 d^1 with a single G^k and nothing else: particle-hole exchange acts
    only in the singlet channel with L = k, so the 60 states split into one
    (2L+1)-fold singlet ^1L above 60 - (2L+1) degenerate states.  The trace
    (C10) is blind to the dropped opposite-spin terms; this spectrum is not
    (same-spin-only exchange gave 54+6 / 46+14)."""
    pd = {"F0pd": 0.0, "F2pd": 0.0, "G1pd": 0.0, "G3pd": 0.0}
    pd[f"G{k}pd"] = 1.0
    st, H = _sector(6, np.zeros(5), cs.pd_coulomb(pd), zeta_p=0.0, window=(5, 5))
    ev = np.round(np.linalg.eigvalsh(H), 8)
    levels, counts = np.unique(ev, return_counts=True)
    assert len(levels) == 2
    assert counts[1] == L_deg and counts[0] == 60 - L_deg  # singlet ^1L on top
