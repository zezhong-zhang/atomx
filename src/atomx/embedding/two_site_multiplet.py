"""Two-site (Ni-O-Ni) charge-transfer cluster for L2,3 XAS: nonlocal screening by a correlated
neighbour.

Bit layout (spin orbital = 2 * cubic_orbital + spin):
  site A d   0..9    (core-excited site; same bits as charge_transfer_multiplet, so apply_dipole works)
  site A L  10..19   (Loewdin-orthogonalised ligand orbitals of A)
  2p core   20..25   (site A only)
  site B d  26..35   (correlated neighbour, always the initial configuration's integrals)
  site B L  36..45
Both d shells carry the full Slater Coulomb interaction, d SOC and the same double-counting
shift; the p-d core-valence terms act on site A only.  The one-body matrix comes from the
Wannier Hamiltonian (wannier_l23.two_site_one_body).  Hamiltonian blocks are built
vectorised over all determinants (numpy int64 bit arithmetic).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from atomx.embedding.charge_transfer_multiplet import (
    KB_EV,
    L23Result,
    apply_dipole,
    continued_fraction,
    core_soc_matrix,
    d_soc_matrix,
    lanczos_coefficients,
    pd_coulomb_terms,
    spin_diagonal,
)
from atomx.embedding.ed_dmft import coulomb_cubic, interaction_table

DA, LA, CORE, DB, LB = 0, 10, 20, 26, 36
NBITS = 46
SPATIAL = {"dA": DA, "LA": LA, "dB": DB, "LB": LB}     # 5 spatial orbitals each, in this order


@dataclass
class TwoSiteParameters:
    h1: np.ndarray                 # 20x20 spatial one-body over [dA, LA, dB, LB] (cubic order)
    F0dd_A: float
    F2dd_A: float
    F4dd_A: float
    F0dd_B: float
    F2dd_B: float
    F4dd_B: float
    zeta_d: float
    zeta_p: float = 0.0
    pd: dict | None = None         # site-A core-valence terms (2p5 block only)


def _one_body(par: TwoSiteParameters) -> np.ndarray:
    h = np.zeros((NBITS, NBITS), complex)
    offs = [DA, LA, DB, LB]
    for a, oa in enumerate(offs):
        for b, ob in enumerate(offs):
            blk = par.h1[5 * a:5 * a + 5, 5 * b:5 * b + 5]
            if np.any(np.abs(blk) > 1e-12):
                h[oa:oa + 10, ob:ob + 10] = spin_diagonal(blk)
    if par.zeta_d:
        for o in (DA, DB):
            h[o:o + 10, o:o + 10] += d_soc_matrix(par.zeta_d)
    if par.zeta_p:
        h[CORE:CORE + 6, CORE:CORE + 6] = core_soc_matrix(par.zeta_p)
    return h


def two_site_states(n_d0: int, n_core: int, max_ligand_holes: int, n_min: int | None = None) -> np.ndarray:
    """Determinants: A and B each hold >= n_min (default n_d0) d electrons, <= max_ligand_holes
    holes in the 20 ligand spin orbitals, n_core 2p electrons, electron number conserved.
    n_min = n_d0 - 1 admits the intersite d^(n-1) d^(n+1) (Mott-Hubbard) configurations."""
    n_min = n_d0 if n_min is None else n_min
    from itertools import combinations
    lig_bits = list(range(LA, LA + 10)) + list(range(LB, LB + 10))
    lig_full = sum(1 << b for b in lig_bits)
    cores = [sum(1 << (CORE + i) for i in c) for c in combinations(range(6), n_core)]
    dsets = {n: [sum(1 << i for i in c) for c in combinations(range(10), n)] for n in range(11)}
    out = []
    for k in range(max_ligand_holes + 1):
        n_tot = 2 * n_d0 + (6 - n_core) + k
        for nA in range(n_min, 11):
            nB = n_tot - nA
            if nB < n_min or nB > 10:
                continue
            for holes in combinations(lig_bits, k):
                lig = lig_full
                for hb in holes:
                    lig &= ~(1 << hb)
                for dA in dsets[nA]:
                    for dB in dsets[nB]:
                        base = dA | lig | (dB << DB)
                        out += [base | c for c in cores]
    return np.unique(np.array(out, dtype=np.int64))


def _popcount_below(S: np.ndarray, i: int) -> np.ndarray:
    return np.bitwise_count(S & np.int64((1 << i) - 1)).astype(np.int64)


def _op(S, sign, ops):
    """Apply a product of fermion operators right-to-left; ops = [(i, dagger), ...] in the order
    they act.  Returns (S', sign', ok-mask)."""
    ok = np.ones(S.shape, bool)
    for i, dag in ops:
        bit = (S >> i) & 1
        ok &= (bit == 0) if dag else (bit == 1)
        sign = sign * np.where(_popcount_below(S, i) % 2, -1, 1)
        S = S ^ np.int64(1 << i)
    return S, sign, ok


def build_block(states: np.ndarray, par: TwoSiteParameters) -> sp.csr_matrix:
    n = len(states)
    h = _one_body(par)
    rows, cols, vals = [np.arange(n)], [np.arange(n)], []
    diag = np.zeros(n)
    for i in range(NBITS):
        if abs(h[i, i]) > 1e-12:
            diag += h[i, i].real * ((states >> i) & 1)
    vals.append(diag.astype(complex))

    def add(S2, amp, ok, src):
        S2, amp, src = S2[ok], amp[ok], src[ok]
        pos = np.searchsorted(states, S2)
        pos = np.minimum(pos, n - 1)
        hit = states[pos] == S2
        rows.append(pos[hit])
        cols.append(src[hit])
        vals.append(amp[hit])

    idx = np.arange(n)
    one = np.ones(n, np.int64)
    for i in range(NBITS):
        for j in range(NBITS):
            if i != j and abs(h[i, j]) > 1e-12:
                S2, sg, ok = _op(states, one, [(j, False), (i, True)])
                add(S2, h[i, j] * sg, ok, idx)
    # d-shell Coulomb on A and B (table keyed by the 10-bit shell occupation)
    for off, F in ((DA, (par.F0dd_A, par.F2dd_A, par.F4dd_A)), (DB, (par.F0dd_B, par.F2dd_B, par.F4dd_B))):
        table = interaction_table(coulomb_cubic({"F0": F[0], "F2": F[1], "F4": F[2]}))
        occ = (states >> off) & 1023
        rest = states & ~np.int64(1023 << off)
        for d in np.unique(occ):
            sel = np.nonzero(occ == d)[0]
            for d2, amp in table[int(d)]:
                S2 = rest[sel] | np.int64(d2 << off)
                add(S2, np.full(len(sel), amp, complex), np.ones(len(sel), bool), sel)
    if par.pd:
        for i, j, k, l, v in pd_coulomb_terms(**par.pd):       # c+_i c+_j c_l c_k
            S2, sg, ok = _op(states, one, [(k, False), (l, False), (j, True), (i, True)])
            add(S2, v * sg, ok, idx)
    H = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    return (H + H.getH()) * 0.5


@dataclass
class TwoSiteLanczos:
    ground_energies_eV: np.ndarray
    ground_weights: np.ndarray
    chains: list                    # (weight, e0, a, b, norm) per ground state and dipole q
    dims: tuple

    def spectrum(self, omega_eV, gamma_l3_eV, gamma_l2_eV, l3_l2_split_eV):
        gam = np.where(omega_eV < l3_l2_split_eV, gamma_l3_eV, gamma_l2_eV)
        out = np.zeros_like(omega_eV, dtype=float)
        for wt, e0, a, b, nrm in self.chains:
            out += wt * (-continued_fraction(omega_eV + e0 + 0.5j * gam, a, b, nrm).imag / math.pi)
        return out


def two_site_lanczos(n_d: int, initial: TwoSiteParameters, final: TwoSiteParameters, *, max_ligand_holes: int = 2,
                     temperature_K: float = 300.0, n_ground: int = 16, n_lanczos: int = 300,
                     boltzmann_cut: float = 1e-3) -> TwoSiteLanczos:
    st_i = two_site_states(n_d, 6, max_ligand_holes)
    st_f = two_site_states(n_d, 5, max_ligand_holes)
    Hi, Hf = build_block(st_i, initial), build_block(st_f, final)
    Eg, Vg = spla.eigsh(Hi, k=min(n_ground, Hi.shape[0] - 2), which="SA")
    o = np.argsort(Eg)
    Eg, Vg = Eg[o], Vg[:, o]
    w = np.exp(-(Eg - Eg[0]) / (KB_EV * max(temperature_K, 1e-6)))
    keep = w / w.sum() > boltzmann_cut
    Eg, Vg, w = Eg[keep], Vg[:, keep], w[keep] / w[keep].sum()
    sti, stf = [int(x) for x in st_i], [int(x) for x in st_f]
    chains = []
    for e0, vec, wt in zip(Eg, Vg.T, w, strict=True):
        for q in (-1, 0, 1):
            a, b, nrm = lanczos_coefficients(Hf, apply_dipole(vec, sti, stf, q), n_lanczos)
            if nrm:
                chains.append((wt, e0, a, b, nrm))
    return TwoSiteLanczos(Eg, w, chains, (len(st_i), len(st_f)))


def two_site_spectrum(n_d: int, initial: TwoSiteParameters, final: TwoSiteParameters, *, max_ligand_holes: int = 2,
                      omega_eV: np.ndarray, gamma_l3_eV: float, gamma_l2_eV: float, l3_l2_split_eV: float,
                      temperature_K: float = 300.0, n_ground: int = 16, n_lanczos: int = 300,
                      boltzmann_cut: float = 1e-3) -> L23Result:
    st_i = two_site_states(n_d, 6, max_ligand_holes)
    st_f = two_site_states(n_d, 5, max_ligand_holes)
    Hi, Hf = build_block(st_i, initial), build_block(st_f, final)
    Eg, Vg = spla.eigsh(Hi, k=min(n_ground, Hi.shape[0] - 2), which="SA")
    o = np.argsort(Eg)
    Eg, Vg = Eg[o], Vg[:, o]
    w = np.exp(-(Eg - Eg[0]) / (KB_EV * max(temperature_K, 1e-6)))
    keep = w / w.sum() > boltzmann_cut
    Eg, Vg, w = Eg[keep], Vg[:, keep], w[keep] / w[keep].sum()
    gam = np.where(omega_eV < l3_l2_split_eV, gamma_l3_eV, gamma_l2_eV)
    spec = np.zeros_like(omega_eV, dtype=float)
    srule = 0.0
    sti, stf = [int(x) for x in st_i], [int(x) for x in st_f]
    for e0, vec, wt in zip(Eg, Vg.T, w, strict=True):
        for q in (-1, 0, 1):
            t = apply_dipole(vec, sti, stf, q)
            a, b, nrm = lanczos_coefficients(Hf, t, n_lanczos)
            srule += wt * nrm
            if nrm:
                spec += wt * (-continued_fraction(omega_eV + e0 + 0.5j * gam, a, b, nrm).imag / math.pi)
    return L23Result(omega_eV=omega_eV, spectrum=spec, ground_energies_eV=Eg, ground_weights=w,
                     dims=(len(st_i), len(st_f)), sum_rule=srule)


__all__ = ["TwoSiteParameters", "two_site_states", "build_block", "two_site_spectrum", "two_site_lanczos",
           "TwoSiteLanczos"]
