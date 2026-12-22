"""Solid-state (band-delocalisation) widths of L2,3 final states: feasibility scan for rutile TiO2.

In the 2p5 3d^(n+1) final state the photo-excited d electron can hop away into the lattice d band.
Golden rule with the DFT hybridisation function of one Ti d shell embedded in the d-only Wannier
lattice (Delta(w) = w - h_loc - G_loc(w)^-1):

    Gamma_i = 2 sum_{j,m,m'} <i|c+_m|j> (-Im Delta_mm'(e_ij)) <j|c_m'|i>,  e_ij = E_i - E_j - E_shift

j runs over the 2p5 3d^n states (for Ti4+: the bare core hole).  E_shift places the localised
(excitonic) electron relative to the band: E_shift = U_pd_eff, the extra core-hole binding of the
localised electron, unknown here and scanned (a first-principles value needs a Z+1 supercell).
The scan is a mechanism test, not a fit: the r reported for each E_shift is diagnostic.
"""

from __future__ import annotations

import json

import fp_xas_atomx as F
import fp_xas_auger_widths as A
import fp_xas_score as S
import numpy as np

from atomx.embedding import charge_transfer_multiplet as ai
from atomx.embedding.wannier_l23 import mp_grid, projected_wannier


def hybridisation(name="rutile-TiO2", kgrid=(12, 12, 12), eta=0.05, omega=None):
    s = F.SYSTEMS[name]
    wm = projected_wannier(s["run"], tm=s["tm"], with_oxygen=False)
    tm0 = [a for a, _, t, _ in wm.labels if t == "d"][0]
    d = [i for i, (a, _, t, _) in enumerate(wm.labels) if a == tm0 and t == "d"]
    ks = mp_grid(kgrid)
    Rs = list(wm.HR)
    Hk = np.einsum("kr,rij->kij", np.exp(2j * np.pi * ks @ np.array(Rs, float).T), np.stack([wm.HR[R] for R in Rs]))
    Hk = 0.5 * (Hk + Hk.conj().transpose(0, 2, 1))
    E, V = np.linalg.eigh(Hk)
    h_loc = wm.HR[(0, 0, 0)][np.ix_(d, d)]
    eps_bar = float(np.trace(h_loc).real / 5)
    if omega is None:
        omega = np.arange(E.min() - 2, E.max() + 2, 0.01)
    Vd = V[:, d, :]
    Delta = np.zeros((len(omega), 5, 5), complex)
    for n, w in enumerate(omega):
        G = np.einsum("kin,kn,kjn->ij", Vd, 1.0 / (w + 1j * eta - E), Vd.conj(), optimize=True) / len(ks)
        Delta[n] = (w + 1j * eta) * np.eye(5) - h_loc - np.linalg.inv(G)
    return omega - eps_bar, Delta, dict(band_min=float(E.min() - eps_bar), band_max=float(E.max() - eps_bar))


def band_widths(bf, st_f, Ef, Vf, omega_rel, Delta, E_shift):
    """Gamma per final eigenstate (eV FWHM); bf the 2p5 block, st_f its states."""
    # 2p5 3d^n space reachable by one d annihilation
    st_j = sorted({int(t) for s in st_f for m in range(10) for t in [ai._apply_c(int(s), m)[0]] if t is not None})
    idx = {s: n for n, s in enumerate(st_j)}
    Ej, Vj = np.linalg.eigh(ai.build_block(np.array(st_j, dtype=np.int64), bf).toarray())
    # C[m][j_basis, i_basis] = <j|c_m|i>
    C = []
    for m in range(10):
        M = np.zeros((len(st_j), len(st_f)))
        for n, s in enumerate(st_f):
            t, g = ai._apply_c(int(s), m)
            if t is not None:
                M[idx[t], n] = g
        C.append(Vj.T.conj() @ M @ Vf)
    ImD = -np.imag(Delta)                                   # (w, 5, 5) orbital, spin-diagonal
    Gam = np.zeros(len(Ef))
    for i in range(len(Ef)):
        e = Ef[i] - Ej - E_shift                           # electron energy rel. band centre
        for j in range(len(Ej)):
            if e[j] < omega_rel[0] or e[j] > omega_rel[-1]:
                continue
            k = int(np.clip(np.searchsorted(omega_rel, e[j]), 0, len(omega_rel) - 1))
            for sp in (0, 1):
                a = np.array([C[2 * mm + sp][j, i] for mm in range(5)])
                Gam[i] += 2 * np.real(a.conj() @ ImD[k] @ a)
    return Gam


def main():
    name = "rutile-TiO2"
    om, D, band = hybridisation(name)
    bi, bf, st_i, st_f = A.fp_aci_blocks(name)
    Ef, Vf = np.linalg.eigh(ai.build_block(st_f, bf).toarray())
    Gs, _ = A.relaxed_gammas_ion("Ti4+", st_f)
    Gauger = sum(Gs.values())
    # reference: the lowest final state's raw electron energy E_f0 - E_j0 (block conventions);
    # x = position of the lowest (L3 threshold) excitonic level relative to the band bottom
    st_j = sorted({int(t) for s in st_f for m in range(10) for t in [ai._apply_c(int(s), m)[0]] if t is not None})
    Ej0 = np.linalg.eigvalsh(ai.build_block(np.array(st_j, dtype=np.int64), bf).toarray())[0]
    raw0 = Ef[0] - Ej0
    out = dict(band=band, raw0=float(raw0), scan={})
    print("band (rel. centre)", band, "raw0", raw0)
    for x in np.arange(-4.0, 1.01, 0.5):           # x < 0: threshold exciton bound below the band bottom
        Es = raw0 - (band["band_min"] + x)
        Gb = band_widths(bf, st_f, Ef, Vf, om, D, Es)
        Gop = Gauger + Vf @ np.diag(Gb) @ Vf.conj().T
        o, mu, g = A.level_spectrum(bi, bf, st_i, st_f, Gop)
        sc = S.score(name, o, mu)
        out["scan"][f"{x:.1f}"] = dict(r=sc["pearson_r"], Gamma_L3=g["L3"], Gamma_L2=g["L2"])
        print(f"x {x:4.1f}  r {sc['pearson_r']:.4f}  <G>_L3 {g['L3']:.3f}  <G>_L2 {g['L2']:.3f}", flush=True)
    (F.OUT / "band_widths_tio2_scan.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
