"""atomx first-principles L2,3 XAS for TiO2, Fe2O3, NiO, CuO, scored against NIMS BL-11 PEY data.

Predeclared models (nothing is fitted to the experimental spectra):

FP-A   ligand-field multiplet: d-only projected-Wannier crystal field (PBE, ABACUS) +
       Dirac-Fock atomic integrals of 2p6 3d^n / 2p5 3d^(n+1), kappa = 1 (bare DF).
FP-A80 identical, with every multipole Coulomb integral scaled by 0.80 -- the customary
       empirical reduction (Cowan; de Groot); reported as a reference, not as a fit.
FP-B   charge-transfer multiplet (MLFT): p-d projected Wannier, symmetry-adapted
       ligand orbitals (Haverkort 2012), DF integrals kappa = 1, ligand holes <= 2.
       U_dd and U_pd are the only non-DFT inputs (literature constrained-RPA/PES values,
       listed in U_LIT with sources); the d-level double counting is fixed by requiring
       the cluster's ground-state d occupation to equal the PBE Wannier occupation
       ("fixed-n_d" double counting) -- no spectral input.

Common choices (declared before scoring): Lorentzian FWHM 0.30 eV below the L3/L2
boundary and 0.60 eV above it (Coster-Kronig broadened L2), T = 300 K, the scorer's
0.2 eV Gaussian instrument function and corr-max rigid shift.

CuO: its d-only projection is degenerate (min singular value 0, metallic PBE with
entangled bands), so FP-A uses the p-d Wannier model folded onto the d shell to second
order, h_eff = h_d + V (eps_d - h_L)^-1 V^+ (eps_d = mean d level).  A first run that
used the bare p-d d block (ionic crystal field only, no covalent eg-t2g splitting) gave
an orbitally unquenched hole and a near-absent L2 (B_th 0.98 vs 0.80): kept in the
docs as a recorded failure.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fp_xas_score import dump, plot, score  # noqa: E402

from atomx.embedding import charge_transfer_multiplet as ai  # noqa: E402
from atomx.embedding.charge_transfer_multiplet import ConfigIntegrals  # noqa: E402
from atomx.embedding.wannier_l23 import (  # noqa: E402
    cluster_one_body,
    d_density_matrix,
    projected_wannier,
)

OUT = HERE.parent / "output" / "fp_xas"
SYSTEMS = {
    "rutile-TiO2": dict(run="/data/runs/abacus_l23/rutile-TiO2", tm="Ti", ion="Ti4+", n_d=0),
    "a-Fe2O3": dict(run="/data/runs/abacus_l23/a-Fe2O3", tm="Fe", ion="Fe3+", n_d=5),
    "NiO": dict(run=str(Path.home() / "data/dmft/nio_pm"), tm="Ni", ion="Ni2+", n_d=8),
    "CuO": dict(run="/data/runs/abacus_l23/CuO", tm="Cu", ion="Cu2+", n_d=9),
}
GAMMA_L3, GAMMA_L2 = 0.30, 0.60
TEMPERATURE_K, BOLTZMANN_CUT, LANCZOS_STEPS = 300.0, 1e-3, 400


def wannier_inputs(name: str, *, require_density=True, update=True) -> dict:
    cache = OUT / "wannier" / f"{name}.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            res = {k: z[k] for k in z.files}
        if not require_density or "d_rho" in res:
            return res
        s = SYSTEMS[name]                         # older cache: add the DFT d density matrices
        for tag, ox in (("d", False), ("pd", True)):
            wm = projected_wannier(s["run"], tm=s["tm"], with_oxygen=ox)
            tm0 = [a for a, _, t, _ in wm.labels if t == "d"][0]
            res[f"{tag}_rho"] = d_density_matrix(wm, tm0, s["n_d"])
        if update:
            np.savez(cache, **res)
        return res
    s = SYSTEMS[name]
    res = {}
    for tag, ox in (("d", False), ("pd", True)):
        wm = projected_wannier(s["run"], tm=s["tm"], with_oxygen=ox)
        tm0 = [a for a, _, t, _ in wm.labels if t == "d"][0]
        c = cluster_one_body(wm, tm0)
        if require_density and not update:  # FP-A reads projections without upgrading the archive
            res[f"{tag}_rho"] = d_density_matrix(wm, tm0, s["n_d"])
        res[f"{tag}_h_d"] = c.h_d
        res[f"{tag}_min_singular"] = wm.min_singular
        res[f"{tag}_block"] = np.array(wm.band_block)
        if ox:
            res["pd_h_L"], res["pd_V_dL"] = c.h_L, c.V_dL
            res["pd_bonds"] = np.array(c.bond_lengths)
            # PBE occupation of the d Wannier functions (from the p-d Wannier Hamiltonian)
            res["pd_n_d"] = _wannier_nd(wm, tm0, s["n_d"])
    if update:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, **res)
    return res


def _wannier_nd(wm, tm0, n_d_formal) -> float:
    """d occupation of one TM site in the p-d Wannier model at PBE filling.
    Filling: all O-2p bands (3 n_O) + formal d count n_d per TM site (electron count of the block)."""
    from atomx.embedding.wannier_l23 import mp_grid
    ks = mp_grid((8, 8, 8))
    Rs = list(wm.HR)
    Hk = np.einsum("kr,rij->kij", np.exp(2j * np.pi * ks @ np.array(Rs, float).T), np.stack([wm.HR[R] for R in Rs]))
    Hk = 0.5 * (Hk + Hk.conj().transpose(0, 2, 1))
    E, V = np.linalg.eigh(Hk)
    n_o = sum(1 for _, _, t, _ in wm.labels if t == "p")
    n_tm = sum(1 for _, _, t, _ in wm.labels if t == "d") // 5
    n_el_spin = n_o + n_tm * n_d_formal / 2.0                     # electrons per spin per cell
    e = np.sort(E.ravel())
    nst = n_el_spin * len(ks)
    lo = int(np.floor(nst))
    mu = e[lo] if lo == nst else 0.5 * (e[lo - 1] + e[lo])
    occ = (mu > E).astype(float)
    if lo != nst:                                                 # metallic: split the partially filled level
        frac = nst - occ.sum()
        at = np.isclose(E, e[lo], atol=1e-9)
        occ[at] += frac / max(at.sum(), 1)
    d_idx = [i for i, (a, _, t, _) in enumerate(wm.labels) if a == tm0 and t == "d"]
    rho = np.einsum("kin,kn,kjn->ij", V, occ, V.conj(), optimize=True) / len(ks)
    return float(2 * np.real(np.trace(rho[np.ix_(d_idx, d_idx)])))


def downfold(w) -> np.ndarray:
    """Second-order Loewdin folding of the ligand shell onto the d shell (p-d Wannier model)."""
    h_d, h_L, V = w["pd_h_d"], w["pd_h_L"], w["pd_V_dL"]
    eps = np.trace(h_d).real / 5
    return h_d + V @ np.linalg.solve(eps * np.eye(5) - h_L, V.conj().T)


def ion_integrals(ion: str):
    d = json.loads((OUT / "atomic_integrals.json").read_text())[ion]
    ini = ConfigIntegrals(**{k: v for k, v in d["initial"].items()})
    fin = ConfigIntegrals(**{k: v for k, v in d["final"].items()})
    return ini, fin


def split_point(omega, spec, onset, zeta_p):
    """L3/L2 boundary: intensity minimum between onset + 0.75 zeta_p and onset + 1.5 zeta_p + 2 eV."""
    m = (omega > onset + 0.75 * zeta_p) & (omega < onset + 1.5 * zeta_p + 2.0)
    return float(omega[m][np.argmin(spec[m])])


KAPPA_SOURCE = {"Ti4+": "Ti III", "Fe3+": "Fe IV", "Ni2+": "Ni III", "Cu2+": "Ni III"}


def model_kappa(model: str, name: str) -> float:
    """FP-A: 1 (bare DF).  FP-A80: 0.80 (customary).  FP-Aat: free-ion kappa_dd from NIST
    term energies (scripts/fp_xas_kappa_free_ion.py; nearest multi-term ion for d0/d9),
    applied to the d-d and p-d multipole integrals alike."""
    if model.endswith("80"):
        return 0.8
    if model.startswith("FP-Aat"):
        k = json.loads((OUT / "kappa_free_ion.json").read_text())
        return float(k[KAPPA_SOURCE[SYSTEMS[name]["ion"]]]["kappa_dd"])
    model = model.replace("+Jex", "")
    if model.startswith("FP-Aci"):          # ab initio: relativistic CI (scripts/fp_xas_kappa_ci_ions.py)
        k = json.loads((OUT / "kappa_ci_ions.json").read_text())
        return float(k[KAPPA_SOURCE[SYSTEMS[name]["ion"]]]["kappa_eff"])
    return 1.0


def aspherical_dc(name: str, rho: np.ndarray, kappa: float) -> np.ndarray:
    """Multipole mean field at the DFT d density (subtract from h_d).  F2/F4: initial
    configuration; for d0 (no initial d integrals) those of the 2p5 3d1 final configuration."""
    ini, fin = ion_integrals(SYSTEMS[name]["ion"])
    src = ini if ini.F2dd else fin
    return ai.multipole_mean_field(rho, kappa * src.F2dd, kappa * src.F4dd)


def _lfm_blocks(name: str, kappa: float, adc: bool, jex: bool):
    s = SYSTEMS[name]
    w = wannier_inputs(name, require_density=adc, update=False)
    h_d = downfold(w) if name == "CuO" else w["d_h_d"]
    if adc:
        h_d = h_d - aspherical_dc(name, w["pd_rho"] if name == "CuO" else w["d_rho"], kappa)
    h_d = h_d - np.trace(h_d).real / 5 * np.eye(5)
    ini, fin = ion_integrals(s["ion"])
    bi = ai.block_from_integrals(ini, h_d, kappa=kappa)
    bf = ai.block_from_integrals(fin, h_d, kappa=kappa)
    if jex:      # Weiss field h = z J2 S from PBE+U(linear response) total energies (NiO only)
        bi.spin_field = bf.spin_field = 6 * json.loads((OUT / "nio_j2.json").read_text())["J2_eV"]
    return s["n_d"], bi, bf, fin.zeta_p


def lfm_spectrum(name: str, kappa: float, adc: bool = False, jex: bool = False):
    return _spectrum(*_lfm_blocks(name, kappa, adc, jex), with_ligands=False)


def _spectrum(n_d, bi, bf, zeta_p, *, with_ligands, max_holes=2):
    # Match the standalone dense ensemble, including thermally occupied
    # roots beyond 24. Use the same sparse roots for all three axes.
    st_i = ai.ras_states(n_d, 6, max_holes, with_ligands)
    st_f = ai.ras_states(n_d, 5, max_holes, with_ligands)
    prepared = ai.prepare_l23_blocks(st_i, st_f, bi, bf, n_ground=len(st_i) if len(st_i) <= 400 else 24,
                                     temperature_K=TEMPERATURE_K, boltzmann_cut=BOLTZMANN_CUT)

    def scan(**kwargs):
        return prepared.l23_spectrum(**kwargs, n_lanczos=LANCZOS_STEPS)

    om = np.arange(-150.0, 150.0, 0.05)
    sp = scan(omega_eV=om, gamma_l3_eV=GAMMA_L3, gamma_l2_eV=GAMMA_L3, l3_l2_split_eV=1e9).spectrum
    onset = float(om[np.argmax(sp >= 0.05 * sp.max())])
    om = np.arange(onset - 8.0, onset + 1.5 * zeta_p + 25.0, 0.02)
    probe = scan(omega_eV=om, gamma_l3_eV=GAMMA_L3, gamma_l2_eV=GAMMA_L3, l3_l2_split_eV=1e9)
    cut = split_point(om, probe.spectrum, onset, zeta_p)
    res = scan(omega_eV=om, gamma_l3_eV=GAMMA_L3, gamma_l2_eV=GAMMA_L2, l3_l2_split_eV=cut)
    return res, cut


# U values: Haverkort, Zwierzycki & Andersen, PRB 85, 165113 (2012), Table II (fitted there to
# XAS/PES; refs. Bocquet et al., Tanaka & Jo).  Ti4+ values are those of SrTiO3.  Fe2O3 and
# CuO have no U in that source and are not run in FP-B (no unsourced numbers).
U_LIT = {"NiO": dict(U_dd=7.3, U_pd=8.5, delta=4.7), "rutile-TiO2": dict(U_dd=6.0, U_pd=8.0, delta=6.0)}
FPB_DC = {"FP-B-nd": "fixed_nd", "FP-B-fll": "fll", "FP-B-lit": "delta",
          "FP-B-fll-aDC": "fll", "FP-B-lit-aDC": "delta", "FP-B-fll-ci": "fll", "FP-B-lit-ci": "delta",
          "FP-B-fll-ci-2s": "fll", "FP-B-lit-ci-2s": "delta", "FP-B-J-ci": "delta", "FP-B-JU-ci": "delta",
          "FP-B-JU-ci-dmft": "delta", "FP-B-JU-ci-pbeb": "delta",
          "FP-B-JU-ci-dmfts": "delta",
          **{f"FP-B-JU-ci-ch{n}{t}": "delta" for n in range(1, 31) for t in ("", "s", "p", "o", "c", "a")}}


def fpb_kappas(model: str, name: str):
    """(kappa_dd, kappa_pd).  '-ci': atomic-correlation values from atomx CI (no experiment):
    kappa_dd from kappa_ci_ions.json (S5-EOL), kappa_pd = kappa_G of the Ni2+ 2p5 3d9 C3-guerra CI
    (kappa_pd_ci_ni2.json); only Ni has the p-d CI, other ions keep kappa_pd = 1."""
    model = re.sub(r"-ch\d+[spoca]?$", "", model).removesuffix("-2s").removesuffix("-dmfts").removesuffix("-dmft").removesuffix("-pbeb")
    if not model.endswith("-ci"):
        return 1.0, 1.0
    kdd = model_kappa("FP-Aci", name)
    kpd = 1.0
    if SYSTEMS[name]["ion"] == "Ni2+":
        kpd = json.loads((OUT / "kappa_pd_ci_ni2.json").read_text())["C3-guerra"]["kappa_G"]
    return kdd, kpd


def two_shell_inputs(name: str, *, update=True) -> dict:
    """Block-Lanczos two-shell O-2p bath. Read-only callers never create an archive."""
    cache = OUT / "wannier" / f"{name}_2shell.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    from atomx.embedding.wannier_l23 import two_shell_bath
    s = SYSTEMS[name]
    wm = projected_wannier(s["run"], tm=s["tm"], with_oxygen=True)
    tm0 = [a for a, _, t, _ in wm.labels if t == "d"][0]
    b = two_shell_bath(wm, tm0)
    res = dict(h_L1=b.h_L1, V_dL1=b.V_dL1, h_L2=b.h_L2, V_L1L2=b.V_L1L2, n_bath=b.n_bath_orbitals)
    if update:
        np.savez(cache, **res)
    return res


def dmft_bath_inputs(w: dict, source: str = "dmft", spin: bool = False, bath_file: str = "nio_dmft_bath.json"):
    """Wannier O 2p ligand (star pole 1) + the valence-top pole of the AFM ED-DMFT hybridization
    (star pole 2: nonlocal Ni-O-Ni channel; scripts/fp_nio_dmft_aim.py star), placed at its DMFT
    distance above the O 2p centroid; star -> chain (L1', L2') exactly, per orbital (and spin).
    spin=False: spin-averaged pole (5x5).  spin=True: 10x10 spin-orbital matrices, DMFT spin s ->
    cluster spin s (s=0 is the DMFT majority spin, moment +1.89)."""
    b = json.loads((OUT / bath_file).read_text())[source]
    V2 = np.array(b["near"]["V2"])                                  # (spin, orbital)
    gap = np.array(b["near"]["centre"]) - np.array(b["main"]["centre"])
    if not spin:
        V2, gap = V2.mean(0, keepdims=True), gap.mean(0, keepdims=True)
    e1 = np.real(np.diag(w["pd_h_L"]))[None, :]
    V1 = np.real(np.diag(w["pd_V_dL"]))[None, :]
    e2 = e1 + gap
    V = np.sqrt(V1**2 + V2)
    eL1 = (V1**2 * e1 + V2 * e2) / V**2
    eL2 = (V2 * e1 + V1**2 * e2) / V**2
    t = V1 * np.sqrt(V2) * (e2 - e1) / V**2

    def mat(x):                     # (1|2, 5) -> 5x5 or 10x10 (order 2a+s)
        return np.diag(x[0] if x.shape[0] == 1 else x.T.reshape(-1)).astype(complex)

    return (mat(eL1), mat(V), dict(h_L2=mat(eL2), V_LL2=mat(t)), float(eL1.mean() - e1.mean()))


CHAIN_WINDOW = (-9.0, 0.5)   # occupied O 2p + valence-top window of the DMFT Gamma (eV rel. mu);
                             # excludes O 2s (-18 eV) and the empty Ni 4s/4p continuum


def dmft_chain_inputs(w: dict, n_shell: int, spin: bool, window=CHAIN_WINDOW, source: int = 0,
                      rigid: bool = True, hyb_file: str = "nio_dmft_hybridization.npz"):
    """Lanczos (Wilson-chain) discretisation of the AFM ED-DMFT hybridization of site A
    (output/fp_xas/nio_dmft_hybridization.npz; scripts/fp_nio_dmft_aim.py hyb) per cubic orbital
    and spin: chain site 1 couples to d with V = sqrt(int Gamma), site n has energy a_n and
    hopping b_n; n_shell sites reproduce the first 2 n_shell moments of Gamma in the window.
    Bath energies are shifted rigidly so that the mean chain-site-1 level equals the Wannier
    ligand mean (Delta* is referenced to it, as for FP-B-JU-ci).  source 0 = DMFT, 1 = PBE."""
    with np.load(OUT / hyb_file, allow_pickle=False) as z:
        om, g = z["om"], z["gam"][source]
    m = (om >= window[0]) & (om < window[1])
    om, g = om[m], np.clip(g[:, :, m], 0.0, None) * (om[1] - om[0])
    if not spin:
        g = g.mean(0, keepdims=True)
    ns = g.shape[0]
    a = np.zeros((n_shell, ns, 5))
    b = np.zeros((n_shell, ns, 5))           # b[0] = V_d-L1, b[n] = <L_n|H|L_n+1>
    for s in range(ns):
        for o in range(5):
            v = np.sqrt(g[s, o])
            b[0, s, o] = np.linalg.norm(v)
            Q = [v / b[0, s, o]]
            for n in range(n_shell):
                q = Q[-1]
                a[n, s, o] = q @ (om * q)
                if n + 1 == n_shell:
                    break
                r = om * q
                for qq in Q:                 # full reorthogonalisation (twice)
                    r = r - (qq @ r) * qq
                for qq in Q:
                    r = r - (qq @ r) * qq
                b[n + 1, s, o] = np.linalg.norm(r)
                Q.append(r / b[n + 1, s, o])
    if rigid:
        a += np.real(np.trace(w["pd_h_L"])) / 5 - a[0].mean()

    def mat(x):
        return np.diag(x[0] if x.shape[0] == 1 else x.T.reshape(-1)).astype(complex)

    chain = [(mat(a[n]), mat(b[n])) for n in range(1, n_shell)]
    return mat(a[0]), mat(b[0]), (dict(bath_chain=chain) if chain else {})


def dmft_consistent_d_level(window=CHAIN_WINDOW, avg=(-4.0, 4.0), orbital_average: bool = False) -> np.ndarray:
    """d level of the DMFT impurity (rel. mu): eps = H_loc - E_dc(FLL, U=8, J=1) plus the static
    remainder c = Re[Delta_full - Delta_window] (O 2s, Ni 4s/4p), spin averaged and averaged
    over ``avg`` where it is flat to +-0.2 eV."""
    with np.load(OUT / "nio_dmft_hybridization.npz", allow_pickle=False) as z:
        om, g, R = z["om"], z["gam"][0], z["redel"]
        eps_minus_mu = z["eps"] - z["mu"]
    dw, eta = om[1] - om[0], 0.05
    m = (om >= window[0]) & (om < window[1])
    sel = np.where((om >= avg[0]) & (om <= avg[1]))[0][::10]
    c = np.zeros(5)
    for o in range(5):
        vals = []
        for s in (0, 1):
            for i in sel:
                d = om[i] - om[m]
                vals.append(R[s, o, i] - (g[s, o, m] * dw * d / (d * d + eta * eta)).sum())
        c[o] = np.mean(vals)
    if orbital_average:          # keep the H_loc crystal field; only the mean remainder shifts the level
        c[:] = c.mean()
    return np.diag(eps_minus_mu + c).astype(complex)


def _resolve_mlft(name: str, model: str):
    """Resolve physical blocks and the two screening coefficients in one read."""
    if model not in FPB_DC or name not in U_LIT:
        raise ValueError(f"unsupported charge-transfer model {model} for {name}")
    if model.startswith(("FP-B-J-ci", "FP-B-JU-ci")) and name != "NiO":
        raise ValueError("the J2-derived charge-transfer inputs are specific to NiO")
    s, u = SYSTEMS[name], U_LIT[name]
    w = wannier_inputs(name, require_density=model.endswith("aDC"), update=False)
    ini, fin = ion_integrals(s["ion"])
    dc = FPB_DC[model]
    h_d = w["pd_h_d"] - (aspherical_dc(name, w["pd_rho"], 1.0) if model.endswith("aDC") else 0.0)
    kdd, kpd = fpb_kappas(model, name)
    delta = u["delta"]
    if model.startswith("FP-B-JU-ci"):
        # fully first-principles inputs: U_dd = linear-response U, U_pd = U_dd F0pd/F0dd (bare DF),
        # Delta from the two-site J = PBE+U J2 condition with these U (nio_delta_from_J_ULR.json)
        j = json.loads((OUT / "nio_delta_from_J_ULR.json").read_text())
        u = dict(u, U_dd=j["U_dd"], U_pd=j["U_pd"])
        delta = j["Delta_star_eV"]
    if model == "FP-B-J-ci":
        # Delta fixed so that the converged two-site cluster reproduces the PBE+U(linear-response)
        # J2 (scripts: fp_nio_exchange.py, two_site_multiplet); no spectroscopic input for Delta
        delta = json.loads((OUT / "nio_delta_from_J.json").read_text())["Delta_star_eV"]
    h_L, V_dL, extra = w["pd_h_L"], w["pd_V_dL"], {}
    if model.endswith("-2s"):
        b = two_shell_inputs(name, update=False)
        h_L, V_dL, extra = b["h_L1"], b["V_dL1"], dict(h_L2=b["h_L2"], V_LL2=b["V_L1L2"])
    if model.endswith(("-dmft", "-pbeb", "-dmfts")):
        h_L, V_dL, extra, d_eps_L = dmft_bath_inputs(w, "pbe" if model.endswith("-pbeb") else "dmft",
                                                     spin=model.endswith("-dmfts"))
        delta = delta + d_eps_L          # keep Delta referenced to the O 2p (Wannier) ligand level
    mch = re.search(r"-ch(\d+)([spoca]?)$", model)
    if mch and mch.group(2) in "ca" and mch.group(2):
        # DC-consistent DMFT-AIM: d level and bath from the same AFM ED-DMFT (U=8, J=1 -> multiplet
        # averaged U_dd = 8 - (2/63) 14 eV), no rigid shift; U_pd/U_dd as in FP-B-JU-ci (bare DF ratio)
        h_L, V_dL, extra = dmft_chain_inputs(w, int(mch.group(1)), spin=False, rigid=False)
        h_d = dmft_consistent_d_level(orbital_average=mch.group(2) == "a")
        ratio = u["U_pd"] / u["U_dd"]
        u = dict(u, U_dd=8.0 - 2.0 / 63.0 * 14.0)
        u["U_pd"] = ratio * u["U_dd"]
        delta = (np.trace(h_d).real / 5 - np.trace(h_L).real / 5 + s["n_d"] * u["U_dd"])  # -> zero shift
    elif mch:
        # suffix: "" DMFT spin-averaged, "s" DMFT spin-resolved, "p" PBE Delta,
        # "o" DMFT O 2p band only (valence-top Ni-O-Ni window excluded)
        h_L, V_dL, extra = dmft_chain_inputs(w, int(mch.group(1)), spin=mch.group(2) == "s",
                                             source=1 if mch.group(2) == "p" else 0,
                                             window=(-9.0, -1.75) if mch.group(2) == "o" else CHAIN_WINDOW)
    m = ai.mlft_setup(s["n_d"], h_d, h_L, V_dL, ini, fin, U_dd=u["U_dd"], U_pd=u["U_pd"],
                      kappa=kdd, kappa_pd=kpd, **extra,
                      n_d_target=float(w["pd_n_d"]), double_counting=dc,
                      delta_target=delta if dc == "delta" else None)
    nsh = 1 + len(extra.get("bath_chain", [])) + ("h_L2" in extra) if extra else True
    diagnostics = dict(double_counting=dc, Delta_eV=m.charge_transfer_energy, n_d_cluster=m.n_d_cluster,
                       n_d_pbe=float(w["pd_n_d"]), weights=m.weights, **u)
    return (s["n_d"], m, fin.zeta_p, nsh, diagnostics), (kdd, kpd)


def mlft_blocks(name: str, model: str):
    """Return (n_d, MLFTSetup, core SOC in eV, occupied bath shells, diagnostics).

    These are the resolved FP-B inputs before the three XAS scans. Both
    occupancy sectors retain the original closed-core and double-counting
    conventions. Pass the shell count as with_ligands, with up to two holes.
    """
    blocks, _ = _resolve_mlft(name, model)
    return blocks


def mlft_spectrum(name: str, model: str):
    n_d, m, zeta, nsh, extra = mlft_blocks(name, model)
    res, cut = _spectrum(n_d, m.initial, m.final, zeta, with_ligands=nsh)
    res.extra = extra
    return res, cut


def baselines() -> dict:
    """FEFF10 (all four) and OCEAN (rutile) spectra, re-scored with the same scorer."""
    out = {name: {} for name in SYSTEMS}
    z = np.load(OUT / "feff" / "feff_l23.npz")
    for name in SYSTEMS:
        out[name]["FEFF10"] = score(name, z[f"{name}_E"], z[f"{name}_mu"])
    o = np.load(OUT / "ocean_rutile.npz")
    out["rutile-TiO2"]["OCEAN"] = score("rutile-TiO2", o["E"], o["mu"])
    for name in SYSTEMS:                         # later OCEAN runs: ocean_<name>.npz (E offset arbitrary)
        f = OUT / f"ocean_{name}.npz"
        if f.exists() and name != "rutile-TiO2":
            o = np.load(f)
            out[name]["OCEAN"] = score(name, o["E"], o["mu"])
    return out


def _manifest(value):
    """Encode named values with exact array fingerprints and no pickle."""
    def array(a):
        if isinstance(a, np.generic):
            return a.item()
        if not isinstance(a, np.ndarray) or a.dtype.hasobject:
            raise TypeError("expected numeric spectral data")
        return dict(shape=a.shape, dtype=a.dtype.str, sha256=hashlib.sha256(a.tobytes()).hexdigest())

    return json.dumps(value, sort_keys=True, allow_nan=False, default=array)


def _digest(value):
    return hashlib.sha256(_manifest(value).encode()).hexdigest()


def _lfm_sources():
    """Bind the loaded L-edge implementation and its operator dependencies."""
    import numba
    import scipy

    from atomx.angular import wigner
    from atomx.embedding import (
        abacus_cf,
        bitset,
        core_spectra,
        ed_dmft,
        impurity,
        wannier_l23,
    )

    modules = (ai, abacus_cf, bitset, core_spectra, ed_dmft, impurity, wannier_l23, wigner)
    files = {mod.__name__: Path(mod.__file__) for mod in modules}
    files["fp_xas_atomx"] = Path(__file__)
    return dict(files={k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in files.items()},
                python=sys.version, numpy=np.__version__, scipy=scipy.__version__, numba=numba.__version__)


def _lfm_replay(path, key):
    """A missing or damaged cache entry is a miss. Never read legacy NPZs here."""
    try:
        with np.load(path, allow_pickle=False) as saved:
            omega, mu = saved["omega"], saved["mu"]
            meta = json.loads(str(saved["meta"]))
            if (not isinstance(meta, dict) or meta.get("spectrum_key") != key
                    or hashlib.sha256(str(saved["manifest"]).encode()).hexdigest() != key
                    or omega.ndim != 1 or not omega.size or mu.shape != omega.shape
                    or not np.isfinite(omega).all() or not np.isfinite(mu).all()
                    or not np.all(np.diff(omega) > 0)
                    or str(saved["digest"]) != _digest([omega, mu, meta])):
                return None
            return omega, mu, meta
    except (OSError, BadZipFile, ValueError, KeyError, TypeError, EOFError):
        return None


def _lfm_prediction(model, name):
    if not re.fullmatch(r"FP-A(80|(?:ci|at)?(?:-aDC|\+Jex)?)", model):
        raise ValueError(f"unsupported ligand-field model {model}")
    if model.endswith("+Jex") and name != "NiO":
        raise ValueError("the J2 exchange field is specific to NiO")
    sources = _lfm_sources()
    kappa = model_kappa(model, name)
    blocks = _lfm_blocks(name, kappa, model.endswith("aDC"), model.endswith("+Jex"))
    return _cached_spectrum(model, name, blocks, kappa=kappa, sources=sources)


def _mlft_prediction(model, name):
    sources = _lfm_sources()
    (n_d, m, zeta, nsh, extra), (kdd, kpd) = _resolve_mlft(name, model)
    # n_d_cluster and configuration weights are outputs of the setup solve.
    # Sparse last-bit variations in them must not identify a distinct Hamiltonian.
    params = {k: v for k, v in extra.items() if k not in ("n_d_cluster", "weights")}
    params.update(kappa_dd=kdd, kappa_pd=kpd, delta_eps_d=m.delta_eps_d,
                  bath_shells=int(nsh), max_ligand_holes=2)
    blocks = (n_d, m.initial, m.final, zeta)
    # Legacy kappa is kept for score consumers. FP-B uses kappa_dd and kappa_pd.
    omega, mu, meta = _cached_spectrum(model, name, blocks, kappa=model_kappa(model, name),
                                       sources=sources, with_ligands=nsh, mlft=params)
    # Return the current setup diagnostics even when the absorption came from disk.
    return omega, mu, dict(meta, **extra, kappa_dd=kdd, kappa_pd=kpd)


def _cached_spectrum(model, name, blocks, *, kappa, sources, with_ligands=False, mlft=None):
    n_d, initial, final, zeta = blocks
    # The script hash binds all three grids, onset and split rules. These
    # spectra are unscored. The current measurement is evaluated on every hit.
    identity = dict(version=1, model=model, oxide=name, ion=SYSTEMS[name]["ion"], n_d=n_d,
                    initial=asdict(initial), final=asdict(final), zeta_p=zeta, kappa=kappa,
                    gamma_eV=[GAMMA_L3, GAMMA_L2], temperature_K=TEMPERATURE_K, kB_eV_K=ai.KB_EV,
                    boltzmann_cut=BOLTZMANN_CUT, n_lanczos=LANCZOS_STEPS, sources=sources)
    if mlft is not None:
        identity["mlft"] = mlft
    key = _digest(identity)
    path = OUT / ("fp_b_cache" if mlft is not None else "fp_a_cache") / f"{key}.npz"
    cached = _lfm_replay(path, key)
    if cached is not None:
        if _lfm_sources() != sources:
            raise RuntimeError("L-edge sources changed during setup, restart before replay")
        return cached
    res, cut = _spectrum(*blocks, with_ligands=with_ligands)
    omega, mu = res.omega_eV, res.spectrum
    meta = dict(kappa=kappa, dims=list(res.dims), l3_l2_cut_rel_eV=cut,
                n_ground_states=len(res.ground_weights), sum_rule=float(res.sum_rule),
                spectrum_key=key)
    if _lfm_sources() != sources:
        raise RuntimeError("L-edge sources changed during calculation, restart before caching")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            np.savez(tmp, omega=omega, mu=mu, meta=json.dumps(meta),
                     manifest=_manifest(identity), digest=_digest([omega, mu, meta]))
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    return omega, mu, meta


def run_model(model: str, name: str):
    """Read only validated, unscored spectra and always score the current experiment."""
    prediction = _lfm_prediction if model.startswith("FP-A") else _mlft_prediction
    om, mu, meta = prediction(model, name)
    sc = score(name, om, mu)
    sc.update(model=model, **meta)
    return sc


def main(models=("FP-A", "FP-A80")):
    results = baselines()
    for model in models:
        for name in SYSTEMS:
            if model.startswith("FP-B") and name not in U_LIT:
                continue
            if (model.endswith("+Jex") or model.startswith(("FP-B-J-ci", "FP-B-JU-ci"))) and name != "NiO":
                continue
            t = time.time()
            try:
                sc = run_model(model, name)
            except ValueError as exc:                  # recorded failure, e.g. n_d outside the RAS
                print(f"{model:9s} {name:12s} FAILED: {exc}", flush=True)
                results[name][f"atomx {model}"] = {"failed": str(exc)}
                continue
            results[name][f"atomx {model}"] = sc
            print(f"{model:7s} {name:12s} r={sc['pearson_r']:.3f} nrms={sc['nrms']:.3f} shift={sc['abs_shift_eV']:+.2f} "
                  f"L2-L3 {sc['L2_minus_L3_exp']:.2f}/{sc['L2_minus_L3_th']:.2f} "
                  f"B {sc['branching_exp']:.3f}/{sc['branching_th']:.3f} ({time.time() - t:.0f}s)", flush=True)
    tag = "_".join(m.replace("-", "") for m in models)
    dump(results, OUT / f"atomx_scores_{tag}.json")
    plot(results, OUT / f"atomx_vs_exp_{tag}.png", "atomx first-principles multiplet vs FEFF10/OCEAN vs NIMS BL-11 PEY")
    return results


if __name__ == "__main__":
    main(tuple(sys.argv[1:]) or ("FP-A", "FP-A80"))
