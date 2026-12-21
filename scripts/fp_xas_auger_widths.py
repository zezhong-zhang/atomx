"""Multiplet-resolved L2,3-M45M45 Auger widths of the Ni2+ 2p5 3d9 final states, and their effect
on the NiO L2,3 spectrum (d-only crystal-field model, FP-Aci inputs).

Ab initio ingredients (no experimental input):
  * bound 2p, 3d radial functions: atomx Dirac-Fock of 1s2 2s2 2p5 3s2 3p6 3d9 (Ni2+, jj
    configuration average; DiracFock keeps the 2p hole stationary);
  * continuum eps-l (l = 1, 3, 5) at the Koopmans Auger energy
    E = |e_2p| - |e_3d3/2| - |e_3d5/2| (2p and 3d averaged over j), from
    atomx.numerics.bspline.continuum.solve_continuum, energy-normalised, bare nuclear field:
    the same convention as atomx.scattering.autoionization;
  * signed radial integrals R^k_l = R^k(2p, eps l; 3d, 3d), pairing (2p,3d)(eps l,3d), averaged
    over j with (2j+1) weights; k = 1, 3 (p-d parity), l odd.
Operator: A_{l m s} = sum <p mp, eps l m | 1/r12 | d a, d b> c+_{p mp s'} c_{d b s} c_{d a s'}
(cubic d labels), Gamma_i = 2 pi sum_{l m s} || A_{lms} psi_i ||^2 for each 2p5 3d9 eigenstate.
The L2-L3M45 Coster-Kronig channel is NOT included (closed for the free ion; it opens in the
solid), so the L2 widths here are lower bounds.
"""
import json

import fp_xas_atomx as F
import fp_xas_score as S
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.signal import find_peaks

from atomx import Atom, Basis
from atomx.embedding import ab_initio_l23 as ai
from atomx.embedding.core_spectra import core_index
from atomx.methods.dirac_fock import DiracFock
from atomx.types import NuclearModel

HA = 27.211386245988
OUT = F.OUT / "auger_widths_ni2.json"


def radial_integrals(ns=120, r_max=60.0, kappa_choice="j+"):
    """Signed R^k_l on a fine grid with shooting continua in the final-ion field (atomx
    autoionization convention: V = -Z/r + Y0[rho_init] - Y0[2 rho_3d - rho_2p]).  One continuum
    kappa per l (j = l + 1/2 for "j+", j = l - 1/2 for "j-") so the relative sign of k = 1, 3 is
    fixed; bound 2p and 3d are (2j+1)-averaged radial functions."""
    from atomx.numerics.bspline.evaluate import eval_P, eval_Q
    from atomx.numerics.quadrature import grid_slater_rk, make_fine_grid, yk_on_grid
    from atomx.numerics.shooting.dirac_continuum import solve_dirac_continuum_shooting

    atom = Atom(28, config="1s2 2s2 2p5 3s2 3p6 3d9", charge=2, engine="bspline",
                basis=Basis(ns=ns, ks=11, r_max=r_max))
    res = atom.solve(DiracFock(nuclear=NuclearModel.POINT), max_iter=60).result
    by, bsp, e = res.orbitals_by_subshell(), res._bsp_data, res.orbital_energies
    e2p = (2 * e["2p1/2"] + 4 * e["2p3/2"]) / 6
    e3d = (4 * e["3d3/2"] + 6 * e["3d5/2"]) / 10
    E_kin = abs(e2p) - 2 * abs(e3d)
    gr = bsp["gr"].ravel()
    ev = {key: (eval_P(by[key][0], bsp).ravel(), eval_Q(by[key][1], bsp).ravel()) for key in by}
    occ = {(sh.n, sh.kappa): float(sh.occupation) for sh in res.subshells}
    rho_full = sum(o * (ev[k][0] ** 2 + ev[k][1] ** 2) for k, o in occ.items())

    def avg(keys_w):
        W = sum(w for _, w in keys_w)
        return (sum(w * ev[k][0] for k, w in keys_w) / W, sum(w * ev[k][1] for k, w in keys_w) / W)
    P2p = avg([((2, 1), 2), ((2, -2), 4)])
    P3d = avg([((3, 2), 4), ((3, -3), 6)])
    rho_delta = 2 * (P3d[0] ** 2 + P3d[1] ** 2) - (P2p[0] ** 2 + P2p[1] ** 2)
    V0 = -28.0 / gr + yk_on_grid(rho_full, gr, 0) - yk_on_grid(rho_delta, gr, 0)

    def V(r):
        return np.interp(r, gr, V0)
    fg = make_fine_grid(float(bsp["t"][-1]), np.sqrt(2 * E_kin), z_inner=28.0)

    def on_fg(PQ):
        return np.interp(fg, gr, PQ[0]), np.interp(fg, gr, PQ[1])
    p2, d3 = on_fg(P2p), on_fg(P3d)
    R = {}
    for l in (1, 3, 5):
        kap = -(l + 1) if kappa_choice == "j+" else l
        r_c, Pc, Qc, _ = solve_dirac_continuum_shooting(E_kin, kap, V, r_max=float(bsp["t"][-1]), n_grid=4000,
                                                        Z_residual=28.0, match_phase=False)
        ce = (np.interp(fg, r_c, Pc), np.interp(fg, r_c, Qc))
        for k in (1, 3):
            if abs(l - 2) <= k <= l + 2:
                R[(l, k)] = grid_slater_rk(*p2, *ce, *d3, *d3, fg, k)
    return R, E_kin * HA


def amplitude_ops(R):
    """Sparse A_{lms}: 2p5 3d9 block (cubic d) -> 2p6 3d7 block."""
    T = ai._T()                                     # c+_a = sum_m T[a,m] c+_m
    st_f = ai.ras_states(8, 5, 0, False)
    st_o = ai.ras_states(7, 6, 0, False)
    io = {s: n for n, s in enumerate(st_o)}
    mp_list, md_list = (-1, 0, 1), (-2, -1, 0, 1, 2)
    ops = []
    for l in sorted({lk[0] for lk in R}):
        for m in range(-l, l + 1):
            # V[mp, a, b] in cubic d labels
            V = np.zeros((3, 5, 5), complex)
            for ip, mpv in enumerate(mp_list):
                for i1, m1 in enumerate(md_list):
                    for i2, m2 in enumerate(md_list):
                        if mpv + m != m1 + m2:
                            continue
                        v = sum(Rk * ai.gaunt(1, mpv, k, 2, m1) * ai.gaunt(l, m, k, 2, m2)
                                for (ll, k), Rk in R.items() if ll == l)
                        if v:
                            V[ip] += v * np.outer(T[:, i1], T[:, i2])
            for s in (0, 1):                          # continuum spin = spin of electron b
                rows, cols, vals = [], [], []
                for n, st in enumerate(st_f):
                    for ip, mpv in enumerate(mp_list):
                        for sp_ in (0, 1):            # spin of p = spin of electron a
                            pbit = core_index(mpv, sp_)
                            for a in range(5):
                                for b in range(5):
                                    v = V[ip, a, b]
                                    if abs(v) < 1e-14:
                                        continue
                                    ba, bb = 2 * a + sp_, 2 * b + s
                                    s1, g1 = ai._apply_c(st, ba)
                                    if s1 is None:
                                        continue
                                    s2, g2 = ai._apply_c(s1, bb)
                                    if s2 is None:
                                        continue
                                    s3, g3 = ai._apply_cdag(s2, pbit)
                                    if s3 is None:
                                        continue
                                    j = io.get(s3)
                                    if j is not None:
                                        rows.append(j)
                                        cols.append(n)
                                        vals.append(v * g1 * g2 * g3)
                ops.append(sp.csr_matrix((vals, (rows, cols)), shape=(len(st_o), len(st_f))))
    return ops, st_f


def spectrum_with_widths(Gamma_op, extra_fwhm=0.0, extra_l2=None):
    """extra_fwhm: constant added to every level; extra_l2 (if given) replaces it for L2 levels
    (levels more than 10 eV above the lowest final state)."""
    w = F.wannier_inputs("NiO")
    ini, fin = F.ion_integrals("Ni2+")
    k = F.model_kappa("FP-Aci", "NiO")
    h = w["d_h_d"] - np.trace(w["d_h_d"]).real / 5 * np.eye(5)
    bi, bf = ai.block_from_integrals(ini, h, kappa=k), ai.block_from_integrals(fin, h, kappa=k)
    st_i, st_f = ai.ras_states(8, 6, 0, False), ai.ras_states(8, 5, 0, False)
    Ei, Vi = np.linalg.eigh(ai.build_block(st_i, bi).toarray())
    Ef, Vf = np.linalg.eigh(ai.build_block(st_f, bf).toarray())
    G = np.real(np.einsum("ji,jk,ki->i", Vf.conj(), Gamma_op, Vf))            # eV FWHM per level
    wts = np.exp(-(Ei - Ei[0]) / (ai.KB_EV * 300.0))
    wts /= wts.sum()
    om = np.arange(Ef[0] - Ei[0] - 8, Ef[-1] - Ei[0] + 8, 0.02)
    mu = np.zeros_like(om)
    for wi, vi, e0 in zip(wts, Vi.T, Ei, strict=True):
        if wi < 1e-4:
            continue
        for q in (-1, 0, 1):
            t = ai.apply_dipole(vi, st_i, st_f, q)
            amp = np.abs(Vf.conj().T @ t) ** 2
            for a, ef, g in zip(amp, Ef, G, strict=True):
                if a > 1e-10:
                    is_l2 = ef > Ef[0] + 10.0
                    gg = g + (extra_l2 if (is_l2 and extra_l2 is not None) else extra_fwhm)
                    mu += wi * a * (gg / (2 * np.pi)) / ((om - (ef - e0)) ** 2 + (gg / 2) ** 2)
    return om, mu, Ef - Ei[0], G


def doublet(om, mu):
    m = S.gaussian(om, mu, 0.2)
    i3 = np.argmax(m)
    rel = om - om[i3]
    pk, _ = find_peaks(m * ((rel > 14) & (rel < 21)), prominence=0.005 * m.max())
    top = sorted(sorted(pk, key=lambda i: -m[i])[:2])
    return float(rel[top[1]] - rel[top[0]]), float(m[top[1]] / m[top[0]])


if __name__ == "__main__":
    R, Ekin = radial_integrals()
    ops, st_f = amplitude_ops(R)
    Gam = sum((A.getH() @ A).toarray() for A in ops) * 2 * np.pi * HA            # Hartree -> eV
    om, mu, Ef, G = spectrum_with_widths(Gam)
    l3 = Ef < Ef.min() + 10
    sc = F.score("NiO", om, mu)
    spl, rat = doublet(om, mu)
    om0, mu0, _, _ = spectrum_with_widths(np.zeros_like(Gam), extra_fwhm=float(G.mean()))
    spl0, rat0 = doublet(om0, mu0)
    # matched-total comparison: channels not computed here (L-M23M45, L-M23M23, L2-L3M45 CK) are kept
    # as the constants of the reference model (FWHM GAMMA_L3 / GAMMA_L2 in total); only the M45M45
    # part is level-resolved.
    gl3, gl2 = float(G[l3].mean()), float(G[~l3].mean())
    om1, mu1, _, _ = spectrum_with_widths(Gam, extra_fwhm=max(F.GAMMA_L3 - gl3, 0.0), extra_l2=max(F.GAMMA_L2 - gl2, 0.0))
    om2, mu2, _, _ = spectrum_with_widths(np.zeros_like(Gam), extra_fwhm=F.GAMMA_L3, extra_l2=F.GAMMA_L2)
    sc1, sc2 = F.score("NiO", om1, mu1), F.score("NiO", om2, mu2)
    matched = {"level_resolved": {"r": sc1["pearson_r"], "L2_split_eV": doublet(om1, mu1)[0], "L2_ratio_hi_lo": doublet(om1, mu1)[1]},
               "constant_reference": {"r": sc2["pearson_r"], "L2_split_eV": doublet(om2, mu2)[0], "L2_ratio_hi_lo": doublet(om2, mu2)[1]}}
    res = {"E_kin_eV": Ekin, "matched_total_width": matched, "R_k_l_au": {f"l{l}k{k}": v for (l, k), v in R.items()},
           "Gamma_L3_levels_eV": [float(np.min(G[l3])), float(np.mean(G[l3])), float(np.max(G[l3]))],
           "Gamma_L2_levels_eV": [float(np.min(G[~l3])), float(np.mean(G[~l3])), float(np.max(G[~l3]))],
           "with_level_widths": {"r": sc["pearson_r"], "L2_split_eV": spl, "L2_ratio_hi_lo": rat},
           "uniform_width_same_mean": {"L2_split_eV": spl0, "L2_ratio_hi_lo": rat0},
           "exp": {"L2_split_eV": 1.01, "L2_ratio_hi_lo": 0.82}}
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


# ---------------------------------------------------------------------------------------------
# Charge-transfer cluster: same M45M45 amplitude, ligand orbitals are spectators.  The decay
# A = sum <p eps|v|d d'> c+_p c_d' c_d acts on the d/core bits only; the 2p6 3d^(n-2) L^k final
# ionic states are collected on the fly, so Gamma_i = 2 pi sum ||A psi_i||^2 needs no final basis.
def _V_tensors(R):
    T = ai._T()
    mp_list, md_list = (-1, 0, 1), (-2, -1, 0, 1, 2)
    out = []
    for l in sorted({lk[0] for lk in R}):
        for m in range(-l, l + 1):
            V = np.zeros((3, 5, 5), complex)
            for ip, mpv in enumerate(mp_list):
                for i1, m1 in enumerate(md_list):
                    for i2, m2 in enumerate(md_list):
                        if mpv + m != m1 + m2:
                            continue
                        v = sum(Rk * ai.gaunt(1, mpv, k, 2, m1) * ai.gaunt(l, m, k, 2, m2)
                                for (ll, k), Rk in R.items() if ll == l)
                        if v:
                            V[ip] += v * np.outer(T[:, i1], T[:, i2])
            out.append(V)
    return out


def cluster_gamma_operator(R, st_f):
    """Dense Gamma (eV FWHM) on the cluster 2p5 block spanned by st_f."""
    Vs = _V_tensors(R)
    G = np.zeros((len(st_f), len(st_f)), complex)
    mp_list = (-1, 0, 1)
    for V in Vs:
        for s in (0, 1):
            idx, rows, cols, vals = {}, [], [], []
            for n, st in enumerate(st_f):
                st = int(st)
                for ip, mpv in enumerate(mp_list):
                    for sp_ in (0, 1):
                        pbit = core_index(mpv, sp_)
                        for a in range(5):
                            for b in range(5):
                                v = V[ip, a, b]
                                if abs(v) < 1e-14:
                                    continue
                                s1, g1 = ai._apply_c(st, 2 * a + sp_)
                                if s1 is None:
                                    continue
                                s2, g2 = ai._apply_c(s1, 2 * b + s)
                                if s2 is None:
                                    continue
                                s3, g3 = ai._apply_cdag(s2, pbit)
                                if s3 is None:
                                    continue
                                rows.append(idx.setdefault(s3, len(idx)))
                                cols.append(n)
                                vals.append(v * g1 * g2 * g3)
            A = sp.csr_matrix((vals, (rows, cols)), shape=(len(idx), len(st_f)))
            G += (A.getH() @ A).toarray()
    return G * 2 * np.pi * HA


def cluster_spectrum(model="FP-B-JU-ci", R=None, extra_l3=0.0, extra_l2=0.0, level_resolved=True, Gop=None):
    """XAS of the NiO charge-transfer cluster with per-eigenstate widths."""
    m_ = _cluster_setup(model)
    st_i = ai.ras_states(8, 6, 2, True)
    st_f = ai.ras_states(8, 5, 2, True)
    Hi = ai.build_block(st_i, m_.initial)
    Ei, Vi = (np.linalg.eigh(Hi.toarray()) if Hi.shape[0] < 6000 else spla.eigsh(Hi, k=6, which="SA"))
    o = np.argsort(Ei)
    Ei, Vi = Ei[o], Vi[:, o]
    Ef, Vf = np.linalg.eigh(ai.build_block(st_f, m_.final).toarray())
    if Gop is None:
        Gop = cluster_gamma_operator(R, st_f) if level_resolved else np.zeros((len(st_f),) * 2)
    G = np.real(np.einsum("ji,jk,ki->i", Vf.conj(), Gop, Vf))
    wts = np.exp(-(Ei - Ei[0]) / (ai.KB_EV * 300.0))
    wts /= wts.sum()
    om = np.arange(Ef[0] - Ei[0] - 8, Ef[0] - Ei[0] + 40, 0.02)
    mu = np.zeros_like(om)
    amp_tot = np.zeros(len(Ef))
    for wi, vi in zip(wts, Vi.T, strict=True):
        if wi < 1e-4:
            continue
        for q in (-1, 0, 1):
            amp_tot += wi * np.abs(Vf.conj().T @ ai.apply_dipole(vi, st_i, st_f, q)) ** 2
    e0 = Ei[0]
    # L3/L2 boundary: largest gap in the dipole-weighted final energies between 8 and 25 eV
    bright = np.where(amp_tot > 1e-6 * amp_tot.max())[0]
    eb = Ef[bright]
    gaps = np.diff(eb)
    win = (eb[:-1] - eb[0] > 8) & (eb[:-1] - eb[0] < 25)
    cut = eb[:-1][win][np.argmax(gaps[win])] + 1e-6
    for a, ef, g in zip(amp_tot, Ef, G, strict=True):
        if a > 1e-10:
            gg = g + (extra_l2 if ef > cut else extra_l3)
            mu += a * (gg / (2 * np.pi)) / ((om - (ef - e0)) ** 2 + (gg / 2) ** 2)
    return om, mu, G[bright], Ef[bright] > cut, amp_tot[bright]


def _cluster_setup(model):
    s, u = F.SYSTEMS["NiO"], F.U_LIT["NiO"]
    w = F.wannier_inputs("NiO")
    ini, fin = F.ion_integrals("Ni2+")
    kdd, kpd = F.fpb_kappas(model, "NiO")
    delta = u["delta"]
    if model == "FP-B-JU-ci":
        j = json.loads((F.OUT / "nio_delta_from_J_ULR.json").read_text())
        u = dict(u, U_dd=j["U_dd"], U_pd=j["U_pd"])
        delta = j["Delta_star_eV"]
    return ai.mlft_setup(s["n_d"], w["pd_h_d"], w["pd_h_L"], w["pd_V_dL"], ini, fin, U_dd=u["U_dd"],
                         U_pd=u["U_pd"], kappa=kdd, kappa_pd=kpd, n_d_target=float(w["pd_n_d"]),
                         double_counting="delta", delta_target=delta)


# ---------------------------------------------------------------------------------------------
# Vibronic (NiO6 breathing-mode) broadening, per final eigenstate.  Bond-length derivatives of the
# cluster Hamiltonian from Harrison scaling of the Wannier inputs (V_pd ~ d^-3.5, crystal field
# ~ d^-5), Delta held at its J-condition value.  Hellmann-Feynman force difference
# dF_f = <f|dH/dQ|f> - <g|dH/dQ|g>, Q = sqrt(6) dr (A1g, mass M_O); Gaussian variance
# sigma_f^2 = dF_f^2 hbar/(2 M_O omega) coth(hbar omega / 2kT).  hbar omega is an input (see doc).
def cluster_blocks_scaled(model, s):
    s_, u = F.SYSTEMS["NiO"], F.U_LIT["NiO"]
    w = F.wannier_inputs("NiO")
    ini, fin = F.ion_integrals("Ni2+")
    kdd, kpd = F.fpb_kappas(model, "NiO")
    j = json.loads((F.OUT / "nio_delta_from_J_ULR.json").read_text())
    u = dict(u, U_dd=j["U_dd"], U_pd=j["U_pd"])
    hd = w["pd_h_d"]
    m0 = np.trace(hd).real / 5
    hd_s = m0 * np.eye(5) + (hd - m0 * np.eye(5)) * s ** -5
    return ai.mlft_setup(s_["n_d"], hd_s, w["pd_h_L"], w["pd_V_dL"] * s ** -3.5, ini, fin, U_dd=u["U_dd"],
                         U_pd=u["U_pd"], kappa=kdd, kappa_pd=kpd, n_d_target=float(w["pd_n_d"]),
                         double_counting="delta", delta_target=j["Delta_star_eV"])


def vibronic_sigmas(model="FP-B-JU-ci", hbar_omega=0.069, T=300.0, r0=2.084, ds=0.005):
    st_i, st_f = ai.ras_states(8, 6, 2, True), ai.ras_states(8, 5, 2, True)
    m0, mp, mm = (cluster_blocks_scaled(model, s) for s in (1.0, 1 + ds, 1 - ds))
    Hi = ai.build_block(st_i, m0.initial).toarray()
    Hf = ai.build_block(st_f, m0.final).toarray()
    dr = 2 * ds * r0 * 1e-10                                          # m
    dHi = (ai.build_block(st_i, mp.initial) - ai.build_block(st_i, mm.initial)).toarray() / dr
    dHf = (ai.build_block(st_f, mp.final) - ai.build_block(st_f, mm.final)).toarray() / dr
    Ei, Vi = np.linalg.eigh(Hi)
    Ef, Vf = np.linalg.eigh(Hf)
    g = Vi[:, 0]
    Fg = np.real(g.conj() @ dHi @ g)
    Ff = np.real(np.einsum("ji,jk,ki->i", Vf.conj(), dHf, Vf))
    dF = (Ff - Fg) / np.sqrt(6.0) * 1.602176634e-19                   # J/m along Q
    hbar, amu, kB = 1.054571817e-34, 1.66053906660e-27, 8.617333262e-5
    w_ = hbar_omega * 1.602176634e-19 / hbar
    var = dF ** 2 * hbar / (2 * 16.0 * amu * w_) / np.tanh(hbar_omega / (2 * kB * T))
    return Ef, np.sqrt(var) / 1.602176634e-19, (Ff - Fg) * 1e-10   # sigma (eV), force diff (eV/A)


# ---------------------------------------------------------------------------------------------
# All L-MM channels: M45M45, M23M45 (direct + exchange through ordered pairs) and M23M23.  The
# closed 3p shell is carried as six explicit bits (P3_OFFSET..+5, spherical m) set in every
# cluster state, so A = sum_{a,b} V[p,a,b] c+_p c_b c_a over ordered pairs gives direct and exchange
# terms automatically.  Each channel has its own Koopmans kinetic energy and continua in its own
# final-ion field; channels add incoherently.
P3_OFFSET = 40
SHELLS = {"2p": [((2, 1), 2), ((2, -2), 4)], "3p": [((3, 1), 2), ((3, -2), 4)], "3d": [((3, 2), 4), ((3, -3), 6)]}
LQ = {"2p": 1, "3p": 1, "3d": 2}


def atomic_setup(ns=120, r_max=60.0, Z=28, config="1s2 2s2 2p5 3s2 3p6 3d9", charge=2):
    from atomx.numerics.bspline.evaluate import eval_P, eval_Q
    atom = Atom(Z, config=config, charge=charge, engine="bspline", basis=Basis(ns=ns, ks=11, r_max=r_max))
    res = atom.solve(DiracFock(nuclear=NuclearModel.POINT), max_iter=60).result
    by, bsp, e = res.orbitals_by_subshell(), res._bsp_data, res.orbital_energies
    gr = bsp["gr"].ravel()
    ev = {key: (eval_P(by[key][0], bsp).ravel(), eval_Q(by[key][1], bsp).ravel()) for key in by}
    occ = {(sh.n, sh.kappa): float(sh.occupation) for sh in res.subshells}
    from atomx.numerics.quadrature import yk_on_grid
    rho = sum(o * (ev[k][0] ** 2 + ev[k][1] ** 2) for k, o in occ.items())
    orb, eps = {}, {}
    lab = {(2, 1): "2p1/2", (2, -2): "2p3/2", (3, 1): "3p1/2", (3, -2): "3p3/2", (3, 2): "3d3/2", (3, -3): "3d5/2"}
    for name, kw in SHELLS.items():
        if any(k not in ev for k, _ in kw):
            continue
        W = sum(w for _, w in kw)
        orb[name] = (sum(w * ev[k][0] for k, w in kw) / W, sum(w * ev[k][1] for k, w in kw) / W)
        eps[name] = sum(w * e[lab[k]] for k, w in kw) / W
    for n in (1, 2, 3):
        orb[f"{n}s"] = ev[(n, -1)]
    return dict(gr=gr, rho=rho, orb=orb, eps=eps, t_max=float(bsp["t"][-1]), Y0=yk_on_grid, Z=float(Z))


def channel_integrals(at, A, B, orthogonalise=True, final_state_orbitals=False, E_kin=None):
    """final_state_orbitals: `at` was solved in the final-ion configuration, so its density is
    already the final-state field (no hole correction); E_kin (Hartree) overrides Koopmans."""
    """R^k_l = R^k(2p, eps l; A, B) for every allowed (l, k); E_kin (Koopmans, Hartree)."""
    from atomx.numerics.quadrature import grid_slater_rk, make_fine_grid
    from atomx.numerics.shooting.dirac_continuum import solve_dirac_continuum_shooting
    gr, orb = at["gr"], at["orb"]
    E = abs(at["eps"]["2p"]) - abs(at["eps"][A]) - abs(at["eps"][B])
    dens = lambda s: orb[s][0] ** 2 + orb[s][1] ** 2                         # noqa: E731
    if E_kin is not None:
        E = E_kin
    corr = 0.0 if final_state_orbitals else at["Y0"](dens(A) + dens(B) - dens("2p"), gr, 0)
    V0 = -at["Z"] / gr + at["Y0"](at["rho"], gr, 0) - corr
    fg = make_fine_grid(at["t_max"], np.sqrt(2 * E), z_inner=at["Z"])
    on = lambda s: (np.interp(fg, gr, orb[s][0]), np.interp(fg, gr, orb[s][1]))  # noqa: E731
    lA, lB = LQ[A], LQ[B]
    R = {}
    for l in range(0, 7):
        ks = [k for k in range(0, 7) if abs(1 - lA) <= k <= 1 + lA and (1 + k + lA) % 2 == 0
              and abs(l - lB) <= k <= l + lB and (l + k + lB) % 2 == 0]
        if not ks:
            continue
        r_c, Pc, Qc, _ = solve_dirac_continuum_shooting(E, -(l + 1), lambda r: np.interp(r, gr, V0), r_max=at["t_max"],
                                                        n_grid=4000, Z_residual=at["Z"], match_phase=False)
        ce = [np.interp(fg, r_c, Pc), np.interp(fg, r_c, Qc)]
        if orthogonalise:
            # Gram-Schmidt against the occupied same-l bound orbitals (the shooting continuum in
            # the final-ion field is not orthogonal to them; the overlap feeds the k=0 monopole)
            names = {0: ["1s", "2s", "3s"], 1: ["2p", "3p"], 2: ["3d"]}.get(l, [])
            wq = np.gradient(fg)
            basis = []
            for nm in names:
                b = list(on(nm))
                for c in basis:
                    ov = np.sum((b[0] * c[0] + b[1] * c[1]) * wq)
                    b = [b[0] - ov * c[0], b[1] - ov * c[1]]
                nb = np.sqrt(np.sum((b[0] ** 2 + b[1] ** 2) * wq))
                basis.append([b[0] / nb, b[1] / nb])
            for c in basis:
                ov = np.sum((ce[0] * c[0] + ce[1] * c[1]) * wq)
                ce = [ce[0] - ov * c[0], ce[1] - ov * c[1]]
        for k in ks:
            R[(l, k)] = grid_slater_rk(*on("2p"), *ce, *on(A), *on(B), fg, k)
    return R, E * HA


def _orbitals(shell):
    """(bit, l, coefficient vector over spherical m, spin) for one shell; d uses cubic labels."""
    if shell == "3d":
        T = ai._T()
        return [(2 * a + s, 2, T[a, :], s) for a in range(5) for s in (0, 1)]   # c_m = sum_a T[a,m] c_a
    if shell == "2p":               # core bits: Coster-Kronig (the 2p hole moves, a d electron leaves)
        return [(core_index(m, s), 1, np.eye(3)[m + 1], s) for m in (-1, 0, 1) for s in (0, 1)]
    return [(P3_OFFSET + 2 * (m + 1) + s, 1, np.eye(3)[m + 1], s) for m in (-1, 0, 1) for s in (0, 1)]


def amplitude_channel(R, pairs, st_f):
    """Like gamma_channel, but returns the amplitude matrices (one per continuum l, m, s) and
    the final-determinant list, for energy-resolved (non-closure) widths."""
    idx, mats = {}, []
    ls = sorted({lk[0] for AB in pairs for lk in R[AB]})
    for l in ls:
        for m in range(-l, l + 1):
            for s in (0, 1):
                rows, cols, vals = [], [], []
                for A, B in pairs:
                    oa, ob = _orbitals(A), _orbitals(B)
                    lA, lB = LQ[A], LQ[B]
                    for mpv in (-1, 0, 1):
                        for sp_ in (0, 1):
                            pbit = core_index(mpv, sp_)
                            for bit_a, _, ca, sa in oa:
                                if sa != sp_:
                                    continue
                                for bit_b, _, cb, sb in ob:
                                    if sb != s or bit_a == bit_b:
                                        continue
                                    v = 0.0
                                    for (ll, k), Rk in R[(A, B)].items():
                                        if ll != l:
                                            continue
                                        for i1, m1 in enumerate(range(-lA, lA + 1)):
                                            if ca[i1] == 0:
                                                continue
                                            m2 = mpv + m - m1
                                            if abs(m2) > lB or cb[m2 + lB] == 0:
                                                continue
                                            v += Rk * ai.gaunt(1, mpv, k, lA, m1) * ai.gaunt(l, m, k, lB, m2) * ca[i1] * cb[m2 + lB]
                                    if abs(v) < 1e-14:
                                        continue
                                    for n, st in enumerate(st_f):
                                        s1, g1 = ai._apply_c(int(st), bit_a)
                                        if s1 is None:
                                            continue
                                        s2, g2 = ai._apply_c(s1, bit_b)
                                        if s2 is None:
                                            continue
                                        s3, g3 = ai._apply_cdag(s2, pbit)
                                        if s3 is None:
                                            continue
                                        rows.append(idx.setdefault(s3, len(idx)))
                                        cols.append(n)
                                        vals.append(v * g1 * g2 * g3)
                mats.append((rows, cols, vals))
    dets = sorted(idx, key=idx.get)
    out = [sp.csr_matrix((v, (r, c)), shape=(len(dets), len(st_f))) for r, c, v in mats if v]
    return out, dets


def gamma_channel(R, pairs, st_f):
    """Gamma (eV) on st_f (3p bits already set) for one final-ion channel; pairs = [(A, B), ...]
    ordered shell pairs sharing that channel, R[(A, B)] their integrals."""
    G = np.zeros((len(st_f), len(st_f)), complex)
    ls = sorted({lk[0] for AB in pairs for lk in R[AB]})
    mp_list = (-1, 0, 1)
    for l in ls:
        for m in range(-l, l + 1):
            for s in (0, 1):
                idx, rows, cols, vals = {}, [], [], []
                for AB in pairs:
                    A, B = AB
                    oa, ob = _orbitals(A), _orbitals(B)
                    lA, lB = LQ[A], LQ[B]
                    for mpv in mp_list:
                        for sp_ in (0, 1):
                            pbit = core_index(mpv, sp_)
                            for bit_a, _, ca, sa in oa:
                                if sa != sp_:
                                    continue
                                for bit_b, _, cb, sb in ob:
                                    if sb != s or bit_a == bit_b:
                                        continue
                                    v = 0.0
                                    for (ll, k), Rk in R[AB].items():
                                        if ll != l:
                                            continue
                                        for i1, m1 in enumerate(range(-lA, lA + 1)):
                                            if ca[i1] == 0:
                                                continue
                                            m2 = mpv + m - m1
                                            if abs(m2) > lB or cb[m2 + lB] == 0:
                                                continue
                                            v += Rk * ai.gaunt(1, mpv, k, lA, m1) * ai.gaunt(l, m, k, lB, m2) * ca[i1] * cb[m2 + lB]
                                    if abs(v) < 1e-14:
                                        continue
                                    for n, st in enumerate(st_f):
                                        s1, g1 = ai._apply_c(int(st), bit_a)
                                        if s1 is None:
                                            continue
                                        s2, g2 = ai._apply_c(s1, bit_b)
                                        if s2 is None:
                                            continue
                                        s3, g3 = ai._apply_cdag(s2, pbit)
                                        if s3 is None:
                                            continue
                                        rows.append(idx.setdefault(s3, len(idx)))
                                        cols.append(n)
                                        vals.append(v * g1 * g2 * g3)
                if vals:
                    Amat = sp.csr_matrix((vals, (rows, cols)), shape=(len(idx), len(st_f)))
                    G += (Amat.getH() @ Amat).toarray()
    return G * 2 * np.pi * HA


def all_channel_gammas(st_f, at=None, orthogonalise=True):
    at = at or atomic_setup()
    full3p = sum(1 << (P3_OFFSET + i) for i in range(6))
    st3 = [int(s) | full3p for s in st_f]
    out, meta = {}, {}
    for name, pairs in (("M45M45", [("3d", "3d")]), ("M23M45", [("3p", "3d"), ("3d", "3p")]), ("M23M23", [("3p", "3p")])):
        R, E = {}, None
        for AB in pairs:
            R[AB], E = channel_integrals(at, *AB, orthogonalise=orthogonalise)
        out[name] = gamma_channel(R, pairs, st3)
        meta[name] = dict(E_kin_eV=E, R={f"{A}{B}:l{l}k{k}": v for (A, B) in pairs for (l, k), v in R[(A, B)].items()})
    return out, meta


FINAL_CONFIGS = {"M45M45": ([("3d", "3d")], "1s2 2s2 2p6 3s2 3p6 3d7"),
                 "M23M45": ([("3p", "3d"), ("3d", "3p")], "1s2 2s2 2p6 3s2 3p5 3d8"),
                 "M23M23": ([("3p", "3p")], "1s2 2s2 2p6 3s2 3p4 3d9")}


def relaxed_channel_gammas(st_f, ns=120, r_max=60.0):
    """Final-ion orbitals and field per channel, Delta-SCF kinetic energy (validated on Ar+ L23-M23M23:
    0.117 eV vs 0.155 eV frozen; exp total 2p3/2 width 0.118 eV)."""
    def etot(cfg, q):
        r = Atom(28, config=cfg, charge=q, engine="bspline", basis=Basis(ns=ns, ks=11, r_max=r_max)).solve(
            DiracFock(nuclear=NuclearModel.POINT), max_iter=60).result
        return r.total_energy
    E0 = etot("1s2 2s2 2p5 3s2 3p6 3d9", 2)
    full3p = sum(1 << (P3_OFFSET + i) for i in range(6))
    st3 = [int(s) | full3p for s in st_f]
    out, meta = {}, {}
    for name, (pairs, cfg) in FINAL_CONFIGS.items():
        at = atomic_setup(ns, r_max, 28, cfg, 4)
        E = E0 - etot(cfg, 4)
        R = {AB: channel_integrals(at, *AB, final_state_orbitals=True, E_kin=E)[0] for AB in pairs}
        out[name] = gamma_channel(R, pairs, st3)
        meta[name] = dict(E_kin_eV=E * HA, R={f"{A}{B}:l{l}k{k}": v for (A, B) in pairs for (l, k), v in R[(A, B)].items()})
    return out, meta


# ---------------------------------------------------------------------------------------------
# Transfer test: the same relaxed all-channel widths on the d-only FP-Aci model of every oxide.
ION_CONFIGS = {   # Z, initial 2p5 configuration, charge, n_d in the 2p5 state
    "Ti4+": (22, "1s2 2s2 2p5 3s2 3p6 3d1", 4, 1),
    "Fe3+": (26, "1s2 2s2 2p5 3s2 3p6 3d6", 3, 6),
    "Ni2+": (28, "1s2 2s2 2p5 3s2 3p6 3d9", 2, 9),
    "Cu2+": (29, "1s2 2s2 2p5 3s2 3p6 3d10", 2, 10),
}


def _cfg(n3p, n3d, tail=""):
    return "1s2 2s2 2p6 3s2 3p%d" % n3p + (" 3d%d" % n3d if n3d else "") + tail


def relaxed_gammas_ion(ion, st_f, ns=120, r_max=60.0, n4s=0, n_scr=0, screen_4s=False):
    """n4s > 0: screened-atom variant, n4s electrons added in 4s (charge lowered by n4s) in the
    initial and every final configuration; 3d occupations unchanged.
    n_scr > 0: screened FINAL state (solid-state Cini-Sawatzky screening, 3d^(n-2) -> 3d^(n-1) L):
    the final-ion orbitals, field and Delta-SCF energy are those of the configuration with n_scr
    extra 3d electrons (charge q + 2 - n_scr); the Auger operator is unchanged (the hole pair is
    still created in the 3d/3p shells of the cluster).
    screen_4s: when the 3d shell is already full (Cu M23M23), put the screening electron in 4s."""
    Z, cfg0, q, nd = ION_CONFIGS[ion]
    tail = " 4s%d" % n4s if n4s else ""
    cfg0, q = cfg0 + tail, q - n4s

    def solve(cfg, charge):
        return Atom(Z, config=cfg, charge=charge, engine="bspline", basis=Basis(ns=ns, ks=11, r_max=r_max)).solve(
            DiracFock(nuclear=NuclearModel.POINT), max_iter=60).result
    E0 = solve(cfg0, q).total_energy
    at0 = atomic_setup(ns, r_max, Z, cfg0, q)
    full3p = sum(1 << (P3_OFFSET + i) for i in range(6))
    st3 = [int(s) | full3p for s in st_f]
    chans = {"M45M45": ([("3d", "3d")], 6, nd - 2), "M23M45": ([("3p", "3d"), ("3d", "3p")], 5, nd - 1),
             "M23M23": ([("3p", "3p")], 4, nd)}
    out, meta = {}, {}
    for name, (pairs, n3p, n3d) in chans.items():
        if n3d < 0:
            continue
        n3d_orb = min(n3d + n_scr, 10)
        n4s_scr = (n3d + n_scr - n3d_orb) if screen_4s else 0     # 3d full: screening charge -> 4s
        tail_c = tail if not n4s_scr else (" 4s%d" % (n4s + n4s_scr))
        cfg = _cfg(n3p, n3d_orb, tail_c)
        n_added = (n3d_orb - n3d) + n4s_scr
        at = atomic_setup(ns, r_max, Z, cfg, q + 2 - n_added)
        for sh in ("3d", "3p"):          # shells emptied in the final ion: take the initial-state orbital
            if sh not in at["orb"]:
                at["orb"][sh] = at0["orb"][sh]
                at["eps"][sh] = at0["eps"][sh]          # unused (E_kin is Delta-SCF)
        E = E0 - solve(cfg, q + 2 - n_added).total_energy
        R = {AB: channel_integrals(at, *AB, final_state_orbitals=True, E_kin=E)[0] for AB in pairs}
        out[name] = gamma_channel(R, pairs, st3)
        meta[name] = dict(E_kin_eV=E * HA)
    return out, meta


KO_L3 = {"rutile-TiO2": 0.22, "a-Fe2O3": 0.36, "NiO": 0.48, "CuO": 0.56}     # Krause & Oliver 1979
OXIDE_ION = {"rutile-TiO2": "Ti4+", "a-Fe2O3": "Fe3+", "NiO": "Ni2+", "CuO": "Cu2+"}


def screened_final_widths(names=("rutile-TiO2", "a-Fe2O3", "NiO", "CuO")):
    """Multi-configuration final state test: Gamma_L3 (FP-Aci levels) with unscreened (3d^(n-2),
    free ion) vs screened (3d^(n-1)) final-ion orbitals/fields.  Predeclared: the screened arm
    is accepted as the cause of the overestimate only if Gamma/K&O falls within 1 +- 0.15 for
    all four oxides."""
    out = {}
    for name in names:
        bi, bf, st_i, st_f = fp_aci_blocks(name)
        row = {}
        for k in (0, 1):
            Gs, meta = relaxed_gammas_ion(OXIDE_ION[name], st_f, n_scr=k)
            _, _, g = level_spectrum(bi, bf, st_i, st_f, sum(Gs.values()))
            ch = {}
            for c, G in Gs.items():
                _, _, gc = level_spectrum(bi, bf, st_i, st_f, G)
                ch[c] = gc["L3"]
            row[f"n_scr={k}"] = dict(Gamma_L3=g["L3"], Gamma_L2=g["L2"], ratio_KO=g["L3"] / KO_L3[name],
                                     channels_L3=ch, E_kin_eV={c: m["E_kin_eV"] for c, m in meta.items()})
            print(name, k, json.dumps(row[f"n_scr={k}"], default=float), flush=True)
        out[name] = row
    (F.OUT / "auger_screened_final.json").write_text(json.dumps(out, indent=1, default=float))
    return out


def scoreboard(n_scr=1):
    """Section-4.1 scoreboard (FP-Aci levels; NiO + PBE+U Weiss field; TiO2 + band widths at the
    Z+1 x) with Auger widths from screened (n_scr=1) or free-ion (n_scr=0) final states.
    n_scr=0 must reproduce output/fp_xas/scoreboard_final.json (consistency check)."""
    import fp_xas_band_widths as BW
    out = {}
    for name in ("rutile-TiO2", "a-Fe2O3", "NiO", "CuO"):
        bi, bf, st_i, st_f = fp_aci_blocks(name)
        if name == "NiO":
            bi.spin_field = bf.spin_field = 6 * json.loads((F.OUT / "nio_j2.json").read_text())["J2_eV"]
        Gs, _ = relaxed_gammas_ion(OXIDE_ION[name], st_f, n_scr=n_scr)
        Gop = sum(Gs.values())
        if name == "rutile-TiO2":
            om, D, band = BW.hybridisation(name)
            Ef, Vf = np.linalg.eigh(ai.build_block(st_f, bf).toarray())
            st_j = sorted({int(t) for s_ in st_f for m in range(10) for t in [ai._apply_c(int(s_), m)[0]]
                           if t is not None})
            Ej0 = np.linalg.eigvalsh(ai.build_block(np.array(st_j, dtype=np.int64), bf).toarray())[0]
            x = json.loads((F.OUT / "tio2_band_widths_zplus1.json").read_text())["x_minority_eV"]["x"]
            Gb = BW.band_widths(bf, st_f, Ef, Vf, om, D, (Ef[0] - Ej0) - (band["band_min"] + x))
            Gop = Gop + Vf @ np.diag(Gb) @ Vf.conj().T
        o, mu, g = level_spectrum(bi, bf, st_i, st_f, Gop)
        sc = S.score(name, o, mu)
        out[name] = dict(r=round(sc["pearson_r"], 4), nrms=round(sc["nrms"], 4), Gamma_L3=round(g["L3"], 3),
                         Gamma_L2=round(g["L2"], 3))
        if name == "NiO":
            out[name]["L2_split"], out[name]["L2_ratio"] = doublet(o, mu)
        print(name, n_scr, out[name], flush=True)
    (F.OUT / f"scoreboard_nscr{n_scr}.json").write_text(json.dumps(out, indent=1, default=float))
    return out


def pv_factors(ion="Ni2+", n_scr=1, ns=120, r_max=60.0,
               grid_eV=(2, 5, 10, 20, 50, 100, 200, 350, 500, 650, 750, 820, 900, 980, 1100, 1300, 1600, 2000,
                        3000, 5000, 8000)):
    """Principal-value factor of the Auger continuum coupling, per channel:
        Re Sigma_c = (I_c / 2 pi) Gamma_c,   I_c = PV int_0^inf g_c(E) / (E0_c - E) dE,
    g_c(E) = sum R^2(E) / sum R^2(E0) (same final-ion orbitals/field as relaxed_gammas_ion).
    Valid when the matrix-element pattern of A(E) is E independent (checked: d ln R^2/dE
    ~ -0.16 %/eV).  I_c is dimensionless; tail beyond the grid from a power-law fit."""
    Z, cfg0, q, nd = ION_CONFIGS[ion]
    at0 = atomic_setup(ns, r_max, Z, cfg0, q)

    def solve(cfg, charge):
        return Atom(Z, config=cfg, charge=charge, engine="bspline", basis=Basis(ns=ns, ks=11, r_max=r_max)).solve(
            DiracFock(nuclear=NuclearModel.POINT), max_iter=60).result
    E0tot = solve(cfg0, q).total_energy
    chans = {"M45M45": ([("3d", "3d")], 6, nd - 2), "M23M45": ([("3p", "3d"), ("3d", "3p")], 5, nd - 1),
             "M23M23": ([("3p", "3p")], 4, nd)}
    out = {}
    for name, (pairs, n3p, n3d) in chans.items():
        if n3d < 0:
            continue
        n3d_orb = min(n3d + n_scr, 10)
        cfg = _cfg(n3p, n3d_orb, "")
        at = atomic_setup(ns, r_max, Z, cfg, q + 2 - (n3d_orb - n3d))
        for sh in ("3d", "3p"):
            if sh not in at["orb"]:
                at["orb"][sh] = at0["orb"][sh]
                at["eps"][sh] = at0["eps"][sh]
        E0 = (E0tot - solve(cfg, q + 2 - (n3d_orb - n3d)).total_energy) * HA

        def s2(E_eV, at=at, pairs=pairs):
            R = {AB: channel_integrals(at, *AB, final_state_orbitals=True, E_kin=E_eV / HA)[0] for AB in pairs}
            return sum(v * v for r in R.values() for v in r.values())
        g0 = s2(E0)
        Eg = np.array(grid_eV, float)
        g = np.array([s2(e) for e in Eg]) / g0
        # PV with subtraction: int_0^Emax (g - 1)/(E0 - E) dE + ln(E0 / (Emax - E0)) + tail
        Ef = np.unique(np.concatenate([np.geomspace(Eg[0], Eg[-1], 4000), [E0]]))
        gi = np.exp(np.interp(np.log(Ef), np.log(Eg), np.log(np.clip(g, 1e-30, None))))
        integ = np.where(np.abs(Ef - E0) > 1e-9, (gi - 1.0) / np.where(Ef == E0, 1, E0 - Ef), 0.0)
        I = np.trapz(integ, Ef) + (g[0] - 1.0) * np.log(E0 / (E0 - Eg[0])) + np.log(E0 / (Eg[-1] - E0))
        p = -np.polyfit(np.log(Eg[-3:]), np.log(g[-3:]), 1)[0]
        I += -g[-1] / max(p, 1e-3) * (Eg[-1] / (Eg[-1] - E0))     # tail: -int g/(E - E0) ~ -g(Emax)/p
        out[name] = dict(E0_eV=E0, g=dict(zip(map(float, Eg), map(float, g), strict=True)), tail_power=float(p), I=float(I))
        print(name, "E0", round(E0, 1), "I", round(I, 3), "p", round(p, 2), np.round(g, 3), flush=True)
    (F.OUT / f"auger_pv_factors_{ion.replace('+', 'p')}.json").write_text(json.dumps(out, indent=1))
    return out


def pv_operator(st_f, ion="Ni2+", n_scr=1, ns=120, r_max=60.0,
                grid_eV=(2, 5, 10, 20, 50, 100, 150, 200, 275, 350, 425, 500, 575, 650, 725, 800, 860, 920, 1000,
                         1100, 1300, 1600, 2000, 3000, 5000)):
    """Partial-wave-resolved real part of the Auger self-energy on st_f (eV):
        Re Sigma = sum_l sum_{a,b} C^l_ab T_a^+ T_b,  C^l_ab = PV int R_a(E) R_b(E) / (E0 - E) dE
    (a, b = (ordered shell pair, k) sharing the continuum l), built from the eigen-decomposition of
    C^l with gamma_channel.  Replaces the scalar estimate I_c Gamma_c / 2 pi of pv_factors."""
    Z, cfg0, q, nd = ION_CONFIGS[ion]
    at0 = atomic_setup(ns, r_max, Z, cfg0, q)

    def solve(cfg, charge):
        return Atom(Z, config=cfg, charge=charge, engine="bspline", basis=Basis(ns=ns, ks=11, r_max=r_max)).solve(
            DiracFock(nuclear=NuclearModel.POINT), max_iter=60).result
    E0tot = solve(cfg0, q).total_energy
    full3p = sum(1 << (P3_OFFSET + i) for i in range(6))
    st3 = [int(x) | full3p for x in st_f]
    chans = {"M45M45": ([("3d", "3d")], 6, nd - 2), "M23M45": ([("3p", "3d"), ("3d", "3p")], 5, nd - 1),
             "M23M23": ([("3p", "3p")], 4, nd)}
    S = np.zeros((len(st_f), len(st_f)), complex)
    info = {}
    Eg = np.array(grid_eV, float)
    for name, (pairs, n3p, n3d) in chans.items():
        if n3d < 0:
            continue
        n3d_orb = min(n3d + n_scr, 10)
        cfg = _cfg(n3p, n3d_orb, "")
        at = atomic_setup(ns, r_max, Z, cfg, q + 2 - (n3d_orb - n3d))
        for sh in ("3d", "3p"):
            if sh not in at["orb"]:
                at["orb"][sh] = at0["orb"][sh]
                at["eps"][sh] = at0["eps"][sh]
        E0 = (E0tot - solve(cfg, q + 2 - (n3d_orb - n3d)).total_energy) * HA
        Es = np.sort(np.append(Eg, E0))
        Rs = [{AB: channel_integrals(at, *AB, final_state_orbitals=True, E_kin=e / HA)[0] for AB in pairs} for e in Es]
        keys = sorted({(AB, lk) for AB in pairs for lk in Rs[0][AB]}, key=str)
        X = np.array([[R[AB][lk] for AB, lk in keys] for R in Rs])            # (E, component)
        i0 = int(np.argmin(np.abs(Es - E0)))
        Ef = np.unique(np.concatenate([np.geomspace(Es[0], Es[-1], 6000), [E0]]))
        Xf = np.stack([np.interp(np.log(Ef), np.log(Es), X[:, c]) for c in range(X.shape[1])], 1)
        j0 = int(np.argmin(np.abs(Ef - E0)))
        lev = {}
        for l in sorted({lk[0] for _, lk in keys}):
            cs = [c for c, (_, lk) in enumerate(keys) if lk[0] == l]
            C = np.zeros((len(cs), len(cs)))
            for a_, ca in enumerate(cs):
                for b_, cb in enumerate(cs):
                    f = Xf[:, ca] * Xf[:, cb]
                    f0 = f[j0]
                    den = np.where(np.arange(len(Ef)) == j0, 1.0, E0 - Ef)
                    integ = np.where(np.arange(len(Ef)) == j0, 0.0, (f - f0) / den)
                    val = np.trapz(integ, Ef) + f0 * np.log(E0 / (Ef[-1] - E0))
                    val += f[0] * np.log(E0 / (E0 - Ef[0]))                   # 0..E_min, f ~ f(E_min)
                    p = max(-np.polyfit(np.log(Es[-3:]), np.log(np.abs(X[-3:, ca] * X[-3:, cb]) + 1e-30), 1)[0], 0.5)
                    val += -f[-1] / p * (Ef[-1] / (Ef[-1] - E0))
                    C[a_, b_] = val                                           # dimensionless (dE/(E0-E))
            lam, U = np.linalg.eigh(C)
            for n in range(len(lam)):
                if abs(lam[n]) < 1e-12:
                    continue
                R = {AB: {} for AB in pairs}
                for a_, c in enumerate(cs):
                    AB, lk = keys[c]
                    R[AB][lk] = float(U[a_, n])
                S += lam[n] * gamma_channel(R, pairs, st3) / (2 * np.pi)
            lev[l] = lam.tolist()
        info[name] = dict(E0_eV=E0, eigs=lev, R_at_E0={str(k): float(X[i0, c]) for c, k in enumerate(keys)})
        print(name, "E0", round(E0, 1), {l: np.round(v, 5).tolist() for l, v in lev.items()}, flush=True)
    return S, info


def level_spectrum(bi, bf, st_i, st_f, Gop, extra_l3=0.0, extra_l2=0.0, l3_l2_gap=None):
    Ei, Vi = np.linalg.eigh(ai.build_block(st_i, bi).toarray())
    Ef, Vf = np.linalg.eigh(ai.build_block(st_f, bf).toarray())
    G = np.real(np.einsum("ji,jk,ki->i", Vf.conj(), Gop, Vf))
    wts = np.exp(-(Ei - Ei[0]) / (ai.KB_EV * 300.0))
    wts /= wts.sum()
    amp = np.zeros(len(Ef))
    for wi, vi in zip(wts, Vi.T, strict=True):
        if wi < 1e-4:
            continue
        for q in (-1, 0, 1):
            amp += wi * np.abs(Vf.conj().T @ ai.apply_dipole(vi, st_i, st_f, q)) ** 2
    br = np.where(amp > 1e-6 * amp.max())[0]
    eb = Ef[br]
    win = (eb[1:] - eb[0] > 3) & (eb[1:] - eb[0] < 30)
    j = np.argmax(np.where(win, np.diff(eb), -1.0))
    cut = 0.5 * (eb[j] + eb[j + 1])
    om = np.arange(Ef[0] - Ei[0] - 8, Ef[0] - Ei[0] + 40, 0.02)
    mu = np.zeros_like(om)
    for a, ef, g in zip(amp, Ef, G, strict=True):
        if a > 1e-10:
            gg = g + (extra_l2 if ef > cut else extra_l3)
            mu += a * (gg / (2 * np.pi)) / ((om - (ef - Ei[0])) ** 2 + (gg / 2) ** 2)
    isl2 = Ef[br] > cut
    return om, mu, dict(L3=float(np.average(G[br][~isl2], weights=amp[br][~isl2])),
                        L2=float(np.average(G[br][isl2], weights=amp[br][isl2])))


def fp_aci_blocks(name):
    s = F.SYSTEMS[name]
    w = F.wannier_inputs(name)
    h_d = F.downfold(w) if name == "CuO" else w["d_h_d"]
    h_d = h_d - np.trace(h_d).real / 5 * np.eye(5)
    ini, fin = F.ion_integrals(s["ion"])
    k = F.model_kappa("FP-Aci", name)
    nd = s["n_d"]
    return (ai.block_from_integrals(ini, h_d, kappa=k), ai.block_from_integrals(fin, h_d, kappa=k),
            ai.ras_states(nd, 6, 0, False), ai.ras_states(nd, 5, 0, False))
