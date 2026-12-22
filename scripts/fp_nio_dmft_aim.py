"""NiO L2,3 XAS with a DMFT hybridization bath (LDA+DMFT core-level AIM, Hariki-Winder-Kunes 2017 style).

Step 1 (this file, `hyb`): rebuild the converged AFM ED-DMFT lattice (atomx afm_dmft, ABACUS PBE
Hamiltonian, U=8 J=1, ~/data/dmft/nio_afm/afm_U8J1.pkl) and evaluate the spin- and orbital-resolved
local hybridization Delta_{a,s}(w) of site A on the real axis, plus the PBE (Sigma=0) reference.
Output: output/fp_xas/nio_dmft_hybridization.npz (Gamma = -Im Delta / pi relative to mu).

Data are taken from the user's private run directory; only derived numbers go into docs.
"""
from __future__ import annotations

import os
import pickle
import sys
from types import SimpleNamespace

os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
import numpy as np

from atomx.embedding import abacus_hr as ah
from atomx.embedding import afm_dmft as af
from atomx.embedding import cluster_auger as CA
from atomx.embedding.ed_dmft import hybridization

D = os.path.expanduser("~/data/dmft/nio_afm/")
OUT = os.path.join(os.path.dirname(__file__), "..", "output", "fp_xas")


def lattice(nk=6):
    HR = ah.read_csr(D + "OUT.NiO_AFMcell/data-HR-sparse_SPIN0.csr")
    SR = ah.read_csr(D + "OUT.NiO_AFMcell/data-SR-sparse_SPIN0.csr")
    Hl, _ = ah.lowdin_hk(HR, SR, ah.kmesh(nk))
    return Hl


def hyb(eta=0.05, pkl="afm_U8J1.pkl", out="nio_dmft_hybridization.npz"):
    with open(D + pkl, "rb") as fh:
        r = pickle.load(fh)
    Hl = lattice()
    WA, WB = r["WA"], r["WB"]
    sol = SimpleNamespace(sigma_inf_s=r["sigma_inf_s"], sigma_poles_s=r["sigma_poles_s"])
    edc, mu = r["edc"], r["mu"]
    Hloc = np.real(np.diag(np.einsum("ia,kij,jb->ab", WA.conj(), Hl, WA) / len(Hl)))
    eps = Hloc - edc
    om = np.arange(-25.0, 25.0, 0.02)
    z = mu + om + 1j * eta
    gam = np.zeros((2, 2, 5, len(om)))            # [dmft/pbe, spin, orbital, w]
    redel = np.zeros((2, 5, len(om)))             # Re Delta (DMFT), for the static remainder
    for s in (0, 1):
        H, nb = af.afm_extended_hamiltonian(Hl, WA, WB, sol, s, edc)
        E, V = np.linalg.eigh(H)
        D_s = hybridization(E, V, WA, nb, eps, af._spin_sigma(sol, s), z)
        gam[0, s] = -D_s.imag / np.pi
        redel[s] = D_s.real
    E0, V0 = np.linalg.eigh(Hl)
    D0 = hybridization(E0, V0, WA, Hl.shape[1], Hloc, None, r["mu_pbe"] + om + 1j * eta)
    gam[1, 0] = gam[1, 1] = -D0.imag / np.pi
    np.savez(os.path.join(OUT, out), om=om, gam=gam, redel=redel, mu=mu, edc=edc, eps=eps,
             Hloc=Hloc, n_d=r["n_d"], moment=r["moment"])
    dw = om[1] - om[0]
    for lab, g in (("DMFT", gam[0]), ("PBE", gam[1])):
        for s in (0, 1):
            for a, nm in ((0, "eg"), (1, "t2g")):
                occ = om < 0
                w_o, w_u = g[s, a, occ].sum() * dw, g[s, a, ~occ & (om < 6)].sum() * dw
                c_o = (g[s, a, occ] * om[occ]).sum() * dw / max(w_o, 1e-9)
                print(f"{lab} s={s} {nm}: V2_occ={w_o:.2f} centre={c_o:+.2f}  V2_unocc(0..6)={w_u:.2f}")
    return gam


def hyb_contour(pkl, out, eta=0.05, n_e=48.0):
    """As hyb(), but the lattice Green's function on complex frequencies (multibath_ed.ContourLattice;
    no auxiliary pole orbitals, so it works for the many-pole multi-bath self-energy).  The energy
    reference is the valence-band top defined as in the extended-Hamiltonian runs: the smallest x
    with N(x) >= n_e - 0.01 (contour bisection)."""
    from atomx.embedding import multibath_ed as mb

    with open(D + pkl, "rb") as fh:
        r = pickle.load(fh)
    Hl = lattice()
    WA, WB = r["WA"], r["WB"]
    sol = SimpleNamespace(sigma_inf_s=r["sigma_inf_s"], sigma_poles_s=r["sigma_poles_s"])
    edc = r["edc"]
    lat = mb.ContourLattice(Hl, WA, WB, sol, edc)
    e_low = min(float(np.linalg.eigvalsh(Hl).min()), min(float(v[0].min()) for v in sol.sigma_poles_s.values()
                                                            if len(v[0]))) - 5.0
    lo, hi = r["mu"] - 6.0, r["mu"] + 1.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if lat.occupation(mid, e_low, 240)[0] < n_e - 0.01 else (lo, mid)
    mu = hi
    Hloc = np.real(np.diag(np.einsum("ia,kij,jb->ab", WA.conj(), Hl, WA) / len(Hl)))
    eps = Hloc - edc
    om = np.arange(-25.0, 25.0, 0.02)
    z = mu + om + 1j * eta
    gam = np.zeros((2, 2, 5, len(om)))
    redel = np.zeros((2, 5, len(om)))
    for s in (0, 1):
        D_s = mb._hybridization_contour(lat, s, eps, lat.sig[s][0], z)
        gam[0, s] = -D_s.imag / np.pi
        redel[s] = D_s.real
    E0, V0 = np.linalg.eigh(Hl)
    D0 = hybridization(E0, V0, WA, Hl.shape[1], Hloc, None, r["mu_pbe"] + om + 1j * eta)
    gam[1, 0] = gam[1, 1] = -D0.imag / np.pi
    np.savez(os.path.join(OUT, out), om=om, gam=gam, redel=redel, mu=mu, edc=edc, eps=eps,
             Hloc=Hloc, n_d=r["n_d"], moment=r["moment"])
    dw = om[1] - om[0]
    print(f"{pkl}: mu_ref (VB top) {mu:.4f} (stored mu {r['mu']:.4f})")
    for s in (0, 1):
        for a, nm in ((0, "eg"), (1, "t2g")):
            occ = om < 0
            w_o = gam[0, s, a, occ].sum() * dw
            c_o = (gam[0, s, a, occ] * om[occ]).sum() * dw / max(w_o, 1e-9)
            print(f"  DMFT s={s} {nm}: V2_occ={w_o:.3f} centre={c_o:+.3f}")
    return gam


def star(main=(-9.0, -1.75), near=(-1.75, 0.5)):
    """Two-pole star reading of the DMFT hybridization per cubic orbital and spin:
    main = O 2p band (already represented by the Wannier ligand orbital),
    near = the feature at the valence top that comes from the neighbouring correlated Ni sites
    (Sigma of sites A/B inside G_loc), i.e. the DMFT nonlocal-screening channel.
    Returns V^2 and centroid (eV, relative to mu) of each window."""
    import json
    d = np.load(os.path.join(OUT, "nio_dmft_hybridization.npz"))
    om, g = d["om"], d["gam"]
    dw = om[1] - om[0]
    out = {"windows_eV_rel_mu": {"main": main, "near": near}, "source": "afm_U8J1 ED-DMFT (U=8, J=1), eta=0.05"}
    for k, lab in ((0, "dmft"), (1, "pbe")):
        res = {}
        for wname, (lo, hi) in (("main", main), ("near", near)):
            m = (om >= lo) & (om < hi)
            v2 = g[k][:, :, m].sum(-1) * dw                          # (spin, orbital)
            c = (g[k][:, :, m] * om[m]).sum(-1) * dw / np.maximum(v2, 1e-12)
            res[wname] = {"V2": v2.tolist(), "centre": c.tolist()}
        out[lab] = res
    with open(os.path.join(OUT, "nio_dmft_bath.json"), "w") as fh:
        fh.write(json.dumps(out, indent=1))
    for lab in ("dmft", "pbe"):
        for wname in ("main", "near"):
            v2 = np.array(out[lab][wname]["V2"])
            c = np.array(out[lab][wname]["centre"])
            print(f"{lab} {wname}: eg V2 up/dn {v2[0,0]:.3f}/{v2[1,0]:.3f} c {c[0,0]:+.2f}/{c[1,0]:+.2f};"
                  f" t2g V2 {v2[0,1]:.3f}/{v2[1,1]:.3f} c {c[0,1]:+.2f}/{c[1,1]:+.2f}")
    return out



def delta_scan(n_shell=16, deltas=(3.5, 4.79, 6.0, 7.0, 8.0, 9.0), window=None, spin=False,
               hyb_file="nio_dmft_hybridization.npz", tag=""):
    """Sensitivity (not a fit): full DMFT chain bath (spin averaged), Delta (referenced to chain
    site 1) scanned; does any Delta keep a sharp L2 doublet?  Writes nio_dmft_delta_scan.json."""
    import json

    import fp_xas_atomx as F
    from fp_xas_auger_widths import doublet

    from atomx.embedding import charge_transfer_multiplet as ai
    name = "NiO"
    s = F.SYSTEMS[name]
    w = F.wannier_inputs(name)
    ini, fin = F.ion_integrals(s["ion"])
    j = json.loads((F.OUT / "nio_delta_from_J_ULR.json").read_text())
    kdd, kpd = F.fpb_kappas("FP-B-JU-ci", name)
    h_L, V_dL, extra = F.dmft_chain_inputs(w, n_shell, spin=spin, window=window or F.CHAIN_WINDOW, hyb_file=hyb_file)
    out = {}
    for d in deltas:
        m = ai.mlft_setup(s["n_d"], w["pd_h_d"], h_L, V_dL, ini, fin, U_dd=j["U_dd"], U_pd=j["U_pd"], kappa=kdd,
                          kappa_pd=kpd, **extra, n_d_target=float(w["pd_n_d"]), double_counting="delta",
                          delta_target=d)
        res, _ = F._spectrum(s["n_d"], m.initial, m.final, fin.zeta_p, with_ligands=1 + len(extra["bath_chain"]))
        sc = F.score(name, res.omega_eV, res.spectrum)
        try:
            spl, rat = doublet(res.omega_eV, res.spectrum)
        except IndexError:
            spl, rat = None, None
        out[f"{d:.2f}"] = dict(r=sc["pearson_r"], split=spl, ratio=rat, weights=m.weights)
        print(f"Delta {d:5.2f}: r {sc['pearson_r']:.3f} doublet {spl} / {rat}  {m.weights}", flush=True)
    tag = ("" if window is None else "_o") + ("_s" if spin else "") + tag
    with open(os.path.join(OUT, f"nio_dmft_delta_scan{tag}.json"), "w") as fh:
        fh.write(json.dumps(out, indent=1, default=float))
    return out


def complete_exchange(m, st, nsh, target):
    """Set a Weiss field so that the TOTAL exchange splitting of the ground triplet equals 2 * target
    (target = z J2 S = 6 J2): the spin-resolved bath already supplies h_bath; the added field is
    target - |h_bath| along the bath direction.  Returns (h_bath, h_total) with the sign convention of split()."""
    import scipy.sparse as sps
    import scipy.sparse.linalg as spla

    from atomx.embedding import charge_transfer_multiplet as ai
    bath_bits = list(range(ai.ND, ai.NS)) + list(range(ai.NT, ai.NT + ai.ND * (nsh - 1)))
    allb = list(range(ai.ND)) + bath_bits
    up = [b for b in allb if (b - (0 if b < ai.NT else ai.NT)) % 2 == 0]
    dn = [b for b in allb if b not in up]
    Sz = sps.diags([0.5 * (sum((x >> b) & 1 for b in up) - sum((x >> b) & 1 for b in dn)) for x in st])

    def split():
        E, V = spla.eigsh(ai.build_block(st, m.initial), k=6, which="SA")
        o = np.argsort(E)
        E, V = E[o], V[:, o]
        sz = np.array([np.real(np.vdot(v, Sz @ v)) for v in V.T])[:3]
        return float(E[int(np.argmin(sz))] - E[int(np.argmax(sz))]) / 2

    m.initial.spin_field = m.final.spin_field = 0.0
    h_bath = split()                    # E(min S_z) - E(max S_z) over 2: < 0 when the bath favours M_S = -1
    # the added field reinforces the bath direction: spin_field > 0 raises spin up (favours M_S = -1)
    m.initial.spin_field = m.final.spin_field = -np.sign(h_bath) * (target - abs(h_bath))
    return h_bath, split()


def auger_on_bath(n_scr=1, weiss=False, pv=False, hyb_file="nio_dmft_hybridization.npz", spin_bath=False, tag="",
                  arms_only=None, o_edge=-1.75, adc=False, delta=None, complete_j=False):
    """Level-resolved screened-final-state Auger widths (fp_xas_auger_widths, n_scr) on
    (a) the single-ligand FP-B-JU-ci cluster and (b) the O 2p continuum chain (ch16o);
    no constant widths.  Predeclared: (b) must move split and ratio toward 1.01 / 0.82 relative
    to (a) and keep r >= 0.93.  Writes nio_auger_on_bath.json."""
    import json

    import fp_xas_atomx as F
    import fp_xas_auger_widths as A
    import scipy.sparse.linalg as spla

    from atomx.embedding import charge_transfer_multiplet as ai
    CA.P3_OFFSET = 400                               # keep the explicit 3p bits clear of the bath chain
    name = "NiO"
    s = F.SYSTEMS[name]
    w = F.wannier_inputs(name)
    ini, fin = F.ion_integrals(s["ion"])
    j = json.loads((F.OUT / "nio_delta_from_J_ULR.json").read_text())
    kdd, kpd = F.fpb_kappas("FP-B-JU-ci", name)
    arms = {"FP-B-JU-ci": (w["pd_h_L"], w["pd_V_dL"], {}),
            "ch16o": F.dmft_chain_inputs(w, 16, spin=spin_bath, window=(-9.0, o_edge), hyb_file=hyb_file)}
    if arms_only:
        arms = {k: v for k, v in arms.items() if k in arms_only}
    out = {}
    import fp_nio_two_site_j as T
    h_d = w["pd_h_d"] - T.adc_matrix(adc, kdd)
    for arm, (h_L, V_dL, extra) in arms.items():
        m = ai.mlft_setup(s["n_d"], h_d, h_L, V_dL, ini, fin, U_dd=j["U_dd"], U_pd=j["U_pd"], kappa=kdd,
                          kappa_pd=kpd, **extra, n_d_target=float(w["pd_n_d"]), double_counting="delta",
                          delta_target=j["Delta_star_eV"] if delta is None else delta)
        if weiss:                       # PBE+U(linear response) Weiss field h = 6 J2 on the d spin
            m.initial.spin_field = m.final.spin_field = 6 * json.loads((F.OUT / "nio_j2.json").read_text())["J2_eV"]
        nsh = 1 + len(extra.get("bath_chain", []))
        st_i = ai.ras_states(s["n_d"], 6, 2, nsh if nsh > 1 else True)
        if complete_j:
            hb, ht = complete_exchange(m, st_i, nsh, 6 * json.loads((F.OUT / "nio_j2.json").read_text())["J2_eV"])
            print(f"  exchange: h_bath {hb:.4f} -> h_total {ht:.4f} eV", flush=True)
        st_f = ai.ras_states(s["n_d"], 5, 2, nsh if nsh > 1 else True)
        Hi = ai.build_block(st_i, m.initial)
        Ei, Vi = spla.eigsh(Hi, k=12, which="SA") if Hi.shape[0] > 400 else np.linalg.eigh(Hi.toarray())
        o = np.argsort(Ei)
        Ei, Vi = Ei[o], Vi[:, o]
        Gs, _ = A.relaxed_gammas_ion("Ni2+", st_f, n_scr=n_scr)
        Hf = ai.build_block(st_f, m.final).toarray()
        if pv == "l":               # partial-wave-resolved Re Sigma (pv_operator)
            S_pv, _ = CA.pv_operator(st_f, "Ni2+", n_scr=n_scr)
            Hf = Hf + S_pv
        elif pv:                    # real part of the Auger self-energy, Re Sigma_c = I_c/(2 pi) Gamma_c
            Ic = json.loads((F.OUT / "auger_pv_factors_Ni2p.json").read_text())
            Hf = Hf + sum(Ic[c]["I"] / (2 * np.pi) * G for c, G in Gs.items())
        Ef, Vf = np.linalg.eigh(Hf)
        G = np.real(np.einsum("ji,jk,ki->i", Vf.conj(), sum(Gs.values()), Vf))
        wts = np.exp(-(Ei - Ei[0]) / (ai.KB_EV * 300.0))
        wts /= wts.sum()
        amp = np.zeros(len(Ef))
        for wi, vi in zip(wts, Vi.T, strict=True):
            if wi > 1e-4:
                for q in (-1, 0, 1):
                    amp += wi * np.abs(Vf.conj().T @ ai.apply_dipole(vi, st_i, st_f, q)) ** 2
        om = np.arange(Ef[0] - Ei[0] - 8, Ef[0] - Ei[0] + 40, 0.02)
        mu = np.zeros_like(om)
        for a, ef, g in zip(amp, Ef, G, strict=True):
            if a > 1e-10:
                mu += a * (g / (2 * np.pi)) / ((om - (ef - Ei[0])) ** 2 + (g / 2) ** 2)
        np.savez(os.path.join(OUT, f"nio_auger_on_bath_{arm}{tag}{'_weiss' if weiss else ''}{('_pv' + ('l' if pv == 'l' else '')) if pv else ''}.npz"), omega=om, mu=mu)
        sc = F.score(name, om, mu)
        spl, rat = A.doublet(om, mu)
        br = amp > 1e-6 * amp.max()
        out[arm] = dict(r=sc["pearson_r"], split=spl, ratio=rat, dims=[len(st_i), len(st_f)],
                        Gamma_mean_bright=float(np.average(G[br], weights=amp[br])))
        print(arm, out[arm], flush=True)
    with open(os.path.join(OUT, "nio_auger_on_bath%s%s%s.json" % (tag, "_weiss" if weiss else "", ("_pv" + ("l" if pv == "l" else "")) if pv else "")), "w") as fh:
        fh.write(json.dumps(out, indent=1, default=float))
    return out


def rixs_best(n_shell=16, o_edge=-1.75, hyb_file="nio_dmft_hybridization_U6nb3.npz", adc=False, delta=None,
              xas_tag="_U6nb3s", tag="", complete_j=False):
    """L3 RIXS of the first-principles best XAS model (auger_nb3): two-site-J Delta*, nb=3 spin-resolved
    DMFT chain (O 2p window), level-resolved screened Auger widths as the core-hole damping matrix.
    Incident energy = maximum of the model's own L3 XAS.  Predeclared comparison as fp_rixs_nio.py:
    d-d anchors 1.1 / 1.8 / 3.0 eV (strongest theory peak within +-0.5 eV, deviation reported, no
    fitting) and the spin-flip line 0.125 eV (Chiuzbaian et al. PRL 95, 197402 (2005)); loss
    resolution 0.10 eV FWHM.  Writes rixs_nio_best.json / .npz."""
    import json
    import time

    import fp_xas_atomx as F
    from scipy.signal import find_peaks

    from atomx.embedding import charge_transfer_multiplet as ai
    CA.P3_OFFSET = 400
    name = "NiO"
    s = F.SYSTEMS[name]
    w = F.wannier_inputs(name)
    ini, fin = F.ion_integrals(s["ion"])
    j = json.loads((F.OUT / "nio_delta_from_J_ULR.json").read_text())
    kdd, kpd = F.fpb_kappas("FP-B-JU-ci", name)
    h_L, V_dL, extra = F.dmft_chain_inputs(w, n_shell, spin=True, window=(-9.0, o_edge), hyb_file=hyb_file)
    import fp_nio_two_site_j as T
    h_d = w["pd_h_d"] - T.adc_matrix(adc, kdd)
    m = ai.mlft_setup(s["n_d"], h_d, h_L, V_dL, ini, fin, U_dd=j["U_dd"], U_pd=j["U_pd"], kappa=kdd,
                      kappa_pd=kpd, **extra, n_d_target=float(w["pd_n_d"]), double_counting="delta",
                      delta_target=j["Delta_star_eV"] if delta is None else delta)
    nsh = 1 + len(extra["bath_chain"])
    st_i = ai.ras_states(s["n_d"], 6, 2, nsh)
    st_f = ai.ras_states(s["n_d"], 5, 2, nsh)
    if complete_j:
        complete_exchange(m, st_i, nsh, 6 * json.loads((F.OUT / "nio_j2.json").read_text())["J2_eV"])
    Gs, _ = CA.relaxed_gammas_ion("Ni2+", st_f, n_scr=1)
    Gam = sum(Gs.values())
    xas = np.load(os.path.join(OUT, f"nio_auger_on_bath_ch16o{xas_tag}.npz"))
    om, mu = xas["omega"], xas["mu"]
    i3 = int(np.argmax(mu))
    loss = np.arange(-0.5, 6.0, 0.005)
    t = time.time()
    r = ai.rixs_lanczos(st_i, st_f, m.initial, m.final, omega_in_eV=np.array([om[i3]]), loss_eV=loss,
                        gamma_core_eV=Gam, loss_fwhm_eV=0.10)
    dt = time.time() - t
    y = r.map[0]
    pk, _ = find_peaks(y, prominence=0.01 * y[loss > 0.5].max())
    pk = pk[loss[pk] > 0.5]
    anchors = []
    for a in (1.1, 1.8, 3.0):
        near = [p for p in pk if abs(loss[p] - a) <= 0.5]
        if near:
            p = max(near, key=lambda p: y[p])
            anchors.append({"exp_eV": a, "theory_eV": round(float(loss[p]), 3), "dev_eV": round(float(loss[p] - a), 3)})
        else:
            anchors.append({"exp_eV": a, "theory_eV": None, "dev_eV": None})
    ef, wf = r.final_energies_eV, r.final_weights[0]
    sel = (ef > 0.03) & (ef < 0.5) & (wf > 0.01 * wf.sum())
    spin_flip = float(np.sum(ef[sel] * wf[sel]) / np.sum(wf[sel])) if sel.any() else None
    out = {"omega_in_rel_eV": float(om[i3]), "anchors": anchors, "spin_flip_eV": spin_flip, "spin_flip_exp_eV": 0.125,
           "spin_flip_weight": float(wf[sel].sum() / wf.sum()) if sel.any() else 0.0,
           "peaks_eV": [round(float(loss[p]), 3) for p in pk],
           "peak_heights_rel": [round(float(y[p] / y[pk].max()), 3) for p in pk], "dims": [len(st_i), len(st_f)],
           "time_s": dt}
    print(json.dumps(out), flush=True)
    np.savez(os.path.join(OUT, f"rixs_nio_best{tag}.npz"), loss=loss, intensity=y)
    with open(os.path.join(OUT, f"rixs_nio_best{tag}.json"), "w") as fh:
        fh.write(json.dumps(out, indent=1))
    return out


def ck_test(E_ref_eV=(4.0, 8.0, 14.0), x_exc=None):
    """L2-L3M45 Coster-Kronig, level and energy resolved, on the single-ligand FP-B-JU-ci cluster
    (+ Weiss field + screened Auger widths).  A = sum V[p; 2p, 3d] c+_p c_3d c_2p (direct and exchange
    via ordered pairs (2p,3d), (3d,2p)); final 2p5 d8 states from the core-hole block; channel open
    when E_kin = (E_i - E_L3,0) - x_b - (E_f - E_f,0) > 0, x_b = |x| of the Z+1 threshold exciton
    below the CBM (nio_band_widths.json).  R from the 2p5 3d8 (charge 3) ion at E_ref (sensitivity).
    Predeclared: ratio toward 0.82 by >= 0.05, split within 0.1 eV of 1.02, r >= 0.93."""
    import json

    import fp_xas_atomx as F
    import fp_xas_auger_widths as A
    import scipy.sparse as sps

    from atomx.embedding import charge_transfer_multiplet as ai
    HA = CA.HA
    name = "NiO"
    s = F.SYSTEMS[name]
    w = F.wannier_inputs(name)
    ini, fin = F.ion_integrals(s["ion"])
    j = json.loads((F.OUT / "nio_delta_from_J_ULR.json").read_text())
    kdd, kpd = F.fpb_kappas("FP-B-JU-ci", name)
    if x_exc is None:
        x_exc = abs(json.loads((F.OUT / "nio_band_widths.json").read_text())["zplus1"]["x_eV"])
    m = ai.mlft_setup(s["n_d"], w["pd_h_d"], w["pd_h_L"], w["pd_V_dL"], ini, fin, U_dd=j["U_dd"], U_pd=j["U_pd"],
                      kappa=kdd, kappa_pd=kpd, n_d_target=float(w["pd_n_d"]), double_counting="delta",
                      delta_target=j["Delta_star_eV"])
    m.initial.spin_field = m.final.spin_field = 6 * json.loads((F.OUT / "nio_j2.json").read_text())["J2_eV"]
    st_i = ai.ras_states(s["n_d"], 6, 2, True)
    st_f = ai.ras_states(s["n_d"], 5, 2, True)
    st_c = ai.ras_states(s["n_d"] - 1, 5, 2, True)          # CK final: 2p5, one d electron less
    Ei, Vi = np.linalg.eigh(ai.build_block(st_i, m.initial).toarray())
    Ef, Vf = np.linalg.eigh(ai.build_block(st_f, m.final).toarray())
    Ec, Vc = np.linalg.eigh(ai.build_block(st_c, m.final).toarray())
    Gs, _ = A.relaxed_gammas_ion("Ni2+", st_f, n_scr=1)
    G_aug = np.real(np.einsum("ji,jk,ki->i", Vf.conj(), sum(Gs.values()), Vf))
    wts = np.exp(-(Ei - Ei[0]) / (ai.KB_EV * 300.0))
    wts /= wts.sum()
    amp = np.zeros(len(Ef))
    for wi, vi in zip(wts, Vi.T, strict=True):
        if wi > 1e-4:
            for q in (-1, 0, 1):
                amp += wi * np.abs(Vf.conj().T @ ai.apply_dipole(vi, st_i, st_f, q)) ** 2
    br = np.where(amp > 1e-6 * amp.max())[0]
    E_L3_0 = Ef[br[0]]
    Z, cfg0, q, nd = CA.ION_CONFIGS["Ni2+"]
    at = CA.atomic_setup(120, 60.0, Z, "1s2 2s2 2p5 3s2 3p6 3d8", q + 1)
    cidx = {d: n for n, d in enumerate(st_c)}
    out = {"x_b_eV": x_exc}

    def spectrum(G):
        om = np.arange(Ef[0] - Ei[0] - 8, Ef[0] - Ei[0] + 40, 0.02)
        mu = np.zeros_like(om)
        for a, ef, g in zip(amp, Ef, G, strict=True):
            if a > 1e-10:
                mu += a * (g / (2 * np.pi)) / ((om - (ef - Ei[0])) ** 2 + (g / 2) ** 2)
        sc = F.score(name, om, mu)
        try:
            spl, rat = A.doublet(om, mu)
        except IndexError:
            spl, rat = None, None
        return dict(r=sc["pearson_r"], split=spl, ratio=rat)

    out["no_CK"] = spectrum(G_aug)
    print("no CK", out["no_CK"], flush=True)
    for Eref in E_ref_eV:
        pairs = [("2p", "3d"), ("3d", "2p")]
        R = {AB: CA.channel_integrals(at, *AB, final_state_orbitals=True, E_kin=Eref / HA)[0] for AB in pairs}
        # drop the direct k=0 monopole (2p->2p scalar): it cannot move the 2p hole (not CK); it is
        # the excited 3d electron autoionising into the band, treated by the band-width model
        R[("2p", "3d")] = {lk: v for lk, v in R[("2p", "3d")].items() if lk[1] != 0}
        mats, dets = CA.amplitude_channel(R, pairs, list(st_f))
        P = sps.csr_matrix((np.ones(len(dets)), ([cidx[d] for d in dets], range(len(dets)))),
                           shape=(len(st_c), len(dets)))
        Ekin = (Ef[:, None] - E_L3_0) - x_exc - (Ec[None, :] - Ec[0])          # (initial level, CK final)
        open_ = Ekin > 0
        Gck = np.zeros(len(Ef))
        for Am in mats:
            M = Vc.conj().T @ (P @ Am).toarray() @ Vf                          # (CK final, level)
            Gck += np.sum(np.abs(M.T) ** 2 * open_, axis=1)
        Gck *= 2 * np.pi * HA
        isl2 = (Ef - E_L3_0) > 10.0
        res = spectrum(G_aug + Gck)
        res.update(Gck_L2_mean=float(np.average(Gck[br][isl2[br]], weights=amp[br][isl2[br]])),
                   Gck_L3_mean=float(np.average(Gck[br][~isl2[br]], weights=amp[br][~isl2[br]])),
                   Gck_L2_range=[float(Gck[br][isl2[br]].min()), float(Gck[br][isl2[br]].max())])
        out[f"E_ref={Eref}"] = res
        print("CK E_ref", Eref, res, flush=True)
    with open(os.path.join(OUT, "nio_coster_kronig.json"), "w") as fh:
        fh.write(json.dumps(out, indent=1, default=float))
    return out


def exchange_condition(n_shell=16, deltas=(2.5, 3.0, 3.5, 4.0, 4.8, 5.5, 6.0, 6.5, 7.0, 8.0),
                       hyb_file="nio_dmft_hybridization.npz", tag=""):
    """Single-site first-principles DC for the spin-resolved DMFT bath: the AFM bath carries the
    neighbours' exchange field, so the impurity d8 triplet splits, E(M_S=-1) - E(M_S=+1) = 2 h_eff.
    Condition h_eff = 6 J2 (PBE+U linear response, nio_j2.json) fixes Delta.  No Weiss field added.
    Writes nio_dmft_exchange_condition.json."""
    import json

    import fp_xas_atomx as F
    import scipy.sparse as sps
    import scipy.sparse.linalg as spla

    from atomx.embedding import charge_transfer_multiplet as ai
    name = "NiO"
    s = F.SYSTEMS[name]
    w = F.wannier_inputs(name)
    ini, fin = F.ion_integrals(s["ion"])
    j = json.loads((F.OUT / "nio_delta_from_J_ULR.json").read_text())
    kdd, kpd = F.fpb_kappas("FP-B-JU-ci", name)
    h_target = 6 * json.loads((F.OUT / "nio_j2.json").read_text())["J2_eV"]
    h_L, V_dL, extra = F.dmft_chain_inputs(w, n_shell, spin=True, hyb_file=hyb_file)
    nsh = 1 + len(extra["bath_chain"])
    st = ai.ras_states(s["n_d"], 6, 2, nsh)
    bath_bits = list(range(ai.ND, ai.NS)) + list(range(ai.NT, ai.NT + ai.ND * (nsh - 1)))
    up = [b for b in list(range(ai.ND)) + bath_bits if (b - (0 if b < ai.NT else ai.NT)) % 2 == 0]
    dn = [b for b in list(range(ai.ND)) + bath_bits if b not in up]
    Sz = sps.diags([0.5 * (sum((x >> b) & 1 for b in up) - sum((x >> b) & 1 for b in dn)) for x in st])
    Sz = Sz - sps.identity(len(st)) * float(np.mean(Sz.diagonal()[:1]) * 0)   # absolute Sz
    out = {"h_target_eV": h_target}
    for d in deltas:
        m = ai.mlft_setup(s["n_d"], w["pd_h_d"], h_L, V_dL, ini, fin, U_dd=j["U_dd"], U_pd=j["U_pd"], kappa=kdd,
                          kappa_pd=kpd, **extra, n_d_target=float(w["pd_n_d"]), double_counting="delta",
                          delta_target=d)
        H = ai.build_block(st, m.initial)
        E, V = spla.eigsh(H, k=6, which="SA")
        o = np.argsort(E)
        E, V = E[o], V[:, o]
        sz = np.array([np.real(np.vdot(v, Sz @ v)) for v in V.T])
        sz0 = sz - np.round(np.median(sz[:3]))                          # relative to the M_S = 0 member
        i_p, i_m = int(np.argmax(sz0[:3])), int(np.argmin(sz0[:3]))
        split = float(E[i_m] - E[i_p])
        out[f"{d:.2f}"] = dict(E=(E[:6] - E[0]).tolist(), Sz=sz.tolist(), split_eV=split, h_eff_eV=split / 2,
                               weights=m.weights)
        print(f"Delta {d:4.2f}: E-E0 {np.round(E[:4] - E[0], 4)} Sz {np.round(sz[:4], 3)} -> h_eff {split / 2:.4f} "
              f"(target {h_target:.4f})", flush=True)
    with open(os.path.join(OUT, f"nio_dmft_exchange_condition{tag}.json"), "w") as fh:
        fh.write(json.dumps(out, indent=1, default=float))
    return out


if __name__ == "__main__":
    {"hyb": hyb, "star": star, "scan": delta_scan, "auger": auger_on_bath, "auger_weiss": lambda: auger_on_bath(weiss=True),
     "auger_weiss_pv": lambda: auger_on_bath(weiss=True, pv=True), "ck": ck_test,
     "auger_weiss_pvl": lambda: auger_on_bath(weiss=True, pv="l"),
     "jcond": exchange_condition,
     "scan_s": lambda: delta_scan(deltas=(2.6, 2.8, 3.0, 3.2, 3.5), spin=True),
     "hyb_nb": lambda: (hyb_contour("afm_U6.59J1.165_nb1.pkl", "nio_dmft_hybridization_U6nb1.npz"),
                        hyb_contour("afm_U6.59J1.165_nb3.pkl", "nio_dmft_hybridization_U6nb3.npz")),
     "jcond_nb": lambda: [exchange_condition(hyb_file=f"nio_dmft_hybridization_U6nb{k}.npz", tag=f"_U6nb{k}")
                          for k in (1, 3)],
     "scan_nb3": lambda: delta_scan(hyb_file="nio_dmft_hybridization_U6nb3.npz", tag="_U6nb3", spin=True,
                                    deltas=(3.45, 4.8, 6.0)),
     "auger_nb3": lambda: auger_on_bath(hyb_file="nio_dmft_hybridization_U6nb3.npz", spin_bath=True, tag="_U6nb3s",
                                        arms_only=("ch16o",)),
     "auger_nb3_edges": lambda: [auger_on_bath(hyb_file="nio_dmft_hybridization_U6nb3.npz", spin_bath=True,
                                               tag=f"_U6nb3s_e{-e:.2f}", arms_only=("ch16o",), o_edge=e)
                                 for e in (-1.5, -2.0, -1.25, -2.5)],
     "rixs_best": rixs_best,
     "repro_pbe": lambda d: (auger_on_bath(hyb_file="nio_dmft_hybridization_U6nb3.npz", spin_bath=True,
                                           tag=f"_U6nb3s_aDCpbe_D{d:.3f}_J", arms_only=("ch16o",), adc="pbe",
                                           delta=d, complete_j=True),
                             rixs_best(adc="pbe", delta=d, xas_tag=f"_U6nb3s_aDCpbe_D{d:.3f}_J",
                                       tag=f"_U6nb3s_aDCpbe_D{d:.3f}_J", complete_j=True)),
     "repro_j": lambda: [(auger_on_bath(hyb_file="nio_dmft_hybridization_U6nb3.npz", spin_bath=True, tag=t,
                                        arms_only=("ch16o",), adc=a, delta=d, complete_j=True),
                          rixs_best(adc=a, delta=d, xas_tag=t, tag=t, complete_j=True))
                         for t, a, d in (("_U6nb3s_D4.669_J", False, 4.669), ("_U6nb3s_aDC_D4.520_J", True, 4.520))],
     "repro": lambda: [(auger_on_bath(hyb_file="nio_dmft_hybridization_U6nb3.npz", spin_bath=True, tag=t,
                                      arms_only=("ch16o",), adc=a, delta=d),
                        rixs_best(adc=a, delta=d, xas_tag=t, tag=t))
                       for t, a, d in (("_U6nb3s_D4.669", False, 4.669), ("_U6nb3s_aDC_D4.520", True, 4.520))],
     "hyb_u6": lambda: hyb(pkl="afm_U6.59J1.165.pkl", out="nio_dmft_hybridization_U6.npz"),
     "jcond_u6": lambda: exchange_condition(hyb_file="nio_dmft_hybridization_U6.npz", tag="_U6"),
     "scan_u6": lambda: (delta_scan(hyb_file="nio_dmft_hybridization_U6.npz", tag="_U6", deltas=(3.4, 4.8, 6.0, 7.0)),
                         delta_scan(hyb_file="nio_dmft_hybridization_U6.npz", tag="_U6", spin=True,
                                    deltas=(3.4, 4.8, 6.0, 7.0)))}[sys.argv[1] if len(sys.argv) > 1 else "hyb"](*[float(a) for a in sys.argv[2:]])
