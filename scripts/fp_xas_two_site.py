"""NiO L2,3 XAS with the two-site (Ni-O-Ni, 180-degree) charge-transfer cluster.

Same inputs as FP-B-*-ci (CI kappa_dd / kappa_pd, PBE Wannier one-body, U_dd/U_pd and the
double-counting shift of the matching single-site model), plus the correlated next-nearest Ni
(two_site_multiplet).  Tests whether nonlocal screening by a neighbouring NiO6 narrows the L2 doublet
(single-site 1.28 / 1.42 eV vs experiment 1.01 eV).  Usage:
  PYTHONPATH=src python scripts/fp_xas_two_site.py FP-B2-lit-ci FP-B2-fll-ci
"""
import json
import sys
import time

import fp_xas_atomx as F
import numpy as np
from scipy.signal import find_peaks

from atomx.embedding import charge_transfer_multiplet as ai
from atomx.embedding import two_site_multiplet as ts

NAME = "NiO"


def params(model):
    single = model.replace("FP-B2", "FP-B")
    s, u = F.SYSTEMS[NAME], F.U_LIT[NAME]
    w = F.wannier_inputs(NAME)
    ini, fin = F.ion_integrals(s["ion"])
    kdd, kpd = F.fpb_kappas(single, NAME)
    dc = F.FPB_DC[single]
    delta = u["delta"]
    if single == "FP-B-JU-ci":       # all-first-principles U and J-condition Delta (see fp_xas_atomx)
        j = json.loads((F.OUT / "nio_delta_from_J_ULR.json").read_text())
        u = dict(u, U_dd=j["U_dd"], U_pd=j["U_pd"])
        delta = j["Delta_star_eV"]
    m = ai.mlft_setup(s["n_d"], w["pd_h_d"], w["pd_h_L"], w["pd_V_dL"], ini, fin, U_dd=u["U_dd"], U_pd=u["U_pd"],
                      kappa=kdd, kappa_pd=kpd, n_d_target=float(w["pd_n_d"]), double_counting=dc,
                      delta_target=delta if dc == "delta" else None)
    h1 = np.load(F.OUT / "wannier" / "NiO_2site.npz")["h1"].astype(complex)
    h1[0:5, 0:5] += m.delta_eps_d * np.eye(5)
    h1[10:15, 10:15] += m.delta_eps_d * np.eye(5)
    F0i = ai.slater_F0(u["U_dd"], kdd * ini.F2dd, kdd * ini.F4dd)
    F0f = ai.slater_F0(u["U_dd"], kdd * fin.F2dd, kdd * fin.F4dd)
    pd = {"F0pd": ai.slater_F0pd(u["U_pd"], kpd * fin.G1pd, kpd * fin.G3pd), "F2pd": kpd * fin.F2pd,
          "G1pd": kpd * fin.G1pd, "G3pd": kpd * fin.G3pd}
    h1f = h1.copy()
    h1f[0:5, 0:5] -= ai.closed_core_shift(pd) * np.eye(5)
    pi = ts.TwoSiteParameters(h1=h1, F0dd_A=F0i, F2dd_A=kdd * ini.F2dd, F4dd_A=kdd * ini.F4dd, F0dd_B=F0i,
                              F2dd_B=kdd * ini.F2dd, F4dd_B=kdd * ini.F4dd, zeta_d=ini.zeta_d)
    pf = ts.TwoSiteParameters(h1=h1f, F0dd_A=F0f, F2dd_A=kdd * fin.F2dd, F4dd_A=kdd * fin.F4dd, F0dd_B=F0i,
                              F2dd_B=kdd * ini.F2dd, F4dd_B=kdd * ini.F4dd, zeta_d=fin.zeta_d,
                              zeta_p=fin.zeta_p, pd=pd)
    return pi, pf, fin.zeta_p, m


def doublet(E, mu):
    i3 = np.argmax(mu)
    rel = E - E[i3]
    pk, _ = find_peaks(mu * ((rel > 14) & (rel < 21)), prominence=0.005 * mu.max())
    top = sorted(pk, key=lambda i: -mu[i])[:2]
    return float(abs(rel[top[0]] - rel[top[1]])), sorted(float(rel[i]) for i in top)


if __name__ == "__main__":
    for model in sys.argv[1:] or ["FP-B2-lit-ci", "FP-B2-fll-ci"]:
        t = time.time()
        pi, pf, zp, m = params(model)
        lz = ts.two_site_lanczos(8, pi, pf, max_ligand_holes=2)
        om = np.arange(-150.0, 150.0, 0.05)
        sp0 = lz.spectrum(om, F.GAMMA_L3, F.GAMMA_L3, 1e9)
        onset = float(om[np.argmax(sp0 >= 0.05 * sp0.max())])
        om = np.arange(onset - 8.0, onset + 1.5 * zp + 25.0, 0.02)
        cut = F.split_point(om, lz.spectrum(om, F.GAMMA_L3, F.GAMMA_L3, 1e9), onset, zp)
        mu = lz.spectrum(om, F.GAMMA_L3, F.GAMMA_L2, cut)
        sc = F.score(NAME, om, mu)
        sp, pos = doublet(om, mu)
        out = {"model": model, "r": sc["pearson_r"], "L2_doublet_eV": round(sp, 3), "L2_peaks_rel_eV": pos, "dims": lz.dims,
               "Delta_single_site_eV": m.charge_transfer_energy, "n_ground": len(lz.ground_weights),
               "seconds": round(time.time() - t, 1)}
        np.savez(F.OUT / f"atomx_{model}_{NAME}.npz", omega=om, mu=mu, meta=json.dumps(out))
        print(json.dumps(out), flush=True)
