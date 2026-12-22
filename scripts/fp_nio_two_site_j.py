"""Two-site (Ni-O-Ni, 180 deg) superexchange J(Delta) of the FP-B-JU-ci cluster and the Delta* at
which J equals the PBE+U(linear response) J2 (output/fp_xas/nio_j2.json).

J from the lowest S_tot = 0 and S_tot = 1 states of the two S = 1 ions (E1 - E0 = J for H = J S_A.S_B):
the 9 lowest eigenvalues are grouped 1 + 3 + 5 (spin-orbit splitting << J is averaged per group).
Basis: n_d >= 8 per site, <= max_ligand_holes holes (converged at 3-4, docs/trace cont. 16),
n_min = 7 adds the Mott-Hubbard d7 d9 channel.
Options: aDC = subtract the kappa-scaled aspherical (F2, F4) HF mean field of the PBE d density
from both sites' d levels (charge_transfer_multiplet.multipole_mean_field).  Writes nio_delta_from_J_ULR[_aDC].json
(the plain file is rewritten only with --write).

Usage: python fp_nio_two_site_j.py [--adc] [--holes 3] [--write]
"""
import json
import sys
import time

import fp_xas_atomx as F
import numpy as np
import scipy.sparse.linalg as spla
from scipy.optimize import brentq

from atomx.embedding import charge_transfer_multiplet as ai
from atomx.embedding import two_site_multiplet as ts


def adc_matrix(adc, kdd):
    """adc: False | True (HF multipole field, kappa F) | "pbe" (aspherical PBE field, fp_nio_pbe_aspherical)."""
    w = F.wannier_inputs("NiO")
    if adc == "pbe":
        return np.array(json.loads((F.OUT / "nio_pbe_aspherical_dc.json").read_text())["M_PBE"])
    return F.aspherical_dc("NiO", w["pd_rho"], kdd) if adc else np.zeros((5, 5))


def params(delta, adc=False):
    s = F.SYSTEMS["NiO"]
    w = F.wannier_inputs("NiO")
    ini, fin = F.ion_integrals(s["ion"])
    j = json.loads((F.OUT / "nio_delta_from_J_ULR.json").read_text())
    kdd, kpd = F.fpb_kappas("FP-B-JU-ci", "NiO")
    h_d = w["pd_h_d"] - adc_matrix(adc, kdd)
    m = ai.mlft_setup(s["n_d"], h_d, w["pd_h_L"], w["pd_V_dL"], ini, fin, U_dd=j["U_dd"], U_pd=j["U_pd"],
                      kappa=kdd, kappa_pd=kpd, n_d_target=float(w["pd_n_d"]), double_counting="delta",
                      delta_target=delta)
    h1 = np.load(F.OUT / "wannier" / "NiO_2site.npz")["h1"].astype(complex)
    dadc = adc_matrix(adc, kdd)
    for o in (0, 10):
        h1[o:o + 5, o:o + 5] += m.delta_eps_d * np.eye(5) - dadc
    F0 = ai.slater_F0(j["U_dd"], kdd * ini.F2dd, kdd * ini.F4dd)
    return ts.TwoSiteParameters(h1=h1, F0dd_A=F0, F2dd_A=kdd * ini.F2dd, F4dd_A=kdd * ini.F4dd, F0dd_B=F0,
                                F2dd_B=kdd * ini.F2dd, F4dd_B=kdd * ini.F4dd, zeta_d=ini.zeta_d)


_ST = {}


def J_of(delta, adc=False, holes=3):
    key = holes
    if key not in _ST:
        _ST[key] = ts.two_site_states(8, 6, holes, n_min=7)
    st = _ST[key]
    H = ts.build_block(st, params(delta, adc))
    E = np.sort(spla.eigsh(H, k=12, which="SA", tol=1e-11)[0])
    e0, e1 = E[0], E[1:4].mean()
    return float(e1 - e0)


if __name__ == "__main__":
    adc = "pbe" if "--adc-pbe" in sys.argv else ("--adc" in sys.argv)
    holes = int(sys.argv[sys.argv.index("--holes") + 1]) if "--holes" in sys.argv else 3
    target = json.loads((F.OUT / "nio_j2.json").read_text())["J2_eV"]
    t = time.time()
    for d in (4.0, 4.79, 6.0):
        print(f"Delta {d}: J = {1e3 * J_of(d, adc, holes):.2f} meV (target {1e3 * target:.2f}) "
              f"[{time.time() - t:.0f}s, dim {len(_ST[holes])}]", flush=True)
    dstar = brentq(lambda d: J_of(d, adc, holes) - target, 3.0, 8.0, xtol=1e-3)
    print(f"Delta* = {dstar:.3f} eV (aDC={adc}, holes={holes})", flush=True)
    j = json.loads((F.OUT / "nio_delta_from_J_ULR.json").read_text())
    if adc:
        (F.OUT / f"nio_delta_from_J_ULR_aDC{'pbe' if adc == 'pbe' else ''}.json").write_text(json.dumps(
            dict(j, Delta_star_eV=dstar, aDC=True, holes=holes, J_target_meV=1e3 * target), indent=1))
