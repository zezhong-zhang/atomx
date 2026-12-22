"""Where does E(3T2) come from in the single-frame NiO cluster?  Channel switch-off diagnostic.

For a saved d+p+s frame (fp_nio_dps_frame npz) with its consistent aspherical DC
(fp_nio_hse_aspherical: PBE-aDC for a PBE frame, HSE-aDC for an HSE frame), E(3T2) of the cluster
with every combination of
  * occupied bath (hole chain: O 2p charge transfer) on / off,
  * empty bath (particle chain: Ni 4s/4p + O/empty bands) on / off.
"Off" sets the d-bath hopping of that chain to zero and keeps its site energies, so the scalar
d level (Delta* 4.669 referenced to the first hole-chain site) is the same in all four runs.
Everything else is fp_nio_dps_frame.t2 (8 hole + 4 particle shells, <= 2 excitations).

Diagnostic only (2026-12-22): no parameter is tuned; it locates the channel of the 10Dq deficit.
Usage: fp_nio_dd_channels.py TAG DC NB   e.g.  _hse311 HSE 16
Writes output/fp_xas/nio_dd_channels{TAG}_nb{NB}.json.
"""
import json
import sys

import fp_nio_dps_frame as M
import fp_nio_hse_aspherical as H
import fp_xas_atomx as F
import numpy as np
import scipy.sparse.linalg as spla

from atomx.embedding import charge_transfer_multiplet as ai


def e3t2(om, gam, h_d, *, hole_on: bool, part_on: bool, n_hole=8, n_part=4, max_exc=2):
    s = F.SYSTEMS["NiO"]
    w = F.wannier_inputs("NiO")
    ini, fin = F.ion_integrals(s["ion"])
    j = json.loads((F.OUT / "nio_delta_from_J_ULR.json").read_text())
    kdd, kpd = F.fpb_kappas("FP-B-JU-ci", "NiO")
    occ, emp = om < 0.0, om > 0.0
    hole = M.chain(om[occ], gam[:, occ], n_hole)
    part = M.chain(om[emp], gam[:, emp], n_part)
    V1 = hole[0][1] if hole_on else 0 * hole[0][1]
    m = ai.mlft_setup(s["n_d"], h_d, hole[0][0], V1, ini, fin, U_dd=j["U_dd"], U_pd=j["U_pd"], kappa=kdd,
                      kappa_pd=kpd, bath_chain=hole[1:], n_d_target=float(w["pd_n_d"]),
                      double_counting="delta", delta_target=M.DELTA)
    if part_on:
        m.initial.particle_chain = part
        npart = n_part
    else:
        m.initial.particle_chain = None
        npart = 0
    st = ai.ras_states_ph(s["n_d"], 6, max_exc, n_hole, npart)
    Hm = ai.build_block(st, m.initial)
    E, V = spla.eigsh(Hm, k=14, which="SA", tol=1e-10)
    o = np.argsort(E)
    E, V = E[o], V[:, o]
    nd = ai.d_number_diagonal(st)
    nd_g = float(np.mean([np.real(np.vdot(V[:, i], nd * V[:, i])) for i in range(3)]))
    return {"E_3T2": float(E[3:12].mean() - E[0:3].mean()), "dim": len(st), "n_d_ground": nd_g,
            "low_levels": (E - E[0]).round(3).tolist()}


def main(tag="_hse311", dc="HSE", nb=16):
    z = np.load(F.OUT / f"nio_dps_hybridization{tag}_nb{nb}.npz")
    sk = H.slater_integrals(H.OMEGA)
    D = H.dc_matrices(z["rho_d"], sk)
    h_d = z["h_d"] - D[dc]
    res = {"tag": tag, "dc": dc, "nb": nb, "tenDq_hd_after_dc": H.split(h_d)}
    for hole_on in (False, True):
        for part_on in (False, True):
            key = f"hole={'on' if hole_on else 'off'},particle={'on' if part_on else 'off'}"
            res[key] = e3t2(z["om"], z["gam"], h_d, hole_on=hole_on, part_on=part_on)
            print(key, round(res[key]["E_3T2"], 4), "n_d", round(res[key]["n_d_ground"], 3), flush=True)
    (F.OUT / f"nio_dd_channels{tag}_nb{nb}.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0] if a else "_hse311", a[1] if len(a) > 1 else "HSE", int(a[2]) if len(a) > 2 else 16)
