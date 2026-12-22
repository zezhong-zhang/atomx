"""Does the NiO E(3T2) deficit depend on how the correlated d orbitals are defined?

One PBE calculation (ABACUS v3.11, /data/runs/abacus_nio_hse_v311/pbe unless FP_NIO_RUN is set), the
fp_nio_dps_frame construction with
  frame  : "dps" (O 2p + Ni 3d/4s/4p, 12 WFs; bands 14/16/18) or "pd" (O 2p + Ni 3d, 8 WFs; bands 8/10),
  dtrial : "natural" (occupied natural orbital of the two d zetas), "zeta0", "zeta1" (one d zeta),
the PBE-consistent aspherical DC evaluated with each frame's own d density matrix, and the same
cluster (Delta* 4.669, U, kappa, 8 hole + 4 particle shells).

Declared before running (2026-12-22): if every definition gives E(3T2) <= 0.7 eV the d definition is
not the cause of the deficit; if some reach 1.1 +- 0.15 and others do not, the result is definition
dependent and the spread is reported (no definition is picked by agreement with experiment).
A trial whose window projection is rank deficient (min singular value < 0.05; zeta1 alone, the
diffuse polarisation zeta, gives n_d ~ 0.5) is not a d definition and is recorded as invalid.
Writes output/fp_xas/nio_d_definition.json.
"""
import json
import os
import time

os.environ.setdefault("FP_NIO_RUN", "/data/runs/abacus_nio_hse_v311/pbe")

import fp_nio_dps_frame as M  # noqa: E402
import fp_nio_hse_aspherical as H  # noqa: E402
import fp_xas_atomx as F  # noqa: E402
import numpy as np  # noqa: E402

VARIANTS = [("dps", d, nb) for d in ("natural", "zeta0", "zeta1") for nb in (14.0, 16.0, 18.0)] + \
           [("pd", d, nb) for d in ("natural", "zeta0", "zeta1") for nb in (8.0, 10.0)]


def main():
    sk = H.slater_integrals(H.OMEGA)
    out = []
    for frame, dtrial, nb in VARIANTS:
        t = time.time()
        try:
            om, gam, h_d, info = M.build(nb, frame=frame, dtrial=dtrial)
        except Exception as exc:  # rank-deficient window etc.: record, do not drop silently
            out.append({"frame": frame, "dtrial": dtrial, "n_bands": nb, "error": repr(exc)})
            print(frame, dtrial, nb, "ERROR", repr(exc), flush=True)
            continue
        if info["min_singular"] < 0.05:   # trial not representable in the window: not a valid d definition
            out.append({"frame": frame, "dtrial": dtrial, "n_bands": nb, "invalid": "rank-deficient projection",
                        "min_singular": info["min_singular"], "n_d": info["n_d"]})
            print(frame, dtrial, nb, "INVALID rank-deficient, n_d", round(info["n_d"], 3), flush=True)
            (F.OUT / "nio_d_definition.json").write_text(json.dumps(out, indent=1))
            continue
        rho = np.asarray(info["rho_d"])
        D = H.dc_matrices(rho, sk)
        hd = h_d - D["PBE"]
        occ = om < 0
        dw = om[1] - om[0]
        r = {"frame": frame, "dtrial": dtrial, "n_bands": nb, "min_singular": info["min_singular"],
             "n_d": info["n_d"], "rho_eg_t2g": [float(np.diag(rho)[[0, 3]].mean()), float(np.diag(rho)[[1, 2, 4]].mean())],
             "tenDq_hd_raw": H.split(h_d), "aDC_PBE_eg_minus_t2g": H.split(D["PBE"]), "tenDq_hd_after_dc": H.split(hd),
             "V2_occ_eg_t2g": [float(gam[[0, 3]][:, occ].sum(1).mean() * dw), float(gam[[1, 2, 4]][:, occ].sum(1).mean() * dw)],
             "V2_emp_eg_t2g": [float(gam[[0, 3]][:, ~occ].sum(1).mean() * dw), float(gam[[1, 2, 4]][:, ~occ].sum(1).mean() * dw)],
             "E_3T2": M.t2(om, gam, hd, 8, 4, 2)[0], "time_s": time.time() - t}
        out.append(r)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
        (F.OUT / "nio_d_definition.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
