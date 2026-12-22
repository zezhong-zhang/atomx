# ruff: noqa: B023  (closures are evaluated inside the same loop iteration)
"""Ab initio Slater reduction for Ni III 3d8: relativistic CI with core-polarisation configurations.

Compares atomx CI (Dirac-Coulomb, B-spline, DF orbitals of the configuration average)
fine-structure levels of the 3d8 manifold with NIST ASD, and converts each CI space into an
'effective kappa' by fitting the scaled-DF model (F2, F4 x kappa, DF zeta_3d) to the CI levels
(no experimental input in that conversion).  Spaces are fixed in advance:
  S0  3p6 3d8
  S1  + 3p4 3d10, 3s1 3p6 3d9               (3p^2 -> 3d^2, 3s -> 3d)
  S2  S1 + 3p5 3d8 4f1, 3p6 3d7 4d1, 3p6 3d7 4s1
Orbital optimisation: "gs" = atomx default MCDHF on the ground level; "eol" = extended
optimised levels, statistical average of the nine 3d8 fine-structure levels (CIStateAverage),
so correlation orbitals are not biased toward 3F4 (the S2-gs run over-lowered the ground term).
"""
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from atomx import Atom, Basis, Correlation
from atomx.embedding import charge_transfer_multiplet as ai
from atomx.embedding.impurity import _soc_matrix  # noqa: F401
from atomx.physics.csf.state_average import CIStateAverage

CM_EV = 1 / 8065.543937
NIST = {8: [0.0, 23108.7], 6: [1360.7], 4: [2269.6, 14031.6, 16661.6], 2: [16977.8], 0: [17230.7, 52532.0]}
CORE = "1s2 2s2 2p6 3s2 "
SPACES = {
    "S0": ["3p6 3d8"],
    "S1": ["3p6 3d8", "3p4 3d10", "3s1 3p6 3d9"],
    "S2": ["3p6 3d8", "3p4 3d10", "3s1 3p6 3d9", "3p5 3d8 4f1", "3p6 3d7 4d1", "3p6 3d7 4s1"],
    "S3": ["3p6 3d8", "3p4 3d10", "3s1 3p6 3d9", "3p6 3d7 4d1", "3p6 3d6 4d2"],   # + 3d radial pair correlation
    "S4": ["3p6 3d8", "3p4 3d10", "3s1 3p6 3d9", "3p6 3d7 4d1", "3p6 3d6 4d2", "3p6 3d6 4f2"],  # + angular (f) pairs
    "S5": ["3p6 3d8", "3p4 3d10", "3s1 3p6 3d9", "3p6 3d7 4d1", "3p6 3d6 4d2", "3p6 3d6 4f2",
           "3p4 3d9 4d1"],                                                          # + 3p2 -> 3d 4d
}
OUT = Path(__file__).resolve().parents[1] / "output" / "fp_xas" / "kappa_ci_ni3.json"


EOL = CIStateAverage(states=tuple((j2, 1, r, 1) for j2, n in ((8, 2), (6, 1), (4, 3), (2, 1), (0, 2))
                                   for r in range(n)), statistical=True)


def ci_levels(cfgs, opt="gs"):
    full = [(CORE + c).replace("3s2 3s1", "3s1") for c in cfgs]
    full = [f if "3s1" not in f else f.replace("3s2 ", "") for f in full]
    kw = {"correlation": Correlation(state_average=EOL, max_determinants=12000)} if opt == "eol" else {}
    a = Atom(28, charge=2, config=full, basis=Basis(ns=90, ks=9, r_max=40.0), corrections="none", **kw)
    a.solve()
    rows = a.result.level_table
    E0 = rows[0]["E_hartree"]
    by = {}
    for r in rows:
        by.setdefault(r["twoJ"], []).append((r["E_hartree"] - E0) * 27.211386245988)
    return {j: sorted(v)[:len(NIST[j])] for j, v in by.items() if j in NIST}


def model_levels(k, F2, F4, zd):
    b = ai.BlockParameters(h_d=np.zeros((5, 5)), F0dd=0, F2dd=k * F2, F4dd=k * F4, zeta_d=zd)
    st = ai.ras_states(8, 6, 0, False)
    H = ai.build_block(st, b).toarray()
    E, V = np.linalg.eigh(H)
    # J of each eigenstate from degeneracy (2J+1)
    lv = []
    for e in E - E[0]:
        if lv and e - lv[-1][0] < 1e-7:
            lv[-1][1] += 1
        else:
            lv.append([e, 1])
    by = {}
    for e, g in lv:
        by.setdefault(g - 1, []).append(e)
    return {j: sorted(v)[:len(NIST[j])] for j, v in by.items() if j in NIST}


def flat(d):
    return np.array([e for j in sorted(NIST) for e in d[j]])


nist = flat({j: [e * CM_EV for e in v] for j, v in NIST.items()})
ion = ai.dirac_fock_ion(28, 8, zeta_p_method="koopmans").initial
res = {}
prev = json.loads(OUT.read_text()) if OUT.exists() else {}
runs = ([(n, c, "gs") for n, c in SPACES.items() if n not in ("S4", "S5")]
        + [(n + "-eol", c, "eol") for n, c in SPACES.items() if n != "S0"])
for name, cfgs, opt in runs:
    if name in prev and "failed" not in prev[name]:
        res[name] = prev[name]
        print(name, "cached", prev[name]["kappa_eff"], flush=True)
        continue
    t = time.time()
    try:
        ci = flat(ci_levels(cfgs, opt))
    except Exception as exc:                                   # recorded, not hidden
        res[name] = {"failed": repr(exc)}
        print(name, "FAILED", exc, flush=True)
        continue
    k = float(least_squares(lambda x: flat(model_levels(x[0], ion.F2dd, ion.F4dd, ion.zeta_d)) - ci, [0.9]).x[0])
    res[name] = {"configs": cfgs, "orbitals": opt, "levels_eV": ci.round(4).tolist(), "nist_eV": nist.round(4).tolist(),
                 "rms_vs_nist_eV": float(np.sqrt(np.mean((ci - nist) ** 2))), "kappa_eff": round(k, 4),
                 "seconds": round(time.time() - t, 1)}
    print(name, json.dumps(res[name]), flush=True)
OUT.write_text(json.dumps(res, indent=1))
