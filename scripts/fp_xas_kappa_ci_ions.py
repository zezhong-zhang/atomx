# ruff: noqa: B023  (closures are evaluated inside the same loop iteration)
"""Ab initio kappa_dd for Ti III (3d2), Fe IV (3d5), Ni III (3d8) with the S5-eol CI recipe
validated on Ni III (scripts/fp_xas_kappa_ci.py: kappa_eff 0.823 vs NIST 0.821):

  3p6 3d^n + 3p4 3d^(n+2) + 3s1 3p6 3d^(n+1) + 3d^(n-1) 4d1 + 3d^(n-2) 4d2 + 3d^(n-2) 4f2
  + 3p4 3d^(n+1) 4d1   (S3 recipe = first five, kept in the output under "<ion> S3"),
  orbitals optimised on the statistical average of all 3d^n fine-structure levels (EOL).

kappa_eff: least-squares scale of the bare DF F2/F4 (with DF zeta_3d) reproducing the CI
levels -- no experimental input.  NIST ASD levels are printed for validation only.
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from atomx import Atom, Basis, Correlation
from atomx.embedding import charge_transfer_multiplet as ai
from atomx.physics.csf.state_average import CIStateAverage

ROOT = Path(__file__).resolve().parents[1]
LEV = ROOT / "output" / "nist_spectra" / "raw" / "levels"
OUT = ROOT / "output" / "fp_xas" / "kappa_ci_ions.json"
CM_EV = 1 / 8065.543937
IONS = {"Ti III": (22, 2, "asd.022002"), "Fe IV": (26, 5, "asd.026003"), "Ni III": (28, 8, "asd.028002")}


def nist_levels(fname, n):
    out, cur = {}, None
    for ln in (LEV / fname).read_text(encoding="utf-8", errors="ignore").split("\n"):
        c = ln.split("|")
        if len(c) < 4:
            continue
        if c[0].strip():
            cur = c[0].strip()
        E = re.sub(r"[^\d.]", "", c[3])
        J = c[2].strip()
        if cur and cur.split(".")[-1] == f"3d{n}" and E and J:
            num, _, den = J.partition("/")
            out.setdefault(int(round(2 * float(num) / float(den or 1))), []).append(float(E) * CM_EV)
    return {j: sorted(v) for j, v in out.items()}


def model_levels(n, F2, F4, zd, k):
    b = ai.BlockParameters(h_d=np.zeros((5, 5)), F0dd=0, F2dd=k * F2, F4dd=k * F4, zeta_d=zd)
    E = np.linalg.eigvalsh(ai.build_block(ai.ras_states(n, 6, 0, False), b).toarray())
    lv = []
    for e in E - E[0]:
        if lv and e - lv[-1][0] < 1e-7:
            lv[-1][1] += 1
        else:
            lv.append([e, 1])
    by = {}
    for e, g in lv:
        by.setdefault(g - 1, []).append(e)
    return by


def occ(n, sh):
    return f"{sh}{n}" if n else ""


res = json.loads(OUT.read_text()) if OUT.exists() else {}
for old in [k for k in res if " " in k and not k.endswith(" S3") and "configs" in res[k] and len(res[k]["configs"]) == 5]:
    res[old + " S3"] = res.pop(old)                      # keep the S3-recipe results under a new key
S6 = "--s6" in sys.argv          # second correlation layer: + 3d^(n-1) 5d1, 3d^(n-2) 4d1 5d1
argv = [a for a in sys.argv[1:] if a != "--s6"]
for ion_name, (Z, n, f) in IONS.items():
    name = ion_name + (" S6" if S6 else "")
    if name in res and "failed" not in res[name]:
        print(name, "cached", res[name]["kappa_eff"])
        continue
    if argv and ion_name not in argv:
        continue
    t = time.time()
    core = "1s2 2s2 2p6 "
    cfgs = [f"3s2 3p6 3d{n}", f"3s2 3p4 3d{n + 2}", f"3s1 3p6 3d{n + 1}"]
    if n >= 1:
        cfgs.append(f"3s2 3p6 {occ(n - 1, '3d')} 4d1".replace("  ", " "))
    if n >= 2:
        cfgs.append(f"3s2 3p6 {occ(n - 2, '3d')} 4d2".replace("  ", " "))
        cfgs.append(f"3s2 3p6 {occ(n - 2, '3d')} 4f2".replace("  ", " "))
    cfgs.append(f"3s2 3p4 3d{n + 1} 4d1")
    if S6:
        cfgs.append(f"3s2 3p6 {occ(n - 1, '3d')} 5d1".replace("  ", " "))
        if n >= 2:
            cfgs.append(f"3s2 3p6 {occ(n - 2, '3d')} 4d1 5d1".replace("  ", " "))
    ref = model_levels(n, 10.0, 6.2, 0.05, 1.0)              # J-split pattern (small zeta lifts LS degeneracy)
    counts = {j: len(v) for j, v in ref.items()}
    eol = CIStateAverage(states=tuple((j2, 1, r, 1) for j2, c in counts.items() for r in range(c)), statistical=True)
    try:
        a = Atom(Z, charge=Z - 18 - n, config=[core + c for c in cfgs], basis=Basis(ns=90, ks=9, r_max=40.0),
                 corrections="none", correlation=Correlation(state_average=eol, max_determinants=60000 if S6 else 20000))
        a.solve()
        rows = a.result.level_table
    except Exception as exc:
        res[name] = {"failed": repr(exc), "configs": cfgs}
        print(name, "FAILED", exc, flush=True)
        OUT.write_text(json.dumps(res, indent=1))
        continue
    E0 = rows[0]["E_hartree"]
    ci = {}
    for r in rows:
        ci.setdefault(r["twoJ"], []).append((r["E_hartree"] - E0) * 27.211386245988)
    ci = {j: sorted(v)[:counts[j]] for j, v in ci.items() if j in counts}
    ion = ai.dirac_fock_ion(Z, n, zeta_p_method="koopmans").initial

    def flat(d, js):
        return np.array([e for j in js for e in d[j]])
    js = sorted(counts)
    k = float(least_squares(lambda x: flat(model_levels(n, ion.F2dd, ion.F4dd, ion.zeta_d, x[0]), js)
                            - flat(ci, js), [0.9]).x[0])
    nist = nist_levels(f, n)
    jn = [j for j in js if j in nist and len(nist[j]) >= counts[j]]
    rms_nist = float(np.sqrt(np.mean((flat(ci, jn) - flat({j: nist[j][:counts[j]] for j in jn}, jn)) ** 2)))
    res[name] = {"configs": cfgs, "kappa_eff": round(k, 4), "rms_ci_vs_nist_eV": rms_nist,
                 "seconds": round(time.time() - t, 1)}
    print(name, json.dumps(res[name]), flush=True)
    OUT.write_text(json.dumps(res, indent=1))
