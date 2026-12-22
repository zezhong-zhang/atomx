# ruff: noqa: B023  (closures are evaluated inside the same loop iteration)
"""Slater reduction kappa_dd from free-ion term energies (NIST ASD), no solid-state input.

For each ion with a multi-term 3d^n ground configuration: DF F2/F4 (atomx, same recipe as
the L-edge integrals) and one kappa scaling both, least squares on the J-weighted term
centroids relative to the ground term.  Terms are matched by energy order within equal
degeneracy (LS assignment checked against NIST labels printed alongside).
Ti4+ (d0) and Cu2+ (d9) have no multi-term ground configuration: the rule assigns them
the value of the nearest ion along the series in the same charge state family
(Ti2+ 3d2 = Ti III for Ti; Ni2+ = Ni III for Cu) -- declared, not fitted to XAS.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from atomx.embedding import charge_transfer_multiplet as ai

LEV = Path(__file__).resolve().parents[1] / "output" / "nist_spectra" / "raw" / "levels"
OUT = Path(__file__).resolve().parents[1] / "output" / "fp_xas" / "kappa_free_ion.json"
CM_EV = 1 / 8065.543937
IONS = {"Ti III": (22, 2, "asd.022002"), "Fe IV": (26, 5, "asd.026003"), "Ni III": (28, 8, "asd.028002")}


def nist_terms(fname, cfg):
    cur = term = None
    terms = {}
    for ln in (LEV / fname).read_text(encoding="utf-8", errors="ignore").split("\n"):
        c = ln.split("|")
        if len(c) < 4:
            continue
        if c[0].strip():
            cur = c[0].strip()
        if c[1].strip():
            term = c[1].strip()
        E = re.sub(r"[^\d.]", "", c[3])
        J = c[2].strip()
        if cur and cur.split(".")[-1] == cfg and E and J:
            num, _, den = J.partition("/")
            g = 2 * (float(num) / float(den or 1)) + 1
            terms.setdefault(term, []).append((g, float(E)))
    return {t: sum(g * e for g, e in v) / sum(g for g, _ in v) * CM_EV for t, v in terms.items()}


def model_levels(n, F2, F4, k):
    b = ai.BlockParameters(h_d=np.zeros((5, 5)), F0dd=0, F2dd=k * F2, F4dd=k * F4, zeta_d=0.0)
    E = np.linalg.eigvalsh(ai.build_block(ai.ras_states(n, 6, 0, False), b).toarray())
    lv = []
    for e in E - E[0]:
        if lv and e - lv[-1][0] < 1e-6:
            lv[-1][1] += 1
        else:
            lv.append([e, 1])
    return lv


def term_degeneracy(t):
    m = re.match(r"(\d+)([SPDFGHIK])", t)
    S2p1, L = int(m.group(1)), "SPDFGHIK".index(m.group(2))
    return S2p1 * (2 * L + 1)


res = {}
for name, (Z, n, f) in IONS.items():
    ion = ai.dirac_fock_ion(Z, n, zeta_p_method="koopmans").initial
    cent = nist_terms(f, f"3d{n}")
    cent = {t: e for t, e in cent.items() if re.match(r"^\d[SPDFGHIK]$", t)}   # plain LS terms only
    g0 = min(cent, key=cent.get)
    # match NIST terms to model levels by degeneracy, energy order (seniority duplicates skipped)
    by_g = {}
    for t in sorted(cent, key=cent.get):
        by_g.setdefault(term_degeneracy(t), []).append(t)

    def resid(k, ret=False):
        lv = model_levels(n, ion.F2dd, ion.F4dd, k[0])
        mod_by_g = {}
        for e, g in lv:
            mod_by_g.setdefault(g, []).append(e)
        pairs = []
        for g, ts in by_g.items():
            for t, e in zip(ts, mod_by_g.get(g, []), strict=False):
                pairs.append((t, cent[t] - cent[g0], e))
        if ret:
            return pairs
        return np.array([p[2] - p[1] for p in pairs if p[0] != g0])

    k = float(least_squares(resid, [0.8]).x[0])
    pairs = resid([k], ret=True)
    res[name] = {"kappa_dd": round(k, 4), "F2dd_DF": ion.F2dd, "F4dd_DF": ion.F4dd,
                 "rms_eV": float(np.sqrt(np.mean(resid([k]) ** 2))),
                 "terms": [(t, round(a, 3), round(b, 3)) for t, a, b in pairs]}
    print(name, json.dumps(res[name]), flush=True)
OUT.write_text(json.dumps(res, indent=1))
sys.exit(0)
