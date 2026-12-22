# ruff: noqa: B023  (closures are evaluated inside the same loop iteration)
"""Ab initio p-d multiplet reduction for the Ni2+ 2p5 3d9 core-excited manifold (L2,3 final state).

atomx relativistic CI (Dirac-Coulomb, B-spline) on frozen reference orbitals
(Correlation(radial_optimization="fac_frozen")) gives the 2p5 3d9 fine-structure levels.
The orbital-relaxing MCDHF path is not usable here: the CSF optimizer has no core-hole
constraint and collapses the 2p hole into 3p (2p3/2 / 3p3/2 labels swap, 2p1/2-hole levels
appear ~816 eV up; reproduced on Ne I 2p5 3p).  dirac_fock.py's core_hole_stationary guard
covers only the jj-average DF path.  Frozen orbitals mean the correlation orbitals are not
optimised, so the kappa reductions below are lower bounds on the correlation effect.  They are converted, without
experimental input, into effective scale factors of the DF p-d integrals by fitting the
L23 model block (charge_transfer_multiplet, 2p5 3d9, zero crystal field) to the CI levels:
  kappa_F  scales F2(pd),  kappa_G  scales G1(pd), G3(pd),  s_zeta scales zeta_2p (Koopmans DF).
zeta_3d is fixed at the DF value.  Spaces fixed in advance:
  C0  2p5 3d9                                 (sanity: kappa_F = kappa_G = 1 expected)
  C1  + 2p5 3s1 3d10, 2p5 3p4 3d10 4d1         (3s -> 3d, 3p^2 -> 3d 4d)
  C2  C1 + 2p5 3d8 4d1, 2p5 3p5 3d9 4p1        (3d -> 4d relaxation, 3p -> 4p core polarisation)
Motivation: the NiO L2 doublet splitting is 1.26 eV in FP-Aci (kappa_pd = kappa_dd) vs 1.02 eV
in experiment; the dd-kappa from the 3d8 CI need not apply to the p-d exchange.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from atomx import Atom, Basis, Correlation
from atomx.embedding import charge_transfer_multiplet as ai

HARTREE_EV = 27.211386245988
GUERRA = "--guerra" in sys.argv
if GUERRA:
    # Script-level protocol switch, no atomx source change: after construction the CSF solver is
    # told to run its configuration-averaged DF loop (Guerra Eq 10, CI-weight-averaged
    # occupations) instead of the correlated-gradient MCDHF stage.  That loop uses DFSolver,
    # whose core_hole_stationary guard keeps the 2p hole in 2p.  Orbitals are optimised for the
    # CI-weighted configuration average (EAL-like), not variationally for each level.
    from atomx.methods.csf import solver as _S
    _init = _S.VariationalCSFSolver.__init__

    def _guerra_init(self, *a, **k):
        _init(self, *a, **k)
        self.radial_optimization = "guerra_average"
    _S.VariationalCSFSolver.__init__ = _guerra_init
CORE = "1s2 2s2 2p5 3s2 3p6 "
SPACES = {
    "C0": ["3d9"],
    "C1": ["3d9", "3s1 3d10", "3p4 3d10 4d1"],
    "C2": ["3d9", "3s1 3d10", "3p4 3d10 4d1", "3d8 4d1", "3p5 3d9 4p1"],
    "C3": ["3d9", "3s1 3d10", "3p4 3d10 4d1", "3d8 4d1", "3p5 3d9 4p1", "3d7 4d2", "3d7 4f2"],
}
OUT = Path(__file__).resolve().parents[1] / "output" / "fp_xas" / "kappa_pd_ci_ni2.json"
ION = ai.dirac_fock_ion(28, 8, zeta_p_method="koopmans").final


def model_levels(kF, kG, sz):
    pd = {"F0pd": 0.0, "F2pd": kF * ION.F2pd, "G1pd": kG * ION.G1pd, "G3pd": kG * ION.G3pd}
    b = ai.BlockParameters(h_d=np.zeros((5, 5)), F0dd=0, F2dd=ION.F2dd, F4dd=ION.F4dd, zeta_d=ION.zeta_d,
                           zeta_p=sz * ION.zeta_p, pd=pd)
    E = np.linalg.eigvalsh(ai.build_block(ai.ras_states(8, 5, 0, False), b).toarray())
    return np.sort(E - E.min())                                   # 60 states with degeneracy


def j_pattern():
    """(2J, count) of the 2p5 3d9 levels from the model degeneracies."""
    E = model_levels(1, 1, 1)
    lv = []
    for e in E:
        if lv and e - lv[-1][0] < 1e-7:
            lv[-1][1] += 1
        else:
            lv.append([e, 1])
    cnt = {}
    for _, g in lv:
        cnt[g - 1] = cnt.get(g - 1, 0) + 1
    return cnt


def full_config(c):
    core = CORE
    if c.startswith("3s1"):
        core, c = core.replace("3s2 ", "3s1 "), c[4:]
    if "3p4" in c or "3p5" in c:
        core = core.replace("3p6 ", "")
    return (core + c).strip()


def ci_states(cfgs):
    pat = j_pattern()
    kw = {"correlation": Correlation(max_determinants=40000)} if GUERRA else \
        {"correlation": Correlation(radial_optimization="fac_frozen", max_determinants=20000)}
    a = Atom(28, charge=2, config=[full_config(c) for c in cfgs], basis=Basis(ns=90, ks=9, r_max=40.0),
             corrections="none", **kw)
    a.solve()
    rows = a.result.level_table
    by = {}
    for r in rows:
        by.setdefault(r["twoJ"], []).append(r["E_hartree"] * HARTREE_EV)
    E = []
    for j2, n in pat.items():
        for e in sorted(by[j2])[:n]:
            E += [e] * (j2 + 1)
    E = np.sort(E)
    return E - E.min()


if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if not a.startswith("--")] or list(SPACES)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    for space in names:
        name = space + ("-guerra" if GUERRA else "")
        t = time.time()
        try:
            ci = ci_states(SPACES[space])
        except Exception as exc:                                  # recorded, not hidden
            res[name] = {"failed": repr(exc)}
            print(name, "FAILED", exc, flush=True)
            continue
        fit = least_squares(lambda x: model_levels(*x) - ci, [0.9, 0.9, 1.0])
        kF, kG, sz = map(float, fit.x)
        res[name] = {"configs": SPACES[space], "kappa_F": round(kF, 4), "kappa_G": round(kG, 4), "s_zeta_p": round(sz, 4),
                     "fit_rms_eV": float(np.sqrt(np.mean(fit.fun ** 2))), "seconds": round(time.time() - t, 1)}
        print(name, json.dumps(res[name]), flush=True)
        OUT.write_text(json.dumps(res, indent=1))
