"""Non-local (Ni-O-Ni, 180 deg) shift of the NiO 3T2 d-d excitation from the two-site cluster.

Same local model as fp_nio_two_site_j.py (p-d Wannier one-body of NiO_2site.npz, PBE-aDC,
Delta* = 4.669, U and kappa of FP-B-JU-ci, d SOC).  The reference is the SAME Hamiltonian with every
one-body coupling between the A block (d_A, L_A) and the B block (d_B, L_B) set to zero, so
delta = E(3T2; coupled) - E(3T2; decoupled) is the shift from one correlated neighbour bond.

3T2 identification: t2g^5 eg^3 on one site.  N_t2g = number of electrons in the t2g d spin orbitals of
both sites (diagonal in determinants).  Ground manifold = lowest 9 states (S=1 x S=1); the 3T2 manifold
= the lowest 54 states (2 sites x 9 x 3) with <N_t2g> lower than the ground value by more than 0.5.
E(3T2) = mean(3T2 manifold) - mean(ground manifold).

Declared before running (2026-12-22): with six 180 deg bonds per Ni and bond additivity (an
approximation, reported as such), 6*delta in +0.23..+0.5 eV would account for the remaining 3T2
deficit; |6*delta| < 0.1 eV rejects the non-local direction.
Usage: fp_nio_two_site_dd.py [holes n_min]   (default 3 7; 2 8 is the cheaper truncation check)
Writes output/fp_xas/nio_two_site_dd_h{holes}n{n_min}.json.
"""
import json
import sys
import time

import fp_nio_two_site_j as TJ
import fp_xas_atomx as F
import numpy as np
import scipy.sparse.linalg as spla

from atomx.embedding import two_site_multiplet as ts

DELTA = 4.669
T2G_BITS = [o + 2 * a + s for o in (ts.DA, ts.DB) for a in (1, 2, 4) for s in (0, 1)]


def spectrum(st, par, k=96):
    H = ts.build_block(st, par)
    E, V = spla.eigsh(H, k=k, which="SA", tol=1e-10)
    o = np.argsort(E)
    E, V = E[o], V[:, o]
    S = np.asarray(st, dtype=np.int64)
    nt = np.zeros(len(S))
    for b in T2G_BITS:
        nt += (S >> b) & 1
    n_t2g = np.einsum("ik,i,ik->k", V.conj(), nt, V).real
    return E, n_t2g


def e3t2(E, n_t2g):
    g = slice(0, 9)
    ref = n_t2g[g].mean()
    exc = [i for i in range(9, len(E)) if n_t2g[i] < ref - 0.5][:54]
    if len(exc) < 54:
        raise RuntimeError(f"only {len(exc)} t2g-hole states among the {len(E)} computed; raise k")
    return float(E[exc].mean() - E[g].mean()), {
        "ground_spread_meV": float(1e3 * (E[8] - E[0])), "gap_to_10th_eV": float(E[9] - E[0]),
        "n_t2g_ground": float(ref), "n_t2g_3T2": float(n_t2g[exc].mean()),
        "T2_window_eV": [float(E[exc[0]] - E[0]), float(E[exc[-1]] - E[0])],
        "highest_state_eV": float(E[-1] - E[0])}


def main(holes=3, n_min=7):
    t = time.time()
    st = ts.two_site_states(8, 6, holes, n_min=n_min)
    res = {"Delta": DELTA, "aDC": "pbe", "holes": holes, "n_min": n_min, "dim": len(st)}
    for label in ("coupled", "decoupled"):
        p = TJ.params(DELTA, "pbe")
        if label == "decoupled":
            p.h1[0:10, 10:20] = 0.0
            p.h1[10:20, 0:10] = 0.0
        E, nt = spectrum(st, p)
        e, info = e3t2(E, nt)
        res[label] = dict(E_3T2=e, **info)
        print(label, round(e, 4), json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in info.items()}),
              f"[{time.time() - t:.0f}s]", flush=True)
    res["delta_per_bond_eV"] = res["coupled"]["E_3T2"] - res["decoupled"]["E_3T2"]
    res["six_bonds_additive_eV"] = 6 * res["delta_per_bond_eV"]
    print("delta per bond", round(res["delta_per_bond_eV"], 4), "x6", round(res["six_bonds_additive_eV"], 4), flush=True)
    (F.OUT / f"nio_two_site_dd_h{holes}n{n_min}.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    a = [int(x) for x in sys.argv[1:3]]
    main(*a) if a else main()
