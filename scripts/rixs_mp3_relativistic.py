"""MP3: relativistic multipole channels at real edges (Dirac-Fock orbitals).

Dirac-Fock (nonlocal HF exchange) orbitals of the ion from atomx.Atom; the
one-electron channel strengths use the shared finite-frequency kernels of
properties/transitions/multipole.py (spherical Bessel j_L(kr) retained) and
the reduced angular factors of properties/transitions/angular.py:

    S(kappa_i -> kappa_f, X L) = angular_XL^2 * R_XL(omega)^2, weighted by the
    Einstein prefactor alpha^{2L+1} omega^{2L+1} (L+1)(2L+1)/(L ((2L+1)!!)^2)
    so that ranks are compared as rates (same core level, same omega);
    "own_retardation_err" = S_long-wavelength / S_exact - 1 (MP1 convention),

compared with the long-wavelength (static) kernel. Reported per edge:
channel fractions (E1..E4, M1..M3), each channel's own retardation
correction, the E1 length/velocity gauge ratio (a diagnostic: HF exchange
is nonlocal), target <r> (4f/5f collapse) and the nonrelativistic MP1
Thomas-Fermi numbers for the same edge.

Output: output/rixs_mp3/report.json
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / "output" / ".numba_cache_mp3"))

import numpy as np  # noqa: E402

from atomx import Atom  # noqa: E402
from atomx.constants import HARTREE_EV  # noqa: E402
from atomx.numerics.radial_workspace import make_grid_workspace  # noqa: E402
from atomx.properties.transitions import multipole as mk  # noqa: E402
from atomx.properties.transitions.angular import angular_eL, angular_mL  # noqa: E402
from atomx.properties.transitions.rates import einstein_A_prefactor  # noqa: E402

OUT = ROOT / "output" / "rixs_mp3"
OUT.mkdir(parents=True, exist_ok=True)

# label, Z, charge, core subshells, target subshells, edge energy eV, MP1 edge label
EDGES = [
    ("Ni L3 2p3/2->3d", 28, 2, ["2p3/2"], ["3d3/2", "3d5/2"], 853.0, "Ni L3 2p->3d"),
    ("Cu L3 2p3/2->3d", 29, 2, ["2p3/2"], ["3d3/2", "3d5/2"], 931.0, "Cu L3 2p->3d"),
    ("Fe K 1s->3d", 26, 3, ["1s1/2"], ["3d3/2", "3d5/2"], 7112.0, "Fe K pre 1s->3d"),
    ("Cu K 1s->3d", 29, 2, ["1s1/2"], ["3d3/2", "3d5/2"], 8979.0, "Cu K pre 1s->3d"),
    ("Gd L3 2p3/2->4f", 64, 3, ["2p3/2"], ["4f5/2", "4f7/2"], 7243.0, "Gd L3 2p->4f"),
    ("Ir L3 2p3/2->5d", 77, 4, ["2p3/2"], ["5d3/2", "5d5/2"], 11215.0, "Ir L3 2p->5d"),
    ("U L3 2p3/2->5f", 92, 4, ["2p3/2"], ["5f5/2", "5f7/2"], 17166.0, "U L3 2p->5f"),
]
CONFIG = {92: "1s2 2s2 2p6 3s2 3p6 3d10 4s2 4p6 4d10 4f14 5s2 5p6 5d10 6s2 6p6 5f2"}  # U4+ [Rn]5f2


def workspace(atom):
    m = atom.orbital(atom.orbital_energies and next(iter(atom.orbital_energies))).metric
    r, w = np.asarray(m.radius, float), np.asarray(m.weights, float)
    start = 1 if r[0] <= 0 else 0
    return make_grid_workspace(r[start:], w[start:]), start


def mean_r(atom, ws, start, label):
    o = atom.orbital(label)
    P, Q = np.asarray(o.P)[start:], np.asarray(o.Q)[start:]
    return float(np.sum(ws["grw"] * ws["gr"] * (P**2 + Q**2)) / np.sum(ws["grw"] * (P**2 + Q**2)))


def channels(atom, ws, start, core, target, omega):
    oi, of = atom.orbital(core), atom.orbital(target)
    Pi, Qi = np.asarray(oi.P)[start:], np.asarray(oi.Q)[start:]
    Pf, Qf = np.asarray(of.P)[start:], np.asarray(of.Q)[start:]
    ki, kf = oi.kappa, of.kappa
    out = {}
    for L in range(1, 5):
        a = angular_eL(ki, kf, L)
        if a != 0.0:
            Rf = mk.radial_eL(Pi, Qi, Pf, Qf, ws, L, kappa_i=ki, kappa_f=kf, omega=omega)
            R0 = mk.radial_eL(Pi, Qi, Pf, Qf, ws, L)
            ent = {"S": (a * Rf) ** 2, "S_lw": (a * R0) ** 2}
            if L == 1:
                Rv = mk.radial_eL_velocity(Pi, Qi, Pf, Qf, ws, L, kappa_i=ki, kappa_f=kf, omega=omega)
                ent["velocity_over_length"] = (Rv / Rf) ** 2
            out[f"E{L}"] = ent
        b = angular_mL(ki, kf, L)
        if b != 0.0:
            Rf = mk.radial_mL(Pi, Qi, Pf, Qf, ws, L, omega=abs(omega))
            R0 = mk.radial_mL(Pi, Qi, Pf, Qf, ws, L)
            out[f"M{L}"] = {"S": (b * Rf) ** 2, "S_lw": (b * R0) ** 2}
    return out


def main():
    mp1 = {}
    mp1_path = ROOT / "output" / "rixs_mp1" / "report.json"
    if mp1_path.exists():
        mp1 = {e["edge"]: e for e in json.loads(mp1_path.read_text())["edges"]}
    rows = []
    for label, Z, q, cores, targets, E_eV, mp1_label in EDGES:
        atom = (Atom(Z, CONFIG[Z], charge=q, corrections="none") if Z in CONFIG
                else Atom(Z, charge=q, corrections="none"))
        atom.solve()
        have = set(atom.orbital_energies)
        missing = [t for t in cores + targets if t not in have]
        if missing or not atom.converged:
            print(f"{label}: skipped (converged={atom.converged}, missing {missing})")
            rows.append({"edge": label, "skipped": True, "missing": missing, "converged": bool(atom.converged)})
            continue
        ws, start = workspace(atom)
        omega = E_eV / HARTREE_EV
        tot = {}
        per_kappa = {}
        for c in cores:
            for t in targets:
                ch = channels(atom, ws, start, c, t, omega)
                per_kappa[f"{c}->{t}"] = ch
                for name, v in ch.items():
                    # comparable across ranks only as rates: x prefactor(omega, L)
                    pf = einstein_A_prefactor(omega, int(name[1:]))
                    acc = tot.setdefault(name, {"S": 0.0, "S_lw": 0.0})
                    acc["S"] += pf * v["S"]
                    acc["S_lw"] += pf * v["S_lw"]
        S_all = sum(v["S"] for v in tot.values())
        lead = max(tot, key=lambda n: tot[n]["S"])
        row = {
            "edge": label, "Z": Z, "charge": q, "photon_eV": E_eV,
            "r_target_au": {t: mean_r(atom, ws, start, t) for t in targets},
            "r_core_au": {c: mean_r(atom, ws, start, c) for c in cores},
            "channels": {n: {"fraction": v["S"] / S_all,
                             "own_retardation_err": v["S_lw"] / v["S"] - 1 if v["S"] > 0 else None}
                         for n, v in sorted(tot.items(), key=lambda kv: (int(kv[0][1:]), kv[0][0]))},
            "leading": lead,
            "per_kappa": {k_: {n: {"S": v["S"], "S_lw": v["S_lw"], **({"vel/len": v["velocity_over_length"]}
                                                                      if "velocity_over_length" in v else {})}
                               for n, v in ch.items()} for k_, ch in per_kappa.items()},
        }
        if mp1_label in mp1:
            m = mp1[mp1_label]
            row["mp1_nonrel_TF"] = {"r_target_au": m["r_target_au"], "channels": m.get("channels")}
        rows.append(row)
        print(f"{label:18s} <r>_target={row['r_target_au']}  lead={lead}")
        print("   rel : " + "  ".join(f"{n}={c['fraction']:.2e}(ret {c['own_retardation_err']:+.1e})"
                                     for n, c in row["channels"].items()))
        if "mp1_nonrel_TF" in row and row["mp1_nonrel_TF"]["channels"]:
            print("   MP1 : " + "  ".join(f"{n}={c['fraction']:.2e}(ret {c['own_retardation_err']:+.1e})"
                                         for n, c in row["mp1_nonrel_TF"]["channels"].items()))
    done = [r for r in rows if not r.get("skipped")]
    gates = {
        "G_mp3_all_edges_solved": len(done) == len(EDGES),
        "G_mp3_relativity_opens_M1_in_1s_3d": all(
            "M1" in r["channels"] and r["channels"]["M1"]["fraction"] > 0 for r in done if "1s->3d" in r["edge"]),
        "G_mp3_E1_retardation_matches_nonrel_light_ions": all(
            abs(r["channels"]["E1"]["own_retardation_err"]
                / r["mp1_nonrel_TF"]["channels"]["E1"]["own_retardation_err"] - 1) < 0.3
            for r in done if r["Z"] <= 29 and "E1" in r["channels"]),
        "G_mp3_f_collapse": all(min(r["r_target_au"].values()) < 1.5 for r in done
                                if "4f" in r["edge"] or "5f" in r["edge"]),
    }
    print("gates:", gates)
    (OUT / "report.json").write_text(json.dumps({"edges": rows, "gates": gates}, indent=2, default=float))
    assert all(gates.values()), gates


if __name__ == "__main__":
    main()
