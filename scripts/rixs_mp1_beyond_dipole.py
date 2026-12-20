"""MP1: beyond-dipole one-photon strengths at real absorption edges.

For each edge: Thomas-Fermi central potential (atomx.potentials), core and
target orbitals as eigenstates of that same H0 (so E1 length == velocity
holds exactly), photon k from the experimental edge energy. Compare the
exact e^{ik.r} eps.p line strength with Taylor truncations of the amplitude
and of the intensity (order-consistent / "origin-independent" scheme).

Output: output/rixs_mp1/report.json, mp1.png
"""
import json
from pathlib import Path

import numpy as np

from atomx.embedding import retarded_photon as rp
from atomx.potentials.thomas_fermi import thomas_fermi_potential

OUT = Path(__file__).resolve().parents[1] / "output" / "rixs_mp1"
OUT.mkdir(parents=True, exist_ok=True)
NMAX = 10

# label, Z, ion charge, core (n,l), target (n,l), edge energy [eV]
EDGES = [
    ("O K 1s->2p", 8, 0, (1, 0), (2, 1), 530.0),
    ("Ni L3 2p->3d", 28, 2, (2, 1), (3, 2), 853.0),
    ("Cu L3 2p->3d", 29, 2, (2, 1), (3, 2), 931.0),
    ("Fe K pre 1s->3d", 26, 3, (1, 0), (3, 2), 7112.0),
    ("Cu K pre 1s->3d", 29, 2, (1, 0), (3, 2), 8979.0),
    ("Cu K 1s->4p", 29, 2, (1, 0), (4, 1), 8990.0),
    ("Gd L3 2p->4f", 64, 3, (2, 1), (4, 3), 7243.0),
    ("Gd L3 2p->5d", 64, 3, (2, 1), (5, 2), 7243.0),
    ("Ir L3 2p->5d", 77, 4, (2, 1), (5, 2), 11215.0),
    ("U L3 2p->5f", 92, 4, (2, 1), (5, 3), 17166.0),
    ("U L3 2p->6d", 92, 4, (2, 1), (6, 2), 17166.0),
]


def orbital(V, grid, n, l):
    return rp.solve_central(V, grid, l, n - l)[n - l - 1]


def main():
    grid = rp.log_grid(1e-7, 60.0, 16000)
    rows = []
    for label, Z, charge, (nc, lc), (nt, lt), E_eV in EDGES:
        V = thomas_fermi_potential(Z, float(Z - charge), grid.r)
        core, tgt = orbital(V, grid, nc, lc), orbital(V, grid, nt, lt)
        k = rp.photon_wavenumber_au(E_eV)
        r_core = float(grid.integrate(core.R**2 * grid.r**3))
        r_tgt = float(grid.integrate(tgt.R**2 * grid.r**3))
        S_ex, P = rp.line_strength_orders(tgt, core, k, n_max=NMAX)
        n0, amp, inten = rp.truncated_strengths(P)
        # robustness: same edge in the neutral-atom potential (different target)
        Vn = thomas_fermi_potential(Z, float(Z), grid.r)
        S_n, P_n = rp.line_strength_orders(orbital(Vn, grid, nt, lt), orbital(Vn, grid, nc, lc), k, n_max=NMAX)
        _, amp_n, _ = rp.truncated_strengths(P_n)
        # multipole content of the leading k-power beyond n0
        row = {
            "edge": label, "Z": Z, "ion_charge": charge, "photon_eV": E_eV, "k_au": k,
            "r_core_au": r_core, "r_target_au": r_tgt, "k_r_core": k * r_core,
            "leading_only_err_neutral_potential": float((amp_n[0] - S_n) / S_n),
            "leading_order": n0,
            "leading_channel": {0: "E1", 1: "E2(+M1)", 2: "E3+M2"}.get(n0, f"k^{n0}"),
            "S_exact": S_ex,
            "rel_err_amplitude_trunc": [(a - S_ex) / S_ex for a in amp],
            "rel_err_intensity_trunc": [(i - S_ex) / S_ex for i in inten],
            "intensity_trunc_negative": bool(np.any(inten < 0)),
            "order_weights_P_nn": [float(P[n, n]) / S_ex for n in range(NMAX + 1)],
        }
        # electric / magnetic multipole channels (all orders in k r per channel)
        ch = rp.multipole_line_strengths(tgt, core, k, n_max=NMAX)
        S_sum = sum(v[0] for v in ch.values())
        row["channels"] = {f"{t}{lam}": {"fraction": v[0] / S_ex,
                                         "own_retardation_err": (v[1] - v[0]) / v[0] if v[0] > 0 else 0.0}
                           for (t, lam), v in sorted(ch.items(), key=lambda kv: (kv[0][1], kv[0][0]))
                           if v[0] > 1e-30 * S_ex}
        row["channel_sum_rel_err"] = (S_sum - S_ex) / S_ex
        rows.append(row)
        print("    channels: " + "  ".join(f"{n}={c['fraction']:.3e}(ret {c['own_retardation_err']:+.1e})"
                                         for n, c in row["channels"].items()))
        print(f"{label:18s} k*r_c={k*r_core:6.4f} lead={row['leading_channel']:8s} "
              f"dip-only err={row['rel_err_amplitude_trunc'][0]:+.3e}  "
              f"+1 order amp={row['rel_err_amplitude_trunc'][1]:+.3e} "
              f"int={row['rel_err_intensity_trunc'][1]:+.3e}  "
              f"+2 amp={row['rel_err_amplitude_trunc'][2]:+.3e} int={row['rel_err_intensity_trunc'][2]:+.3e}")

    # K pre-edge E2 vs main-edge E1 strength (same Cu potential)
    by = {r["edge"]: r for r in rows}
    ratio_cu = by["Cu K pre 1s->3d"]["S_exact"] / by["Cu K 1s->4p"]["S_exact"]
    ratio_gd = by["Gd L3 2p->4f"]["S_exact"] / by["Gd L3 2p->5d"]["S_exact"]
    print(f"Cu K: S(1s->3d, E2)/S(1s->4p, E1) = {ratio_cu:.3e}")
    print(f"Gd L3: S(2p->4f, E2)/S(2p->5d, E1) = {ratio_gd:.3e}")

    # gates: convergence of the truncated series to the exact strength
    gates = {
        "G_mp1_series_converges": all(abs(r["rel_err_amplitude_trunc"][-1]) < 1e-7 for r in rows),
        "G_mp1_dipole_edges_have_E1_leading": all(
            r["leading_order"] == 0 for r in rows if r["edge"].endswith(("2p", "3d", "4p", "5d", "6d"))
            and not r["edge"].startswith(("Fe K pre", "Cu K pre"))),
        "G_mp1_quadrupole_edges_have_E2_leading": all(
            by[e]["leading_order"] == 1 for e in ("Fe K pre 1s->3d", "Cu K pre 1s->3d",
                                                  "Gd L3 2p->4f", "U L3 2p->5f")),
    }
    gates["G_mp1_correction_set_by_core"] = all(
        abs(r["leading_only_err_neutral_potential"] / r["rel_err_amplitude_trunc"][0] - 1) < 0.25 for r in rows)
    gates["G_mp1_channels_sum_to_exact"] = all(abs(r["channel_sum_rel_err"]) < 1e-10 for r in rows)
    print("gates:", gates)
    report = {"potential": "Thomas-Fermi (Moliere) with Latter tail for the ion charge, common to core and target;"
                           " TF does not collapse 4f/5f, so absolute E2/E1 ratios are indicative only",
              "operator": "e^{ik.r} eps.p, nonrelativistic, velocity form",
              "edges": rows, "S_E2_over_S_E1": {"Cu_K": ratio_cu, "Gd_L3": ratio_gd},
              "gates": gates}
    (OUT / "report.json").write_text(json.dumps(report, indent=2))
    plot(rows)
    assert all(gates.values()), gates


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, key, title in ((axes[0], "rel_err_amplitude_trunc", "amplitude truncated, then squared"),
                           (axes[1], "rel_err_intensity_trunc", "intensity truncated (order-consistent)")):
        for r in rows:
            err = np.abs(np.array(r[key][:5]))
            ax.semilogy(range(len(err)), np.maximum(err, 1e-17), "o-", label=f"{r['edge']} (kr={r['k_r_core']:.3f})")
        ax.set_xlabel("extra Taylor orders beyond leading")
        ax.set_ylabel("|S_trunc / S_exact - 1|")
        ax.set_title(title)
        ax.grid(alpha=.3)
    axes[1].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "mp1.png", dpi=130)


if __name__ == "__main__":
    main()
