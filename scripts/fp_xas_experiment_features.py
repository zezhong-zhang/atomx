#!/usr/bin/env python3
"""FP0: measured L2,3 benchmark set (rutile TiO2, a-Fe2O3, NiO, CuO).

Ritsumeikan SR Center BL-11 scans (NIMS MDR, CC-BY-NC-SA; read from the
caller's copy, never vendored).  For each oxide and for both electron-yield
channels (PEY, TEY): pre-edge line, edge-jump normalisation, 2:1 arctan step;
then the comparison features every theory is scored on:

* white-line peak positions (prominence-selected local maxima of mu - step);
* L3 and L2 maxima and their separation;
* branching ratio B = I(L3) / (I(L3) + I(L2)) of the step-removed signal;
* PEY - TEY spread of every feature (the measurement's own systematic floor).

Usage: XAS_DB=<.../nims_raw_data> python scripts/fp_xas_experiment_features.py
Outputs: output/fp_xas/experiment_features.json, experiment_l23.png
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from atomx.reference_data.soft_xray_l_edge import find_bl11_l_edges, normalise_l23

ROOT = Path(os.environ.get("XAS_DB", Path.home() / "code/hyper-xas/xas-database/nims_raw_data"))
OUT = Path(__file__).resolve().parents[1] / "output/fp_xas"

#: per-oxide windows (eV): pre-edge, post-edge, L3, L2, L3/L2 integration split
WINDOWS = {
    "rutile-TiO2": dict(ion="Ti4+ d0", pre=(441, 452), post=(490, 505), l3=(455, 462), l2=(462, 470),
                        split=462.0, lo=452.0, hi=475.0),
    "a-Fe2O3": dict(ion="Fe3+ d5", pre=(684, 702), post=(760, 800), l3=(703, 716), l2=(716, 730),
                    split=716.0, lo=702.0, hi=735.0),
    "NiO": dict(ion="Ni2+ d8", pre=(835, 848), post=(885, 920), l3=(850, 862), l2=(865, 876),
                split=863.0, lo=848.0, hi=880.0),
    "CuO": dict(ion="Cu2+ d9", pre=(914, 927), post=(990, 1004), l3=(927, 940), l2=(946, 958),
                split=943.0, lo=927.0, hi=960.0),
}


def features(E, mu, w, *, prominence=0.04):
    m = (w["lo"] <= E) & (w["hi"] >= E)
    x, y = E[m], mu[m]
    pk, prop = find_peaks(y, prominence=prominence * y.max())
    peaks = [{"E_eV": round(float(x[i]), 3), "height": round(float(y[i] / y.max()), 4),
              "prominence": round(float(p / y.max()), 4)} for i, p in zip(pk, prop["prominences"], strict=True)]
    yp = np.clip(y, 0.0, None)
    l3 = x < w["split"]
    i3 = float(np.trapezoid(yp[l3], x[l3]))
    i2 = float(np.trapezoid(yp[~l3], x[~l3]))
    return peaks, i3 / (i3 + i2)


def main() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    scans = find_bl11_l_edges(ROOT)
    report: dict = {"source": "Ritsumeikan SR Center BL-11 via NIMS MDR (CC-BY-NC-SA)",
                    "root": str(ROOT), "oxides": {}}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (name, w) in zip(axes.flat, WINDOWS.items(), strict=True):
        scan = scans[name]
        rec = {"ion": w["ion"], "edge": scan.edge, "date": scan.date, "file": scan.source, "channels": {}}
        for ch in ("PEY", "TEY"):
            y = scan.yields[ch]
            ok = np.isfinite(y)
            n = normalise_l23(scan.energy_eV[ok], y[ok], pre_edge=w["pre"], post_edge=w["post"],
                              l3_window=w["l3"], l2_window=w["l2"], step_width_eV=1.0)
            peaks, B = features(n.energy_eV, n.mu, w)
            rec["channels"][ch] = {"L3_max_eV": n.l3_peak_eV, "L2_max_eV": n.l2_peak_eV,
                                   "L2_minus_L3_eV": round(n.l2_peak_eV - n.l3_peak_eV, 3),
                                   "branching_ratio": round(B, 4), "peaks": peaks,
                                   "edge_jump_raw": n.convention["edge_jump_raw"]}
            m = (n.energy_eV >= w["lo"]) & (n.energy_eV <= w["hi"])
            ax.plot(n.energy_eV[m], n.mu[m] / n.mu[m].max(), label=ch, lw=1.2 if ch == "PEY" else 0.8)
        pe, te = rec["channels"]["PEY"], rec["channels"]["TEY"]
        rec["pey_tey_spread"] = {"L3_max_eV": round(abs(pe["L3_max_eV"] - te["L3_max_eV"]), 3),
                                 "L2_minus_L3_eV": round(abs(pe["L2_minus_L3_eV"] - te["L2_minus_L3_eV"]), 3),
                                 "branching_ratio": round(abs(pe["branching_ratio"] - te["branching_ratio"]), 4)}
        report["oxides"][name] = rec
        for p in pe["peaks"]:
            ax.axvline(p["E_eV"], color="0.85", lw=0.6, zorder=0)
        ax.set_title(f"{name} ({w['ion']})  B={pe['branching_ratio']:.3f}")
        ax.set_xlabel("photon energy (eV)")
        ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "experiment_l23.png", dpi=110)
    (OUT / "experiment_features.json").write_text(json.dumps(report, indent=1))
    return report


if __name__ == "__main__":
    r = main()
    for name, rec in r["oxides"].items():
        pe = rec["channels"]["PEY"]
        print(f"{name:12s} L3 {pe['L3_max_eV']:.2f}  L2-L3 {pe['L2_minus_L3_eV']:.2f}  B {pe['branching_ratio']:.3f}"
              f"  spread {rec['pey_tey_spread']}")
        print("    peaks:", [p["E_eV"] for p in pe["peaks"]])
