"""Shared scoring of a theoretical L2,3 spectrum against the FP0 measurement.

One rule for every method (FEFF, OCEAN, atomx):

* the theory is convolved with a Gaussian of FWHM ``instrument_fwhm_eV``
  (beamline resolution; the method's own lifetime broadening is its own);
* one reported rigid shift maximises Pearson r within the fixed range about
  the onset estimate. Relative energy axes do not test absolute energies;
* both curves are normalised to unit area over the comparison window after the
  experiment's 2:1 continuum step has been removed (theory carries no step);
* metrics: Pearson r and normalised RMS over the window, L2-L3 maximum
  separation, branching ratio I(L3)/(I(L3)+I(L2)), and the matched positions of
  the experimental peaks (nearest theory peak within 1.5 eV, relative to L3 max).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from atomx.reference_data.soft_xray_l_edge import find_bl11_l_edges, normalise_l23

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "output/fp_xas"


def _load_windows():
    import importlib.util
    spec = importlib.util.spec_from_file_location("fpx", HERE / "fp_xas_experiment_features.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.WINDOWS, mod.ROOT


WINDOWS, ROOT = _load_windows()


def experiment(name: str, channel: str = "PEY"):
    w = WINDOWS[name]
    scan = find_bl11_l_edges(ROOT)[name]
    y = scan.yields[channel]
    ok = np.isfinite(y)
    n = normalise_l23(scan.energy_eV[ok], y[ok], pre_edge=w["pre"], post_edge=w["post"],
                      l3_window=w["l3"], l2_window=w["l2"], step_width_eV=1.0)
    return n.energy_eV, n.mu, w


def gaussian(E, y, fwhm):
    if fwhm <= 0:
        return y
    dE = np.median(np.diff(E))
    s = fwhm / 2.3548 / dE
    k = np.arange(-int(5 * s) - 1, int(5 * s) + 2)
    g = np.exp(-0.5 * (k / s) ** 2)
    return np.convolve(y, g / g.sum(), mode="same")


def _peaks(x, y):
    pk, _ = find_peaks(y, prominence=0.015 * y.max())
    return x[pk]


SEARCH_EV = 5.0


def score(name: str, E_th, mu_th, *, instrument_fwhm_eV: float = 0.2, channel: str = "PEY") -> dict:
    return score_scan(name,E_th,mu_th,*experiment(name,channel),
                      instrument_fwhm_eV=instrument_fwhm_eV)


def score_scan(name, E_th, mu_th, Ex, mx, w, *, instrument_fwhm_eV=0.2):
    """Score against one explicit experiment() tuple, shared across all theories."""
    grid = np.arange(w["lo"], w["hi"], 0.02)
    yx = np.interp(grid, Ex, mx)
    E_th = np.asarray(E_th, float)
    order = np.argsort(E_th)
    fine = np.arange(E_th.min(), E_th.max(), 0.02)
    yt_f = gaussian(fine, np.interp(fine, E_th[order], np.asarray(mu_th, float)[order]), instrument_fwhm_eV)
    l3x = grid[(grid >= w["l3"][0]) & (grid <= w["l3"][1])][np.argmax(yx[(grid >= w["l3"][0]) & (grid <= w["l3"][1])])]
    # One rigid shift per (method, oxide): coarse guess puts the theory's absorption onset (first
    # point at 10 % of its maximum) on the experiment's; the shift is then the maximiser of the
    # Pearson correlation over +-SEARCH_EV around that guess (0.02 eV steps).  Peak-label alignment
    # is not used: methods differ in which feature is strongest (OCEAN rutile: L2 t2g).
    # SEARCH_EV was 20 in the first scoring round; it let a two-line d9 spectrum (atomx CuO)
    # slide its L2 onto the experimental L3 (spin-orbit splitting ~ 20 eV).  It is 5 eV now,
    # below every L3-L2 splitting in the set (Ti 5.6 eV), and all methods were re-scored.
    onset_t = fine[np.argmax(yt_f >= 0.1 * yt_f.max())]
    onset_x = grid[np.argmax(yx >= 0.1 * yx.max())]
    guess = onset_x - onset_t
    best = (-2.0, guess)
    for sh in guess + np.arange(-SEARCH_EV, SEARCH_EV, 0.02):
        cand = np.interp(grid, fine + sh, yt_f, left=0.0, right=0.0)
        if cand.std() == 0:
            continue
        rr = float(np.corrcoef(yx, cand)[0, 1])
        if rr > best[0]:
            best = (rr, sh)
    shift = float(best[1])
    yt = np.interp(grid, fine + shift, yt_f, left=0.0, right=0.0)
    split = w["split"]

    def norm(y):
        return y / np.trapezoid(np.clip(y, 0, None), grid)

    a, b = norm(yx), norm(yt)
    r = float(np.corrcoef(a, b)[0, 1])
    rms = float(np.sqrt(np.mean((a - b) ** 2)) / a.max())

    def branching(y):
        y = np.clip(y, 0, None)
        m = grid < split
        i3, i2 = np.trapezoid(y[m], grid[m]), np.trapezoid(y[~m], grid[~m])
        return float(i3 / (i3 + i2))

    def l2max(y):
        m = (grid >= w["l2"][0]) & (grid <= w["l2"][1])
        return float(grid[m][np.argmax(y[m])])

    px, pt = _peaks(grid, a), _peaks(grid, b)
    matched = []
    for p in px:
        d = pt - p
        j = int(np.argmin(np.abs(d))) if len(pt) else -1
        matched.append({"exp_rel_eV": round(float(p - l3x), 3),
                        "theory_rel_eV": round(float(pt[j] - l3x), 3) if j >= 0 and abs(d[j]) < 1.5 else None})
    return {"oxide": name, "abs_shift_eV": round(shift, 3), "pearson_r": round(r, 4), "nrms": round(rms, 4),
            "L2_minus_L3_exp": round(l2max(a) - l3x, 3), "L2_minus_L3_th": round(l2max(b) - l3x, 3),
            "branching_exp": round(branching(a), 4), "branching_th": round(branching(b), 4),
            "peaks": matched, "instrument_fwhm_eV": instrument_fwhm_eV,
            "_curves": (grid, a, b)}


def plot(results: dict, path: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (name, by_method) in zip(axes.flat, results.items(), strict=False):
        first = True
        for method, res in by_method.items():
            if "_curves" not in res:
                continue
            g, a, b = res["_curves"]
            if first:
                ax.plot(g, a, "k", lw=1.6, label="experiment (PEY)")
                first = False
            ax.plot(g, b, lw=1.1, label=f"{method}  r={res['pearson_r']:.3f}  shift {res['abs_shift_eV']:+.1f} eV")
        ax.set_title(name)
        ax.set_xlabel("photon energy (eV)")
        ax.legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def dump(results: dict, path: Path):
    clean = {n: {m: {k: v for k, v in r.items() if not k.startswith("_")} for m, r in d.items()}
             for n, d in results.items()}
    path.write_text(json.dumps(clean, indent=1))
    return clean
