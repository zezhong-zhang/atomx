"""One NiO thermal state, five spectra. Run in a pinned single-thread process."""

import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from atomx.embedding import l23_ionization, l23_loss
from atomx.workflows import l23
from docs.spectra_strategy import check_thermal as base
from docs.spectra_strategy import nio_radial

# Freeze the exact FP-Aci+Jex analysis window and incident energy from
# check_thermal.pipeline. The axis and split are independent of experiment.
AXIS = np.arange(2504) * 0.02 - 38.80
INCIDENT = -30.02
SPLIT = -18.96
VOLUME = 7.884**3 / 4  # bohr^3 per NiO (rocksalt primitive cell)
STRU = "845bd8e31d151ef6044de2fada329ed8cbee7cd70e69af671189b1be269e9f5b"
LIMIT = 16


def solve(radial, shared):
    """Do identical observable work, changing only reuse within this call."""
    a, b, _ = base.blocks()
    shift = radial["core_offset_eV"]

    def start():
        p = base.ct.prepare_l23(
            8, a, b, temperature_K=300, n_ground=24, boltzmann_cut=1e-3
        )
        return l23.L23Workflow(parent=p, core_offset_eV=shift)

    flow = start()
    x = flow.xas(
        AXIS + shift, gamma_l3_eV=0.3, gamma_l2_eV=0.6, l3_l2_split_eV=SPLIT + shift
    )
    r = (flow if shared else start()).rixs(
        [INCIDENT + shift], base.LOSS, gamma_core_eV=0.3, loss_fwhm_eV=0.1
    )
    curves = dict(xas=base.arrays(x, r)[:4], rixs=base.arrays(x, r)[4:])
    scattering = flow if shared else start()
    for entry in radial["points"]:
        q = entry["q_bohr_inv"]
        density = scattering.density(
            q_bohr_inv=(0, 0, q),
            radial_l1=entry["radial_l1"],
            radial_l3=entry["radial_l3"],
        )
        loss, s = density.eels_sticks()
        v = 4 * np.pi * base.ct.HARTREE_EV / (VOLUME * q * q)
        chi, w = density.response(x.omega_eV, eta_eV=0.15, bare_eV=v)
        curves[f"loss_{q:g}"] = (loss, s, chi, w)
    ion = (flow if shared else start()).ionize(8, hole=b)
    removal, xps = ion.xps_sticks()
    curves["xps"] = (removal + radial["xps_offset_eV"], xps)
    if not shared:
        ion = start().ionize(8, hole=b)
    emission, xes = ion.xes_sticks(a)
    curves["xes"] = (emission + radial["xes_offset_eV"], xes)
    return curves, x, r


def digests(curves):
    result = {}
    for key, arrays in curves.items():
        h = hashlib.sha256()
        for x in arrays:
            a = np.ascontiguousarray(x)
            if not np.isfinite(a).all():
                raise ValueError("nonfinite observable")
            h.update(repr((a.dtype.str, a.shape)).encode() + b"\0")
            h.update(a.tobytes())
        result[key] = h.hexdigest()
    return result


def worker(mode):
    tic = time.perf_counter()
    cpu = time.process_time()
    load = os.getloadavg()[0]
    radial = nio_radial.run() if mode == "df" else nio_radial.load()
    start = time.perf_counter()
    curves, _, _ = solve(radial, mode != "separate")
    digest = digests(curves)
    return dict(
        mode=mode,
        digest=digest,
        cluster_s=time.perf_counter() - start,
        work_s=time.perf_counter() - tic,
        cpu_s=time.process_time() - cpu,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        load=[load, os.getloadavg()[0]],
        cpu=sorted(os.sched_getaffinity(0)),
    )


def sources():
    modules = [
        __file__,
        base.__file__,
        base.INPUT,
        base.cs.__file__,
        base.ct.__file__,
        base.fp.__file__,
        nio_radial.__file__,
        nio_radial.OUTPUT,
        l23.__file__,
        l23_loss.__file__,
        l23_ionization.__file__,
    ]
    return {Path(p).name: base.sha(Path(p)) for p in modules}


def bench(digest, live):
    if len(os.sched_getaffinity(0)) != 1 or any(
        os.getenv(key) != "1" for key in base.THREADS
    ):
        raise RuntimeError("pin one CPU and set all solver threads to one")
    rows = []
    for mode in ["separate", "shared", "shared", "separate"] * 2 + (
        ["df"] if live else []
    ):
        cmd = [sys.executable, "-m", __spec__.name, "--worker", mode]
        start = time.perf_counter()
        pipe = subprocess.run(
            cmd, capture_output=True, text=True, check=True, timeout=420
        )
        wall = time.perf_counter() - start
        row = json.loads(pipe.stdout)
        if row.pop("digest") != digest:
            raise ArithmeticError("cold worker spectra changed")
        row["process_s"] = wall
        rows.append(row)
    # startup and all imports are timed, OS and compiled caches may be warm
    return dict(
        runs=rows, load_limit=LIMIT, load_ok=all(max(r["load"]) <= LIMIT for r in rows)
    )


def moments(e, w):
    return dict(
        lines=len(w), weight=float(w.sum()), centroid_eV=float(np.average(e, weights=w))
    )


def report(radial, curves, x, r):
    other, _, _ = solve(radial, False)
    if digests(curves) != digests(other):
        raise ArithmeticError("shared execution changed outputs")
    ref_x, ref_r, _ = base.pipeline(True)
    old = base.arrays(ref_x, ref_r)
    error = []
    for j, (arr, ref) in enumerate(zip(base.arrays(x, r), old, strict=True)):
        obs = arr - radial["core_offset_eV"] if j in (0, 4) else arr
        np.testing.assert_allclose(obs, ref, rtol=0, atol=1e-9)
        error.append(float(np.max(abs(obs - ref))))
    f = base.features(x, r)
    f["incident_eV"] = f.pop("incident_relative_eV")
    out = dict(
        features=f,
        digest=digests(curves),
        max_error_prior=error,
        xps=moments(*curves["xps"]),
        xes=moments(*curves["xes"]),
        loss={},
    )
    for entry in radial["points"]:
        q = entry["q_bohr_inv"]
        loss, s, chi, w = curves[f"loss_{q:g}"]
        v = 4 * np.pi * base.ct.HARTREE_EV / (VOLUME * q * q)
        if np.any(chi.imag > 0) or np.any(w.imag > 0):
            raise ArithmeticError("noncausal channel")
        out["loss"][f"{q:g}"] = dict(
            **moments(loss, s),
            bare_eV=v,
            max_negative_im_chi=float(-chi.imag.min()),
            max_negative_im_W=float(-w.imag.min()),
        )
    return out


def experiment(x):
    from docs.spectra_strategy import ligand

    (e, y, windows), origin = ligand.experiment()
    # The response at its raw energy is the first score. Report the pre-existing
    # alignment metric separately for historical continuity only.
    grid = np.arange(windows["lo"], windows["hi"], 0.02)
    obs = np.interp(grid, e, y)
    smooth = base.fp.gaussian(x.omega_eV, x.spectrum, 0.20)
    direct = np.interp(grid, x.omega_eV, smooth, left=0, right=0)
    peak = grid[(grid >= windows["l3"][0]) & (grid <= windows["l3"][1])]
    peak = float(peak[np.argmax(np.interp(peak, e, y))])
    cross = base.fp.score_scan("NiO", x.omega_eV, x.spectrum, e, y, windows)
    cross.pop("_curves")
    data = dict(
        source=origin,
        raw_pearson=float(np.corrcoef(obs, direct)[0, 1]),
        measured_L3_eV=peak,
        predicted_L3_eV=float(x.omega_eV[np.argmax(smooth)]),
        historical_aligned=cross,
    )
    return data, (grid, obs / obs.max(), smooth / smooth.max())


def plot(path, curves, x, r, measured):
    import matplotlib.pyplot as plt

    with plt.rc_context(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    ):
        fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
        fig.subplots_adjust(
            left=0.067, right=0.976, top=0.79, bottom=0.105, hspace=0.61, wspace=0.32
        )
        fig.text(
            0.058,
            0.925,
            "NiO    /    One thermal ensemble, five spectra",
            size=21,
            weight="bold",
            color="#173653",
        )
        fig.text(
            0.06,
            0.868,
            "300 K    ·    Local 3d⁸ multiplet    ·    Four configuration centres from Dirac–Fock    ·    No fitted energy shift",
            color="#425c70",
            size=12,
        )
        for ax in axes.flat:
            ax.grid(axis="y", color="#e9edf2", zorder=-10)
            ax.tick_params(length=3)
            ax.ticklabel_format(axis="y", scilimits=(-2, 3))
        green, blue, red = "#007d71", "#1c5185", "#b44622"
        ax, ay, az = axes[0]
        grid, obs, model = measured
        ax.plot(grid, obs, color=red, label="BL-11 PEY")
        ax.plot(x.omega_eV, model, color=blue, label="AtomX")
        ax.set(xlabel="Photon energy (eV)", ylabel="Peak normalized")
        ax.legend(frameon=False, fontsize=9)
        ay.plot(r.loss_eV, r.map[0], color=blue)
        ay.set(xlabel="Energy loss (eV)", ylabel="Reduced intensity")
        for q, c in (("1", green), ("3", blue)):
            _, _, chi, _ = curves["loss_" + q]
            u = -chi.imag / np.pi
            az.plot(x.omega_eV, u / u.max(), label=f"q = {q} / bohr", color=c)
        az.legend(frameon=False, fontsize=9)
        az.set(xlabel="Energy loss (eV)", ylabel="Peak normalized")
        ax, ay, az = axes[1]
        for ax0, label, color in ((ax, "xps", green), (ay, "xes", green)):
            e, weights = curves[label]
            hist, edges = np.histogram(e, bins=240, weights=weights)
            ax0.stairs(hist, edges, color=color, fill=True)
        ax.set(xlabel="Removal energy (eV)", ylabel="2p weight per bin")
        ay.set(xlabel="Photon energy (eV)", ylabel="Reduced weight per bin")
        for q, c in (("1", green), ("3", blue)):
            az.plot(
                x.omega_eV,
                -curves["loss_" + q][3].imag,
                label=f"q = {q} / bohr",
                color=c,
            )
        az.legend(frameon=False, fontsize=9)
        az.set(xlabel="Energy transfer (eV)", ylabel="−Im W (eV)")
        for a, label in zip(
            axes.flat,
            (
                "XAS  /  raw energy",
                "RIXS  /  L₃ slice",
                "Core loss  /  [001]",
                "XPS  /  sudden removal",
                "XES  /  ionic decay",
                "Local screened interaction",
            ),
            strict=True,
        ):
            a.set_title(label, loc="left", color="#173653", weight="bold", pad=11)
        fig.text(
            0.058,
            0.017,
            "Only XAS overlays a measurement.   XPS and XES show 240 equal bins each.   Local loss and W omit the periodic dielectric matrix.",
            fontsize=9,
            color="#425c70",
        )
        fig.savefig(path, dpi=155)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=["df", "shared", "separate"])
    parser.add_argument("--experiment", action="store_true")
    parser.add_argument("--plot", type=Path)
    parser.add_argument("--timing", action="store_true")
    parser.add_argument(
        "--live", action="store_true", help="also time the four atomic DF solves"
    )
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker)
    if args.plot and not args.experiment or args.live and not args.timing:
        parser.error("--plot needs --experiment and --live needs --timing")
    before = sources()
    radial = nio_radial.load()
    curves, x, r = solve(radial, True)
    data = report(radial, curves, x, r)
    data.update(
        sources=before, volume_bohr3=VOLUME, structure_sha256=STRU, numpy=np.__version__
    )
    if args.experiment:
        data["experiment"], measured = experiment(x)
        if args.plot:
            plot(args.plot, curves, x, r, measured)
    if args.timing:
        data["timing"] = bench(data["digest"], args.live)
    if before != sources():
        raise RuntimeError("changed inputs")
    return data


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, sort_keys=True, allow_nan=False))
