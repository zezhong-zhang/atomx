"""NiO FP-Aci+Jex. Frozen BL-11 score and same-state L-edge replay."""

import argparse
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from atomx.embedding import charge_transfer_multiplet as ct
from atomx.embedding import core_spectra as cs
from atomx.reference_data import soft_xray_l_edge as xray
from scripts import fp_xas_score as fp

HERE = Path(__file__).resolve().parent
INPUT = HERE / "nio_inputs.json"
SCAN = "0806fec7-4e87-471c-a85f-93abaca2e206/21033034.dat"
RAW = "77eaf3a5894a5fedf52fd70c527adc68a01422bdfbf90d49cce09d627e4ecdd1"
DD = (1.1, 1.8, 3.0)
LOSS = np.arange(-0.5, 6, 0.005)
THREADS = (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMBA_NUM_THREADS",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def numeric(*arrays):
    digest = hashlib.sha256()
    for a in arrays:
        a = np.array(a, dtype="<f8", copy=True)
        a[a == 0] = 0
        digest.update(a.tobytes())
    return digest.hexdigest()


def export(folder):
    names = (
        "wannier/NiO.npz",
        "nio_j2.json",
        "kappa_ci_ions.json",
        "atomic_integrals.json",
    )
    with np.load(folder / names[0], allow_pickle=False) as w:
        h = w["d_h_d"]
    field, ions, atom = [json.loads((folder / k).read_bytes()) for k in names[1:]]
    ni = atom["Ni2+"]
    return dict(
        source_sha256={k: sha(folder / k) for k in names},
        d_real_eV=h.real.tolist(),
        d_imag_eV=h.imag.tolist(),
        J2_eV=field["J2_eV"],
        kappa=ions["Ni III"]["kappa_eff"],
        initial=ni["initial"],
        final=ni["final"],
    )


def blocks():
    inputs = json.loads(INPUT.read_bytes())
    h = np.array(inputs["d_real_eV"]) + 1j * np.array(inputs["d_imag_eV"])
    h -= np.trace(h).real * np.eye(5) / 5

    def make(key):
        ints = ct.ConfigIntegrals(**inputs[key])
        block = ct.block_from_integrals(ints, h, kappa=inputs["kappa"])
        block.spin_field = 6 * inputs["J2_eV"]
        return block

    return make("initial"), make("final"), inputs["final"]["zeta_p"]


def pipeline(shared):
    bi, bf, zeta = blocks()
    prepared = ct.prepare_l23(8, bi, bf) if shared else None

    def spectrum(axis, cut=1e9, width=0.30):
        args = dict(
            omega_eV=axis, gamma_l3_eV=0.30, gamma_l2_eV=width, l3_l2_split_eV=cut
        )
        return (
            prepared.l23_spectrum(**args)
            if shared
            else ct.l23_spectrum(8, bi, bf, **args)
        )

    axis = np.arange(-150.0, 150.0, 0.05)
    y = spectrum(axis).spectrum
    onset = axis[np.argmax(y >= 0.05 * y.max())]
    axis = np.arange(onset - 8, onset + 1.5 * zeta + 25, 0.02)
    y = spectrum(axis).spectrum
    between = (axis > onset + 0.75 * zeta) & (axis < onset + 1.5 * zeta + 2)
    split = axis[between][np.argmin(y[between])]
    x = spectrum(axis, split, 0.60)
    incident = axis[axis < split][np.argmax(x.spectrum[axis < split])]
    args = dict(
        omega_in_eV=np.array([incident]),
        loss_eV=LOSS,
        gamma_core_eV=0.30,
        loss_fwhm_eV=0.1,
        n_final=45,
    )
    r = prepared.rixs_map(**args) if shared else ct.rixs_map(8, bi, bf, **args)
    return x, r, dict(features(x, r), split_eV=float(split))


def features(x, r):
    axis = x.omega_eV
    y = fp.gaussian(axis, x.spectrum, 0.2)
    rel = axis - axis[np.argmax(y)]
    peaks = find_peaks(y * ((rel > 14) & (rel < 21)), prominence=0.005 * y.max())[0]
    left, right = sorted(sorted(peaks, key=lambda i: -y[i])[:2])
    loss, iy = r.loss_eV, r.map[0]
    pk = find_peaks(iy, prominence=0.01 * iy[loss > 0.5].max())[0]
    dd = []
    for anchor in DD:
        near = pk[(loss[pk] > 0.5) & (abs(loss[pk] - anchor) <= 0.5)]
        dd.append(float(loss[near[np.argmax(iy[near])]]) if len(near) else None)
    e, w = r.final_energies_eV, r.final_weights[0]
    low = (e > 0.03) & (e < 0.5) & (w > 0.01 * w.sum())
    spin = float(np.average(e[low], weights=w[low])) if low.any() else None
    sep = float(axis[right] - axis[left])
    ratio = float(y[right] / y[left])
    return dict(
        incident_relative_eV=float(r.omega_in_eV[0]),
        dims=x.dims,
        xas_sum=x.sum_rule,
        weights=x.ground_weights.tolist(),
        gaps_eV=(x.ground_energies_eV - x.ground_energies_eV[0]).tolist(),
        dd_eV=dd,
        spin_eV=spin,
        l2_split_eV=sep,
        l2_ratio=ratio,
        rixs_total=float(w.sum()),
        anti_fraction=float(w[e < -1e-8].sum() / w.sum()),
        gates=dict(
            spacing=abs(sep - 1.02) <= 0.1,
            ratio=abs(ratio - 0.82) <= 0.06,
            dd=[
                a is not None and abs(a - b) <= 0.15
                for a, b in zip(dd, DD, strict=True)
            ],
            spin=spin is not None and abs(spin - 0.125) <= 0.02,
        ),
    )


def direct(x, r, split):
    """Determinant-by-determinant Hamiltonian, separate one-body lift, complex solve."""
    bi, bf, _ = blocks()
    si = ct.ras_states(8, 6, 0, False)
    sn = ct.ras_states(8, 5, 0, False)
    e, v = np.linalg.eigh(ct.build_block(si, bi, fast=False).toarray())
    h = ct.build_block(sn, bf, fast=False).toarray()
    t = np.stack(
        [
            cs._one_body_sparse(
                si,
                sn,
                [(d, p, a) for (d, p, k), a in ct.dipole_cubic().items() if k == q],
            )
            @ v
            for q in (-1, 0, 1)
        ]
    )
    w = np.exp(-(e - e[0]) / (ct.KB_EV * 300))
    w /= w.sum()
    w[(w <= 1e-3) | (np.arange(len(e)) >= 24)] = 0
    w /= w.sum()
    np.testing.assert_allclose(w[w > 0], x.ground_weights, atol=1e-12)
    # An independent sum over exact core poles also tests the XAS recursion.
    energies, states = np.linalg.eigh(h)
    halfwidth = np.where(x.omega_eV < split, 0.15, 0.30)
    exact = np.zeros_like(halfwidth)
    for g in np.flatnonzero(w):
        weights = np.sum(abs(states.conj().T @ t[:, :, g].T) ** 2, axis=1)
        detuning = x.omega_eV[:, None] + e[g] - energies
        exact += (
            w[g]
            * halfwidth
            / np.pi
            * ((1 / (detuning**2 + halfwidth[:, None] ** 2)) @ weights)
        )
    np.testing.assert_allclose(exact, x.spectrum, atol=1e-10, rtol=1e-10)
    old, new = np.zeros((2, len(LOSS)))
    sigma = 0.1 / np.sqrt(8 * np.log(2))
    total = 0.0
    for g in np.flatnonzero(w):
        psi = np.linalg.solve(
            (r.omega_in_eV[0] + e[g] + 0.15j) * np.eye(len(h)) - h, t[:, :, g].T
        )
        weights = w[g] * np.sum(
            abs(t.conj().transpose(0, 2, 1) @ psi) ** 2, axis=(0, 2)
        )
        total += weights.sum()
        for y, origin in ((new, e[g]), (old, e[0])):
            y += (
                np.exp(-0.5 * ((LOSS[:, None] - (e - origin)) / sigma) ** 2)
                @ weights
                / (sigma * np.sqrt(2 * np.pi))
            )
    np.testing.assert_allclose(new, r.map[0], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(total, r.final_weights.sum(), rtol=1e-11)
    p = ct.prepare_l23(8, bi, bf)
    other = p.rixs_lanczos(
        omega_in_eV=r.omega_in_eV,
        loss_eV=LOSS,
        gamma_core_eV=0.30,
        loss_fwhm_eV=0.1,
        workers=1,
    )
    np.testing.assert_allclose(new, other.map[0], rtol=1e-10, atol=1e-10)
    return old, dict(
        wrong_origin_max_over_peak=float(abs(old - new).max() / new.max()),
        xas_exact_max_abs=float(abs(exact - x.spectrum).max()),
        direct_max_abs=float(abs(r.map[0] - new).max()),
        lanczos_max_abs=float(abs(other.map[0] - new).max()),
        strength_difference=float(abs(total - r.final_weights.sum())),
    )


def arrays(x, r):
    return (
        x.omega_eV,
        x.spectrum,
        x.ground_energies_eV,
        x.ground_weights,
        r.omega_in_eV,
        r.loss_eV,
        r.map,
        r.final_energies_eV,
        r.final_weights,
    )


def validate():
    x, r, data = pipeline(True)
    a, b, independent = pipeline(False)
    for left, right in zip(arrays(x, r), arrays(a, b), strict=True):
        np.testing.assert_allclose(left, right, atol=1e-12, rtol=1e-12)
    if data["gates"] != independent["gates"]:
        raise ArithmeticError("score disagreement")
    old, oracle = direct(x, r, data["split_eV"])
    return (
        x,
        r,
        old,
        dict(
            model="NiO FP-Aci+Jex",
            features=data,
            checks=oracle,
            input_sha256=sha(INPUT),
            spectra_sha256=numeric(*arrays(x, r)),
        ),
    )


def compare(x, r, old, folder):
    from scripts.experimental_sources import soft

    if export(folder) != json.loads(INPUT.read_bytes()):
        raise ValueError("input blocks no longer match the four archived sources")
    record, e, mu = next(iter(soft._nims(fp.ROOT / SCAN, fp.ROOT.parent, "NiO")))
    if (
        record["sha256"] != RAW
        or record["channel"] != "PEY"
        or record["license"] != "CC-BY-4.0"
    ):
        raise ValueError("wrong scan, rights or yield")
    record.update(data_sha256=numeric(e, mu), points=len(e))
    windows = fp.WINDOWS["NiO"]
    meas = xray.normalise_l23(
        e,
        mu,
        pre_edge=windows["pre"],
        post_edge=windows["post"],
        l3_window=windows["l3"],
        l2_window=windows["l2"],
        step_width_eV=1.0,
    )
    result = {}
    curves = {}
    archive = {}

    def read(path, key, val):
        target = folder / path
        with np.load(target, allow_pickle=False) as file:
            axis, y = file[key], file[val]
        archive[path] = dict(file_sha256=sha(target), data_sha256=numeric(axis, y))
        return axis, y

    models = {
        "atomx": (x.omega_eV, x.spectrum),
        "FEFF10": read("feff/feff_l23.npz", "NiO_E", "NiO_mu"),
        "OCEAN": read("ocean_NiO.npz", "E", "mu"),
    }
    for name, (axis, y) in models.items():
        score = fp.score_scan("NiO", axis, y, meas.energy_eV, meas.mu, windows)
        curves[name] = score.pop("_curves")
        result[name] = score
    xa, ya = read("atomx_FP-Aci+Jex_NiO.npz", "omega", "mu")
    loss, yr = read("rixs_nio_FP-Aci+Jex.npz", "loss", "intensity")
    np.testing.assert_array_equal(xa, x.omega_eV)
    np.testing.assert_array_equal(loss, r.loss_eV)
    np.testing.assert_allclose(old, yr, rtol=1e-10, atol=1e-10)
    return dict(
        scan=record,
        windows=windows,
        search_eV=fp.SEARCH_EV,
        score=result,
        archives=archive,
        unkeyed_xas_max_abs=float(abs(ya - x.spectrum).max()),
        wrong_origin_replay_max_abs=float(abs(old - yr).max()),
    ), curves


def figure(curves, r, old, path, gap):
    import matplotlib.pyplot as plt

    colors = {"atomx": "#006e73", "OCEAN": "#d57920", "FEFF10": "#7560a4"}
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.5))
    fig.subplots_adjust(
        left=0.080, right=0.982, bottom=0.139, top=0.855, hspace=0.48, wspace=0.19
    )
    fig.text(
        0.078,
        0.944,
        "NiO    /    L-edge absorption and energy loss",
        weight="bold",
        size=18,
    )
    fig.text(
        0.08,
        0.902,
        "FP-Aci+Jex    •    300 K cluster    •    one shared ensemble    •    45 initial and 60 intermediate states",
        size=11,
    )
    ax, zoom, dd, tail = axes.ravel()
    for a in axes.ravel():
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="#ebebeb")
        a.set_axisbelow(True)
    grid, exp, _ = curves["atomx"]
    for a in (ax, zoom):
        a.plot(grid, exp, c="#232930", lw=1.9, label="BL-11 PEY")
        for name in ("atomx", "OCEAN", "FEFF10"):
            a.plot(grid, curves[name][2], c=colors[name], lw=1.5, label=name)
        a.set_xlabel("Photon energy (eV)")
    ax.set_xlim(848, 880)
    ax.set_ylabel("Area-normalized yield")
    ax.set_title("A   Aligned XAS shape", loc="left", weight="bold")
    ax.legend(ncol=2, fontsize=9, frameon=False)
    zoom.set_xlim(868, 876)
    zoom.set_ylim(
        min(-0.01, 1.1 * exp[(grid > 868) & (grid < 876)].min()),
        max(y[2][(grid > 868) & (grid < 876)].max() for y in curves.values()) * 1.35,
    )
    zoom.set_title("B   L₂ doublet", loc="left", weight="bold")
    dd.plot(LOSS, r.map[0], c=colors["atomx"], lw=2, label="atomx")
    for i, pos in enumerate(DD):
        dd.axvspan(
            pos - 0.15,
            pos + 0.15,
            color="#d57920",
            alpha=0.18,
            label="Published anchors ±0.15 eV" if not i else None,
        )
    dd.set_xlim(0.45, 4)
    dd.set_ylim(0, r.map[0, LOSS > 0.45].max() * 1.35)
    dd.set_title("C   RIXS at the calculated L₃ maximum", loc="left", weight="bold")
    dd.set_ylabel("Intensity (arb. units)")
    dd.legend(ncol=2, fontsize=9, frameon=False)
    tail.plot(LOSS, (r.map[0] - old) / r.map.max() * 100, c=colors["atomx"], lw=2)
    tail.axhline(0, color="#777", lw=0.7)
    tail.axvline(-gap, c="#d57920", ls="--", lw=1)
    tail.set_xlim(-0.25, 0.4)
    tail.set_ylabel("Change (% of peak)")
    tail.set_title(
        "D   RIXS change from thermal energy reference", loc="left", weight="bold"
    )
    for a in (dd, tail):
        a.set_xlabel("Energy loss (eV)")
    fig.text(
        0.079,
        0.051,
        "A–B   M. Ishii & Ritsumeikan SR Center (2021), BL11_Ni-L_001, doi:10.48505/nims.3341, CC BY 4.0. Continuum removed, normalized.",
        size=9,
    )
    fig.text(
        0.079,
        0.025,
        "C   Ghiringhelli et al. and Chiuzbăian et al. (2005), approximate peak energies only.    D   Corrected minus common-origin simulation.",
        size=9,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


def timed(shared):
    start = time.perf_counter()
    cpu = time.process_time()
    x, r, d = pipeline(shared)
    checksum = numeric(*arrays(x, r))
    encoded = json.dumps(d, allow_nan=False)
    return dict(
        shared=shared,
        wall=time.perf_counter() - start,
        cpu=time.process_time() - cpu,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        load=os.getloadavg()[0],
        spectra=checksum,
        metrics=hashlib.sha256(encoded.encode()).hexdigest(),
    )


def timing():
    if (
        any(os.environ.get(k) != "1" for k in THREADS)
        or len(os.sched_getaffinity(0)) != 1
    ):
        raise RuntimeError("pin a single CPU and set worker threads to one")
    data = dict(
        machine=platform.machine(),
        cpu=next(
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        affinity=sorted(os.sched_getaffinity(0)),
        python=platform.python_version(),
        numpy=np.__version__,
        start_load=os.getloadavg()[0],
    )
    order = (False, True, True, False)
    fresh = []
    for shared in order * 2:
        start = time.perf_counter()
        worker = subprocess.run(
            [
                sys.executable,
                "-m",
                "docs.spectra_strategy.check_thermal",
                "--worker",
                str(int(shared)),
            ],
            capture_output=True,
            check=True,
            text=True,
        )
        wall = time.perf_counter() - start
        fresh.append(dict(json.loads(worker.stdout), process_wall=wall))
    warm = [timed(shared) for shared in order * 4]
    for k in ("spectra", "metrics"):
        values = {row.pop(k) for row in warm + fresh}
        if len(values) != 1:
            raise ValueError(f"unmatched {k}")
        data[k] = values.pop()

    def ratio(rows, key):
        return sum(v[key] for v in rows if not v["shared"]) / sum(
            v[key] for v in rows if v["shared"]
        )

    data.update(
        fresh=fresh,
        warm=warm,
        controlled=max(data["start_load"], *[v["load"] for v in warm + fresh]) < 16,
        startup_inclusive_ratio=ratio(fresh, "process_wall"),
        warm_ratio=ratio(warm, "wall"),
    )
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker", choices=("0", "1"))
    p.add_argument("--archive", type=Path)
    p.add_argument("--time", action="store_true")
    p.add_argument("--figure", type=Path)
    args = p.parse_args()
    if args.worker is not None:
        print(json.dumps(timed(args.worker == "1")))
        return
    if args.figure and not args.archive:
        p.error("figure requires --archive")
    x, r, old, data = validate()
    if args.archive:
        data["comparison"], curves = compare(x, r, old, args.archive)
        if args.figure:
            figure(curves, r, old, args.figure, data["features"]["gaps_eV"][1])
    if args.time:
        data["timing"] = timing()
        if data["spectra_sha256"] != data["timing"]["spectra"]:
            raise ValueError("measured and validated spectra differ")
    print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
