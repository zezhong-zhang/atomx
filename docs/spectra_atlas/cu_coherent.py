"""Frozen Cu observations: test neutral-pair geometry on signed shell returns.

These are static charge-contrast controls. They do not specify a retarded
electron self-energy, absolute survival probability or transport kernel.
"""

import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import sici

from docs.spectra_atlas import cu_path as path

FILE = Path(__file__)
sat, old = path.sat, path.old
ARMS = ("turn", "line")
WINDOWS = ("full", "middle", "low", "mid5", "high")


def weights(x):
    """Half the isotropic norm squared of 1-exp(i q.r), endpoint or path mean."""
    x = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(x)) or np.any(x < 0):
        raise ValueError("nonnegative finite qR required")
    y = x * x
    si = sici(x)[0]
    small = x < 0.01
    turn = np.where(small, y * (1 / 6 - y / 120 + y * y / 5040), 1 - np.sinc(x / np.pi))
    mean = np.where(
        small, y * (1 / 18 - y / 600 + y * y / 35280), 1 - si / np.where(small, 1, x)
    )
    return turn, mean


def intensities(kernel, poles, radii, order):
    """Use q, R in atomic units and the same dispersion as the archived PMF."""
    kf, energies, g = poles
    radii = np.asarray(radii, dtype=float)
    if (
        radii.ndim != 1
        or not len(radii)
        or np.any(radii <= 0)
        or not np.isfinite(radii).all()
    ):
        raise ValueError("invalid shell radii")
    alpha = kf**2 / 3
    edges = (np.arange(len(kernel.intensity)) + 0.5) * kernel.step_eV / path.HARTREE_EV
    rates = np.zeros((2, len(radii), len(edges)))
    control = np.zeros(len(edges))
    nodes, w = np.polynomial.legendre.leggauss(order)
    for e, strength in zip(energies, g, strict=True):
        gap = np.maximum(0.0, edges**2 - e**2)
        bounds = np.sqrt(2 * gap / (np.hypot(alpha, np.sqrt(gap)) + alpha))
        half = np.diff(bounds) * 0.5
        q = bounds[:-1] + (nodes[:, None] + 1) * half
        om2 = e * e + q * q * (alpha + q * q / 4)
        p = strength * e * e / np.pi * w[:, None] * half * om2**-1.5
        control[1:] += p.sum(0)
        for i, r in enumerate(radii):
            for out, factor in zip(rates, weights(q * r), strict=True):
                out[i, 1:] += np.einsum("ij,ij->j", p, factor)
    np.testing.assert_allclose(control, kernel.intensity, atol=2e-13, rtol=1e-10)
    return rates


def operator(rate, step):
    # The constant survival prefactor of inaccessible bins divides out.
    p, _, tail = sat.sat.compound_prefix(rate, rate.sum())
    m, _ = sat.sat.conditional_map(path.GRID, sat.K, p, step_eV=step)
    if tail > 1e-14 or not np.isfinite(m).all():
        raise ArithmeticError("conditional kernel")
    np.testing.assert_allclose(m.sum(1), 1, rtol=0, atol=1e-11)
    return m


def score(target, z, delta):
    result = {}
    for key in WINDOWS:
        m = old.WINDOWS[key]
        norm = target[m] @ target[m]
        error = z[m] - target[m]
        result[key] = dict(baseline=float(error @ error / norm))
        for label, changes in zip(ARMS, delta, strict=True):
            # Separate the self terms and the cross terms between distinct shells.
            rows = changes[:, m]
            t = rows.sum(0)
            slope = 2 * (rows @ error) / norm
            quadratic = rows @ rows.T / norm
            result[key][label] = dict(
                R=float((error + t) @ (error + t) / norm),
                linear=slope.tolist(),
                gram=quadratic.tolist(),
            )
    return result


def identity():
    return path.identity() | {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest()
        for f in (FILE, Path(path.__file__), path.ARCHIVE)
    }


def calculate():
    start = time.perf_counter()
    cpu = time.process_time()
    load = [os.getloadavg()[0]]
    old._archives()
    targets = old.val.targets()
    targets.update({"nsls91_" + k: v for k, v in old.held.inputs()[0].items()})
    raw, _ = sat.spectra()
    low = json.loads(
        old.val.transfer.checked(old.held.HERE / "frozen.json", old.held.FROZEN_SHA)
    )
    raw = np.vstack((raw, low["chi_10K"]["atomx"]))
    radii, paths, err = path.loss.single_returns(
        path.prediction.inputs(path.prediction.TF_COMPACT)[0],
        np.r_[old.val.series.T, 10.0],
    )
    parts = path.components(raw, paths.real)
    kernel = sat.kernel()
    m = sat.sat.conditional_map(
        path.GRID, sat.K, kernel.probability, step_eV=kernel.step_eV
    )[0]
    args = kernel, path.loss.poles(32), radii / path.loss.BOHR
    rates = intensities(*args, 12)
    diff = float(np.max(abs(intensities(*args, 6) - rates)))
    correction = np.array(
        [[operator(rate, kernel.step_eV) - m for rate in arm] for arm in rates]
    )
    rows = {}
    for label, target in targets.items():
        component = path.pick(parts, label)
        z = (m @ component.sum(0)) * sat.K**2
        delta = np.einsum("aski,si->ask", correction, component[:9]) * sat.K**2
        rows[label] = score(target, z, delta)
    load.append(os.getloadavg()[0])
    return dict(
        inputs=identity(),
        rows=rows,
        radii_A=radii.tolist(),
        rates=rates.sum(2).tolist(),
        quadrature=diff,
        single_error=err,
        load=load,
        wall=time.perf_counter() - start,
        cpu=time.process_time() - cpu,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def summary(data):
    prior = json.loads(FILE.with_name("cu_pair.json").read_bytes())["cases"]
    rates = np.asarray(data["rates"])
    if (
        data["inputs"] != identity()
        or data["rows"].keys() != prior.keys()
        or not 0 <= data["single_error"] < 1e-9
        or not 0 <= data["quadrature"] < 1e-11
        or not all(0 < data[k] < np.inf for k in ("cpu", "wall", "peak_KiB"))
        or len(data["load"]) != 2
        or not all(0 <= v < np.inf for v in data["load"])
        or rates.shape != (2, 9)
        or not (np.isfinite(rates).all() and np.all(rates > 0))
    ):
        raise ValueError("Cu cohort, kernel or measurement changed")
    np.testing.assert_allclose(
        data["radii_A"], 1.8075 * np.sqrt(np.arange(2, 20, 2)), atol=1e-12, rtol=0
    )
    answer = {}
    for key in WINDOWS:
        answer[key] = {}
        for name, row in data["rows"].items():
            r = row[key]
            ref = prior[name][key]
            np.testing.assert_allclose(r["baseline"], ref["atomx"], rtol=0, atol=1e-10)
            out = dict(atomx=ref["atomx"], feff=ref["feff"])
            for arm in ARMS:
                case = r[arm]
                linear = np.array(case["linear"])
                gram = np.array(case["gram"])
                if (
                    linear.shape != (9,)
                    or gram.shape != (9, 9)
                    or not np.isfinite(linear).all()
                    or not np.isfinite(gram).all()
                    or np.linalg.eigvalsh(gram).min() < -1e-12
                    or not 0 <= case["R"] < np.inf
                ):
                    raise ValueError("shell interference")
                np.testing.assert_allclose(gram, gram.T, atol=1e-14, rtol=0)
                np.testing.assert_allclose(
                    case["R"],
                    r["baseline"] + linear.sum() + gram.sum(),
                    rtol=0,
                    atol=1e-12,
                )
                if key == "full":
                    for item in ("linear", "gram", "R"):
                        check = sum(
                            prior[name][k]["share"] * np.array(row[k][arm][item])
                            for k in ("low", "mid5", "high")
                        )
                        np.testing.assert_allclose(
                            check, case[item], rtol=0, atol=1e-11
                        )
                out[arm] = case["R"]
            answer[key][name] = out
    wins = {
        k: {
            a: {b: sum(v[a] < v[b] for v in rows.values()) for b in ("atomx", "feff")}
            for a in ARMS
        }
        for k, rows in answer.items()
    }
    return dict(scores=answer, wins=wins)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        result = calculate()
        result["report"] = summary(result)
        with Path(sys.argv[1]).open("x") as f:
            json.dump(result, f, separators=(",", ":"), allow_nan=False)
            f.write("\n")
        print(result["report"]["wins"])
    else:
        result = json.loads(FILE.with_suffix(".json").read_bytes())
        assert result["report"] == summary(result)
        print(result["report"]["wins"])
