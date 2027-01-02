"""Resolve the existing Cu loss response by momentum transfer and shell.

Differentiate the threshold-conditioned observable on the original spectra.
No intensity, path, energy or solver input is updated from these derivatives.
"""

import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

from atomx.constants import HARTREE_EV
from docs.spectra_atlas import cu_pair as old
from scripts import cu_k_intrinsic as loss
from scripts import cu_k_satellites as sat
from scripts import tier2_cu_predict as prediction

FILE = Path(__file__)
ARCHIVE = FILE.with_suffix(".json")
GRID = np.linspace(0, 9, 91)
WINDOWS = ("full", "low", "mid5", "high")


def split_rates(kernel, spectrum):
    """Integrate each pole in q, splitting even bins straddling kF or 2kF."""
    kf, omega, g = spectrum
    alpha = kf * kf / 3
    edges = (np.arange(len(kernel.intensity)) + 0.5) * kernel.step_eV / HARTREE_EV
    cuts = [0.0, kf, 2 * kf, np.inf]
    pieces = np.zeros((3, len(edges)))
    x, w = np.polynomial.legendre.leggauss(12)
    for energy, strength in zip(omega, g, strict=True):
        gap = np.maximum(0.0, edges**2 - energy**2)
        q = np.sqrt(2 * gap / (np.hypot(alpha, np.sqrt(gap)) + alpha))
        for out, lo, hi in zip(pieces, cuts[:-1], cuts[1:], strict=True):
            first = max(0, q.searchsorted(lo, side="right") - 1)
            last = min(len(q), q.searchsorted(hi) + 1)
            if last <= first + 1:
                continue
            bounds = np.clip(q[first:last], lo, hi)
            half = np.diff(bounds) * 0.5
            qs = bounds[:-1] + (x[:, None] + 1) * half
            om2 = energy**2 + qs**2 * (alpha + qs**2 / 4)
            out[first + 1 : last] += (
                strength * energy**2 / np.pi * half * (w @ om2**-1.5)
            )
    np.testing.assert_allclose(pieces.sum(0), kernel.intensity, atol=2e-13, rtol=1e-10)
    return pieces


def jacobian(p, rates, step, grid=GRID, out=sat.K):
    """Return M and dM/d log(rate group) with threshold normalization.

    P' = P*rate - P sum(rate). The second term cancels between numerator
    and denominator. Evaluate P*rate by adding P as a positive anchor,
    then subtract its normalized action. This reuses the signed cubic map
    without constructing a dense energy × loss × spline tensor.
    """
    rates = np.asarray(rates)
    if (
        rates.ndim != 2
        or rates.shape[1] != len(p)
        or np.any(rates[:, 0])
        or not (np.isfinite(rates).all() and np.min(rates) >= 0)
    ):
        raise ValueError("expected resolved nonnegative event rates")
    m, a = sat.sat.conditional_map(grid, out, p, step_eV=step)
    jac = []
    for r in rates:
        marked = fftconvolve(p, r)[: len(p)]
        if marked.min() < -1.0e-13:
            raise ArithmeticError("negative marked intensity")
        anchored = p + np.maximum(0, marked)
        mass = anchored.sum()
        b, v = sat.sat.conditional_map(grid, out, anchored / mass, step_eV=step)
        jac.append((b - m) * (mass * v / a)[:, None])
    jac = np.stack(jac)
    np.testing.assert_allclose(jac.sum(axis=2), 0, atol=1e-11, rtol=0)
    return m, jac


def components(raw, shells):
    """Split at spline *knots*. The unassigned low-k part stays separate."""
    if raw.shape != (len(shells), 91) or shells.shape[1:] != (9, 61):
        raise ValueError("expected all nine single-scattering shells")
    z = np.zeros((len(shells), 11, 91))
    z[:, :9, 30:] = shells
    z[:, 9, 30:] = raw[:, 30:] - shells.sum(axis=1)
    z[:, 10, :30] = raw[:, :30]
    np.testing.assert_allclose(z.sum(axis=1), raw, rtol=0, atol=2e-14)
    return z


def pick(stack, label):
    if label == "cooling":
        return stack[0] - stack[9]
    if label.startswith("nsls91_"):
        return stack[10]
    if label.startswith("aps"):
        return stack[9]
    return stack[list(old.val.series.T).index(int(label))]


def score(y, baseline, path, deriv):
    # The residual is that of the complete interfering sum in all columns.
    z = path.sum(0) @ baseline.T * sat.K**2
    dz = path @ deriv.transpose(0, 2, 1) * sat.K**2
    result = {}
    for key in WINDOWS:
        mask = old.WINDOWS[key]
        diff = z[mask] - y[mask]
        norm = y[mask] @ y[mask]
        gradient = 2 * dz[:, :, mask] @ diff / norm
        result[key] = dict(R=float(diff @ diff / norm), gradient=gradient.tolist())
    return result


def identity():
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (
            FILE,
            FILE.with_name("cu_pair.json"),
            prediction.TF_COMPACT,
            loss.POLES,
            Path(sat.__file__),
            Path(sat.sat.__file__),
            Path(loss.__file__),
            Path(old.__file__),
            Path(prediction.__file__),
            Path(loss.constants.__file__),
            Path(loss.real_space.__file__),
            Path(loss.closed_paths.__file__),
            Path(loss.debye.__file__),
            Path(prediction.shells.__file__),
        )
    }


def summary(data):
    prior = json.loads(FILE.with_name("cu_pair.json").read_bytes())["cases"]
    if data["inputs"] != identity() or sorted(data["rows"]) != sorted(prior):
        raise ValueError("input or observational cohort changed")
    if not (
        0 <= data["single_error"] < 1e-9
        and 0 <= data["diff_error"] < 1e-7
        and all(0 < data[k] < np.inf for k in ("wall", "cpu", "peak_KiB"))
        and len(data["load"]) == 2
        and all(0 <= v < np.inf for v in data["load"])
        and len(data["rates"]) == 3
        and all(0 < v < np.inf for v in data["rates"])
    ):
        raise ValueError("independent check failed")
    np.testing.assert_allclose(
        data["radii_A"], 1.8075 * np.sqrt(np.arange(2, 20, 2)), atol=1e-12, rtol=0
    )
    table = {}
    for name, row in data["rows"].items():
        table[name] = {}
        for key in WINDOWS:
            case = row[key]
            np.testing.assert_allclose(
                case["R"], prior[name][key]["atomx"], rtol=0, atol=1e-10
            )
            g = np.array(case["gradient"])
            if g.shape != (3, 11) or not np.isfinite(g).all():
                raise ValueError("invalid momentum or path")
            table[name][key] = dict(
                total=float(g.sum()),
                by_q=g.sum(1).tolist(),
                paths=[
                    float(g[:, 0].sum()),
                    float(g[:, 1:9].sum()),
                    float(g[:, 9].sum()),
                    float(g[:, 10].sum()),
                ],
            )
        shares = np.array([prior[name][w]["share"] for w in WINDOWS[1:]])
        np.testing.assert_allclose(
            np.einsum("i,ijk->jk", shares, [row[w]["gradient"] for w in WINDOWS[1:]]),
            row["full"]["gradient"],
            atol=1.0e-10,
            rtol=0,
        )
    return table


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
    radii, paths, err = loss.single_returns(
        prediction.inputs(prediction.TF_COMPACT)[0], np.r_[old.val.series.T, 10.0]
    )
    parts = components(raw, paths.real)
    p = sat.kernel()
    groups = split_rates(p, loss.poles(32))
    m, j = jacobian(p.probability, groups, p.step_eV)
    # Independent central perturbation only for numerical verification.
    # Mass beyond the available loss prefix cancels at every output E.
    errors = []
    for deriv, r in zip(j, groups, strict=True):

        def evaluate(eps, r=r):
            a = p.intensity + np.expm1(eps) * r
            prob = sat.sat.compound_prefix(a, a.sum())[0]
            return sat.sat.conditional_map(GRID, sat.K, prob, step_eV=p.step_eV)[0]

        h = 1.0e-4
        errors.append(np.max(abs((evaluate(h) - evaluate(-h)) / (2 * h) - deriv)))
    rows = {name: score(y, m, pick(parts, name), j) for name, y in targets.items()}
    load.append(os.getloadavg()[0])
    return dict(
        inputs=identity(),
        rows=rows,
        radii_A=radii.tolist(),
        single_error=err,
        rates=groups.sum(1).tolist(),
        diff_error=max(errors),
        load=load,
        wall=time.perf_counter() - start,
        cpu=time.process_time() - cpu,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        data = calculate()
        data["report"] = summary(data)
        with Path(sys.argv[1]).open("x") as stream:
            stream.write(json.dumps(data, indent=2, allow_nan=False) + "\n")
    else:
        data = json.loads(ARCHIVE.read_bytes())
        assert summary(data) == data["report"]
    for name in ("293", "aps92_derivative", "nsls91_derivative"):
        print(name, data["report"][name])
