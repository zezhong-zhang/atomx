"""Necessary conditions on common output envelopes, never applied to predictions."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from docs.spectra_atlas import cu_pair as cu

HERE = Path(__file__).resolve().parent
WINDOWS = ("full", "mid5", "high")


def bounds(y, z, k, target):
    """Intervals where R can tie or beat target at unchanged phases.

    Treat only *reduced* common damping (d >= 0). Certify strict convexity
    over the entire half-line before bracketing roots. Never keep an optimum.
    """
    y, z, k = map(lambda x: np.asarray(x, dtype=float), (y, z, k))
    if (
        y.ndim != 1
        or y.shape != z.shape
        or y.shape != k.shape
        or not np.all(np.isfinite([y, z, k]))
        or np.any(k <= 0)
        or not 0 <= target < np.inf
        or not np.any(z)
        or not np.any(y)
    ):
        raise ValueError("invalid envelope operands")
    norm = y @ y
    a = z @ z / norm
    b = z @ y / norm
    disc = b * b - a * (1 - target)
    gain = None
    if disc >= 0:
        delta = np.sqrt(disc)
        if b + delta >= 0:
            gain = [max(0.0, (b - delta) / a), (b + delta) / a]
    t = 2 * k * k
    # Each x=z exp(td) moves on a ray away from 0. Minimize 2x²-xy
    # on that ray by clamping y/4 to the allowed signed amplitudes.
    x = np.where((y * 0.25 - z) * z > 0, y * 0.25, z)
    curvature = 2 * (t * t) @ (2 * x * x - x * y) / norm
    if not curvature > 0:
        raise ArithmeticError("no positive curvature certificate")

    def residual(d):
        diff = z * np.exp(t * d) - y
        return diff @ diff / norm - target

    def derivative(d):
        v = z * np.exp(t * d)
        return 2 * (v * t) @ (v - y) / norm

    # A single sample exceeding ||y||*(1+sqrt(target)) certifies an
    # upper endpoint. For a negative initial slope bracket its zero too.
    if np.max(abs(z)) > (1 + np.sqrt(target)) * np.sqrt(norm):
        return dict(gain=gain, d=None, curvature=curvature)
    hi = (
        np.log((2 + np.sqrt(target)) * np.sqrt(norm) / np.max(abs(z)))
        / t[np.argmax(abs(z))]
    )
    if residual(hi) <= 0:
        raise ArithmeticError("invalid tail bound")
    left = 0.0
    if derivative(0.0) < 0:
        if derivative(hi) < 0:
            if residual(0.0) <= 0:
                raise ArithmeticError("derivative bracket")
            return dict(gain=gain, d=None, curvature=curvature)
        left = brentq(derivative, 0.0, hi, xtol=1e-16)
    interval = None
    if residual(left) <= 0:
        interval = [
            0.0 if residual(0.0) <= 0 else brentq(residual, 0.0, left, xtol=1e-16),
            brentq(residual, left, hi, xtol=1e-16),
        ]
    return dict(gain=gain, d=interval, curvature=curvature)


def common(rows, names, windows, key):
    records = [(n, w, rows[n][w][key]) for n in names for w in windows]
    if not records:
        raise ValueError("empty set")
    for n, w, item in records:
        if item is None:
            return dict(feasible=False, excluded=[n, w])
    low = max(records, key=lambda r: r[2][0])
    high = min(records, key=lambda r: r[2][1])
    return dict(
        feasible=bool(low[2][0] <= high[2][1]),
        minimum=low[2][0],
        maximum=high[2][1],
        lower=list(low[:2]),
        upper=list(high[:2]),
    )


def nearest():
    """Longitudinal 110 variance, same Debye control and bond length."""
    result = {}
    for name, digest in [
        ("lattice", "99887eac244311767152caf118eadcf5a5958c445d2e0276502ceacba914a6bb"),
        (
            "six_shells",
            "4e5cff9c1cb7740986d6a685f01e9465ffa51609c0ad8456210bd8bc622a0578",
        ),
    ]:
        p = cu.val.D / name / "shells.csv"
        if cu.held.sha(p) != digest:
            raise ValueError("changed lattice input")
        a = np.loadtxt(p, delimiter=",", skiprows=1)
        for temp in (11, 293):
            (row,) = a[np.all(a[:, :4] == (1, 1, 0, temp), axis=1)]
            r = result.setdefault(str(temp), dict(distance=row[4], debye=row[5]))
            np.testing.assert_array_equal([r["distance"], r["debye"]], row[4:6])
            r[name] = row[6]
    return result


def summary():
    archive = json.loads((HERE / "cu_pair.json").read_bytes())
    cu._archives()
    targets = cu.val.targets()
    cold, _ = cu.held.inputs()
    targets.update({"nsls91_" + name: y for name, y in cold.items()})
    if targets.keys() != archive["cases"].keys() or len(targets) != 17:
        raise ValueError("changed observations")
    low = json.loads(
        cu.val.transfer.checked(cu.held.HERE / "frozen.json", cu.held.FROZEN_SHA)
    )
    a, fine = cu.sat.spectra()
    kernel = cu.sat.kernel()
    curves = cu.channels(np.vstack([a, low["chi_10K"]["atomx"]]), kernel)[1]
    predictions = dict(zip(map(str, cu.val.series.T), curves[:-1], strict=True))
    predictions["cooling"] = curves[0] - curves[-2]

    def evaluate(name, z, row):
        y = targets[name]
        results = {}
        for w in WINDOWS:
            mask = cu.WINDOWS[w]
            obs, pred = y[mask], z[mask]
            r = np.linalg.norm(pred - obs) ** 2 / (obs @ obs)
            np.testing.assert_allclose(r, row[w]["atomx"], rtol=0, atol=1.0e-10)
            results[w] = bounds(obs, pred, cu.K[mask], row[w]["feff"])
            if w == "high":
                # Equality at d=0 is exact by construction. Recompute the target
                # from the same dot product to avoid a spurious positive lower root.
                keep = bounds(
                    obs, pred, cu.K[mask], (pred - obs) @ (pred - obs) / (obs @ obs)
                )
                # For the self-comparison one root is exactly 1. Subtracting
                # two close numbers at a nearly tangent crossing can move it.
                other = 2 * (pred @ obs) / (pred @ pred) - 1
                keep["gain"] = sorted((1.0, max(0.0, other)))
                results["preserve"] = keep
        return results

    rows = {}
    for n in targets:
        if n.startswith("nsls91_"):
            z = curves[-1]
        elif n.startswith("aps"):
            z = predictions["293"]
        else:
            z = predictions[n]
        rows[n] = evaluate(n, z, archive["cases"][n])
    fine_z = cu.channels(fine[[0, -1]], kernel)[1]
    checks = {
        n: evaluate(n, z, archive["fine"][n])
        for n, z in zip(("11", "293"), fine_z, strict=True)
    }
    return dict(
        cases=rows,
        nearest=nearest(),
        fine=checks,
        groups={
            name: {k: common(rows, names, windows, k) for k in ("gain", "d")}
            for name, names, windows in [
                ("full", rows, ("full",)),
                ("full_high", rows, ("full", "high")),
                ("all", rows, WINDOWS),
                ("preserve", rows, ("full", "mid5", "preserve")),
                ("room", ["293"] + [n for n in rows if n.startswith("aps")], WINDOWS),
                (
                    "room_full_high",
                    ["293"] + [n for n in rows if n.startswith("aps")],
                    ("full", "high"),
                ),
            ]
        },
    )


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(
        json.dumps(summary(), indent=2, allow_nan=False) + "\n"
    )
