"""Explain a fixed spectral comparison from archived, signed Cu K returns.

No new solver, scan selection, fitting or model selection. Only replay the
specified temperature, energy reference and loss kernel for each record.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from docs.spectra_tier2.diagnostics import residuals
from docs.spectra_tier2.satellites import feff_control
from scripts import cu_k_heldout as held
from scripts import cu_k_satellites as sat
from scripts import cu_k_validation as val

# These archives bind the original path tables, raw experimental digests, model
# inputs, common kernel implementation and both experimental scoring routes.
ARCHIVES = {
    "satellites/feff_control.json": "e5ed62b839120ffac99e14a3ef32aa181eb0779f3bfac6242a6fb7f043cc24e8",
    "heldout/report.json": "ece84f544cfaa3304c3e56fe6dfc5bb0110cd1c6d61f750b0a47e56fa235e9cc",
    "kgrid/scores.json": "fec5b23f14008fb8fe8be758edc260471bc92f7f515da89d2cab3f316ebb7ac0",
}
K = sat.K
WINDOWS = dict(
    full=K >= 3,
    middle=K < 7,
    low=K < 5,
    mid5=(K >= 5) & (K < 7),
    high=K >= 7,
)


def channels(chi, kernel):
    """Return k²-weighted curves, loss terms and the map on k < 3 knots.

    Positions are *physical shifted momenta*, independent of which knots the
    interpolation stencil uses. For each accepted nonzero loss, account for
    both the displaced sample and the corresponding removal at native k.
    """
    x = np.asarray(chi)
    if x.ndim != 2 or x.shape[1] not in (91, 181) or not np.all(np.isfinite(x)):
        raise ValueError("expected complete signed 0–9 Å⁻¹ rows")
    pmf = kernel.probability
    energy = sat.sat.EV_A2 * K**2
    losses = np.arange(len(pmf)) * kernel.step_eV
    grid = np.linspace(0, 9, x.shape[1])
    native = x[:, 30:] if len(grid) == 91 else x[:, 60::2]
    # Evaluate directly on the shifted points. Compare with the production
    # weighted-moment map below, including its available probability.
    operator, available = sat.apply(np.eye(len(grid)), kernel)
    reference = x @ operator
    interp = CubicSpline(grid, x, axis=1, extrapolate=False)
    split = np.empty((4, len(x), len(K)))
    for i, e in enumerate(energy):
        stop = np.searchsorted(losses, e, side="right")
        w = pmf[1:stop] / pmf[:stop].sum()
        k = np.sqrt((e - losses[1:stop]) / sat.sat.EV_A2)
        shifted = interp(k)
        boundary = np.searchsorted(-k, -3.0, side="right")
        for j, sl in enumerate((slice(boundary, None), slice(None, boundary))):
            split[j, :, i] = shifted[:, sl] @ w[sl]
            split[j + 2, :, i] = -native[:, i] * w[sl].sum()
    mass = pmf.cumsum()[losses.searchsorted(energy, side="right") - 1]
    np.testing.assert_allclose(mass, available, rtol=0, atol=1e-12)
    np.testing.assert_allclose(native + split.sum(0), reference, rtol=0, atol=1e-12)
    return (
        native * K**2,
        reference * K**2,
        split * K**2,
        (operator * K**2).T[:, grid < 3],
    )


def envelope(low_operator, contrast):
    """Signed extrema at each output for arbitrary per-knot mixing in [0,1].

    contrast is the FEFF10 minus atomx input. Negative spline weights must
    reverse the lower and upper endpoints at each affected output.
    """
    c = low_operator * contrast[: low_operator.shape[1]]
    return np.stack((np.minimum(0, c).sum(axis=1), np.maximum(0, c).sum(axis=1)))


def compare(y, raw, final, split, limits):
    """Attribute ΔR before and after the kernel, without dropping cross terms."""
    if (
        y.shape != K.shape
        or raw.shape != (2, len(K))
        or final.shape != raw.shape
        or split.shape != (4, *raw.shape)
        or limits.shape != raw.shape
        or np.any(limits[0] > 0)
        or np.any(limits[1] < 0)
        or not all(np.isfinite(x).all() for x in (y, raw, final, split, limits))
        or any(
            y[m] @ y[m] <= 0 or not np.all(final[:, m].any(axis=1))
            for m in WINDOWS.values()
        )
    ):
        raise ValueError("one finite measurement and two paired predictions required")
    np.testing.assert_allclose(raw + split.sum(0), final, rtol=0, atol=1e-11)
    out = {}
    for name, m in WINDOWS.items():
        obs, base, z = y[m], raw[:, m], final[:, m]
        norm2 = obs @ obs
        pair = residuals.compare(obs, z)
        old = np.sum((base - obs) ** 2, axis=1) / norm2
        # Each term multiplies the *same* sum of final and raw residuals.
        # Summing these signed contributions equals the entire squared-error
        # change, including interference among the increments.
        terms = np.einsum("bmk,mk->bm", split[:, :, m], z + base - 2 * obs) / norm2
        shifts = terms[:, 0] - terms[:, 1]
        diff = z[0] - base[0]
        r0, r1 = pair["R"]
        np.testing.assert_allclose(old + terms.sum(0), [r0, r1], atol=1e-12, rtol=0)
        # Relax shared input constraints by permitting independent extrema
        # at every output. These are optimistic floors, not candidate curves.
        lo, hi = limits[:, m]
        err = z[0] - obs
        mix = np.maximum(0, err + lo) + np.minimum(0, err + hi)
        box = np.maximum(0, abs(err) - (hi - lo))
        out[name] = dict(
            mix_floor=(mix @ mix) / norm2,
            box_floor=(box @ box) / norm2,
            n=int(m.sum()),
            share=norm2 / (y @ y),
            atomx=r0,
            feff=r1,
            raw_atomx=old[0],
            raw_feff=old[1],
            raw_gap=old[0] - old[1],
            gap=r0 - r1,
            below=shifts[0] + shifts[2],
            above=shifts[1] + shifts[3],
            returned=shifts[0] + shifts[1],
            removed=shifts[2] + shifts[3],
            norm_ratios=pair["A"],
            amplitude=pair["delta_amplitude"],
            direction=pair["delta_angle"],
            slope=2 * ((z[0] - obs) @ diff) / norm2,
            quadratic=(diff @ diff) / norm2,
        )
    for keys in (("middle", "high"), ("low", "mid5", "high")):
        for field in (
            "gap",
            "raw_gap",
            "below",
            "above",
            "slope",
            "quadratic",
            "mix_floor",
            "box_floor",
        ):
            total = sum(out[k]["share"] * out[k][field] for k in keys)
            np.testing.assert_allclose(total, out["full"][field], atol=1e-12, rtol=0)
    return out


def _archives():
    common, cold, fast = (
        json.loads(val.transfer.checked(val.D / name, digest))
        for name, digest in ARCHIVES.items()
    )
    modules = (
        held,
        val,
        val.report,
        val.series,
        val.aps,
        val.transfer,
        val.foil,
        feff_control,
        residuals,
        sat,
        sat.sat,
        sat.loss,
    )
    files = [
        *(Path(mod.__file__) for mod in modules),
        sat.loss.POLES,
        feff_control.ARCHIVE,
        *(
            sat.D / name
            for name in (
                "threshold.csv",
                "threshold.json",
                "midpoints.csv",
                "midpoints.json",
                "prediction.csv",
            )
        ),
    ]
    hashes = {p.name: held.sha(p) for p in files}
    if (
        common["inputs"] != fast["inputs"]
        or cold["frozen_sha256"] != held.FROZEN_SHA
        or any(
            hashes[k] != v
            for data in (common, cold)
            for k, v in data["sources"].items()
        )
    ):
        raise ValueError("archived Cu inputs, common kernel or reducer changed")
    return common, cold, fast


def _check(row, reference, accelerated):
    for window, prefix in (("full", ""), ("high", "high_")):
        r = row[window]
        np.testing.assert_allclose(
            [r["raw_atomx"], r["raw_feff"], r["atomx"], r["feff"], r["atomx"]],
            [ref[prefix + "R"] for ref in (*reference, accelerated)],
            rtol=0,
            atol=1e-9,
        )
        np.testing.assert_allclose(
            r["norm_ratios"],
            [ref[prefix + "amplitude"] for ref in reference[2:]],
            rtol=0,
            atol=1e-9,
        )


def summary():
    common, cold, fast = _archives()
    targets = val.targets()
    external, _ = held.inputs()
    targets.update({"nsls91_" + name: y for name, y in external.items()})
    if targets.keys() != fast["scores"].keys() or len(targets) != 17:
        raise ValueError("changed frozen observation set")

    low = json.loads(val.transfer.checked(held.HERE / "frozen.json", held.FROZEN_SHA))
    a, fine_a = sat.spectra()
    f, fine_f = feff_control.spectra(common["feff_input"])
    rows = np.stack([a, f])
    pair = np.array([low["chi_10K"][name] for name in ("atomx", "feff")])
    data = np.concatenate([rows, pair[:, None, :]], axis=1)
    kernel = sat.kernel()
    raw, final, split, operator = channels(data.reshape(-1, 91), kernel)
    raw, final = (x.reshape(2, 11, 61) for x in (raw, final))
    split = split.reshape(4, 2, 11, 61)
    columns = np.loadtxt(sat.D / "prediction.csv", delimiter=",", skiprows=1)
    prediction = columns[:, 2].reshape(10, 61)
    np.testing.assert_allclose(final[0, :10], prediction * K**2, atol=1e-11, rtol=0)

    result = {}
    for name, y in targets.items():
        if name.startswith("nsls91_"):
            ref = cold["cases"][name.removeprefix("nsls91_")]["scores"]
            labels = ("atomx", "feff", "atomx_kernel", "feff_kernel")
            i = 10
        else:
            ref = common["scores"][name]
            labels = ("baseline", "feff", "atomx", "candidate")
            i = (
                9
                if name.startswith("aps") or name == "cooling"
                else list(val.series.T).index(int(name))
            )
        curves = [x[..., i, :] for x in (raw, final, split)]
        limits = envelope(operator, data[1, i] - data[0, i])
        if name == "cooling":
            # 11 K and 293 K are allowed independent input perturbations.
            limits = envelope(operator, f[0] - a[0]) - limits[::-1]
            curves = [x[..., 0, :] - x[..., i, :] for x in (raw, final, split)]
        row = compare(y, *curves, limits)
        _check(row, [ref[k] for k in labels], fast["scores"][name])
        result[name] = row
    fine = {}
    for j, name in ((0, "11"), (-1, "293")):
        fine_data = np.stack([fine_a[j], fine_f[j]])
        np.testing.assert_array_equal(fine_data[:, ::2], rows[:, j])
        base, z, terms, op = channels(fine_data, kernel)
        limits = envelope(op, fine_f[j] - fine_a[j])
        fine[name] = compare(targets[name], base, z, terms, limits)
    return dict(archives=ARCHIVES, cases=result, fine=fine)


if __name__ == "__main__":
    out = json.dumps(summary(), indent=2, allow_nan=False)
    Path(sys.argv[1]).write_text(out + "\n")
