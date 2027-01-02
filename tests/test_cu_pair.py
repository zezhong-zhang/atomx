"""Exact signed attribution and near-edge bounds for fixed Cu predictions."""

import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from docs.spectra_atlas import cu_pair as cu

RESULT = json.loads(Path(cu.__file__).with_suffix(".json").read_bytes())


def test_loss_partition_sign_and_constant():
    p = cu.sat.kernel()
    x = np.linspace(0, 9, 91)
    # For chi(k) = k², every loss w changes chi by -w / (hbar²/2m).
    # Check each return interval separately, independent of interpolation.
    a = cu.sat.sat.EV_A2
    raw, y, s, op = cu.channels(np.stack([x**2, -(x**2), 0 * x + 1]), p)
    assert op.shape == (61, 30)
    np.testing.assert_allclose(y[2], raw[2], rtol=0, atol=1e-12)
    np.testing.assert_allclose(s[:, 0], -s[:, 1], rtol=0, atol=1e-12)
    w = np.arange(len(p.probability)) * p.step_eV
    for i, k in enumerate(cu.K):
        avail = w <= a * k * k
        below = w > a * (k * k - 9)
        for part, take in enumerate((below & avail, ~below & avail)):
            expected = (
                -(w[take] @ p.probability[take])
                * k
                * k
                / (a * p.probability[avail].sum())
            )
            assert s[part, 0, i] + s[part + 2, 0, i] == pytest.approx(
                expected, abs=2e-11
            )
            assert s[part, 2, i] + s[part + 2, 2, i] == pytest.approx(0, abs=2e-12)
    with pytest.raises(ValueError, match="complete"):
        cu.channels(raw, p)


def test_attribution_with_canceling_nonorthogonal_increments():
    k = cu.K
    obs = np.cos(k)
    base = np.stack((np.sin(k), -np.sin(k)))
    offsets = np.stack((base, 0.25 * base, -0.8 * base, -0.3 * base))
    z = base + offsets.sum(0)
    limits = np.zeros_like(z)
    out = cu.compare(obs, base, z, offsets, limits)
    for key, mask in cu.WINDOWS.items():
        row = out[key]
        # Net below and above changes are +0.20 and -0.05 times the same
        # vector, so their cross-inclusive contributions have ratio -4.
        assert row["below"] == pytest.approx(-4 * row["above"])
        assert row["box_floor"] == pytest.approx(row["atomx"])
        assert row["gap"] == pytest.approx(row["direction"] + row["amplitude"])
        for t in (-1.0, 0.2):
            err = (z[0] + t * (z[0] - base[0]) - obs)[mask]
            score = (err @ err) / (obs[mask] @ obs[mask])
            assert score == pytest.approx(
                row["atomx"] + t * row["slope"] + t * t * row["quadratic"]
            )
    with pytest.raises(AssertionError):
        cu.compare(obs, base, -z, offsets, limits)
    with pytest.raises(ValueError):
        cu.compare(obs * 0, base, z, offsets, limits)


def test_box_bound_with_signed_stencils():
    x = cu.K
    transfer = np.stack((np.cos(x), np.sin(x), 0.2 * x - 1.2), axis=1)
    delta = np.array([0.22, -0.33, 0.35])
    limits = cu.envelope(transfer, delta)
    # Enumerate all corners of this synthetic three-knot example.
    for signs in ((0, 1), (-1, 1)):
        shifts = np.array(list(itertools.product(signs, repeat=3))) * delta @ transfer.T
        bounds = np.array([shifts.min(0), shifts.max(0)])
        predicted = (
            limits
            if signs[0] == 0
            else np.array([-1, 1])[:, None] * (limits[1] - limits[0])
        )
        np.testing.assert_allclose(bounds, predicted, atol=1e-14, rtol=0)
        err = np.cos(x * 0.3)
        y = np.ones_like(x)
        base = np.stack([err + y, y - 0.5 * err])
        row = cu.compare(y, base, base, np.zeros((4, *base.shape)), limits)["full"]
        lo, hi = bounds + err
        floor = np.where(lo > 0, lo, np.where(hi < 0, hi, 0))
        key = "mix_floor" if signs[0] == 0 else "box_floor"
        assert row[key] == pytest.approx(np.mean(floor**2))


def _check_row(actual, expected):
    assert actual.keys() == expected.keys()
    for field in actual:
        np.testing.assert_allclose(actual[field], expected[field], rtol=0, atol=1e-11)


def test_frozen_control_and_heldout_replay_without_external_data():
    _, _, fast = cu._archives()
    rows = RESULT["cases"]
    assert RESULT["archives"] == cu.ARCHIVES
    assert rows.keys() == fast["scores"].keys() and len(rows) == 17
    data = json.loads((cu.held.HERE / "frozen.json").read_bytes())["chi_10K"]
    a, f = map(np.asarray, (data["atomx"], data["feff"]))
    raw, final, delta, op = cu.channels(np.stack((a, f)), cu.sat.kernel())
    targets, _ = cu.held.inputs()
    for name, obs in targets.items():
        check = cu.compare(obs, raw, final, delta, cu.envelope(op, f - a))
        for label, row in check.items():
            _check_row(row, rows["nsls91_" + name][label])
    assert rows["nsls91_derivative"]["full"]["gap"] < 0
    assert rows["nsls91_nearest_header"]["full"]["gap"] > 0


def test_failure_bounds_and_independent_directions():
    rows = RESULT["cases"]
    for t in map(str, cu.val.series.T):
        r = rows[t]["middle"]
        assert r["box_floor"] > r["feff"]
        assert r["amplitude"] > 0 > r["direction"]
    for group in [rows, RESULT["fine"]]:
        r = group["293"]["full"]
        assert r["raw_gap"] < 0 < r["gap"]
        assert r["atomx"] > r["mix_floor"] > r["box_floor"] > r["feff"]
        assert r["slope"] > 0 and r["quadratic"] > 0
    r = rows["100"]["full"]
    assert r["mix_floor"] > r["feff"] > r["box_floor"]
    for k in ("aps92_derivative", "aps92_scan_header"):
        assert rows[k]["high"]["slope"] < 0
        assert rows[k]["high"]["quadratic"] > 0


def test_full_replay():
    if not (
        cu.val.foil.ARCHIVE.exists()
        and (cu.val.aps.HYPER_XAS / cu.val.aps.XDI).exists()
        and (cu.val.aps.HYPER_XAS / cu.val.aps.REDUCER).exists()
    ):
        pytest.skip(
            "full replay requires the Kuzmin archive, APS 89 and original reducer"
        )
    out = cu.summary()
    for group in ("cases", "fine"):
        assert out[group].keys() == RESULT[group].keys()
        for key, case in out[group].items():
            for name, row in case.items():
                _check_row(row, RESULT[group][key][name])
