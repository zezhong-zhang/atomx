"""Recompute the graph statistics independently on the archived score grids."""

import json

import numpy as np
import pytest
from scipy.integrate import trapezoid

from docs.spectra_atlas import loss


@pytest.fixture(scope="module")
def data():
    out = loss.summary()
    assert json.loads(json.dumps(out, allow_nan=False)) == out
    assert len(set(loss.SOURCES)) == len(loss.SOURCES)
    assert all((loss.DOC / name).is_file() for name in loss.SOURCES)
    return out


def test_si_absolute_channels_on_one_acquisition(data):
    si = data["si"]
    assert si["mesh"] == 12 and si["n"] == 46 and not si["passed"]
    assert not any(si["stable"].values())
    with np.load(loss.optics.ARCHIVE, allow_pickle=False) as source:
        wavelength, n, k = source["nk"][::-1].T
    for key, obs in (("real", n**2 - k**2), ("imag", 2 * n * k)):
        panel = si[key]
        x, measured, pred, external = np.array(panel["series"])
        np.testing.assert_allclose(x * wavelength, 1.2398419843320026, rtol=1e-12)
        np.testing.assert_allclose(measured, obs, atol=1e-12, rtol=0)
        assert np.all(np.diff(x) > 0)
        for label, y in (("atomx", pred), ("exciting", external)):
            delta = y - obs
            assert panel[label]["R"] == pytest.approx((delta @ delta) / (obs @ obs))
            assert panel[label]["MAE"] == pytest.approx(abs(delta).mean())
        # The native criteria disagree. A lower R cannot erase higher MAE.
        assert panel["atomx"]["R"] < panel["exciting"]["R"]
        assert panel["atomx"]["MAE"] > panel["exciting"]["MAE"]
    assert np.min(si["real"]["series"][1]) < 0


def test_la_trace_scores_on_each_films_own_axis(data):
    la = data["la"]
    assert la["primary"] == "previous" and not la["passed"]
    assert set(la["films"]) == {"lco", "lcco", "lsco", "lbco"}
    axes = set()
    for film in la["films"].values():
        x, y, *models = np.array(film["series"])
        assert len(x) == 214
        axes.add(tuple(x))
        for v in [y, *models]:
            assert trapezoid(v, x) == pytest.approx(1.0, abs=1e-12)
        for name, curve in zip(("previous", "dynamic", "full"), models, strict=True):
            scores = film["scores"][name]
            assert scores["R"] == pytest.approx(
                np.sum((y - curve) ** 2) / np.sum(y * y)
            )
            assert scores["r"] == pytest.approx(np.corrcoef(y, curve)[0, 1])
    assert len(axes) == 4
    means = la["means"]
    assert means["previous"]["R"] < means["dynamic"]["R"] < means["full"]["R"]
    assert (
        means["previous"]["mae_eV"]
        > means["dynamic"]["mae_eV"]
        > means["full"]["mae_eV"]
    )


def test_local_eels_scores_only_and_locked_alignment(data):
    cu = data["eels"]["cu"]
    b = data["eels"]["hbn"]
    for row in [cu, b]:
        assert (
            row["access"] == "scores_only" and "series" not in row and not row["passed"]
        )
    assert cu["window_eV"] == [930, 970] and cu["anchor_eV"] == 932.7
    assert (
        cu["primary"]["R"] < cu["control"]["R"]
        and cu["primary"]["r"] < cu["control"]["r"]
    )
    assert b["window_eV"] == [188, 210] and b["anchor_eV"] == 195.0
    g = b["meshes"]["5"]
    assert b["primary"] == g["singlet"]["scores"]["longitudinal"]
    assert b["control"] == g["IP"]["scores"]["longitudinal"]
    assert b["primary"]["R"] > b["control"]["R"]
    assert g["singlet"]["spacing_eV"] == b["measured_spacing_eV"] == 7.0
    assert g["singlet"]["shift_eV"] > 23.0
    assert b["meshes"]["3"]["IP"]["spacing_eV"] is None
    db = {
        m["id"]: (m, x, y)
        for m, x, y in loss.records()
        if m["id"].startswith("eelsdb-")
    }
    meta, _, _ = db["eelsdb-21635"]
    db["eelsdb-21635"] = (meta, [1.0], [1.0])
    with pytest.raises(ValueError, match="metadata-only"):
        loss._eels(db)


def test_n2_thin_nominal_shape_and_opposing_peak_error(data):
    n = data["n2"]
    assert n["protocol"] == "thin_nominal" and n["peak_count"] == 21
    assert n["incident_eV"][0] == 401.75 and len(n["incident_eV"]) == 6
    x, y, coherent, control = np.array(n["series"])
    assert len(x) == n["samples_per_scan"] == 105 and y.min() < 0
    for name, curve in (("coherent", coherent), ("two_step", control)):
        values = n[name + "_r"]
        assert values[0] == pytest.approx(np.corrcoef(y, curve)[0, 1])
        assert np.mean(values) == pytest.approx(n["mean_" + name + "_r"])
        np.testing.assert_allclose(
            values, n["field_free"][name + "_r"], rtol=0, atol=1e-10
        )
    assert n["mean_coherent_r"] > n["mean_two_step_r"]
    assert n["coherent_r"][1] < n["two_step_r"][1]
    assert n["peak_mae_meV"]["coherent_eV"] > n["peak_mae_meV"]["two_step_eV"]


def test_refuse_changed_si_channel():
    db = {
        m["id"]: (m, x, y) for m, x, y in loss.records() if m["id"].startswith(loss.SI)
    }
    key = loss.SI + "-k"
    m, x, y = db[key]
    db[key] = dict(m, channel="n"), x, y
    with pytest.raises(ValueError, match="channel"):
        loss._silicon(db, {})
