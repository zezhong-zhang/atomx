"""Reconstruct source, sampled response and signs on the independent Si panel."""

import hashlib
import io
import json

import numpy as np
import pytest

from docs.spectra_atlas import si_pair as si


def test_si_all_rows_and_paired_axes():
    data = json.loads(si.ARCHIVE.read_bytes())
    d = si.replay(data)
    original = np.loadtxt(si.SOURCE, skiprows=13)
    assert original.shape == (d["samples"], 3) == (186, 3)
    np.testing.assert_array_equal(original, si.measurement())
    assert (
        d["observation"]["numeric_f64le_row_major_sha256"]
        == hashlib.sha256(original.astype("<f8").tobytes()).hexdigest()
    )
    a = original[:, 0]
    assert (a[0], a[-1]) == (0.234, 0.840)
    assert not d["beats_exciting"]
    assert d["stable"] == {"atomx": False, "exciting": False}
    with np.load(si.op.ARCHIVE, allow_pickle=False) as base:
        asp = base["nk"]
    x = asp[(asp[:, 0] >= 0.234) & (asp[:, 0] <= 0.840)]
    assert d["common"]["samples"] == len(x) == 38
    np.testing.assert_array_equal(d["common"]["wavelength_um"], x[:, 0])
    # Average the tabulated n and k independently, before squaring.
    t, j = si.shared_grid(asp, original)
    np.testing.assert_array_equal(t, x)
    np.testing.assert_allclose(j[0], [0.2384, 1.6894, 3.4384], atol=1e-13, rtol=0)
    np.testing.assert_allclose(j[-1], [0.8266, 3.66232, 0.00532], atol=1e-13, rtol=0)
    for n in ("4", "8", "12"):
        w, real, imag = np.loadtxt(io.StringIO(data["spectra"][n]), skiprows=1).T
        for obs, row in (
            (original, d["runs"][n]),
            (x, d["common"]["aspnes"][n]),
            (j, d["common"]["jellison"][n]),
        ):
            wavelength, index, ext = obs.T
            freq = 1.2398419843320026 / wavelength / si.op.bo.EV_PER_HA
            assert w[0] <= freq.min() < freq.max() <= w[-1]
            for label, pred, target in (
                ("real", real, index**2 - ext**2),
                ("imag", imag, 2 * index * ext),
            ):
                diff = np.interp(freq, w, pred) - target
                score = row["exciting"][label]
                assert score["R"] == pytest.approx((diff @ diff) / (target @ target))
                assert score["MAE"] == pytest.approx(abs(diff).mean())
    assert (
        d["runs"]["12"]["atomx"]["imag"]["R"] > d["runs"]["12"]["exciting"]["imag"]["R"]
    )
    for table in ("aspnes", "jellison"):
        fine = d["common"][table]["12"]
        assert fine["atomx"]["imag"]["R"] < fine["exciting"]["imag"]["R"]
        assert fine["atomx"]["imag"]["MAE"] > fine["exciting"]["imag"]["MAE"]


def test_si_refuses_input_channel_mesh_or_score_drift():
    with pytest.raises(ValueError, match="transcription"):
        si.measurement(si.ARCHIVE)
    data = json.loads(si.ARCHIVE.read_bytes())
    with pytest.raises(ValueError, match="incomplete mesh"):
        si.evaluate({"12": data["spectra"]["12"]})
    with pytest.raises(ValueError, match="unexpected exciting"):
        si.evaluate(data["spectra"] | {"4": data["spectra"]["8"]})
    with pytest.raises(ValueError, match="extrapolation"):
        si._score(si.measurement(), np.array([0.0, 0.01]), None, None)
    data["report"]["common"]["jellison"]["12"]["atomx"]["imag"]["R"] = 0
    with pytest.raises(AssertionError):
        si.replay(data)
