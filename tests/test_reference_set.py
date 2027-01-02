"""Paired Fe XVII line and strength evidence."""

import json

import numpy as np
import pytest

from docs.spectra_atlas import reference_set as ref


def archive():
    return json.loads((ref.HERE / "reference_set.json").read_bytes())


def test_line_set_and_strength():
    data = archive()
    metrics = ref.summary(data)
    assert metrics == data["report"]
    assert metrics["mbpt"]["mae"] == pytest.approx(0.057)
    assert metrics["large"]["mae6"] == pytest.approx(0.0125)
    assert metrics["bq5"]["mae"] < metrics["bq4"]["mae"] < metrics["dc4"]["mae"]
    assert metrics["bq5"]["ratio"] > metrics["dc3"]["ratio"] > 3.55
    assert metrics["bq5"]["velocity_ratio"] == pytest.approx(3.9616075)
    for model in ("fac4", "fac5", "bq4", "bq5", "dc4"):
        m = metrics[model]
        assert len(m["signed"]) == 8
        assert m["splittings"][1] == pytest.approx(m["signed"][3] - m["signed"][2])
        assert m["ratio"] == pytest.approx(m["f"][3] / m["f"][2])
        assert m["mae"] == pytest.approx(np.mean(np.abs(m["signed"])))
    assert all(x > 0 for x in metrics["bq5"]["signed"])


def test_reject_unpaired_lines():
    data = archive()
    data["runs"]["fac4"]["transitions"] = data["runs"]["fac4"]["transitions"].replace(
        "GAUGE\t= 2", "GAUGE\t= 1"
    )
    with pytest.raises(ValueError, match="FAC table"):
        ref.summary(data)
    data = archive()
    data["runs"]["dc4"]["lines"].pop()
    with pytest.raises(ValueError, match="incomplete"):
        ref.summary(data)
    data = archive()
    data["source"]["ids"].reverse()
    with pytest.raises(ValueError, match="source"):
        ref.summary(data)
    data = archive()
    data["runs"]["bq5"]["lines"][0]["weights"] = {"3s": 0.5, "3d": 0.5}
    with pytest.raises(ArithmeticError, match="sector"):
        ref.summary(data)
    data = archive()
    data["runs"]["dc3"]["lines"][1]["amplitude"] *= 2
    with pytest.raises(AssertionError):
        ref.summary(data)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Singles-only CI misses all eight-line FAC-MBPT accuracy and the 3C/3D ratio.",
)
def test_joint_sota():
    d = ref.summary(archive())
    assert d["bq5"]["mae"] < d["mbpt"]["mae"] and abs(d["bq5"]["ratio"] - 3.51) < 0.04


def test_fac_photon_convention_and_relaxation():
    data = archive()
    r = ref.summary(data)
    assert r["facfixed5"]["mae"] > r["bq5"]["mae"] > r["facfr5"]["mae"]
    assert r["facfr5"]["ratio"] != r["fac5"]["ratio"]
    case = data["runs"]["facfr4"]
    case["levels"] = case["levels"].replace("2p+3(3)3.3d+1(5)2", "2p+3(3)3.3d-1(3)2")
    with pytest.raises(ValueError, match="jj"):
        ref.summary(data)


def test_fresh_process_absorption_pairing():
    data = archive()
    clocks = data["clocks"]
    assert ref.paired(clocks, data["runs"]["bq4"]) == pytest.approx(
        [3.70633, 4.50919], abs=1e-5
    )
    for key, value in (("sha256", "mismatch"), ("load", [3, 16]), ("affinity", [1])):
        altered = archive()
        altered["clocks"][1][key] = value
        with pytest.raises(ValueError, match="absorption"):
            ref.summary(altered)
