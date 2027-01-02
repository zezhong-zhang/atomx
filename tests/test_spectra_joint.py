"""Replay NiO physical and numerical gates without redistributing measurements."""

import json
from pathlib import Path

import numpy as np
import pytest

from docs.spectra_strategy import check_thermal as study


def reference():
    return json.loads((study.HERE / "thermal_result.json").read_bytes())


def test_model_and_live_thermal_oracle():
    d = reference()
    x, r, old, current = study.validate()
    assert current["input_sha256"] == d["input_sha256"]
    assert x.dims == (45, 60)
    assert x.sum_rule == pytest.approx(0.8, abs=1e-12)
    assert r.map.shape == (1, 1300)
    assert np.max(abs(old - r.map[0])) > 0.1
    features = current["features"]
    assert features["anti_fraction"] == pytest.approx(0.00143302457, abs=2e-10)
    for key in (
        "weights",
        "gaps_eV",
        "dd_eV",
        "l2_split_eV",
        "l2_ratio",
        "spin_eV",
        "rixs_total",
    ):
        np.testing.assert_allclose(
            features[key], d["features"][key], rtol=1e-8, atol=1e-10
        )
    assert features["gates"] == d["features"]["gates"]
    assert all(features["gates"]["dd"]) and features["gates"]["spin"]
    assert current["checks"]["wrong_origin_max_over_peak"] > 0.007


@pytest.mark.xfail(
    strict=True, reason="FP-Aci+Jex fails joint NiO L2 spacing and ratio"
)
def test_l2_doublet_target():
    gate = reference()["features"]["gates"]
    assert gate["spacing"] and gate["ratio"]


def test_frozen_scan_and_process_scope():
    data = reference()
    record = data["comparison"]
    assert record["scan"]["sha256"] == study.RAW
    assert record["scan"]["channel"] == "PEY"
    assert record["scan"]["points"] == 207
    assert record["wrong_origin_replay_max_abs"] < 1e-10
    assert record["unkeyed_xas_max_abs"] > 0.01
    assert set(record["score"]) == {"atomx", "FEFF10", "OCEAN"}
    assert all(v["branching_exp"] == 0.8176 for v in record["score"].values())
    assert all(v["instrument_fwhm_eV"] == 0.2 for v in record["score"].values())
    for name in ("thermal_before.json", "thermal_result.json"):
        d = json.loads((study.HERE / name).read_bytes())
        assert d["spectra_sha256"] == data["spectra_sha256"] == d["timing"]["spectra"]
        clock = d["timing"]
        loads = [clock["start_load"]]
        for group, key, ratio in (
            ("fresh", "process_wall", "startup_inclusive_ratio"),
            ("warm", "wall", "warm_ratio"),
        ):
            rows = clock[group]
            assert [r["shared"] for r in rows] == [False, True, True, False] * (
                2 if group == "fresh" else 4
            )
            assert all(r["cpu"] > 0 and r["peak_KiB"] > 0 for r in rows)
            loads.extend(r["load"] for r in rows)
            assert clock[ratio] == pytest.approx(
                sum(r[key] for r in rows if not r["shared"])
                / sum(r[key] for r in rows if r["shared"])
            )
        assert clock["controlled"] == (max(loads) < 16)


def test_pair_provenance():
    path = Path(__file__).parents[1] / "docs/spectra_strategy/provenance.json"
    d = json.loads(path.read_bytes())
    assert d["base"].startswith("3fd7850b")
    assert d["archive_data_unchanged"]
    for file, digests in d["changed_atlas_inputs"].items():
        assert digests["before"] != digests["replay"]
        assert study.sha(path.parents[2] / file) == digests["replay"]
