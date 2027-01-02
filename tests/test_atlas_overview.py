"""A comparison entry can represent a window, an ablation or a sample."""

import json

import numpy as np
import pytest

from docs.spectra_atlas import overview as plate


def test_history_and_main_results_replay():
    archived = json.loads((plate.build.HERE / "overview.json").read_bytes())
    results = plate.summary()
    assert results == archived
    records = results["catalog"]["records"]
    assert len(records) == 39
    assert {r["kind"] for r in records if r["panel"] == "code"} == {"外码"}
    assert {r["kind"] for r in records if r["panel"] == "gap"} == {"待验"}
    assert len({r["sha256"] for r in records}) == len(records)
    assert results["edges"]["paired"]["r"]["wins"] == [18, 19]
    assert len(results["cu"]["keys"]) == 17
    assert results["cu"]["full"]["kernel"]["wins"] == 8
    assert results["cu"]["high"]["kernel"]["wins"] == 17
    assert results["cu"]["full"]["native"]["wins"] == 17
    assert results["nio"]["dynamic_full"]["matched"] == 0
    assert results["nio"]["feff10"]["matched"] == 8
    assert results["external"]["ce_rms"] == pytest.approx(0.03234286559)
    assert results["external"]["rr_max"] == pytest.approx(0.04744025294)


def test_cerium_signed_positions_and_intensity():
    z = plate.cerium()
    assert z["gas"]["within"] == 3
    for k in ("film", "paterek"):
        assert z["bands"][k]["count"]["within"] == 1
    assert z["bands"]["film"]["vertical"]["within"] == 2
    assert z["bands"]["paterek"]["vertical"]["within"] == 1
    x, y, t = z["film"]["series"]
    assert len(x) == len(y) == len(t) == 36
    np.testing.assert_allclose(
        np.corrcoef(y, t)[0, 1], z["film"]["r"], rtol=0, atol=1e-14
    )
    r = z["thermal"]
    assert r["cold"][0] < r["old"][0]
    assert r["cold"][0] / r["cold"][1] == r["model"][0]
    assert r["old"][0] / r["old"][1] < r["model"][0] < r["measured"][0]


def test_sample_drift_and_nonfinite_inputs_are_rejected():
    rows = plate.build.table()
    with pytest.raises(ValueError):
        plate.register(rows[:-1])
    rows[15][1] = "同测"
    with pytest.raises(ValueError, match="external checks"):
        plate.register(rows)
    for s in ([0, 1], [np.nan, 2], [1], [1, np.inf]):
        with pytest.raises(ValueError):
            plate.discrepancies([1, 2], s)
    edges = plate.build.read(plate.build.HERE / "matched.json")["edges"]
    edges[1] = edges[0]
    with pytest.raises(ValueError, match="repeated"):
        plate.paired_edges(edges)


def test_same_neon_vacancy_different_conclusions():
    d = plate.neon()
    width, prob = d["experiment"]
    # Closest width and closest fluorescence yield come from different solvers.
    assert d["atomx"][0] > d["XATOM"][0] > d["FAC"][0] > width
    assert prob < d["atomx"][1] < d["FAC"][1] < d["XATOM"][1]


def test_ce_line_order_is_bound_to_transition(monkeypatch):
    original = plate.build.read

    def shuffled(path):
        data = original(path)
        if path.name == "ce_reuse.json":
            data["ion_lines"] = dict(reversed(data["ion_lines"].items()))
        return data

    baseline = plate.cerium()["gas"]
    monkeypatch.setattr(plate.build, "read", shuffled)
    assert plate.cerium()["gas"] == baseline
