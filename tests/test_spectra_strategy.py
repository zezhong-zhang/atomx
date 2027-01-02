"""Regression gates for the 3dcf1515 spectroscopy audit, independent of solvers."""

import csv
import json
from collections import Counter

import pytest

from docs.spectra_strategy import inventory as audit


def test_replay_and_coverage(tmp_path):
    audit.write(tmp_path)
    for filename in ("inventory.json", "elements.csv", "index.html"):
        assert (tmp_path / filename).read_bytes() == (
            audit.HERE / filename
        ).read_bytes()
    d = json.loads((tmp_path / "inventory.json").read_bytes())
    with (tmp_path / "elements.csv").open(encoding="utf-8") as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == len(d["elements"]) == 118
    assert len({(e["row"], e["col"]) for e in d["elements"]}) == 118
    assert [audit.positions(z) for z in (2, 10, 57, 71, 72, 103, 118)] == [
        (1, 18),
        (2, 18),
        (8, 3),
        (8, 17),
        (6, 4),
        (9, 17),
        (7, 18),
    ]
    for z, (row, e) in enumerate(zip(csv_rows, d["elements"], strict=True), 1):
        assert str(e["Z"]) == str(z) == row["Z"]
        assert row["symbol"] == e["symbol"]
        assert (
            sum(int(row[t]) for t in d["techniques"]) == len(e["ids"]) == e["records"]
        )
    assert d["directory"] == dict(
        records=353, scans=313, curves=261, positions=84, digitized=6, local=26
    )
    assert d["assigned"] == dict(
        records=329, scans=289, curves=245, positions=84, digitized=6, local=16
    )
    assert d["breadth"] == {"0": 83, "1": 24, "2": 8, "3": 3}
    assert d["curve_elements"] == 15 and sum(d["top_curves"].values()) == 190
    assert d["historical_nist"]["species"] == 7021
    assert d["historic_panels"] == {"同测": 14, "实验": 11, "外码": 9, "待验": 5}


def test_every_record_once_and_only_observed_e1_is_charge_resolved():
    catalog = json.loads((audit.ROOT / audit.INPUT["catalog"]).read_bytes())["records"]
    d = audit.build()
    owner = {i: r["symbol"] for r in d["elements"] for i in r["ids"]}
    ids = (
        [i for e in d["elements"] for i in e["ids"]]
        + d["proxy_ids"]
        + sum(d["unassigned"].values(), [])
    )
    assert len(ids) == len(set(ids)) == 353
    assert set(ids) == {r["id"] for r in catalog}
    for r in catalog:
        i = r["id"]
        if r["kind"] == "proxy":
            assert i in d["proxy_ids"]
        elif r["element"] in ("B,N", "Survey"):
            assert i in d["unassigned"][r["element"]]
        else:
            assert owner[i] == r["element"] and d["labels"][i] == r["technique"]
    assert Counter(d["labels"].values()) == {
        t: s["records"] for t, s in d["techniques"].items()
    }
    assert [
        tuple(row[k] for k in ("electrons", "species", "candidates", "lines"))
        for row in d["E1_sequences"]
    ] == [(2, 10, 117, 20), (10, 1, 109, 2), (55, 1, 64, 3)]
    assert d["elements"][57]["E1_q"] == [3]
    assert d["elements"][25]["E1_q"] == []  # Fe XVII evidence is outside this catalog.


def test_reject_unknown_tags_duplicate_rows_and_ritz():
    record = json.loads((audit.ROOT / audit.INPUT["catalog"]).read_bytes())["records"][
        0
    ]
    assert record["technique"] == "Atomic E1"
    for changes in (
        dict(channel="Ritz"),
        dict(element="Al,O"),
        dict(kind="simulated"),
        dict(conditions={"Z": 13, "charge": 13}),
    ):
        with pytest.raises(ValueError):
            audit.inventory([{**record, **changes}], audit.elements())
    with pytest.raises(ValueError, match="repeated record"):
        audit.inventory([record, record], audit.elements())


def test_conditional_speed_ceiling_on_same_counterbalanced_batch():
    runs = json.loads((audit.ROOT / audit.INPUT["timing"]).read_bytes())["sd"]["runs"]
    t = audit.timing(runs)
    assert t["original_s"] / t["pair_s"] == pytest.approx(2.693, abs=0.001)
    assert t["relative_to_pair_if_free"]["ci"] == pytest.approx(1.477, abs=0.001)
    assert t["goal_s"] < t["pair_s"] - t["df_s"] - t["ci_s"]
    assert t["rest_s"] < t["goal_s"]
    with pytest.raises(ValueError):
        audit.timing(runs[1:] + runs[:1])
    runs[1]["load"] = [16]
    with pytest.raises(ValueError):
        audit.timing(runs)
