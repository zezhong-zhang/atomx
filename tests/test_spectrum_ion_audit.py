import csv
import json
from pathlib import Path

import pytest

from docs.spectra_strategy import ion_audit as audit


def test_full_shell_decoding():
    assert audit.normalize("[Ne].3s", 11) == audit.normalize("2p6 1s2 3s1 2s2", 11)
    assert audit.normalize("[Cd].5p", 49).endswith("5s2 5p1")
    for bad in ("[Cs].3s", "1s2.2s2.2s1", "1s2..2s", "1s2 2s0", "2d1", "1s2."):
        with pytest.raises(ValueError):
            audit.normalize(bad, 3)


def test_analogue_same_sequence_and_exceptions():
    n3 = "1s2 2s1"
    alt = "1s2 2p1"
    table = {(4, 1): alt, (5, 1): "1s2 2s2"}
    assert audit.classify(6, 3, n3, table) == ("unlisted_analogue", alt)
    assert audit.classify(6, 3, alt, table) == ("unlisted_analogue", n3)
    assert audit.classify(3, 0, n3, table) == ("unlisted_neutral", "")
    assert audit.classify(4, 1, n3, table) == ("source_conflict", alt)
    assert audit.classify(4, 1, alt, table) == ("shell_agreement", "")
    with pytest.raises(ValueError, match="unknown"):
        audit.classify(6, 3, "1s2 3s1", table)
    assert len(audit.compress({(3, 0): ("a", n3, ""), (5, 2): ("a", n3, "")})) == 2


def test_reject_live_database(tmp_path):
    (tmp_path / "full_dhf.sqlite-wal").write_bytes(b"pending")
    with pytest.raises(ValueError, match="offline"):
        audit.snapshots(tmp_path)


def test_coverage_accounting():
    here = Path(audit.__file__).parent
    summary = json.loads((here / "ion_summary.json").read_bytes())
    rows = list(csv.DictReader((here / "ion_coverage.csv").read_text().splitlines()))
    assert len(rows) == 118
    for z, row in enumerate(rows, 1):
        assert row["symbol"] == audit.chemical_symbols[z]
        assert int(row["Z"]) == int(row["listed"]) + int(row["unlisted"]) == z
    assert {k: sum(int(r[k]) for r in rows) for k in summary["totals"]} == summary[
        "totals"
    ]
    assert (
        sum(int(r["neutral_vs_listed"]) > 0 for r in rows)
        == summary["elements_neutral_vs_listed"]
        == 90
    )
    assert (
        sum(summary["ionization_kinds"].values()) == summary["totals"]["listed"] == 6019
    )
    assert summary["totals"]["neutral_vs_listed"] == 3228
    assert summary["statuses"]["source_conflict"] == 2
    assert summary["statuses"]["unlisted_neutral"] == 65
    assert summary["statuses"]["unlisted_analogue"] == 937
