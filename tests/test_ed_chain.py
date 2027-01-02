"""Scope and equivalence checks for the archived isolated impurity run."""

import json

import numpy as np
import pytest

from docs.spectra_strategy import ed_chain as bench


def report():
    return json.loads(bench.HERE.with_suffix(".json").read_bytes())


def test_matched_protocol_and_reject_mixed_sources():
    data = report()
    ed = json.loads(bench.HERE.with_name("ed_result.json").read_bytes())
    assert data["solvers"]["components"] == ed["solver_sha256"]
    assert data["solvers"]["dense"] != data["solvers"]["components"]
    assert data["sources"]["dense"] != data["sources"]["components"]
    assert bench.check(data) == data["controlled_ratio"]
    for row in data["runs"]:
        assert row["sector"] == ed["full"]["N0"]
        assert row["ground_eV"] == pytest.approx(
            ed["full"]["energy_eV"], abs=1e-8, rel=0
        )
        assert row["occupation"] == pytest.approx(
            ed["full"]["occupancy"], abs=1e-8, rel=0
        )
        np.testing.assert_allclose(
            row["residues"], ed["full"]["residue_sums"], atol=1e-8, rtol=0
        )
    data["runs"][1]["solver_sha256"] = data["solvers"]["dense"]
    with pytest.raises(ValueError, match="identity"):
        bench.check(data)


def test_load_and_failed_equivalence_cannot_be_promoted():
    d = report()
    d["runs"][0]["loads"][0] = bench.MAX_LOAD
    assert bench.check(d) is None
    d["runs"][1]["delta"]["green"] = 1.0
    with pytest.raises(ValueError, match="accuracy"):
        bench.check(d)


def test_complex_residual_and_missing_observation():
    ref = {k: 0.0 for k in bench.LIMITS}
    ref.update(green=np.zeros((2, 10, 257)), sigma=np.zeros((2, 10, 257)))
    current = dict(ref, green=ref["green"].copy())
    current["green"][:, 1, 200] = 0.8 * bench.LIMITS["green"]
    with pytest.raises(ValueError, match="green"):
        bench.compare(current, ref)
    del current["moment"]
    with pytest.raises(ValueError, match="incomplete"):
        bench.compare(current, ref)


def test_control_changes_only_the_assembled_eigensolver(tmp_path):
    original = b"ev, vec = _sector_eigh(H)\n"
    source = tmp_path / "src"
    f = source / bench.SOLVER
    f.parent.mkdir(parents=True)
    f.write_bytes(original)
    trees = bench.copies(source, tmp_path / "ok")
    assert (
        trees["dense"] / bench.SOLVER
    ).read_bytes() == b"ev, vec = np.linalg.eigh(H)\n"
    assert (
        (trees["components"] / bench.SOLVER).read_bytes() == f.read_bytes() == original
    )
    f.write_bytes(original * 2)
    with pytest.raises(ValueError, match="control"):
        bench.copies(source, tmp_path / "bad")


def test_concurrent_source_drift_rejected(tmp_path, monkeypatch):
    f = tmp_path / "src" / bench.SOLVER
    f.parent.mkdir(parents=True)
    f.write_bytes(b"ev, vec = _sector_eigh(H)\n")
    original = bench.tree_hash

    def mutate_after_first_copy(root):
        initial_hash = original(root)
        if root.name == "dense":
            f.write_bytes(f.read_bytes() + b"# changed during control\n")
        return initial_hash

    monkeypatch.setattr(bench, "tree_hash", mutate_after_first_copy)
    with pytest.raises(ValueError, match="inconsistent copy"):
        bench.copies(tmp_path / "src", tmp_path / "race")


@pytest.mark.parametrize("loads", [[], [1], [0, float("nan")], [-1, 1]])
def test_incomplete_or_impossible_load_rejected(loads):
    data = report()
    data["runs"][2]["loads"] = loads
    assert bench.check(data) is None
