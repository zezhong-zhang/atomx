import json

import pytest

from docs.spectra_atlas import fe_blocks


def test_historical_arms_must_be_explicit(monkeypatch, tmp_path):
    sources = json.loads(fe_blocks.FILE.with_suffix(".json").read_bytes())["sources"]
    a, b = tmp_path / "orbital", tmp_path / "pair"
    monkeypatch.setattr(fe_blocks, "source", lambda folder: sources[folder.parent.name])
    assert fe_blocks.check_roots(a, b) == {"orbital": a, "pair": b}
    with pytest.raises(ValueError, match="orbital"):
        fe_blocks.check_roots(b, a)
    sources["pair"]["methods/csf/solver.py"] = "other"
    with pytest.raises(ValueError, match="pair"):
        fe_blocks.check_roots(a, b)
