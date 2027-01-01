"""Check the seven long-bond energies without treating derived stencils as new data."""

import json
from hashlib import sha256

import numpy as np
import pytest

from docs.branch_physics import ce_df_long as d


def _read():
    return json.loads((d.d.HERE / "ce_df_long.json").read_bytes())


def test_long_stencil_replay():
    result = _read()
    assert d.ce_structure.sha(d.__file__) == result["sha256"]
    pair = result["points"]
    for p, key in zip(pair, result["point_sha256"], strict=True):
        raw = json.dumps(p, separators=(",", ":"), allow_nan=False) + "\n"
        assert sha256(raw.encode()).hexdigest() == key
    summary = d.evaluate(pair)
    assert result["comparison"] == summary
    assert summary["passed"][0] is False
    old = json.loads(d.d.REFERENCE.read_bytes())["rows"]
    free = {
        r["q_bohr"]: r["ground"]["free"]["energy_Ha"]
        for r in [*old, *pair]
        if r["s_bohr"] == -r["q_bohr"]
    }
    for h, value in zip((2 * d.H, d.H), summary["richardson_Ha_bohr"], strict=True):
        energies = [free[k * h] - free[0] for k in (-2, -1, 1, 2)]
        expected = np.dot(energies, [1, -8, 8, -1]) / (12 * h)
        np.testing.assert_allclose(value, expected, rtol=0, atol=1e-12)


def test_reject_mismatched_long_points():
    pair = _read()["points"]
    with pytest.raises(ValueError, match="references"):
        d.evaluate([pair[0], pair[0]])
    pair[1]["ground"]["geometry_sha256"] = pair[0]["ground"]["geometry_sha256"]
    with pytest.raises(ValueError, match="geometry"):
        d.evaluate(pair)
    pair = _read()["points"]
    pair[0]["ground"]["free"]["retained_gradient_Ha"] = 1e-6
    with pytest.raises(ValueError, match="nonstationary"):
        d.evaluate(pair)
