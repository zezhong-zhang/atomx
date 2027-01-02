"""Frozen reference vs all signed FP64 moments and projected poles."""

import json
from pathlib import Path

import numpy as np
import pytest

from docs.branch_physics import ce_fastpole as fast

p = fast.p


@pytest.mark.parametrize("sign", (1, -1))
def test_torch_complete_moments(sign):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(145)
    # Non-contiguous input, uneven spectator tail and off-diagonal h.
    one = -sign * np.linspace(0.53, 1.3, 103)
    pair = sign * np.linspace(0.61, 1.5, 7)
    parts = rng.normal(size=(8, len(pair), len(one))).transpose(0, 2, 1) * 0.03
    legs = rng.normal(size=(8, 4, len(pair) * 2))[:, :, ::2] * 0.05
    f = rng.normal(size=(4, 4)) * 0.08
    h = f + f.T
    args = one, pair, h, sign > 0, p.ORDER
    t = torch.as_tensor(parts)
    v = torch.as_tensor(legs)
    row, s, q = fast.moments(t, v, *args)
    ref, a, b = p.moments(parts, legs, *args)
    for key in ref:
        np.testing.assert_allclose(row[key], ref[key], atol=1e-13, rtol=0)
    np.testing.assert_allclose(s, a, atol=1e-13, rtol=0)
    np.testing.assert_allclose(q, b, atol=1e-13, rtol=0)
    assert abs(s[0, 1]) > 1e-8
    with pytest.raises(ValueError, match="FP64"):
        fast.moments(t.float(), v, *args)
    with pytest.raises(ValueError, match="crossed pole"):
        fast.moments(t, v, one, pair, h, sign < 0, 5)


def archive():
    return json.loads(Path(fast.__file__).with_suffix(".json").read_bytes())


def test_all_endpoints_and_bands():
    pytest.importorskip("pyscf")
    ref, base = fast.reference()
    data = archive()
    assert data["passed"] and data["limits"] == fast.LIMITS
    assert set(data["samples"]) == set(p.d.KEYS)
    for key, row in data["samples"].items():
        expected = ref["samples"][key]
        replay = fast.predict(key, row, base[key])
        for actual in (row, dict(row, orders=replay)):
            for k, v in fast.errors(actual, expected).items():
                assert v < fast.LIMITS[k]
        for name in ("host", "ghost"):
            for sector in ("pp", "hh"):
                np.testing.assert_allclose(
                    data["condition"][key][name][sector],
                    fast.condition(row[name][sector]),
                    rtol=1e-5,
                    atol=0,
                )
        row["host"]["hh"]["moments"][7][3][5] += 0.001
        assert fast.errors(row, expected)["moments"] > 1e-4
        row["orders"]["1"]["projected_e1"][3] += 0.001
        assert fast.errors(row, expected)["weights"] > 1e-4
        row["orders"]["5"]["band_bound_cm1"] = 0.0
        assert fast.errors(row, expected)["bound_cm1"] > 1.0
        row["orders"]["5"]["host"]["bound"] = None
        with pytest.raises(ValueError, match="pole bound"):
            fast.errors(row, expected)


def test_abba_limits_and_provenance():
    data = archive()
    runs = data["trials"]
    assert tuple(x["tag"] for x in runs) == fast.TRIALS
    for i, run in enumerate(runs):
        assert run["sha256"] == fast._digest(Path(fast.__file__))
        assert run["ref_sha256"] == fast._digest(fast.REFERENCE)
        assert run["affinity"] == runs[0]["affinity"]
        assert len(run["affinity"]) == 1
        assert 0 < run["peak_bytes"] < 6 * 2**30
        assert run["wall_s"] > 0 and run["cpu_s"] > 0
        if i in (1, 2):
            assert run["runtime"]["free_bytes"] > 15 * 2**30
        assert run["reserved_bytes"] < fast.CAP
        assert (run["reserved_bytes"] > 0) == (i in (1, 2))
        assert set(run["errors"]) == set(p.d.KEYS)
        for row in run["errors"].values():
            assert set(row) == set(fast.LIMITS)
            assert all(0 <= v < fast.LIMITS[k] for k, v in row.items())
    assert data["controlled"] == (max(max(x["load"]) for x in runs) < 16)
    if data["controlled"]:
        t = [x["wall_s"] for x in runs]
        np.testing.assert_allclose(data["paired_ratio"], [t[0] / t[1], t[3] / t[2]])
    else:
        assert data["paired_ratio"] is None
