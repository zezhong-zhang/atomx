"""Independent quadratic checks for the Cu envelope exclusions."""

import json

import numpy as np
import pytest

from docs.spectra_atlas import cu_bound as c


def test_constant_k_roots_and_signed_samples():
    z = np.array([1.0, -0.5, 2.0, 0.0])
    y = 1.3 * z
    result = c.bounds(y, z, np.ones_like(y) * 6.0, 0.01)
    gains = 1.3 * np.array([0.9, 1.1])
    np.testing.assert_allclose(result["gain"], gains, atol=1.0e-14, rtol=0)
    np.testing.assert_allclose(result["d"], np.log(gains) / 72, atol=1.0e-14, rtol=0)
    assert c.bounds(-z, z, np.ones_like(y), 0.01)["d"] is None
    assert c.bounds(z, 3 * z, np.ones_like(y), 0.01)["d"] is None
    with pytest.raises(ArithmeticError):
        c.bounds(10 * z, z, np.ones_like(y), 0.01)
    with pytest.raises(ValueError):
        c.bounds(z, z, np.zeros_like(y), 0.01)


def test_archived_comparison():
    d = json.loads((c.HERE / "cu_bound.json").read_bytes())
    original = json.loads((c.HERE / "cu_pair.json").read_bytes())
    for cohort in ["cases", "fine"]:
        assert d[cohort].keys() == original[cohort].keys()
        for name, rows in d[cohort].items():
            for w in c.WINDOWS:
                row = original[cohort][name][w]
                a = row["norm_ratios"][0] ** 2
                roots = np.roots([a, row["atomx"] - 1.0 - a, 1.0 - row["feff"]])
                np.testing.assert_allclose(
                    rows[w]["gain"], np.sort(roots), atol=1.0e-9, rtol=0
                )
                assert rows[w]["curvature"] > 0.0
            for key in ("gain", "d"):
                assert rows["preserve"][key][0] <= int(key == "gain") + 1.0e-12
    for k in ("gain", "d"):
        assert d["groups"]["all"][k]["feasible"]
        assert not d["groups"]["preserve"][k]["feasible"]
        assert c.common(d["cases"], d["cases"], ("preserve",), k)["feasible"]
        assert c.common(d["cases"], d["cases"], c.WINDOWS, k) == d["groups"]["all"][k]
        assert d["groups"]["room"][k] == d["groups"]["all"][k]
    assert d["groups"]["all"]["gain"]["minimum"] == pytest.approx(1.0889836)
    assert d["nearest"] == c.nearest()
    assert all(
        row["lattice"] > row["six_shells"] > row["debye"]
        for row in d["nearest"].values()
    )


def test_room_curve_replay_and_curvature():
    from docs.spectra_atlas import cu_pair

    # Replay the distributed room-temperature figure, not raw proprietary scans.
    table = json.loads((c.HERE / "evidence.json").read_bytes())["data"]
    k, y, z, _ = np.array(table["cu"])
    np.testing.assert_array_equal(k, cu_pair.K)
    rows = json.loads((c.HERE / "cu_bound.json").read_bytes())["cases"]["293"]
    for w in c.WINDOWS:
        m = cu_pair.WINDOWS[w]
        f = np.array(table["cu_kernel"])[m]
        ref = np.linalg.norm(y[m] - f) ** 2 / (y[m] @ y[m])
        for d in rows[w]["d"]:
            r = np.linalg.norm(z[m] * np.exp(2 * d * k[m] ** 2) - y[m]) ** 2 / (
                y[m] @ y[m]
            )
            assert r <= ref + 1.0e-9
            if d:
                assert r == pytest.approx(ref, abs=1.0e-9)
