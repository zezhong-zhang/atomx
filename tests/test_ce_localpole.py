"""Off-diagonal spin, complete-space residual and unshifted sample gates."""

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import block_diag

from docs.branch_physics import ce_localpole as p


def spin_channels(parts, legs, one, pair):
    # Explicit antisymmetric spin pairs with external alpha.
    g, poles = [], []
    for i, e in enumerate(one):
        for j, k in combinations(range(2 * len(pair)), 2):
            a, sa = divmod(j, 2)
            b, sb = divmod(k, 2)
            for spin in range(2):
                direct = (legs[:, :, a].T @ parts[:, i, b]) * (sa == 0 and sb == spin)
                exchange = (legs[:, :, b].T @ parts[:, i, a]) * (sb == 0 and sa == spin)
                g.append(direct - exchange)
                poles.append(pair[a] + pair[b] - e)
    return np.column_stack(g), np.array(poles)


def test_explicit_spin_star():
    rng = np.random.default_rng(238)
    h = np.array([[0.2, -0.1], [-0.1, -0.05]])
    baths = {}
    blocks = [np.eye(2)]
    channels, poles = [], []
    for name, sign in [("pp", 1), ("hh", -1)]:
        pair = sign * np.array([0.7, 1.0, 1.8])
        one = -sign * np.array([0.4, 0.8])
        parts = rng.normal(size=(5, 2, 3)) * 0.10
        legs = rng.normal(size=(5, 2, 3)) * 0.12
        ref = p.moments(parts, legs, one, pair, h, sign > 0, 3)[0]
        g, e = spin_channels(parts, legs, one, pair)
        channels.append(g)
        poles.append(e)
        x = ref["delta_Ha"] / (e - ref["anchor_Ha"])
        m = [(g * x**i) @ g.T for i in range(7)]
        np.testing.assert_allclose(m, ref["moments"], rtol=0, atol=1e-13)
        assert abs(m[1][0, 1]) > 1e-6
        baths[name] = ref
        frame = np.column_stack([(g * x**j).T for j in (1, 2, 3)])
        blocks.append(np.linalg.qr(frame)[0])
    g = np.column_stack(channels)
    star = np.block([[h, g], [g.T, np.diag(np.concatenate(poles))]])
    trial = block_diag(*blocks)
    e, v = np.linalg.eigh(trial.T @ star @ trial)
    y = (trial @ v)[:, 6:8]
    e = e[6:8]
    residual = np.linalg.norm(star @ y - y * e, axis=0)
    heff, z, info = p.solve(h, baths, 3)
    np.testing.assert_allclose(info["energy_Ha"], e, atol=1e-11, rtol=0)
    np.testing.assert_allclose(
        info["residue"], np.sum(y[:2] ** 2, axis=0), atol=1e-11, rtol=0
    )
    np.testing.assert_allclose(info["residual_Ha"], residual, atol=1e-11, rtol=0)
    np.testing.assert_allclose(
        z @ heff @ z.T, (y[:2] * e) @ y[:2].T, atol=1e-11, rtol=0
    )
    full, vec = np.linalg.eigh(star)
    pick = slice(len(poles[1]), len(poles[1]) + len(h))
    exact = p.d.ce_multid._align(full[pick], vec[:, pick])[0]
    assert np.max(abs(full[pick] - e)) <= info["bound"]["pole_Ha"]
    assert np.linalg.norm(exact - heff, ord=2) <= info["bound"]["aligned_Ha"]
    assert p.projection_bound(e, 1.0, np.ones(2), 0.0, 1.0) is None
    with pytest.raises(ValueError, match="incompatible"):
        p.solve(h + 10 * np.eye(2), baths, 3)
    for ref in baths.values():
        ref["anchor_Ha"] += 4.0
    shifted, zz, _ = p.solve(h + 4.0 * np.eye(2), baths, 3)
    np.testing.assert_allclose(shifted - heff, 4.0 * np.eye(2), atol=1e-11, rtol=0)
    np.testing.assert_allclose(zz, z, atol=1e-11, rtol=0)
    with pytest.raises(ValueError, match="bad moments"):
        p.solve(h + 4.0 * np.eye(2), baths, 4)
    with pytest.raises(ValueError, match="crossed pole"):
        p.moments(parts, legs, one, pair, h, True, 3)


def archive():
    return json.loads(Path(p.__file__).with_suffix(".json").read_bytes())


def test_counterpoise_replay():
    pytest.importorskip("pyscf")
    a = archive()
    base = json.loads(p.BASE.read_bytes())
    assert a["sha256"] == p.d._digest(Path(p.__file__))
    assert a["base_sha256"] == p.d._digest(p.BASE)
    assert a["database_sha256"] == base["database_sha256"]
    assert a["engine"] == p._engine()
    assert a["peak_bytes"] < 3 * 2**30
    assert set(a["samples"]) == set(p.d.KEYS)
    for key, row in a["samples"].items():
        sample = base["samples"][key]
        ref = p.d.HERE / f"ce_joint_light_{key}.json"
        assert p.d._digest(ref) == sample["reference_sha256"]
        assert row["observation_ids"] == sample["observation_ids"]
        assert row["observed_cm1"] == sample["observed_cm1"]
        diag = np.asarray(json.loads(ref.read_bytes())["diagonal"])
        runs = p.predict(sample, row, diag)
        for tag in ("host", "ghost"):
            assert row[tag]["sha256"] == sample["endpoints"][tag]["sha256"]
            assert row[tag]["replay_max"] < 1e-9
        assert set(row["orders"]) == set(runs)
        for order, result in runs.items():
            saved = row["orders"][order]
            for k in (
                "bands_cm1",
                "shift_cm1",
                "absolute_cm1",
                "projected_e1",
                "oscillator_strength",
                "host_pole_fraction",
            ):
                np.testing.assert_allclose(
                    result[k],
                    saved[k],
                    rtol=0,
                    atol=1e-6 if k.endswith("cm1") else 1e-10,
                )
            measured = np.asarray(sample["observed_cm1"])
            np.testing.assert_allclose(
                np.array(result["bands_cm1"][:2]) / measured - 1.0,
                saved["relative"],
                rtol=0,
                atol=1e-10,
            )
            net = np.subtract(
                result["diagonal_cm1"]["host"], result["diagonal_cm1"]["ghost"]
            )
            np.testing.assert_allclose(
                result["mixing_cm1"] + net, saved["shift_cm1"], rtol=0, atol=1e-6
            )
            np.testing.assert_allclose(
                result["mixing_cm1"], saved["mixing_cm1"], rtol=0, atol=1e-6
            )
            np.testing.assert_allclose(
                np.subtract(result["bands_cm1"][:2], measured),
                saved["error_cm1"],
                rtol=0,
                atol=1e-6,
            )
            if int(order) == p.ORDER:
                assert result["band_bound_cm1"] < min(
                    abs(x) for x in saved["error_cm1"]
                )
                np.testing.assert_allclose(
                    result["band_bound_cm1"], saved["band_bound_cm1"], rtol=0, atol=1e-5
                )
            for tag in ("host", "ghost"):
                out = result[tag]
                assert max(out["sum_rule_errors"]) < 1e-9
                assert out["projected_residual_Ha"] < 1e-9
                assert all(0.5 < z <= 1.0 for z in out["residue"])
                assert out["dimension"] == 12 * (1 + 2 * int(order))
                for name in ("residue", "residual_Ha", "energy_Ha"):
                    np.testing.assert_allclose(
                        out[name], saved[tag][name], rtol=0, atol=1e-9
                    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Unresolved absolute doublet gate for the fixed final order",
)
def test_unshifted_samples():
    assert all(
        abs(e) <= 0.01
        for row in archive()["samples"].values()
        for e in row["orders"][str(p.ORDER)]["relative"]
    )
