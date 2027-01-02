"""Causal charge transfer, full arrowhead reference, and fixed sample replay."""

import json
from pathlib import Path

import numpy as np
import pytest

from docs.branch_physics import ce_dring as r


def explicit():
    rng = np.random.default_rng(730)
    occ = np.array([-0.8, -0.4, -0.3])
    vir = np.array([0.3, 0.4, 0.6, 0.9])
    ph = rng.normal(size=(6, len(occ), len(vir))) * 0.12
    legs = rng.normal(size=(6, 2, 3)) * 0.27
    blocks, meta = r.response(ph, legs, occ, vir)
    gaps = (vir[None, :] - occ[:, None]).ravel()
    v = 2 * np.sqrt(gaps[:, None]) * ph.reshape(len(ph), -1).T
    h = np.diag(gaps * gaps) + v @ v.T
    return h, v, legs, blocks, meta


def test_true_particle_hole_poles_and_projection():
    h, v, legs, blocks, meta = explicit()
    gap = meta["u_Ha"]
    shifted = h + np.eye(len(h)) * gap**2
    exact = v.T @ np.linalg.solve(h, v)
    high = v.T @ v
    u = np.linalg.solve(shifted, v)
    finite = v.T @ u
    derivative = u.T @ u
    np.testing.assert_allclose(np.trace(high), meta["trace_C_Ha2"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        np.trace(exact @ high), meta["charge_deficit_Ha2"], atol=1e-12, rtol=0
    )
    for j, leg in enumerate(legs.transpose(2, 0, 1)):
        full = [leg.T @ x @ leg for x in (exact, high, finite, derivative)]
        np.testing.assert_allclose(blocks[:, j], full, rtol=0, atol=1e-13)
        assert abs(full[0][0, 1]) > 1e-4
        last = None
        for level in (1, 2):
            omega, g, info = r.modes(blocks[:, j], gap, level)
            assert omega.min() >= gap and max(info["errors"][: 2 * level]) < 1e-11
            if level == 1:
                assert info["excess_trace"] > 1e-6
            # A frequency distinct from the interpolation point.
            f = (2 * gap) ** 2
            sample = leg.T @ v.T @ np.linalg.solve(h + f * np.eye(len(h)), v) @ leg
            model = (g * (2 * omega / (omega**2 + f))) @ g.T
            assert np.linalg.eigvalsh(model - sample)[0] > -1e-11
            if last is not None:
                assert np.linalg.eigvalsh(last - model)[0] > -1e-11
                assert np.linalg.norm(last - sample) > np.linalg.norm(model - sample)
            last = model


@pytest.mark.parametrize("level", [1, 2])
def test_degenerate_spectator_rotation(level):
    _, _, legs, blocks, meta = explicit()
    ang = np.pi / 5
    q = np.array(
        [[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1]]
    )
    rng = np.random.default_rng(730)
    ph = rng.normal(size=(6, 3, 4)) * 0.12
    other, _ = r.response(
        ph, legs @ q, np.array([-0.8, -0.4, -0.3]), np.array([0.3, 0.4, 0.6, 0.9])
    )
    assert np.linalg.norm(blocks[:, 0] - other[:, 0]) > 1e-4
    args = np.array([0.4, 0.4, 0.6]), meta["u_Ha"], 0.0, True, level
    a = r.sector(blocks, *args)[0]
    b = r.sector(other, *args)[0]
    assert a["groups"] == b["groups"] == 2
    np.testing.assert_allclose(a["moments"], b["moments"], rtol=0, atol=1e-12)
    with pytest.raises(ArithmeticError, match="rank"):
        r.modes(np.zeros((4, 2, 2)), 1.0, level)
    with pytest.raises(ArithmeticError, match="spurious"):
        r.modes(blocks[:, 0], 50.0, 1)


def test_nonlinear_roots_and_residues():
    rng = np.random.default_rng(701)
    h = np.array([[0.2, -0.1], [-0.1, -0.4]])
    poles = np.array([-2.0, -1.5, -1.2, 1.1, 1.6, 2.0])
    g = rng.normal(size=(2, len(poles))) * 0.13
    out = r.roots(h, g, poles, -1.0, 1.0)
    star = np.block([[h, g], [g.T, np.diag(poles)]])
    e, v = np.linalg.eigh(star)
    obs = (e > -1) & (e < 1)
    np.testing.assert_allclose(out["energy_Ha"], e[obs], atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        out["residue"], np.sum(v[:2, obs] ** 2, axis=0), atol=1e-12, rtol=0
    )
    z = np.array(out["z"])
    np.testing.assert_allclose(
        z @ out["heff_Ha"] @ z.T,
        (v[:2, obs] * e[obs]) @ v[:2, obs].T,
        atol=1e-12,
        rtol=0,
    )
    shifted = r.roots(h + 4 * np.eye(2), g, poles + 4, 3.0, 5.0)
    np.testing.assert_allclose(
        np.subtract(shifted["heff_Ha"], out["heff_Ha"]),
        4 * np.eye(2),
        rtol=0,
        atol=1e-12,
    )
    with pytest.raises(ValueError, match="Dyson"):
        r.roots(h, g, poles, -2.0, 2.0)


def archive():
    return json.loads(Path(r.__file__).with_suffix(".json").read_bytes())


def test_transfer_data():
    a = archive()
    ref, base = r.fast.reference()
    assert a["identity"] == r.identity()
    assert a["sha256"] == r.fast._digest(Path(r.__file__))
    assert a["database_sha256"] == ref["database_sha256"]
    assert a["peak_bytes"] < r.CAP and a["projection_peak_bytes"] < r.CAP
    assert set(a["samples"]) == set(base)
    orig = json.loads(Path(r.w.__file__).with_suffix(".json").read_bytes())
    for key, data in a["samples"].items():
        assert set(data["levels"]) == {"1", "2"}
        assert data["observation_ids"] == base[key]["observation_ids"]
        assert data["observed_cm1"] == base[key]["observed_cm1"]
        for tag in ("host", "ghost"):
            meta = data[tag]
            control = orig["samples"][key][tag]
            assert meta["sha256"] == control["sha256"]
            assert meta["trace_C_error_Ha2"] < 1e-9
            assert (
                control["charge_deficit_lower_Ha2"]
                < meta["charge_deficit_Ha2"]
                < meta["trace_C_Ha2"]
            )
            assert abs(control["static"]["trace_screened"] - meta["trace_S"]) < 1e-9
            for level, row in data["levels"].items():
                exact = row[tag]["dyson"]
                assert (
                    exact["derivative_error"] < 1e-10
                    and max(exact["residual_Ha"]) < 1e-9
                )
                assert np.min(exact["residue"]) > 0.5
                e, u = np.linalg.eigh(exact["heff_Ha"])
                z = np.asarray(exact["z"])
                np.testing.assert_allclose(e, exact["energy_Ha"], rtol=0, atol=1e-10)
                np.testing.assert_allclose(
                    np.sum((z @ u) ** 2, axis=0), exact["residue"], rtol=0, atol=1e-10
                )
                np.testing.assert_allclose(
                    np.linalg.eigvalsh(z.T @ z)[0],
                    exact["min_primary_norm2"],
                    rtol=0,
                    atol=1e-10,
                )
                assert np.linalg.eigvalsh(z).min() > 0
                assert (
                    row[tag]["pp"]["spectators"] + row[tag]["hh"]["spectators"] == 541
                )
                for sector in ("pp", "hh"):
                    z = row[tag][sector]
                    assert z["min_frequency_Ha"] >= meta["u_Ha"]
                    assert z["poles"] == 12 * int(level) * z["groups"]
                    assert max(z["charge_errors"][: 2 * int(level)]) < 1e-9
                    assert z["min_finite_excess"] > -1e-10
                    if level == "1":
                        assert z["finite_excess"] > 1e-6


def test_two_endpoint_replay():
    pytest.importorskip("pyscf")
    _, base = r.fast.reference()
    for key, data in archive()["samples"].items():
        for branch in data["levels"].values():
            orders = r.fast.predict(key, branch, base[key])
            assert set(orders) == set(branch["orders"])
            for order, projected in orders.items():
                archived = branch["orders"][order]
                assert (archived["band_bound_cm1"] is None) == (
                    projected["band_bound_cm1"] is None
                )
                if projected["band_bound_cm1"] is not None:
                    np.testing.assert_allclose(
                        archived["band_bound_cm1"],
                        projected["band_bound_cm1"],
                        rtol=0,
                        atol=1e-5,
                    )
                for tag in ("host", "ghost"):
                    obs, chk = projected[tag], archived[tag]
                    assert (
                        obs["dimension"]
                        == chk["dimension"]
                        == 12 * (1 + 2 * int(order))
                    )
                    assert (obs["bound"] is None) == (chk["bound"] is None)
                    if obs["bound"] is not None:
                        for field in ("pole_Ha", "aligned_Ha"):
                            np.testing.assert_allclose(
                                obs["bound"][field],
                                chk["bound"][field],
                                rtol=0,
                                atol=1e-9,
                            )
                    for field in (
                        "energy_Ha",
                        "residual_Ha",
                        "residue",
                        "sum_rule_errors",
                        "min_primary_norm2",
                        "projected_residual_Ha",
                    ):
                        np.testing.assert_allclose(
                            obs[field], chk[field], rtol=0, atol=1e-9
                        )
                    assert (
                        max(obs["sum_rule_errors"]) < 1e-9
                        and obs["projected_residual_Ha"] < 1e-9
                    )
            actual = r.bands(key, base[key], branch)
            saved = branch["dyson"]
            diff = np.subtract(actual["bands_cm1"][:2], data["observed_cm1"])
            np.testing.assert_allclose(saved["error_cm1"], diff, rtol=0, atol=1e-6)
            np.testing.assert_allclose(
                saved["relative"], diff / data["observed_cm1"], rtol=0, atol=1e-10
            )
            np.testing.assert_allclose(
                saved["spacing_error_cm1"], diff[1] - diff[0], rtol=0, atol=1e-6
            )
            for result, record in [
                (actual, saved),
                *((o, branch["orders"][k]) for k, o in orders.items()),
            ]:
                for field in (
                    "bands_cm1",
                    "shift_cm1",
                    "absolute_cm1",
                    "levels_cm1",
                    "spacing_cm1",
                    "oscillator_strength",
                    "projected_e1",
                    "host_pole_fraction",
                    "mixing_cm1",
                ):
                    np.testing.assert_allclose(
                        result[field],
                        record[field],
                        rtol=0,
                        atol=1e-6 if field.endswith("cm1") else 1e-10,
                    )
                for tag in ("host", "ghost"):
                    np.testing.assert_allclose(
                        result["diagonal_cm1"][tag],
                        record["diagonal_cm1"][tag],
                        rtol=0,
                        atol=1e-6,
                    )
            error = np.max(
                abs(np.subtract(actual["bands_cm1"], orders["5"]["bands_cm1"]))
            )
            assert error < orders["5"]["band_bound_cm1"]
            np.testing.assert_allclose(
                error, branch["compression_error_cm1"], atol=1e-6, rtol=0
            )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Independent frozen double-band gate for the two transfer levels",
)
@pytest.mark.parametrize("level", ["1", "2"])
def test_absolute_lines(level):
    assert all(
        abs(x) <= 0.01
        for row in archive()["samples"].values()
        for x in row["levels"][level]["dyson"]["relative"]
    )
