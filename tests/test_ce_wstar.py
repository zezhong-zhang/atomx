"""Static direct screening identity, Pauli exchange and spectral controls."""

import json
from pathlib import Path

import numpy as np
import pytest

from docs.branch_physics import ce_wstar as w


def test_auxiliary_screen_vs_explicit_particle_hole_hessian():
    rng = np.random.default_rng(180)
    b = rng.normal(size=(5, 4, 7)) * 0.13
    occ = -np.arange(1.0, 5.0)
    vir = np.arange(1.0, 8.0) / 3
    ph = b.reshape(len(b), -1)
    gaps = np.diag((vir[None, :] - occ[:, None]).ravel())
    chi = w.polarization(b, occ, vir)
    a, reaction, audit = w.dielectric(chi)
    # Direct singlet Hessian in transition space, no auxiliary-space inverse.
    target = 4 * ph @ np.linalg.solve(gaps + 4 * ph.T @ ph, ph.T)
    np.testing.assert_allclose(-reaction, target, rtol=0, atol=1e-13)
    np.testing.assert_allclose(a @ chi @ a, target, rtol=0, atol=1e-13)
    assert np.linalg.eigvalsh(a).min() > 0
    np.testing.assert_allclose(a @ a, np.eye(len(a)) + reaction, rtol=0, atol=1e-13)
    wrong = a @ a @ chi @ a @ a
    np.testing.assert_allclose(target - wrong, target @ target, rtol=0, atol=1e-13)
    assert audit["double_W_deficit"] > 0.01
    c = 4 * ph @ gaps @ ph.T
    actual = np.trace(c - a @ c @ a)
    assert actual > w.high_frequency_lower_bound(audit, gaps.diagonal().min()) > 0
    # A single common gap saturates the lower bound.
    d = 1.6
    same = 4 * ph @ ph.T / d
    x, _, check = w.dielectric(same)
    matrix = d * d * same
    np.testing.assert_allclose(
        np.trace(matrix - x @ matrix @ x),
        w.high_frequency_lower_bound(check, d),
        atol=1e-13,
        rtol=0,
    )
    with pytest.raises(ValueError, match="invalid static"):
        w.high_frequency_lower_bound(check, -d)
    zero = w.dielectric(np.zeros_like(chi))
    np.testing.assert_array_equal(zero[0], np.eye(len(b)))
    with pytest.raises(ArithmeticError, match="nonpositive"):
        w.dielectric(-chi)
    with pytest.raises(ValueError, match="positive"):
        w.polarization(b, -occ, vir)


def test_variational_one_spin_response():
    rng = np.random.default_rng(356)
    ph = rng.normal(size=(7, 2, 6))
    occ = np.array([-0.3, -0.1])
    vir = np.arange(1.0, 7.0)
    rot = np.linalg.qr(rng.normal(size=(6, 6)))[0]
    leg = (ph @ rot).transpose(0, 2, 1)
    h = rot.T @ (vir[:, None] * rot)
    full = np.trace(w.polarization(ph, occ, vir)) / 2
    np.testing.assert_allclose(w.active_trace(leg, h, occ), full, rtol=1e-13, atol=0)
    restricted = w.active_trace(leg[:, :3], h[:3, :3], occ)
    assert 0 < restricted < full
    with pytest.raises(ArithmeticError):
        w.active_trace(leg, -h, occ)


@pytest.mark.parametrize("upper", [True, False])
def test_pauli_spin_and_charge_sums(upper):
    rng = np.random.default_rng(516)
    occ = np.array([-0.9, -0.2])
    vir = np.array([0.3, 0.5, 0.6, 0.8])
    ph = rng.normal(size=(6, len(occ), len(vir))) * 0.1
    h = np.array([[0.05, 0.08], [0.08, 0.12]])
    anchor = float(np.mean(np.linalg.eigvalsh(h)))
    parts, one, pair, sign = (
        (ph, occ, vir, 0.5) if upper else (ph.swapaxes(1, 2), vir, occ, -0.5)
    )
    leg = rng.normal(size=(len(ph), len(h), len(pair))) * 0.2
    for chi in (np.zeros((len(ph), len(ph))), w.polarization(ph, occ, vir)):
        a, reaction, _ = w.dielectric(chi)
        dressed = np.einsum("pq,qna->pna", a, leg)
        row = w.sector(parts, dressed, one, pair, anchor, upper)
        # Bare and screened checks against the original ordered propagator.
        old = w.p.moments(parts, dressed, one, pair, h, upper, w.p.ORDER)[0]
        np.testing.assert_allclose(row["moments"], old["moments"], atol=1e-13, rtol=0)
        if chi.any():
            target = sign * w.contract(leg, reaction)
            np.testing.assert_allclose(
                row["collapsed_direct_Ha"], target, rtol=0, atol=1e-13
            )
        assert row["parallel_trace"] > 0 and row["equal_index_trace"] > 0
    # Symmetric orbital product has zero parallel-spin amplitude.
    identical = np.repeat(dressed[:, :, :1], len(pair), axis=2)
    same_parts = np.repeat(parts[:, :, :1], len(pair), axis=2)
    row = w.sector(same_parts, identical, one, pair, anchor, upper)
    assert row["parallel_trace"] < 1e-20
    assert row["opposite_trace"] > 1e-5


def archive():
    return json.loads(Path(w.__file__).with_suffix(".json").read_bytes())


def test_endpoint_controls():
    result = archive()
    ref, base = w.fast.reference()
    assert result["sha256"] == w.fast._digest(Path(w.__file__))
    assert result["engine"] == w.engine() and result["modules"] == w.dependencies()
    assert result["ref_sha256"] == w.fast._digest(w.fast.REFERENCE)
    assert result["database_sha256"] == ref["database_sha256"]
    assert result["peak_bytes"] < w.CAP and len(result["affinity"]) == 1
    assert set(result["samples"]) == set(w.d.KEYS)
    for key, row in result["samples"].items():
        assert row["observation_ids"] == base[key]["observation_ids"]
        assert row["observed_cm1"] == base[key]["observed_cm1"]
        for name in ("ghost", "host"):
            endpoint = row[name]
            assert endpoint["sha256"] == base[key]["endpoints"][name]["sha256"]
            check = endpoint["static"]
            gap = base[key]["endpoints"][name]["energy_gap_Ha"]
            assert (
                endpoint["charge_deficit_lower_Ha2"]
                == w.high_frequency_lower_bound(check, gap)
                > 0
            )
            assert check["dyson_scaled_residual"] < 1e-10
            assert check["closure_max"] < 1e-9
            assert 0 < check["active_alpha_trace"] < check["trace_chi"] / 2
            assert (
                0
                < check["double_W_deficit"]
                < check["trace_screened"]
                < check["trace_chi"]
            )
            for sector in ("pp", "hh"):
                term = endpoint[sector]
                assert (
                    term["ordered_residual"] < 1e-9 and term["static_error_Ha"] < 1e-9
                )
                assert 0 < term["equal_index_trace"] < term["opposite_trace"]
                np.testing.assert_allclose(
                    term["parallel_trace"],
                    term["opposite_trace"] - term["exchange_trace"],
                    rtol=0,
                    atol=1e-9,
                )
                np.testing.assert_allclose(
                    np.add(term["opposite_anchor_Ha"], term["parallel_anchor_Ha"]),
                    -np.array(term["moments"][1]) / term["delta_Ha"],
                    atol=1e-10,
                    rtol=0,
                )


def test_counterpoise_spectrum():
    pytest.importorskip("pyscf")
    _, base = w.fast.reference()
    for key, row in archive()["samples"].items():
        orders = w.fast.predict(key, row, base[key])
        diagnostics = w.compare(base[key], row)
        for tag, fields in diagnostics.items():
            for field, x in fields.items():
                np.testing.assert_allclose(
                    x, row["projections_cm1"][tag][field], atol=1e-6, rtol=0
                )
        assert set(orders) == set(row["orders"])
        for i, actual in orders.items():
            saved = row["orders"][i]
            observed = np.array(row["observed_cm1"])
            np.testing.assert_allclose(
                np.array(actual["bands_cm1"][:2]) / observed - 1,
                saved["relative"],
                atol=1e-10,
                rtol=0,
            )
            delta = np.subtract(actual["bands_cm1"][:2], observed)
            np.testing.assert_allclose(delta, saved["error_cm1"], rtol=0, atol=1e-6)
            np.testing.assert_allclose(
                delta[1] - delta[0], saved["spacing_error_cm1"], rtol=0, atol=1e-6
            )
            assert (actual["band_bound_cm1"] is None) == (
                saved["band_bound_cm1"] is None
            )
            if actual["band_bound_cm1"] is not None:
                np.testing.assert_allclose(
                    actual["band_bound_cm1"], saved["band_bound_cm1"], rtol=0, atol=1e-5
                )
            if int(i) == w.p.ORDER:
                assert actual["band_bound_cm1"] < min(abs(delta))
            for tag in ("ghost", "host"):
                np.testing.assert_allclose(
                    actual["diagonal_cm1"][tag],
                    saved["diagonal_cm1"][tag],
                    rtol=0,
                    atol=1e-6,
                )
                assert (actual[tag]["bound"] is None) == (saved[tag]["bound"] is None)
                if actual[tag]["bound"] is not None:
                    for field in ("pole_Ha", "aligned_Ha"):
                        np.testing.assert_allclose(
                            actual[tag]["bound"][field],
                            saved[tag]["bound"][field],
                            rtol=0,
                            atol=1e-9,
                        )
                for name in ("residue", "energy_Ha", "residual_Ha"):
                    np.testing.assert_allclose(
                        actual[tag][name], saved[tag][name], rtol=0, atol=1e-9
                    )
                assert max(actual[tag]["sum_rule_errors"]) < 1e-9
                assert actual[tag]["projected_residual_Ha"] < 1e-9
            for name in (
                "bands_cm1",
                "spacing_cm1",
                "absolute_cm1",
                "shift_cm1",
                "mixing_cm1",
                "oscillator_strength",
                "projected_e1",
                "host_pole_fraction",
            ):
                np.testing.assert_allclose(
                    actual[name],
                    saved[name],
                    rtol=0,
                    atol=1e-6 if name.endswith("cm1") else 1e-10,
                )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Absolute positions remain unresolved in the frozen local-star control",
)
def test_fifth_order_per_band():
    assert all(
        abs(e) <= 0.01
        for row in archive()["samples"].values()
        for e in row["orders"]["5"]["relative"]
    )
