"""Controls for direct, sample-specific CeO16 displacement stencils."""

import json
from copy import deepcopy

import numpy as np
import pytest

from docs.branch_physics import ce_efg as e


@pytest.fixture(scope="module")
def data():
    return json.loads(e.ARCHIVE.read_bytes())


@pytest.fixture(scope="module")
def replay(data):
    return e.summary(data)


def test_signed_curvature_and_common_counterforce():
    levels = np.arange(9.0)
    rows = []
    for q, s in e.GRID[:9]:
        # The common attachment slope contributes to the absolute force.
        # The mixed q-s coefficient and relative slopes change sign by state.
        lower = -0.13 + 0.7 * q - 0.18 * s - 0.41 * q * s
        state = lower + levels * (1.3 + 0.4 * q - 0.3 * s + q * s)
        host = -0.1 + 0.3 * q - 0.02 * s + 1.8 * q * q + 1.4 * s * s + 0.24 * q * s
        rows.append(
            dict(
                q_bohr=q,
                s_bohr=s,
                attachment_Ha=state,
                ground=dict(free=dict(energy_Ha=host)),
            )
        )
    r = e.square(rows)
    np.testing.assert_allclose(r["gradient_Ha_bohr"], [1.0, -0.2])
    np.testing.assert_allclose(
        r["diagonal_cm1_bohr2"], np.array([3.6, 2.8]) * e.HARTREE_CM1
    )
    np.testing.assert_allclose(r["mixed_cm1_bohr2"], -0.17 * e.HARTREE_CM1)
    np.testing.assert_allclose(r["gap_mixed_cm1_bohr2"], levels * e.HARTREE_CM1)
    np.testing.assert_allclose(
        r["slopes_cm1_bohr"], np.outer([0.4, -0.3], levels) * e.HARTREE_CM1
    )
    np.testing.assert_allclose(r["off_axis_minus_axial_cm1_bohr"], 0, atol=1e-6)
    with pytest.raises(ValueError, match="corners"):
        e.square(rows[:-1] + rows[:1])


def test_mixed_sample_or_doublet_frame_rejected(data):
    bad = deepcopy(data["paterek"])
    bad[1]["point"]["geometry"] = e.ce_outer.structure("film")[1]
    with pytest.raises(ValueError, match="electronic endpoint"):
        e.quantities("paterek", bad)
    bad = deepcopy(data["paterek"])
    bad[1]["overlap"] = np.zeros((12, 12)).tolist()
    with pytest.raises(ArithmeticError, match="doublet"):
        e.quantities("paterek", bad)
    with pytest.raises(ValueError, match="input"):
        e.summary(dict(data, sha256={}))
    with pytest.raises(ValueError, match="database"):
        e.summary(dict(data, database_sha256=""))


def test_frozen_swap_requires_signed_operator(data):
    frame = data["paterek"][0]["defect"]
    pred = e.split_ions(frame)
    for label, r in pred.items():
        # The fully rediagonalized defect differs from a diagonal-only shift.
        assert max(abs(np.subtract(r["change_cm1"], r["linear_change_cm1"]))) > 0.1
        assert min(r["change_cm1"]) > 0
        assert r["min_d_weight"] > 0.98
        changed = deepcopy(frame)
        changed["swaps"][label][3][5] += 1e-5
        with pytest.raises(ValueError, match="scalar operator"):
            e.split_ions(changed)


def test_archive_integrity_and_independent_slopes(data, replay):
    for key in ("film", "paterek"):
        r = replay["samples"][key]
        assert r["cos2_min"] > 0.95
        for kind in ("axial", "independent"):
            x = r[kind]["scores"]["screened"]
            y = data["report"]["samples"][key][kind]["scores"]["screened"]
            np.testing.assert_allclose(
                x["peaks_cm1"], y["peaks_cm1"], atol=1e-5, rtol=0
            )
            assert abs(x["relative"][1]) < 0.01
    assert 0.001 < replay["gradient_relative_change"] < 0.002
    for name in ("screened", "complete", "paterek", "antisite_a", "antisite_b"):
        thermal = replay["thermal"][name]
        np.testing.assert_allclose(
            thermal["ratio"], data["report"]["thermal"][name]["ratio"], rtol=1e-9
        )
        assert len(thermal["ratio"]) == 8
        assert not data["thermal_scores"][name]["both"]


@pytest.mark.parametrize("sample", ["film", "paterek"])
@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="First band misses the 1% gate"
)
def test_both_bands_in_one_percent(replay, sample):
    assert replay["samples"][sample]["independent"]["scores"]["screened"]["both"]


@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="Cold UV response remains too weak"
)
def test_improve_cold_ratio(replay):
    y = replay["thermal"]
    target = y["observed"][0]
    assert abs(y["screened"]["ratio"][0] - target) < abs(
        y["complete"]["ratio"][0] - target
    )


def test_large_step_separates_gap_and_absolute_curvature(data, replay):
    for row in replay["samples"].values():
        coarse = row["coarse"]
        assert coarse["gradient_relative_change"] < 2e-4
        assert coarse["dipole_relative_change"] < 1e-3
        assert row["raw"]["mixed_cm1_bohr2"] > 0 > coarse["raw"]["mixed_cm1_bohr2"]
        assert coarse["hessian_relative_change"] > 0.09
        assert 11.5 < coarse["host_long_fourth_difference_cm1"] < 11.6
    with pytest.raises(ValueError, match="altered reduced"):
        e.summary(dict(data, frame_set_sha256=""))


def test_boundary_gaussian_matches_independent_radial_quadrature(data):
    pytest.importorskip("pyscf")
    y = e.boundary_check([f["point"] for f in data["paterek"]])
    assert y["pD2"][0] > 460 > y["pD2"][1]
    # The analytic value is checked against Gauss-Legendre by boundary_check.
    # Other versions of PySCF may fix the radial cutoff.
    np.testing.assert_allclose(
        np.array(y["energy_Ha"])[:, 2],
        np.array(data["boundary_check"]["energy_Ha"])[:, 2],
        rtol=1e-10,
    )
    original, _, _, replaced = data["boundary_check"]["fourth_difference_cm1"]
    assert original > 1 and abs(replaced) < 1e-6
