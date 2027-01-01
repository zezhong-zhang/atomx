"""Reproduce one off-diagonal integral and compare both full energy surfaces."""

import json

import numpy as np
import pytest

from docs.branch_physics import ce_ycheck
from docs.branch_physics import ce_ygauss as y


def read(key):
    return json.loads((y.HERE / f"ce_{key}.json").read_bytes())


def test_ecp_radial_vs_three_center():
    pytest.importorskip("pyscf")
    data = read("mforce_check")
    s, _ = y.ce_outer.structure("film")
    outer = y.ce_mutual.ce_aimp.centers(s, 8)
    lab, coords = y.ce_mutual.boundary(s, outer)
    assert lab[11] == "Y"
    for row in data["rows"]:
        q = row["q_bohr"]
        shape = y.sample.shift(s, q, -q)
        m = y.ce_mutual._molecule(shape, outer, y.sample.radial.BASIS, "cc-pvdz", False)
        g = y.gaussian(m, [coords[11]], data["powers"][2])
        np.testing.assert_allclose(
            g[245:247, 245:247], row["gaussian2_Ha"], atol=1e-12, rtol=0
        )
    with pytest.raises(ValueError):
        y.gaussian(m, [coords[11]], [[0.0, 1.0]])


def test_matched_joint_recalculation():
    a = read("ygauss")
    ref = read("mforce")
    old = {(p["q_bohr"], p["s_bohr"]): p for p in ref["rows"]}
    for p in a["rows"]:
        parent = old[p["q_bohr"], p["s_bohr"]]
        assert p["radial_sha"] == parent["radial_sha"]
        assert p["correction"]["off_block"] < 1e-8
        assert min(p["cos2"]) > 0.5
        g = p["ground"]
        for k in ("basis_sha256", "geometry_sha256", "nao", "naux", "dipoles"):
            assert g[k] == parent["ground"][k]
        assert abs(g["free"]["electrons"] - 186) < 1e-9
        assert g["free"]["retained_gradient_Ha"] < 1e-10
        assert g["free"]["dipole_residual"] < 1e-10
        for k in ("gas", "ghost"):
            assert abs(g[k]["energy_Ha"] - parent["ground"][k]["energy_Ha"]) < 1e-9
    for key, rows in (("original", ref["rows"]), ("analytic", a["rows"])):
        trial = ce_ycheck.summary(rows)
        for part in ("raw", "coarse", "relative_change"):
            for name, v in trial[part].items():
                np.testing.assert_allclose(v, a[key][part][name], rtol=1e-10, atol=1e-8)
        for tag, row in trial["line"].items():
            np.testing.assert_allclose(
                row["fourth_cm1"], a[key]["line"][tag]["fourth_cm1"], atol=1e-8
            )
    with pytest.raises(ValueError):
        ce_ycheck.summary(a["rows"][:-1])
    assert a["original"]["relative_change"]["hessian_cm1_bohr2"] > 0.09
    assert abs(a["original"]["line"]["free"]["fourth_cm1"]) > 11


def test_local_gaussian_removes_long_bond_discontinuity():
    analytic = read("ygauss")["analytic"]
    assert abs(analytic["line"]["free"]["fourth_cm1"]) < 0.1
    assert analytic["relative_change"]["hessian_cm1_bohr2"] < 0.01
