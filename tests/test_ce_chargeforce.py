"""Replay periodic SCC, full vs projected stationarity, and spectrum controls."""

from pathlib import Path

import numpy as np
import pytest

from docs.branch_physics import ce_chargeforce as force
from docs.branch_physics import ce_chargeforce_host as host
from docs.branch_physics import ce_chargeforce_optics as radius


def records():
    return radius.read(radius.HERE / "ce_chargeforce.json")


@pytest.mark.parametrize("key", ["efg", "free"])
def test_replay_projected_and_full_forces(key):
    row = records()[key]
    cell = row["cell"]
    case, x = radius.validate(cell)
    axes = force.radial(case)
    np.testing.assert_allclose(
        axes.reshape(2, -1) @ axes.reshape(2, -1).T, 4 * np.eye(2), atol=1e-14
    )
    cage = radius.embedding(cell)
    assert cage.info == row["geometry"]
    np.testing.assert_allclose(
        cage.shape[1] * force.A, x - x[case["center"]], rtol=0, atol=1.0e-12
    )
    np.testing.assert_allclose(
        cage.xyz, cage.shape[1][case["region"]], rtol=0, atol=1e-14
    )
    h = cell["history"]
    assert h[cell["optimizer_end"]]["eV"] == cell["final_eV"]
    # Unprojected traction can be large, even with both radial derivatives at zero.
    assert row["geometry"]["max_projected_eV_A"] < 0.01
    assert row["geometry"]["max_force_eV_A"] > 1.0
    for i, v in enumerate(cell["checks"]):
        dx = v["step_A"]
        ep, em = [datum["eV"] for datum in h[2 * i + 1 : 2 * i + 3]]
        assert (ep - em) / (2 * dx) == v["fd_eV_A"]
        gradient = -np.einsum("ijk,jk->i", axes, cell["initial"]["force_eV_A"])
        assert np.subtract(*gradient) / np.sqrt(2) == pytest.approx(
            v["analytical_eV_A"], abs=1e-13
        )
    for i in range(2):
        left, right = h[-4 + 2 * i], h[-3 + 2 * i]
        np.testing.assert_allclose(
            np.subtract(left["q_A"], right["q_A"]), 0.002 * np.eye(2)[i], atol=1e-14
        )
        np.testing.assert_allclose(
            np.subtract(left["gradient_eV_A"], right["gradient_eV_A"]) / 0.002,
            cell["hessian_eV_A2"][i],
            rtol=1e-13,
        )
    y = row["host"]
    diff = host.difference(cell, y)
    assert diff == y["comparison"]
    assert max(diff["delta_eV_A"]) < 0
    assert abs(diff["fd_eV_A"] - diff["analytical_eV_A"]) < 3.0e-6
    assert abs(y["electronic"]["y_q"] + sum(y["electronic"]["y_shell_e"]) - 3) < 1.0e-6


def test_stationary_does_not_authorize_charge_or_coordinate_mismatch():
    data = records()
    cell = data["efg"]["cell"]
    with pytest.raises(ValueError, match="changed host"):
        host.difference(cell, data["free"]["host"])
    with pytest.raises(ValueError, match="changed charge"):
        radius.validate(dict(cell, final=dict(cell["final"], filled_e=769)))
    with pytest.raises(ArithmeticError, match="minimum"):
        radius.validate(dict(cell, gradient_eV_A=[0.0, 0.0]))
    with pytest.raises(ArithmeticError, match="minimum"):
        radius.validate(dict(cell, restart_eV=0.002))
    with pytest.raises(ArithmeticError, match="minimum"):
        radius.validate(dict(cell, hessian_eV_A2=[[1, 2], [2, 1]]))
    with pytest.raises(ValueError, match="cell"):
        radius.validate(dict(cell, key="free"))


def test_optical_predictions_and_physical_identities():
    data = records()
    old = radius.read(radius.HERE / "ce_strain.json")
    assert len({r["scan_id"] for r in data.values()}) == 2
    assert len({r["database_sha256"] for r in data.values()}) == 1
    assert data["efg"]["radial_sha"] == data["free"]["radial_sha"]
    for key, row in data.items():
        assert row["sample"] == old["scores"][key]["sample"]
        assert row["scan_id"] == old["scans"][row["sample"]]
        for path, digest in row["source"]["sha256"].items():
            assert force.base.sha(Path(radius.ce_outer.ROOT) / path) == digest
        target = np.array(old["scores"][key]["observed_cm1"])
        np.testing.assert_allclose(
            row["match"]["relative"],
            row["bands"]["bands_cm1"][:2] / target - 1,
            atol=1.0e-15,
            rtol=0,
        )
        for name, n in [("host", 106), ("gas", 26), ("ghost", 26)]:
            r = row["ground"][name]
            assert r["electrons"] == n and r["gradient_Ha"] < 1e-10
        assert row["replay"]["bands_cm1"] < 1e-7
        assert row["replay"]["oscillator_strength"] < 1e-10


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="The periodic GFN1 short/long coordinate minima compress both Ce cages too much",
)
def test_both_samples_meet_two_band_target():
    assert all(
        max(map(abs, row["match"]["relative"])) <= 0.01 for row in records().values()
    )


def verify_roundtrip(rows, method, directory):
    from docs.branch_physics import ce_chargeforce_report as report

    for key, row in rows.items():
        force.base.dump(directory / f"{key}.json", row["cell"])
        force.base.dump(directory / f"{key}-host.json", row.pop("host"))
        for p in (host.__file__, report.__file__):
            row["source"]["sha256"].pop(
                str(Path(p).resolve().relative_to(radius.ce_outer.ROOT))
            )
        force.base.dump(directory / f"{key}-opt.json", row)
    return report.combine(directory, method)


def test_archive_roundtrip_and_incompatible_hamiltonian(tmp_path):
    from docs.branch_physics import ce_chargeforce_report as report

    assert verify_roundtrip(records(), "GFN1-xTB", tmp_path) == records()
    with pytest.raises(ValueError, match="changed force"):
        report.combine(tmp_path, "GFN2-xTB")


def test_gfn2_inputs_and_186_electron_boundary(tmp_path):
    from docs.branch_physics import ce_aimp, ce_bath, ce_mutual

    path = radius.HERE / "ce_chargeforce_gfn2.json"
    rows = radius.read(path)
    assert verify_roundtrip(radius.read(path), "GFN2-xTB", tmp_path) == rows
    old = records()
    for key, row in rows.items():
        cell = row["cell"]
        assert all(v > 0 for v in cell["q_A"])
        assert all(v < 0 for v in old[key]["cell"]["q_A"])
        assert row["scan_id"] == old[key]["scan_id"]
        assert row["radial_sha"] == old[key]["radial_sha"]
        assert row["database_sha256"] == old[key]["database_sha256"]
        assert row["geometry"]["max_force_eV_A"] > 1.0
        assert row["geometry"]["max_projected_eV_A"] < 0.01
        shape = radius.embedding(cell).shape
        outer = ce_aimp.centers(shape, 8)
        labels, xyz = ce_mutual.boundary(shape, outer)
        points = ce_bath._centers(*shape[:3], np.vstack([shape[3][:8], outer]), 0.75)
        assert len(labels) == len(xyz) == 26
        assert len(outer) == 8 and len(points) == 152
        assert np.sum(shape[2]) == 0
        np.testing.assert_array_equal(shape[3], shape[4])


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="GFN2 near-EXAFS bond lengths do not recover EFG lines",
)
def test_periodic_second_model_band_target():
    rows = radius.read(radius.HERE / "ce_chargeforce_gfn2.json")
    assert all(max(map(abs, row["match"]["relative"])) <= 0.01 for row in rows.values())
