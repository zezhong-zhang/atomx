"""Frozen NiO cluster controls independent of the local NIMS measurement files."""

import json

import numpy as np
import pytest

from docs.spectra_strategy import ligand as study


def recorded():
    return json.loads(study.INPUT.with_name("ligand.json").read_bytes())


@pytest.fixture(scope="module", params=["zero", "exchange"])
def run(request):
    name = request.param
    params, common = study.inputs()
    setup = study.model(params, common)
    assert setup.charge_transfer_energy == pytest.approx(params["delta"], abs=1e-12)
    field = 0 if name == "zero" else 6 * common["J2_eV"]
    row = recorded()["runs"][name]
    assert row["field_eV"] == field
    p, x, r, split = study.spectra(setup, common["final"]["zeta_p"], field)
    return row, study.base.features(x, r), study.check(p, x, r, split)


def test_all_core_amplitudes_and_loss(run):
    row, features, live = run
    assert live["core_retained"] == live["core_eliminated"] == 60
    assert live["check_amplitudes"] == 9 * 190 * len(features["weights"])
    assert live["xas_points"] == 2504
    for key, ref in row["validation"].items():
        if "error" in key:
            assert 0 <= ref < study.TOL and 0 <= live[key] < study.TOL
        else:
            assert live[key] == pytest.approx(ref, rel=1e-8, abs=1e-10)
    totals = live["strength_at_l3"]
    assert totals["bare_vertices"] < 0.6 * totals["full"]
    assert live["q_interference"] > live["direct_q_strength"] > 0
    assert live["bare_xas_relative_l2"] > 0.3
    assert sum(features["weights"]) == pytest.approx(1)
    assert features["gates"] == row["features"]["gates"]
    for name in (
        "dd_eV",
        "l2_split_eV",
        "l2_ratio",
        "spin_eV",
        "xas_sum",
        "rixs_total",
    ):
        observed, ref = features[name], row["features"][name]
        if ref is None:
            assert observed is None
        else:
            np.testing.assert_allclose(observed, ref, rtol=1e-8, atol=1e-10)


@pytest.mark.xfail(
    strict=True, reason="NiO d-p cluster fails joint doublet and loss gate"
)
def test_joint_gate(run):
    _, features, _ = run
    gate = features["gates"]
    assert gate["spacing"] and gate["ratio"] and gate["spin"] and all(gate["dd"])


def test_fixed_scan_identity_and_inputs():
    data = recorded()
    assert data["verified_archive"]
    assert data["input_sha256"] == study.base.sha(study.INPUT)
    assert data["observation"]["raw"] == study.base.RAW
    assert data["observation"]["points"] == 207
    assert data["observation"]["channel"] == "PEY"
    assert data["tolerance"] == study.TOL
    for row in data["runs"].values():
        assert row["score"]["branching_exp"] == 0.8176
        assert row["score"]["instrument_fwhm_eV"] == 0.20
        assert row["cpu_s"] > 0 and row["wall_s"] > 0
