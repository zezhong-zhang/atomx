"""Recompute benchmark panels without requiring the PDF font stack in CI."""

import json

import numpy as np

from docs.spectra_atlas import evidence


def test_atlas_inputs_and_score_grids():
    old = evidence.read("spectra_atlas/evidence.json")
    assert evidence.inputs() == old["sha256"]
    r = evidence.evidence()
    assert len(r["cohort"]) == len(set(r["cohort"])) == 37
    assert r["groups"][0]["r"]["wins"] == [18, 19]
    assert r["edges"]["Cu metal"][1] < r["edges"]["Cu metal"][2]
    for series in (r["si"], r["cu"], r["n2"], r["film"], *r["la"].values()):
        assert np.all(np.diff(series[0]) > 0)
        assert np.isfinite(series).all()
    assert len(r["la"]) == 4 and len(r["si"][0]) == 46
    for name in ("si", "cu", "n2", "film"):
        np.testing.assert_allclose(r[name], old["data"][name], rtol=1e-11, atol=1e-11)
    for tag, lines in r["la"].items():
        np.testing.assert_array_equal(lines, old["data"]["la"][tag])
    assert json.loads(json.dumps(r["edges"])) == old["data"]["edges"]
    pdf = (evidence.HERE / "atomx_spectra_zh.pdf").read_bytes()
    assert pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF")


def test_joint_report_uses_both_timing_scopes_and_native_observations():
    links = evidence.inputs()
    for name in (
        "thermal",
        "temperature",
        "transmit",
        "defect_relax",
        "joint_light_film",
        "live",
        "chargeforce",
        "chargeforce_gfn2",
        "charge_joint",
        "pw_init",
        "mforce",
        "mforce_check",
        "dvertex",
        "force_chain",
        "share_clock",
        "df_gradient",
        "df_long",
        "df_clock",
        "ygauss",
        "dispatch6",
        "dispatch12",
        "limits",
        "hot_dipole",
    ):
        assert f"docs/branch_physics/ce_{name}.json" in links
    fresh = evidence.read("branch_physics/ce_live.json")
    df = evidence.read("branch_physics/ce_df_clock.json")
    gas = evidence.read("branch_physics/ce_crossover.json")["runs"][0]["ion"]
    assert fresh["optics"]["ion"]["reference"] == gas["reference"]
    for key, control in gas["lines"].items():
        new = fresh["optics"]["ion"]["lines"][key]
        assert new["measured_nm"] == control["measured_nm"]
        assert abs(new["theory_cm1"] - control["theory_cm1"]) < 1e-6
    profiles = evidence.read("branch_physics/ce_transmit.json")["results"]["16"]
    measured = np.array(evidence.read("spectra_atlas/evidence.json")["data"]["film"])
    np.testing.assert_array_equal(profiles["nm"], measured[0])
    assert fresh["film"]["scan_id"] == profiles["scan_id"]
    (ten_um,) = [
        r["substrate_blank"]
        for r in fresh["film"]["scenarios"]["condon_295"]["films"]
        if r["thickness_um"] == 10
    ]
    for arm in df["arms"]:
        assert arm["film_scan"] == fresh["film"]["scan_id"]
        assert arm["film_observed"] == fresh["film"]["observed"]
        np.testing.assert_allclose(
            arm["film_condon_295_10um"]["values"], ten_um["values"], rtol=0, atol=1e-10
        )
        assert arm["gas_reference"] == gas["reference"]
        for key, line in gas["lines"].items():
            raw = arm["gas_lines"][key]
            assert raw["measured_nm"] == line["measured_nm"]
            assert abs(raw["theory_cm1"] - line["theory_cm1"]) < 1e-6
        np.testing.assert_allclose(
            arm["absorption"]["native"]["total"],
            fresh["thermal"]["absorption_cm_1"]["native"]["total"],
            atol=1e-10,
            rtol=0,
        )
    for label in ("condon_295", "bare_slope_295", "external_first_295"):
        for a, b in zip(
            profiles["scenarios"][label]["films"],
            fresh["film"]["scenarios"][label]["films"],
            strict=True,
        ):
            np.testing.assert_allclose(
                a["substrate_blank"]["values"],
                b["substrate_blank"]["values"],
                atol=1e-10,
                rtol=1e-8,
            )
