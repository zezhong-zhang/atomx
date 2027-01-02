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
        "pack_clock",
        "localpole",
        "fastpole",
        "khess",
        "cold",
        "overlap",
        "wstar",
        "dring",
        "nucresp",
        "dephase",
        "reuse",
        "reuse_ao",
        "grad_probe",
        "exgrad",
        "exgrad_refine",
        "dcorr",
        "sideband",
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


def test_five_geometry_report_reuses_the_published_observations():
    previous = evidence.read("branch_physics/ce_df_clock.json")
    clock = evidence.read("branch_physics/ce_pack_clock.json")
    corr = evidence.read("branch_physics/ce_dcorr.json")
    side = evidence.read("branch_physics/ce_sideband.json")
    baseline = previous["arms"][0]
    for arm in clock["arms"]:
        assert arm["film_observed"] == baseline["film_observed"]
        assert (
            arm["checks"]["df"]["basis_id"]
            == clock["arms"][0]["checks"]["df"]["basis_id"]
        )
        if not arm["shared"]:
            np.testing.assert_allclose(
                arm["film_condon_295_10um"]["values"],
                baseline["film_condon_295_10um"]["values"],
                rtol=0,
                atol=1e-10,
            )
            np.testing.assert_allclose(
                arm["absorption_cm_1"],
                baseline["absorption"]["native"]["total"],
                rtol=0,
                atol=1e-10,
            )
    assert (
        clock["database_sha256"] == corr["database_sha256"] == side["database_sha256"]
    )
    assert clock["position"]["observed_cm1"] == corr["samples"]["film"]["observed_cm1"]
    assert clock["position"]["scan"] == baseline["film_scan"]
    for key in ("film", "paterek"):
        sample = corr["samples"][key]
        ctrl = previous["controls"][key]
        assert sample["observed_cm1"] == ctrl["experiment"]["observed_cm1"]
        np.testing.assert_allclose(
            sample["variants"]["3"]["static"]["bands_cm1"][:2],
            ctrl["bands_cm1"][:2],
            atol=1e-6,
            rtol=0,
        )


def test_curvatures_poles_and_timing_have_separate_scopes():
    def ce(tag):
        return evidence.read(f"branch_physics/ce_{tag}.json")

    poles, fast = ce("localpole"), ce("fastpole")
    old, new = ce("df_clock"), ce("overlap")
    cold, hess = ce("cold"), ce("khess")
    assert (
        new["database_sha256"]
        == old["database_sha256"]
        == poles["database_sha256"]
        == cold["database_sha256"]
    )
    assert cold["observed"] == ce("force_chain")["observed"]
    assert (
        new["position"]["observed_cm1"]
        == old["controls"]["film"]["experiment"]["observed_cm1"]
    )
    assert len(hess["coords_sha256"]) == 33
    assert len(hess["q_points"]) == 4
    assert hess["matched"]["extrapolated"][-1]["step_q_bohr"] == 0.00125
    assert all(
        t["ref_sha256"] == evidence.inputs()["docs/branch_physics/ce_localpole.json"]
        for t in fast["trials"]
    )
    for key, trial in poles["samples"].items():
        observed = old["controls"][key]["experiment"]["observed_cm1"]
        assert trial["observed_cm1"] == observed
        for r, root in trial["orders"].items():
            pair = np.array(root["bands_cm1"][:2])
            np.testing.assert_allclose(
                pair - observed, root["error_cm1"], atol=1e-7, rtol=0
            )
            np.testing.assert_allclose(
                fast["samples"][key]["orders"][r]["bands_cm1"][:2],
                pair,
                atol=fast["limits"]["bands_cm1"],
                rtol=0,
            )
    assert all(
        r["film_observed"] == old["arms"][0]["film_observed"] for r in new["arms"]
    )
    assert all(len(a["load"]) == 19 for a in new["arms"])


def test_screening_thermal_and_fields_retain_distinct_endpoints():
    def ce(tag):
        return evidence.read(f"branch_physics/ce_{tag}.json")

    model = ce("dephase")
    v, p = model["validation"], model["prediction"]
    raw = ce("reuse")
    ao = ce("reuse_ao")
    assert v["database_sha256"] == raw["database_sha256"] == ao["database_sha256"]
    maxima = np.max([[r["residual"] for r in axis] for axis in ao["ao"]], axis=(0, 1))
    np.testing.assert_array_equal(maxima, raw["ao_residual"])
    assert [a["shared"] for a in raw["arms"]] == [False, True, True, False]
    assert all(a["checks"]["axes"] == ao["checks"]["axes"] for a in raw["arms"])
    for k in ("film", "paterek"):
        exp = v["positions"][k]["observed_cm1"]
        assert exp == ce("df_clock")["controls"][k]["experiment"]["observed_cm1"]
        for method in ("wstar", "dring"):
            obs = ce(method)["samples"][k]
            assert obs["observed_cm1"] == exp
            r = obs["orders"]["5"] if method == "wstar" else obs["levels"]["2"]["dyson"]
            np.testing.assert_allclose(
                np.subtract(r["bands_cm1"][:2], exp), r["error_cm1"], atol=1e-7, rtol=0
            )
        for tag in ("count", "vertical"):
            rel = np.array(p["positions_cm1"][k][tag]) / exp - 1
            np.testing.assert_allclose(
                rel, v["positions"][k]["errors"][tag]["relative"], atol=1e-12, rtol=0
            )
    x, y = evidence.read("spectra_atlas/evidence.json")["data"]["film"][:2]
    assert p["film"]["nm"] == x
    keep = (np.array(x) >= 300) & (np.array(x) <= 550)
    assert len(x) == 56 and keep.sum() == 36
    signal = p["film"]["stack"][1]["signal"]
    pearson = np.corrcoef(np.array(y)[keep], np.array(signal)[keep])[0, 1]
    np.testing.assert_allclose(
        pearson, v["film"]["stack"][1]["pearson_300_550"], rtol=0, atol=1e-12
    )
    old = ce("cold")["fine"]["absorption_cm_1"]["gaussian"]["total"][0]
    new = p["absorption_cm_1"]["count"]["total"][0]
    assert all(a < b for a, b in zip(new, old, strict=True))
    assert old[0] / old[1] < new[0] / new[1] < v["observed"]["endpoint_340_460"][0]
    assert ce("nucresp")["response"]["oracle_ov"] < 1e-10


def test_front_page_uses_current_full_sample_and_frozen_foil():
    from docs.spectra_atlas import lines, loss, overview

    doc = evidence.read("spectra_atlas/evidence.json")
    panels = doc["data"]
    assert panels["cu_scan"] == "zenodo-15127434-293k"
    assert (
        panels["cover"]
        == evidence.read("spectra_atlas/overview.json")
        == overview.summary()
    )
    assert panels["lines"] == lines.summary()
    assert panels["losses"] == loss.summary()
    for k in ("poster", "lines", "loss", "overview"):
        assert f"docs/spectra_atlas/{k}.py" in doc["sha256"]
    assert [panels["lines"][key]["n"] for key in ("xps14", "xps16", "ka")] == [
        14,
        16,
        24,
    ]
    assert panels["cover"]["edges"]["paired"] == panels["groups"][0]
    np.testing.assert_allclose(
        panels["losses"]["si"]["imag"]["series"][:2],
        panels["si"][:2],
        atol=6e-8,
        rtol=0,
    )
    for name, film in panels["losses"]["la"]["films"].items():
        np.testing.assert_allclose(
            film["series"][:3], panels["la"][name][:3], atol=1e-7, rtol=0
        )
    for m, k in (("atomx", "candidate"), ("native", "feff"), ("kernel", "control")):
        np.testing.assert_allclose(
            panels["cover"]["cu"]["full"][m]["R293"],
            panels["cu_score"][k]["R"],
            rtol=0,
            atol=1e-9,
        )


def test_front_page_link_and_high_resolution_copy():
    from struct import unpack

    png = evidence.HERE / "overview_zh.png"
    data = png.read_bytes()
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    w, h = unpack(">II", data[16:24])
    assert w == 4300 and h == 3445
    page = (evidence.HERE / "index.html").read_text()
    assert f'src="{png.name}"' in page
    assert 'href="atomx_spectra_zh.pdf"' in page


def test_research_columns_stay_aligned_with_experimental_ids():
    d = evidence.read("spectra_atlas/evidence.json")["data"]
    p = d["pairs"]
    ka, old = p["ka"], d["lines"]["ka"]
    assert ka["ids"] == old["ids"] and len(ka["ids"]) == 24
    ref = np.abs(old["reference"]["signed"])
    predicted = np.abs(ka["paired"])
    assert (predicted < ref).sum() == ka["wins"] == 16
    assert (predicted < np.abs(ka["fac"])).sum() == ka["fac_wins"] == 24
    assert predicted.mean() < ref.mean() and predicted.max() > ref.max()
    assert ka["spread"][0] < 0 < ka["spread"][1]
    assert p["xps"]["grid"]["4"]["ids"] == d["lines"]["xps16"]["ids"]
    assert p["xps"]["scan14"]["ids"] == d["lines"]["xps14"]["ids"]
    measured = np.array(d["cu"][1])
    residual = np.array(d["cu_kernel"]) - measured
    np.testing.assert_allclose(
        residual @ residual / (measured @ measured),
        p["cu"]["full"]["feff"],
        rtol=0,
        atol=1e-10,
    )
    assert p["cu"]["mid5"]["share"] * p["cu"]["mid5"]["gap"] > p["cu"]["full"]["gap"]
    assert p["si"]["samples"] == 186 and p["si"]["common"]["samples"] == 38
    a, b = p["ce"]["shared"], p["ce"]["transfer"]
    assert b["cold"][0] > a["cold"][0]
    assert b["ratios"][0] < d["cover"]["ce"]["thermal"]["measured"][0]
    for k in ("film", "paterek"):
        assert b["bands"][k]["spacing"] > a["bands"][k]["spacing"] > 0


def test_coupled_panels_retain_controlled_timings_and_failed_gates():
    d = evidence.read("spectra_atlas/evidence.json")["data"]
    new = evidence.coupled.summary(d["cover"], d["lines"])
    assert json.loads(json.dumps(new)) == d["coupled"]
    s = new["ka"]["summary"]
    assert s["free"]["mae_eV"] < s["ion"]["mae_eV"] < s["theory"]["mae_eV"]
    assert s["ion"]["max_eV"] < s["free"]["max_eV"]
    assert new["ka"]["wins"]["theory"] == 12
    assert new["cu"]["all"]["gain"]["feasible"]
    assert not any(row["feasible"] for row in new["cu"]["preserve"].values())
    ce = new["ce"]
    observed = d["cover"]["ce"]["thermal"]["measured"][0]
    assert ce["condon"]["ratios"][0] < ce["dynamic"]["ratios"][0] < observed
    assert ce["condon"]["oscillator"] < ce["dynamic"]["oscillator"]
    for sample in ce["dynamic"]["bands"].values():
        assert abs(sample["relative"][0]) > 0.01 > abs(sample["relative"][1])
    assert new["hg"]["controlled"] and not new["hg"]["tenfold"]
    for clocks, speed in (
        (new["hg"]["wall"], new["hg"]["speed"]),
        (new["fe_wall"], new["fe_speed"]),
    ):
        a, b, c, e = clocks
        np.testing.assert_allclose(speed, [a / b, e / c])
        assert 1 < (a + e) / (b + c) < 10
    a, b, c, e = new["ce_wall"]
    assert (a + e) / (b + c) > 10  # optical step with solved electronic input only


def test_propagation_controls_and_homepage():
    d = evidence.read("spectra_atlas/evidence.json")["data"]
    r = evidence.propagate.summary()
    assert json.loads(json.dumps(r)) == d["propagate"]
    k = r["ka"]
    assert k["wins"] == {"ion": 20, "free": 7, "theory": 13}
    assert k["passes"] == {"free": False, "ion": False, "theory": False, "grid": True}
    fe = r["fe"]
    assert fe["s"]["mae"] > fe["d4"]["mae"] > fe["facd4"]["mae"]
    assert fe["s"]["ratio"] > fe["d4"]["ratio"] > 3.51
    assert len(r["cu"]) == 17
    assert r["cu"]["293"]["mid5"]["by_q"][0] > r["intersection"] > 0
    assert r["cu"]["aps92_derivative"]["high"]["by_q"][0] < 0
    ce = r["ce"]
    assert len(ce["clock"]["wall_s"]) == 17
    assert ce["thermal"]["observed"][0] == d["cover"]["ce"]["thermal"]["measured"][0]
    for sample in ce["samples"].values():
        assert not sample["independent"]["scores"]["screened"]["both"]
        assert sample["coarse"]["hessian_relative_change"] > 0.09
    for q in r["speed"].values():
        a, b, c, e = q["wall"]
        assert q["controlled"] and 1 < (a + e) / (b + c) < 10
        np.testing.assert_allclose(q["ratios"], [a / b, e / c, (a + e) / (b + c)])
    view = (evidence.HERE / "index.html").read_text()
    assert "53 页矢量报告" in view
    assert f"{fe['d4']['mae']:.3f} eV" in view


def test_static_trials_keep_the_original_observations():
    d = evidence.read("spectra_atlas/evidence.json")["data"]
    u = evidence.static_suite.summary(d["propagate"])
    assert json.loads(json.dumps(u)) == d["static"]
    k = u["ka"]
    assert k["wins"]["theory"] == 14
    assert k["passes"]["linear"] and not k["passes"]["theory"]
    assert k["errors_eV"]["cross"]["Hg"]["splitting"] > 0.87
    assert abs(k["components_eV"]["Hg"]["field"]["splitting"]) < 0.001
    assert u["fe"]["kk"]["mae"] > u["fe"]["fackk"]["mae"]
    f = u["virtual"]
    assert f["d4"]["mae"] > f["old_d4"]["mae"]
    assert 0.04 < abs(f["d4"]["ratio"] - 3.51) < 0.07
    assert abs(f["d4"]["velocity_ratio"] - 3.51) < 0.07
    assert abs(f["d4"]["ratio"] - f["fixed_d4"]["ratio"]) < 1e-4
    q = u["cu"]["scores"]
    assert q["middle"]["293"]["turn"] < q["middle"]["293"]["feff"]
    assert q["full"]["293"]["turn"] > q["full"]["293"]["feff"]
    assert q["high"]["293"]["turn"] > q["high"]["293"]["atomx"]
    ce = u["ce"]
    for s in ce["samples"].values():
        assert (
            s["coarse"]["hessian_relative_change"]
            < 0.001
            < s["previous_hessian_change"]
        )
        assert not s["independent"]["scores"]["screened"]["both"]
        assert s["variable"]["ratio"][0] < ce["observed_ratio"][0]
    assert len(u["speed"]["repeats"]) == 2
    for name in ("single", "double"):
        z = u["speed"][name]
        a, b, c, e = z["wall"]
        assert z["controlled"] == (z["peak"] < 16)
        np.testing.assert_allclose(z["ratios"], [a / b, e / c, (a + e) / (b + c)])
        assert u["stages"][name]["B"][1] <= u["stages"][name]["B"][2]
    page = (evidence.HERE / "index.html").read_text()
    assert "53 页矢量报告" in page
    assert f"{f['d4']['ratio']:.3f}" in page and f"{f['d4']['mae']:.3f} eV" in page
