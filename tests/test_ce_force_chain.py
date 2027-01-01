"""Comparable environments, self-consistent forces, film and hot/cold gates."""

import copy
import hashlib
import json

import numpy as np
import pytest

from docs.branch_physics import ce_force_chain as fc
from docs.branch_physics import ce_share_clock, ce_shared


def _load():
    z = fc.read("force_chain")
    m = fc.read("mforce")
    t = fc.read("dvertex")
    return z, m, t


def test_geometry_and_radial_parent():
    parent = fc.read("chargeforce_gfn2")
    for key, row in fc.read("charge_joint").items():
        ref = parent[key]
        bits = (json.dumps(ref["cell"], separators=(",", ":")) + "\n").encode()
        assert hashlib.sha256(bits).hexdigest() == row["cell_sha256"]
        assert row["geometry"] == ref["geometry"]
        assert row["radial_sha"] == ref["radial_sha"]
        assert row["database_sha256"] == ref["database_sha256"]
        assert row["reference"] == ref["ion_reference"]
        g = row["ground"]
        assert g["dipoles"] == 152
        for k in ("free", "clamped"):
            assert g[k]["retained_gradient_Ha"] < 1e-10
            assert g[k]["electrons"] == pytest.approx(186.0)
        assert g["free"]["energy_Ha"] <= g["clamped"]["energy_Ha"]
        assert row["match"]["observed_cm1"] == ref["match"]["observed_cm1"]
        err = (
            np.array(row["free"]["bands"]["bands_cm1"][:2])
            / ref["match"]["observed_cm1"]
            - 1
        )
        np.testing.assert_allclose(err, row["match"]["relative"], atol=1e-14, rtol=0)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Periodic GFN2 positions fail the joint 186e optical test.",
)
def test_periodic_positions_pass_both():
    assert all(
        max(map(abs, row["match"]["relative"])) <= 0.01
        for row in fc.read("charge_joint").values()
    )


def test_two_coordinates_signed_interference():
    z, m, t = _load()
    mu, b = fc.combine(m, t, z["opposed"])
    assert z["control_cm1"] < 1e-7
    ref = fc.read("joint_light_film")["prediction"]["thermal"]
    for k, v in b.items():
        np.testing.assert_allclose(
            np.linalg.norm(v.reshape(2, -1), axis=1), z["derivative_norm"][k]
        )
        for name, distinct in [("common_", False), ("distinct_", True)]:
            expected = z["thermal"][name + k]
            for i, temp in enumerate(fc.ce_thermal.T):
                lines = fc.ce_moment.resolved(
                    ref, m["mode"], m["raw"], temp, mu, v, distinct=distinct
                )
                got = fc.ce_thermal.alpha(lines, m["mode"]["cell_A"])
                for field in ("total", "ce", "blank", "excess", "dispersion"):
                    np.testing.assert_allclose(
                        got[field], expected[field][i], atol=1e-10, rtol=1e-9
                    )
                assert (
                    np.divide(*got["total"]) <= z["ceilings"][name + k][i]["max_ratio"]
                )
    other = copy.deepcopy(z["opposed"])
    other[0]["frames"][0] = "wrong"
    with pytest.raises(ValueError):
        fc.combine(m, t, other)
    other = copy.deepcopy(z["opposed"])
    other[1]["amplitudes"]["bare"]["real"][1][1][2] += 1
    with pytest.raises(AssertionError):
        fc.combine(m, t, other)


def test_moving_frequencies_and_film():
    z, m, t = _load()
    mu, b = fc.combine(m, t, z["opposed"])
    raw = m["raw"]
    therm = fc.read("joint_light_film")["prediction"]["thermal"]
    lines = fc.ce_moment.resolved(
        therm, m["mode"], raw, 295.0, mu, b["dynamic"], distinct=True
    )
    case = z["film"]["cases"]["distinct_dynamic"]
    for x, y in zip(lines, case["branches"], strict=True):
        np.testing.assert_allclose([x[k] for k in y], list(y.values()), rtol=1e-11)
    for f in case["cases"]:
        r = f["substrate_blank"]
        np.testing.assert_allclose(
            np.array(r["dense_peak_cm1"]) / z["film"]["observed_cm1"] - 1,
            r["relative"],
            atol=1e-13,
        )
        assert max(map(abs, r["relative"])) < 0.01
        assert len(r["values"]) == 56
    # At the same reference site both at room temperature and in the
    # direct ceramic transfer. No recentering for the ratio.
    actual = z["observed"]["endpoint_340_460"]
    assert z["ceilings"]["distinct_dynamic"][0]["max_ratio"] < actual[0]
    assert z["ceilings"]["external_first"][0]["max_ratio"] < actual[0]
    for k in (
        "distinct_dynamic",
        "distinct_dynamic_fixed_e",
        "distinct_dynamic_fixed_ph",
    ):
        values = np.asarray(z["thermal"][k]["total"])
        # The experimental marker coordinates remain in the local database.
        score = z["comparison"][k]["scores"]["total"]
        assert z["observed"] == fc.read("thermal")["observed"]
        np.testing.assert_allclose(
            values[-1] / values[0], [s["hot_over_cold"] for s in score["channels"]]
        )
        np.testing.assert_allclose(
            values[:, 0] / values[:, 1], z["comparison"][k]["ratio_340_460"]
        )
        for j, s in enumerate(score["channels"]):
            assert s["beats_constant"] == (
                s["right_direction"] and s["mae"] < z["observed"]["constant_mae"][j]
            )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Double-mode 340 nm growth misses the constant-baseline test.",
)
def test_both_channels():
    assert fc.read("force_chain")["comparison"]["distinct_dynamic"]["scores"]["total"][
        "both"
    ]


def test_share_identity_and_order():
    for share in (False, True):
        ids = ce_shared.layout(share)
        assert sorted(ids[0] + ids[1]) == list(range(int(share), 5))
    with pytest.raises(TypeError):
        ce_shared.layout(1)
    ref = fc.read("live")
    ref["shared_center"] = False
    assert max(ce_share_clock.check(ref, ref).values()) == 0
    trial = copy.deepcopy(ref)
    trial["mode"]["points"][1]["ground"]["basis_sha256"] = "stale"
    with pytest.raises(ValueError):
        ce_share_clock.check(ref, trial)
    trial = copy.deepcopy(ref)
    trial["film"]["scenarios"]["condon_295"]["films"][0]["substrate_blank"]["values"][
        1
    ] += 1e-5
    with pytest.raises(ArithmeticError):
        ce_share_clock.check(ref, trial)
    arms = [
        dict(shared=s, load=[2], wall_s=1 if s else 11) for s in ce_share_clock.ORDER
    ]
    assert ce_share_clock.ratio(arms)["tenfold"]
    arms[-1]["load"] = [16.0]
    assert not ce_share_clock.ratio(arms)["tenfold"]
    with pytest.raises(ValueError):
        ce_share_clock.ratio(arms[1:])


def test_susceptibility_enclosure_at_variable_width():
    from docs.branch_physics import ce_ceiling

    z, m, _ = _load()
    cell = m["mode"]["cell_A"]
    lines = z["film"]["cases"]["distinct_dynamic"]["branches"]
    bound = ce_ceiling.bound(lines, cell)
    lower, upper = [np.array(bound[k]) for k in ("min_alpha_cm_1", "max_alpha_cm_1")]
    # Both poles, simultaneous and asymmetric widths, including the maximum
    # of every resonant branch at the two probe wavelengths.
    detuning = abs(1e7 / fc.ce_thermal.NM[:, None] - [a["center"] for a in lines[1::2]])
    for widths in detuning:
        trial = copy.deepcopy(lines)
        for row, sigma in zip(trial[1::2], widths, strict=True):
            row["sigma"] = sigma
        signal = fc.ce_thermal.alpha(trial, cell)["total"]
        assert np.all((lower <= signal) & (signal <= upper))
        assert ce_ceiling.bound(trial, cell) == bound


def test_clock_uses_all_probes_and_checks_ground():
    z = fc.read("share_clock")
    measured = ce_share_clock.ratio(z["arms"])
    for k in ("load_range", "load_ok", "tenfold", "ratio", "pairs"):
        assert z[k] == measured[k]
    for trial in z["arms"]:
        loads = trial["load_sources"]
        assert trial["load"] == loads["supervisor"] + loads["gas"] + sum(
            loads["probes"], []
        )
        assert len(trial["load"]) == 20 - int(trial["shared"])
        assert max(trial["max_error"].values()) < 1e-6
        assert max(trial["ground_peaks"]) < 11 * 2**20
        assert trial["residual"] < 1e-8
        assert len(trial["frames"]) == 5
        stages = trial["response_s"]
        assert min(stages.values()) > 0
        assert sum(stages.values()) <= trial["optics_s"] - trial["transform_s"] + 0.01
    m = z["moments"]
    assert max(m["error"][2:]) < 1e-7 and max(m["error"][:2]) < 1e-12
    assert ce_share_clock.ratio(m["arms"])["ratio"] == m["ratio"]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Both fully load-qualified ground-to-score pairs must pass 10x.",
)
def test_both_cold_pairs_reach_tenfold():
    assert fc.read("share_clock")["tenfold"]


def test_temperature_attribution_keeps_common_wave_index():
    z, m, _ = _load()
    t = z["thermal"]["distinct_dynamic"]
    assert [r["temperature_K"] for r in z["attribution"]] == list(fc.ce_thermal.T)
    for i, r in enumerate(z["attribution"]):
        rows = r["branches"]
        assert sum(a["population"] for a in rows[::2]) == pytest.approx(1.0)
        values = fc.ce_mforce.contributions(rows, m["mode"]["cell_A"])
        np.testing.assert_allclose(values, r["alpha_cm_1"], atol=1e-12)
        np.testing.assert_allclose(values.sum(axis=(0, 1)), t["ce"][i], atol=1e-12)
        np.testing.assert_allclose(
            values.sum(axis=(0, 1)) + t["blank"][i] + t["dispersion"][i], t["total"][i]
        )
