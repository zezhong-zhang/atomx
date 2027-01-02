"""Direct, common-state and negative controls for the same vacancy model."""

from copy import deepcopy

import numpy as np
import pytest

from docs.nist_causal import hg_pair as hg


@pytest.fixture(scope="module")
def data():
    d = hg.compare.read(hg.ARCHIVE)
    hg.replay(d)
    return d


def test_complete_panel_and_separate_gates(data):
    r = data["report"]
    assert r["max_grid_eV"] < 0.01
    assert r["max_control_eV"] < 1e-8
    assert r["passes"] == {"C+B": False, "theory": False}
    errors = r["errors_eV"]
    assert len(errors["paired"]) == 12
    x = np.array([[row["KL2"], row["KL3"]] for row in errors["paired"].values()])
    result = r["summary"]["paired"]
    assert result["mae_eV"] == pytest.approx(np.mean(abs(x)))
    assert result["max_eV"] == pytest.approx(np.max(abs(x)))
    assert result["split_mae_eV"] == pytest.approx(np.mean(abs(x[:, 1] - x[:, 0])))
    assert result["centroid_mae_eV"] == pytest.approx(np.mean(abs(x @ [1 / 3, 2 / 3])))
    assert r["wins"] == {"C+B": 13, "theory": 16}
    assert result["mae_eV"] < r["summary"]["theory"]["mae_eV"]
    low, high = r["sensitivity"]["independent_direct_range_eV"]
    assert low < 0 < high
    for n in ("Yb", "Hg"):
        assert (
            abs(errors["paired"][n]["centroid"]) < abs(errors["C+B"][n]["centroid"]) / 2
        )
    assert abs(errors["paired"]["Hg"]["splitting"]) > abs(
        errors["C+B"]["Hg"]["splitting"]
    )


@pytest.mark.xfail(
    strict=True, reason="Ca KL3 exceeds the maximum absolute error of Theory"
)
def test_ka_extreme(data):
    s = data["report"]["summary"]
    assert s["paired"]["max_eV"] < s["theory"]["max_eV"]


@pytest.mark.xfail(strict=True, reason="Hg dominates the loss in fine structure")
def test_ka_fine_structure(data):
    s = data["report"]["summary"]
    assert s["paired"]["split_mae_eV"] < s["C+B"]["split_mae_eV"]


def test_independent_signed_pole_reconstruction(data):
    # Static trace and DBSR coincide. Directly use the finite trace *alone*.
    # The two independent sums must not need a second scalar relaxation.
    holes = {tuple(v["job"]): v for v in data["live"]["holes"]}
    for row in data["live"]["neutral"]:
        n = row["job"][0]

        def energy(h, n=n, row=row):
            v = holes[n, h, 120]
            q = v["final"]
            pole = row["state"]["terms"]["1"][h]
            return (
                v["trial"]["dc_Ha"]
                + q["finite_Ha"]
                + sum(q["frozen_terms_Ha"].values())
                + pole["scalar"]
                - pole["particle"]
                - pole["closed"]
                - pole["open_pv"]
            )

        calc = data["report"]["states_eV"][n]["new"]
        for h in ("L2", "L3"):
            value = (energy("K") - energy(h)) * hg.HARTREE_EV
            assert calc["K" + h] == pytest.approx(value, abs=1e-8, rel=0)


def test_k_cancels_and_independent_observations_remain_incompatible(data):
    # For each pair the L interval has the same sign as KL3-KL2.
    d = data["report"]["matched_L_eV"]
    assert len(d) == 8
    assert {k for k, v in d.items() if v["gap"] > 0} == {"Yb-M3", "Hg-M2", "Hg-M3"}
    assert d["Hg-M2"]["gap"] == pytest.approx(43.3)
    assert d["Hg-M4"]["direct"] == pytest.approx(11822.70 - 9897.68)
    k = hg.lines({"K": 20.0, "L2": 2.0, "L3": 1.75})
    assert k["splitting"] == pytest.approx(
        hg.lines({"K": 15.0, "L2": 2.0, "L3": 1.75})["splitting"]
    )


def test_source_and_coverage(data):
    with pytest.raises(ValueError, match="unknown NIST export"):
        hg.import_pairs(lambda n, url: b"unverified")
    altered = deepcopy(data["lm"])
    altered["Yb"]["lines"]["L2M3"]["direct_eV"] += 1
    with pytest.raises(ValueError, match="L panel identity"):
        hg.independent_channels(altered, {}, {})
    with pytest.raises(FileExistsError):
        hg.compute(hg.ARCHIVE)
    with pytest.raises(ValueError, match="stale"):
        hg.report(data | {"solver": {}})


def test_row_identity_gradient_and_trace(data):
    original = next(v for v in data["rows"] if v["job"] == ["Hg", "K", 120])
    prior = hg.compare.read(hg.blind.RAW)["cases"]["Hg"]
    for key, field, value in (
        ("trial", "gradient_Ha", 1e-5),
        ("trial", "occupied_rotations", 0),
        ("final", "static_Ha", 0.0),
        ("initial", "spinor_sha256", "0" * 64),
        ("derivative", "analytic_Ha", [1.0, -1.0]),
    ):
        row = deepcopy(original)
        row[key][field] = value
        with pytest.raises(ValueError):
            hg.check_row(row, prior)
    row = next(v for v in data["rows"] if v["job"] == ["Mg", "L2", 120])
    assert row["trial"]["occupied_rotations"] == 0


def test_timing_rejects_changed_stationary_state(data):
    live = deepcopy(data["live"])
    live["holes"][0]["final"]["frozen_terms_Ha"]["shabaev"] += 0.015
    with pytest.raises(ValueError, match="timed vacancy drift"):
        hg.live_check(live, {}, {tuple(r["job"]): r for r in data["rows"]})
