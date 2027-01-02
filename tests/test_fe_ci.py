"""Signed matrix and optical checks for n<=4 Fe XVII."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from docs.spectra_strategy import fe_ci as c
from docs.spectra_strategy import fe_native as native


def archive():
    return json.loads(Path(c.__file__).with_suffix(".json").read_bytes())


def test_sign_gauge_identifies_cycle_error_despite_equal_magnitudes():
    a = np.array([[2.0, 4, 3], [4, 7, -2], [3, -2, 9]])
    b = a.copy()
    b[1] *= -1
    b[:, 1] *= -1
    x = c.gauge(a, b)
    assert x["max_Ha"] == 0 and x["sign_changes"] == 1
    b[2, 1] = b[1, 2] = -b[2, 1]
    np.testing.assert_array_equal(abs(a), abs(b))
    assert c.gauge(a, b)["offdiagonal_Ha"] == 4
    with pytest.raises(ValueError, match="phase tree"):
        c.gauge(np.eye(3), a)
    b[0, 1] = 0
    with pytest.raises(ValueError, match="symmetric"):
        c.gauge(a, b)
    with pytest.raises(ValueError, match="dimensions"):
        c.maximum(np.ones((2, 1)), np.ones(2))


@pytest.mark.parametrize(
    "line,error",
    [
        ("H -1 0 1", "invalid integral label"),
        ("R 1 1 1 16 0 1", "invalid integral label"),
        ("H 0 1 1", "kappa mismatch"),
        ("H 0 0 nan", "finite real"),
        ("H 0 0 1", "incomplete"),
    ],
)
def test_integral_identity_and_domain(tmp_path, line, error):
    p = tmp_path / "values"
    p.write_text(line)
    with pytest.raises(ValueError, match="changed"):
        c.table(p, "bad", "test")
    with pytest.raises(ValueError, match=error):
        c.table(p, c.sha(p), "test")


def test_unassigned_subshell_parent_and_wrong_occupation():
    rows = np.array([[[1, -1, 2, 2, 2, 0, 0]]])
    with pytest.raises(ValueError, match="parentage"):
        c.signatures(rows, 2, [])
    rows[0, 0, 3:5] = 0
    with pytest.raises(ValueError, match="multiplicities"):
        c.signatures(rows, 0, [])


def test_orthogonalization_preserves_occupied_in_nonuniform_metric():
    weights = np.linspace(0.4, 1.6, 12)
    q, _ = np.linalg.qr(np.random.default_rng(49).normal(size=(24, 16)))
    waves = q.T.reshape(16, 2, 12) / np.sqrt(weights)
    base = dict(zip(c.ORBITALS, waves, strict=True))
    excited = dict(base)
    excited[(3, -1)] = base[(3, -1)] + 0.25 * base[(1, -1)]
    out, metric = c.orthogonal_complement(base, excited, weights)
    assert metric["max_projection"] == pytest.approx(0.25)
    for key in c.ORBITALS:
        np.testing.assert_allclose(out[key], base[key], atol=2e-14, rtol=0)
    excited[(3, -1)] = base[(1, -1)]
    with pytest.raises(ValueError, match="rank-deficient"):
        c.orthogonal_complement(base, excited, weights)


def check_optical(case):
    lines = c.ref.select(case["lines"], 4, False)
    assert [r["upper"] for r in lines] == case["selected"]
    assert c.sd.score(lines) == case["score"]
    for r in case["lines"]:
        a, b = [np.sum(r[k]) for k in ("length", "velocity")]
        assert a == pytest.approx(r["amplitude"], abs=1e-14)
        assert (b / a) ** 2 == pytest.approx(r["velocity_over_length"], rel=1e-12)
    f = np.array([r["f"] * r["velocity_over_length"] for r in lines])
    assert f[3] / f[2] == pytest.approx(case["ratio_v"], rel=1e-12)
    return f


def test_replay_signed_spectra_two_caches_both_gauges():
    d = archive()
    original = json.loads((c.sd.HERE / "fe_balance.json").read_bytes())
    assert d["labels"] == list(c.ref.IDS)
    assert d["experimental_eV"] == list(c.ref.EXP)
    assert d["threshold_Ha"] == c.TOL == 1e-11
    assert d["fac"]["length"] == c.sd.score(c.fe.fac_lines("dc", original["fac"]["dc"]))
    assert set(d["cases"]) == {"default", "noyk"}
    for name, row in d["cases"].items():
        fv = check_optical(row)
        assert row["live_table"] != row["late_table"]
        assert row["gap_error_Ha"] <= c.TOL
        assert [b["dim"] for b in row["blocks"]] == [238, 554]
        for block in row["blocks"]:
            assert block["passed"]
            assert block["matrix"]["max_Ha"] <= c.TOL
            assert block["matrix"]["weakest_edge_Ha"] > 0.12
            assert block["matrix"]["raw_max_Ha"] > 1
            assert max(block["roots"].values()) <= c.TOL < block["late_max_Ha"]
        if name == "default":
            for key, values in (("length", row["score"]["f"]), ("velocity", fv)):
                np.testing.assert_allclose(
                    values, d["fac"][key]["f"], rtol=3e-5, atol=0
                )
            assert row["score"]["mae"] == pytest.approx(1.08430328)


def test_four_field_combinations_with_transferred_metric():
    d = archive()
    small, large = (d["grid"][n]["models"] for n in ("4000", "8000"))
    for k in ("AA", "AF", "FA", "FF"):
        for item in (small[k], large[k]):
            check_optical(item)
            assert item["metric"]["min_virtual_gram"] > 0.999
        np.testing.assert_allclose(
            small[k]["score"]["signed"], large[k]["score"]["signed"], rtol=0, atol=1e-9
        )
    for k, baseline, atol in (
        ("AA", d["atomx"], 0.00051),
        ("FF", d["cases"]["default"], 0.00014),
    ):
        np.testing.assert_allclose(
            large[k]["score"]["signed"], baseline["score"]["signed"], rtol=0, atol=atol
        )
    m = {k: v["score"]["mae"] for k, v in large.items()}
    assert m["AA"] - m["FA"] == pytest.approx(0.440032, abs=1e-6)
    assert m["AA"] - m["AF"] == pytest.approx(0.162555, abs=1e-6)


@pytest.mark.parametrize("name", ["default", "noyk"])
def test_full_live_ci(name):
    directory = os.environ.get("ATOMX_FE_CI_SNAPSHOTS")
    if not directory:
        pytest.skip("set ATOMX_FE_CI_SNAPSHOTS to the paired native exports")
    p = Path(directory) / name
    snapshot = native.load(p / "ci.npz", disable_yk=name == "noyk")
    expected = native.SNAPSHOTS[name == "noyk"]
    live = c.table(p / "lib/values", expected.values, native.RAW)
    late = c.table(p / "lib/values_post", expected.values_post, native.RAW)
    row = archive()["cases"][name]
    assert (live.digest, late.digest) == (row["live_table"], row["late_table"])
    space = c.fe.space("dc")
    for j, sym in enumerate(c.SYM):
        sig = [c.csf_signature(x) for x in space if (x.total_J2, x.parity) == sym]
        _, block = c.compare(snapshot, sig, live, late, j)
        assert block["passed"] and block["late_max_Ha"] > c.TOL
        assert (
            block["matrix"]["sign_changes"]
            == row["blocks"][j]["matrix"]["sign_changes"]
        )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Common DC integrals miss experiment and the published FAC-MBPT target",
)
def test_experimental_joint_goal():
    row = archive()["cases"]["default"]
    s = row["score"]
    target = c.ref.deviations(c.ref.MBPT)
    assert (
        s["mae"] < target["mae"]
        and max(map(abs, s["splittings"])) < max(map(abs, target["splittings"]))
        and max(abs(r - 3.51) for r in (s["ratio"], row["ratio_v"])) <= 0.04
    )
