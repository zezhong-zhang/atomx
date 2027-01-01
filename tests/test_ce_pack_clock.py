"""The full signed electronic checks are distinct from the final observable gate."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from atomx.constants import HARTREE_CM1
from docs.branch_physics import ce_pack_clock as clock

HERE = clock.ce_outer.HERE


def archive():
    return json.loads((HERE / "ce_pack_clock.json").read_bytes())


def test_replay_sources_and_signed_stencils():
    d = archive()
    assert d["sha256"] == clock.sha(clock.__file__)
    assert d["replay_source"] == clock.ce_pack_oracle.ce_pack_run.source()
    assert clock.ce_pack_oracle.matches(d["resident_source"])
    assert not clock.ce_pack_oracle.matches(dict(d["resident_source"], extra="changed"))
    assert d["control_sha256"] == clock.sha(HERE / "ce_joint_light_film.json")
    for name, digest in d["source"]["sha256"].items():
        assert clock.sha(clock.ce_outer.ROOT / name) == digest
    assert (
        d["database_sha256"]
        == json.loads((HERE / "ce_sideband.json").read_bytes())["database_sha256"]
    )
    ref = d["arms"][0]
    for i, arm in enumerate(d["arms"]):
        assert len(set(arm["frame_sha256"])) == 5
        assert max(arm["scf_residual_Ha"]) < 1e-10
        assert (
            np.shape(arm["delta_Ha"]) == (5, 4)
            and np.max(np.abs(arm["delta_Ha"])) < 1e-10
        )
        assert max(arm["frame_error"].values()) < 1e-10
        assert arm["reference_error"]["tensors"] < 1e-9
        assert arm["residual"] == clock.ce_df_clock.check_grid(
            arm["checks"], ref["checks"]
        )
        assert arm["checks"]["sizes"] == [10416] * 4
        assert arm["film_observed"] == ref["film_observed"]
        assert len(arm["film_condon_295_10um"]["values"]) == 56
        assert np.shape(arm["absorption_cm_1"]) == (8, 2)
        s = arm["sensitivity"]
        e, em, ep = s["potential_Ha"][:3]
        k = (em + ep - 2 * e) * HARTREE_CM1 / s["step_bohr"] ** 2
        assert k == pytest.approx(s["force_cm1_bohr2"], rel=1e-14)
        assert np.sqrt(k * HARTREE_CM1 / s["mass_me"]) == pytest.approx(
            arm["omega_cm1"], rel=1e-14
        )
        np.testing.assert_allclose(
            s["native_error_cm_1"],
            np.max(np.abs(np.subtract(arm["absorption_cm_1"], ref["absorption_cm_1"]))),
            rtol=0,
            atol=1e-13,
        )
        assert len(arm["load"]) == (10 if arm["shared"] else 19)
        if i in (1, 2):
            p = arm["profile"]
            assert p["saved_values"] == 4 * 1606 * 15051
            assert set(p["stages"]) == {"ghost", "clamp", "relax"}
            for stage in p["stages"].values():
                assert stage["widths"][0] == 5 and min(stage["widths"]) > 0
            assert max(p["factor_peak"], p["transform_peak"]) < 34 * 2**30
    assert len(set(r["raw_sha256"] for r in d["arms"])) == 4
    r = clock.ce_share_clock.ratio(d["arms"])
    for k in ("load_ok", "load_range", "ratio", "pairs"):
        assert d[k] == r[k]
    assert d["raw_absolute_ok"] == (not any(a["raw_failures"] for a in d["arms"]))
    assert d["tenfold"] == (r["tenfold"] and d["raw_absolute_ok"])


def test_ao_reference_and_missing_equation_guards():
    data = archive()
    oracle = data["oracle"]
    digest = data["arms"][1]["raw_sha256"]
    parent = {"oracle_sha256": oracle["payload_sha256"]}
    assert clock.validate_oracle(oracle, parent, digest) == data["control"]
    for mutation in ("empty", "nan", "term", "wrong"):
        bad = copy.deepcopy(oracle)
        if mutation == "empty":
            bad["ao"][1].pop()
        elif mutation == "nan":
            bad["ground"]["0"]["ghost"][1] = np.nan
        elif mutation == "term":
            bad["ao"][2][-1]["active_error"][0] = 1e-6
        else:
            bad["parent_sha256"] = "wrong"
        with pytest.raises((ArithmeticError, ValueError)):
            clock.validate_oracle(bad, parent, digest)


@pytest.mark.xfail(
    strict=True,
    reason="Finite-difference curvature changes the thermal absorption above the original absolute gate",
)
def test_matched_final_spectrum():
    d = archive()
    a = d["arms"][0]
    for r in d["arms"][1:]:
        np.testing.assert_allclose(
            r["absorption_cm_1"], a["absorption_cm_1"], rtol=0, atol=1e-10
        )
        np.testing.assert_allclose(
            r["film_condon_295_10um"]["values"],
            a["film_condon_295_10um"]["values"],
            rtol=0,
            atol=1e-10,
        )
    assert d["raw_absolute_ok"]


@pytest.mark.xfail(strict=True, reason="No tenfold complete-run gain on both orders")
def test_matched_wall_time():
    d = archive()
    assert min(d["pairs"]) >= 10 and d["tenfold"]
