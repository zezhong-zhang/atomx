"""B can only move the work in time. No new state or numerical tolerance."""

import json
from concurrent.futures import Future
from io import StringIO
from subprocess import CalledProcessError
from time import perf_counter

import numpy as np
import pytest

from docs.branch_physics import ce_overlap as runner
from docs.branch_physics import ce_overlap_clock as clock

HERE = clock.ce_outer.HERE


def archive():
    return json.loads((HERE / "ce_overlap.json").read_bytes())


def test_layout_and_missing_release(monkeypatch, tmp_path):
    cpus = list(range(10, 22))
    assert runner.layout(cpus) == [[10, 11], [12, 13], [14, 15], [16, 17]]
    with pytest.raises(ValueError):
        runner.layout(cpus[:-1] + cpus[:1])
    monkeypatch.setattr(
        runner.sample, "source", lambda: {"affinity": [0, 1], "threads": {"OMP": "1"}}
    )
    (tmp_path / "radial.npz").write_bytes(b"stale")
    for marker in ("", "c" * 64):
        with pytest.raises(RuntimeError, match="gas completion"):
            runner.point(3, tmp_path, StringIO(marker))


def test_release_only_after_success(monkeypatch, tmp_path):
    events = []

    class Child:
        returncode = 0

        def __init__(self, cmd, **kw):
            assert cmd[2] == "0,1" and kw["stdin"] == runner.subprocess.PIPE

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def communicate(self, marker=None):
            events.append(marker)

    monkeypatch.setattr(runner.subprocess, "Popen", Child)
    radial = tmp_path / "radial.npz"
    radial.write_bytes(b"new")
    failed = Future()
    failed.set_exception(RuntimeError("failed GW"))
    with pytest.raises(RuntimeError, match="failed GW"):
        runner.child([0, 1], 1, tmp_path, failed, perf_counter())
    assert events == [None]
    gas = Future()
    gas.set_result(0.1)
    runner.child([0, 1], 1, tmp_path, gas, perf_counter())
    assert events[-1] == clock.sha(radial) + "\n"
    Child.returncode = 1
    with pytest.raises(CalledProcessError):
        runner.child([0, 1], 1, tmp_path, gas, perf_counter())


def test_full_identity_and_ao_residuals():
    d = archive()
    assert d["sha256"] == clock.sha(clock.__file__)
    assert d["schedule"] == runner.source()
    assert d["audit_sha256"] == clock.audit_sources()
    for name, digest in d["source"]["sha256"].items():
        assert clock.sha(clock.ce_outer.ROOT / name) == digest
    oracle = d["oracle"]
    assert (
        d["database_sha256"]
        == oracle["database_sha256"]
        == json.loads((HERE / "ce_df_clock.json").read_bytes())["database_sha256"]
    )
    assert (
        d["control_sha256"]
        == oracle["reference_sha256"]
        == clock.sha(HERE / "ce_joint_light_film.json")
    )
    assert (
        d["resident_source"]
        == runner.ce_df_live.source()
        == oracle["source"]["resident"]
    )
    assert oracle["source"]["ao_sha256"] == clock.sha(clock.ce_df_control.__file__)
    assert oracle["experiment"] == d["position"]
    assert clock.ce_df_clock.residual(oracle["ao"], ao=True) == d["ao_residual"]
    assert len(oracle["signed_error"]) == 5 and max(oracle["signed_error"]) < 1e-9
    ref = d["arms"][0]
    assert d["raw_absolute_ok"]
    for arm in d["arms"]:
        assert len(arm["frame_sha256"]) == len(set(arm["frame_sha256"])) == 5
        assert max(arm["scf_residual_Ha"]) < 1e-10
        np.testing.assert_array_equal(arm["delta_Ha"], np.zeros((5, 4)))
        assert not any(arm["frame_error"].values())
        checks = arm["checks"]
        assert arm["residual"] == clock.ce_df_clock.check_grid(checks, oracle["checks"])
        for key in ("sha256", "basis_id", "packed_bytes"):
            assert checks["df"][key] == oracle["df"][key]
        assert checks["axes"] == oracle["checks"]["axes"]
        assert not arm["raw_failures"]
        assert len(arm["film_condon_295_10um"]["values"]) == 56
        assert np.shape(arm["absorption_cm_1"]) == (8, 2)
        for key in (
            "film_condon_295_10um",
            "film_observed",
            "absorption_cm_1",
            "omega_cm1",
        ):
            assert arm[key] == ref[key]
    oracle["ao"][2][-1]["active_error"][1] = float("nan")
    with pytest.raises(ArithmeticError):
        clock.ce_df_clock.residual(oracle["ao"], ao=True)


def test_unchanged_load_and_pair_gates():
    d = archive()
    rows = [dict(r, shared=r["overlap"]) for r in d["arms"]]
    for r in rows:
        assert len(r["load"]) == 19
        assert len(r["probe_clocks_s"]) == (4 if r["overlap"] else 0)
        assert 0 < r["worker_peaks_KiB"] < 62 * 2**20
        assert 0 < r["checks"]["peak_reserved_bytes"] < 34 * 2**30
    summary = clock.ce_share_clock.ratio(rows)
    for key in ("load_range", "ratio", "load_ok", "pairs"):
        assert d[key] == summary[key]
    assert d["tenfold"] == (summary["tenfold"] and d["raw_absolute_ok"])
    with pytest.raises(ValueError):
        clock.ce_share_clock.ratio(rows[:-1])
    rows[1]["load"][-1] = 16
    assert not clock.ce_share_clock.ratio(rows)["load_ok"]


@pytest.mark.xfail(strict=True, reason="Full SCF, gas and experiment still miss 10x")
def test_complete_speed_target():
    assert archive()["tenfold"]


def test_reject_swapped_displacements_and_old_source():
    cpus = list(range(12))
    sig = runner.source()
    pts = [dict(affinity=cpus[4:])]
    for crew in runner.layout(cpus):
        pts.append(
            dict(
                affinity=crew,
                producer="overlap",
                producer_sha256=clock.sha(runner.__file__),
                seconds_before_scf=0.1,
                through_scf_s=10,
                child_wall_s=12,
                peak_KiB=1024,
            )
        )
    sample = dict(
        source=dict(affinity=cpus),
        schedule=sig,
        resident_source=runner.ce_df_live.source(),
        mode=dict(points=pts),
        optics=dict(
            ion=dict(timing=dict(process_peak_rss_KiB=1024, child_peak_rss_KiB=1024))
        ),
        wall_s=20,
        peak_KiB=[1024, 1024],
    )
    assert clock.schedule(sample, True)["worker_peaks_KiB"] == 9 * 1024
    pts[1], pts[2] = pts[2], pts[1]
    with pytest.raises(ValueError, match="schedule"):
        clock.schedule(sample, True)
    pts[1], pts[2] = pts[2], pts[1]
    pts[2]["producer_sha256"] = "old"
    with pytest.raises(ValueError, match="process"):
        clock.schedule(sample, True)
