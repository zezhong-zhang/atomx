"""Deterministic reconstruction after occupied-pair partitioning."""

import json

import numpy as np
import pytest

from atomx.numerics.bspline.basis import prepare_bspline_data
from atomx.numerics.bspline.knots import make_knots
from docs.nist_causal import ka_fast as k


def test_direct_exchange_and_interference():
    n, order = 22, 5
    ws = prepare_bspline_data(
        make_knots(n, order, 0.01, 10.0), n, order, kinetic_balance=False
    )
    rng = np.random.default_rng(429)
    shells = {
        a: k.tp.cp.se._Shell(rng.normal(size=n), rng.normal(size=n), j, -1.0)
        for a, j in zip((*k.LABELS, "more"), (-1, 1, -2, -1), strict=True)
    }
    stacks = {
        r: (rng.normal(size=(n, m)), rng.normal(size=(n, m)), np.arange(m) + 1.0)
        for r, m in ((-1, 3), (1, 4), (-2, 5), (2, 2))
    }
    cache = k.tp.pp.ProjectionCache(ws)

    def banks(h):
        return k.tp._ordered(cache, h)

    reference = k.tp._particles(k.LABELS, shells, stacks, cache, banks)
    jobs, order = k.partition(shells, stacks, k.NWORK)
    parts = [k.shard(ws, shells, stacks, j) for j in reversed(jobs)]
    got = k.combine(parts, order)
    for sign in k.SIGNS:
        assert {h: v.particle for h, v in got[sign].items()} == reference[sign]
    assert reference[-1] != reference[1]
    with pytest.raises(ArithmeticError, match="duplicate"):
        k.combine(parts + parts, order)
    with pytest.raises(ArithmeticError, match="incomplete"):
        k.combine(parts[:-1], order)
    with pytest.raises(ValueError, match="worker"):
        k.partition(shells, stacks, 0)


def record():
    return json.loads((k.HERE / "ka_fast.json").read_bytes())


def test_live_matches_prior_hg():
    data = record()
    out = k.summary(data)
    assert out == data["report"]
    assert out["signed_eV"]["KL2"] == pytest.approx(-0.8867568069)
    assert out["signed_eV"]["KL3"] == pytest.approx(0.0054747159)
    assert all(x["lines"] == out["lines_eV"] for x in data["runs"])
    if not out["controlled"]:
        assert out["speed"] is None and out["cpu_ratio"] is None
        assert not out["tenfold"]


def test_no_speed_under_load_or_partial_schedule():
    d = record()
    seed = d["runs"][0]
    d["runs"] = [seed | dict(tag=tag, load=[0.0, k.LIMIT]) for tag in k.ORDER]
    assert k.summary(d)["speed"] is None
    d["runs"].pop()
    with pytest.raises(ValueError, match="schedule"):
        k.summary(d)


def test_snapshot_ignores_only_performance():
    r = json.loads(k.hg.ARCHIVE.read_bytes())["live"]
    parent = r["neutral"][0]["state"]
    h = {v["job"][1]: v for v in r["holes"] if v["job"][0] == "Hg"}
    ref = k.snapshot(parent, h)
    h["K"]["peak_KiB"] += 1
    assert k.snapshot(parent, h) == ref
    h["K"]["derivative"]["analytic_Ha"][0] += 1e-12
    assert k.snapshot(parent, h) != ref


@pytest.mark.parametrize(
    "key,value,match",
    [
        ("states_sha256", "wrong", "physical"),
        ("lines", {}, "physical"),
        ("affinity", [0, 0, 2, 3], "timing"),
        ("workers", 3, "timing"),
        ("pipeline_s", 0.0, "timing"),
        ("cpu_s", float("nan"), "timing"),
    ],
)
def test_mismatch(key, value, match):
    d = record()
    d["runs"][0][key] = value
    with pytest.raises(ValueError, match=match):
        k.summary(d)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="No controlled tenfold cold latency reduction demonstrated",
)
def test_tenfold():
    assert k.summary(record())["tenfold"]


def test_hg_balance_by_exact_occupied_pairs():
    from types import SimpleNamespace

    z, _, config = k.hg.PANEL["Hg"]
    shells = {
        s.label: SimpleNamespace(k=s.kappa) for s in k.hg.run.kl.ke._parent(z, config)
    }
    stacks = dict.fromkeys([-1] + [j for l in range(1, 12) for j in (l, -l - 1)])
    jobs, order = k.partition(shells, stacks, k.NWORK)
    assert len(order) == len(set(order)) == 3695
    counts = []
    for cp, bp, close, _ in jobs:
        owned = {key[:2] for keys in close.values() for key in keys}
        c = sum(
            sum(a != b or r <= s for r, peers in rows.items() for s in peers)
            for tasks in cp.values()
            for (a, b), rows in tasks.items()
        )
        b = sum(
            sum(len(k.tp._weights(shells[a].k, shells[b].k, r, s)[h]) for r, s in jobs)
            for h, tasks in bp.items()
            for (a, b), jobs in tasks.items()
        )
        counts.append((len(owned), c, b))
    assert counts == [
        (16, 1537, 4502),
        (16, 1515, 4431),
        (16, 1531, 4482),
        (15, 1506, 4413),
    ]
