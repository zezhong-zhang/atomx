"""Single-element Kα latency. Split complete 2p1h pairs, preserve reduction order."""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import resource
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from atomx.methods import transverse_poles as tp
from docs.nist_causal import hg_pair as hg
from docs.nist_causal import magnetic as mag

LABELS = tuple(mag.fast.LABELS)
SIGNS = (0, 1, -1)
NWORK = 4
HERE = Path(__file__).resolve().parent


def partition(shells, stacks, nworkers):
    """Balance by the number of radial products, including both orientations."""
    if nworkers < 1 or not set(LABELS) <= shells.keys() or not stacks:
        raise ValueError("worker count or shell coverage")
    cp, cc = tp.pp._schedule(LABELS, shells, stacks)
    bp, bc = tp._schedule(LABELS, shells, stacks)
    last = {key: h for h, keys in cc.items() for key in keys}
    for h, keys in bc.items():
        for key in keys:
            last[key] = max(last.get(key, 0), h)
    close = {}
    for key, h in last.items():
        close.setdefault(h, []).append(key)
    cost = Counter()
    for tasks in cp.values():
        for pair, jobs in tasks.items():
            cost[pair] += sum(map(len, jobs.values()))
    for h, tasks in bp.items():
        for (a, b), jobs in tasks.items():
            cost[a, b] += sum(
                len(tp._weights(shells[a].k, shells[b].k, r, s)[h]) for r, s in jobs
            )
    bins = [set() for _ in range(nworkers)]
    load = [0] * nworkers
    for pair, weight in cost.most_common():
        i = min(range(nworkers), key=load.__getitem__)
        bins[i].add(pair)
        load[i] += weight

    def subset(plan, owned):
        return {
            h: {pair: v for pair, v in tasks.items() if pair in owned}
            for h, tasks in plan.items()
            if owned.intersection(tasks)
        }

    order = [key for h in sorted(close) for key in close[h]]
    jobs = []
    for i, owned in enumerate(bins):
        ends = {
            h: [key for key in keys if key[:2] in owned] for h, keys in close.items()
        }
        jobs.append((subset(cp, owned), subset(bp, owned), ends, LABELS[i::nworkers]))
    return jobs, order


def shard(ws, shells, stacks, job):
    """Retain each scalar contribution, never materialize interprocess radial tables."""
    cp, bp, close, labels = job
    cache = tp.pp.ProjectionCache(ws)
    banks = lru_cache(maxsize=None)(lambda h: tp._ordered(cache, h))
    columns = {
        r: np.ascontiguousarray(np.vstack((p, q))) for r, (p, q, _) in stacks.items()
    }
    scalar, tables, magnetic = {}, {}, {}
    for h in sorted(cp.keys() | bp.keys()):
        if h in cp:
            for key, t in tp.pp._rank_tables(cp[h], shells, columns, h, cache):
                a, b, c, d = key
                tp._add(
                    tables.setdefault(key, {}),
                    h,
                    tp._coulomb(shells[a].k, shells[b].k, c, d, h) * t,
                )
        if h in bp:
            for key, k, t in tp._transforms(bp[h], shells, columns, h, banks(h)):
                tp._add(magnetic.setdefault(key, {}), k, t)
        for pair in close.get(h, ()):
            a, b, r, s = pair
            keys = [pair] if a == b or r == s else [pair, (a, b, s, r)]
            parts = {key: (tables.pop(key, {}), magnetic.pop(key, {})) for key in keys}
            sums = scalar[pair] = {}
            for sign in SIGNS:
                values = {name: 0.0 for name in LABELS if name in (a, b)}
                both = {key: tp._mix(*v, sign) for key, v in parts.items()}
                tp._finish(values, shells, stacks, both, pair)
                sums[sign] = values
    if tables or magnetic:
        raise ArithmeticError("unconsumed radial table")
    terms = {}
    occupied = list(shells.values())
    for name in labels:
        i = list(shells).index(name)
        t = tp._hole_tables(shells[name], occupied, stacks, cache, banks)
        terms[name] = {s: tp._holes(i, occupied, stacks, *t, s) for s in SIGNS}
    banks.cache_clear()
    return scalar, terms


def combine(results, order):
    scalar, terms = {}, {}
    for parts, holes in results:
        if scalar.keys() & parts.keys() or terms.keys() & holes.keys():
            raise ArithmeticError("duplicate contribution")
        scalar.update(parts)
        terms.update(holes)
    if (
        set(order) != scalar.keys()
        or len(order) != len(scalar)
        or terms.keys() != set(LABELS)
    ):
        raise ArithmeticError("incomplete contribution")
    sums = {s: dict.fromkeys(LABELS, 0.0) for s in SIGNS}
    for key in order:
        for s in SIGNS:
            row = scalar[key][s]
            if set(row) != set(LABELS).intersection(key[:2]):
                raise ArithmeticError("incomplete label")
            for name, v in row.items():
                sums[s][name] += v
    out = {}
    for sign, values in sums.items():
        out[sign] = {}
        for name in LABELS:
            args = (values[name], *terms[name][sign])
            if not np.isfinite(args).all():
                raise ArithmeticError("nonfinite pole")
            out[sign][name] = tp.cp.se.Pole(*args)
    return out


def prepare(name):
    start = time.perf_counter()
    r = mag.solve(name, 200)
    stamp = time.perf_counter()
    cache = tp.pp.ProjectionCache(r._bsp_data)
    shells, stacks, gram = tp.pp.virtual_basis(r, 11, cache)
    row = dict(
        spinor=mag.fast.previous.breit.spinor_hash(r.orbitals_by_subshell()),
        nucleus=r.solver_diagnostics["_nuclear_profile"],
        residual=r.residual,
        update=r.solver_diagnostics["undamped_orbital_update_norm"],
        equation=r.solver_diagnostics["relative_equation_residual"],
        energy_Ha=r.total_energy,
        gram=gram,
        counts={str(k): len(v[2]) for k, v in stacks.items()},
        scf_s=stamp - start,
        basis_s=time.perf_counter() - stamp,
    )
    cache.release_shared_banks()
    return row, dict(r._bsp_data), shells, stacks


def solve(pool, name, split):
    if split:
        job = pool.submit(prepare, name)
    else:
        job = pool.submit(mag.compute, (name, 200, 11))
    holes = {h: pool.submit(hg.worker, (name, h, 120)) for h in hg.HOLES}
    if split:
        row, ws, shells, stacks = job.result()
        start = time.perf_counter()
        tasks, order = partition(shells, stacks, NWORK)
        parts = [pool.submit(shard, ws, shells, stacks, t) for t in tasks]
        poles = combine([p.result() for p in parts], order)
        row["terms"] = {
            str(s): {h: asdict(v[label]) for h, label in mag.run.kl.LABELS.items()}
            for s, v in poles.items()
        }
        row["diagram_s"] = time.perf_counter() - start + row.pop("basis_s")
    else:
        row = job.result()
    states = {h: t.result() for h, t in holes.items()}
    return row, states, hg.rebuild(states, row)


# Data protocol
ORDER = ("A1", "B1", "B2", "A2")
LIMIT = 16
ELEMENT = "Hg"


def identity():
    return {
        "baseline": hg.xes.digest(hg.ARCHIVE),
        "solver": hg.solver_identity(),
        "runner": hg.xes.digest(Path(__file__)),
    }


def snapshot(parent, holes):
    def physical(x):
        return {
            k: v
            for k, v in x.items()
            if k not in ("cpu_s", "wall_s", "peak_KiB", "scf_s", "diagram_s")
        }

    obj = dict(
        parent=physical(parent), holes={h: physical(row) for h, row in holes.items()}
    )
    b = json.dumps(obj, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(b).hexdigest()


def run(tag, path):
    if len(os.sched_getaffinity(0)) != NWORK or any(
        os.environ.get(k) != "1"
        for k in (
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMBA_NUM_THREADS",
            "OMP_NUM_THREADS",
        )
    ):
        raise ValueError("threads or CPU set")
    start = time.perf_counter()
    with ProcessPoolExecutor(NWORK, mp_context=mp.get_context("spawn")) as pool:
        r, states, t = solve(pool, ELEMENT, tag.startswith("B"))
    elapsed = time.perf_counter() - start
    usage = [
        resource.getrusage(x) for x in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)
    ]
    data = dict(
        tag=tag,
        affinity=sorted(os.sched_getaffinity(0)),
        workers=NWORK,
        pipeline_s=elapsed,
        cpu_s=sum(x.ru_utime + x.ru_stime for x in usage),
        parent_peak_KiB=usage[0].ru_maxrss,
        child_peak_KiB=usage[1].ru_maxrss,
        scf_s=r["scf_s"],
        diagram_s=r["diagram_s"],
        states_sha256=snapshot(r, states),
        lines=t["new"],
    )
    with path.open("x") as stream:
        json.dump(data, stream, allow_nan=False)


def collect(path, verify):
    import subprocess
    import sys
    import tempfile

    if path.exists():
        raise FileExistsError(path)
    before = identity()
    runs = []
    for tag in ("B",) if verify else ORDER:
        load = [os.getloadavg()[0]]
        if not verify and load[0] >= LIMIT:
            if runs:
                hg.write(path, dict(identity=before, runs=runs, stopped="load"))
            raise RuntimeError("guard on entry")
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "output.json"
            start = time.perf_counter()
            cmd = [
                sys.executable,
                "-m",
                "docs.nist_causal.ka_fast",
                str(out),
                "--worker",
                tag,
            ]
            with subprocess.Popen(cmd) as proc:
                while proc.poll() is None:
                    try:
                        proc.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        load.append(os.getloadavg()[0])
                if proc.returncode:
                    raise RuntimeError("calculation failed")
            wall = time.perf_counter() - start
            load.append(os.getloadavg()[0])
            data = json.loads(out.read_bytes())
            if data["tag"] != tag or identity() != before:
                raise ValueError("changed worker")
            runs.append(data | dict(load=load, wall_s=wall))
            if not verify and max(load) >= LIMIT and tag != ORDER[-1]:
                hg.write(path, dict(identity=before, runs=runs, stopped="load"))
                raise RuntimeError("load guard after run")
    result = dict(identity=before, runs=runs)
    result["report"] = summary(result)
    hg.write(path, result)


def summary(data):
    if data["identity"] != identity():
        raise ValueError("changed source")
    d = json.loads(hg.ARCHIVE.read_bytes())
    ref = hg.replay(d)
    r = next(v["state"] for v in d["live"]["neutral"] if v["job"][0] == ELEMENT)
    states = {v["job"][1]: v for v in d["live"]["holes"] if v["job"][0] == ELEMENT}
    target = snapshot(r, states)
    result = hg.rebuild(states, r)["new"]
    rows = data["runs"]
    tags = tuple(v["tag"] for v in rows)
    if tags not in (ORDER, ("B",)):
        raise ValueError("schedule")
    for v in rows:
        if v["states_sha256"] != target or v["lines"] != result:
            raise ValueError("physical data drift")
        if not (
            len(v["load"]) >= 2
            and all(0 <= x < np.inf for x in v["load"])
            and 0
            < v["scf_s"] + v["diagram_s"]
            <= v["pipeline_s"]
            <= v["wall_s"]
            < np.inf
            and min(v["scf_s"], v["diagram_s"]) > 0
            and 0 < v["cpu_s"] < np.inf
            and v["affinity"] == rows[0]["affinity"]
            and len(set(v["affinity"])) == len(v["affinity"]) == v["workers"] == NWORK
            and min(v["parent_peak_KiB"], v["child_peak_KiB"]) > 0
            and v["parent_peak_KiB"] + NWORK * v["child_peak_KiB"] < 14 * 1024**2
        ):
            raise ValueError("invalid timing")
    load = max(max(v["load"]) for v in rows)
    controlled = tags == ORDER and load < LIMIT
    speed = cpu = None
    if controlled:
        a, b, c, d = rows
        speed = [a["wall_s"] / b["wall_s"], d["wall_s"] / c["wall_s"]]
        cpu = (b["cpu_s"] + c["cpu_s"]) / (a["cpu_s"] + d["cpu_s"])
    return dict(
        atom=ELEMENT,
        lines_eV=result,
        signed_eV=ref["errors_eV"]["paired"][ELEMENT],
        peak_load=load,
        controlled=controlled,
        speed=speed,
        cpu_ratio=cpu,
        tenfold=controlled and min(speed) >= 10,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path, nargs="?", default=HERE / "ka_fast.json")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--worker", choices=(*ORDER, "B"))
    mode.add_argument("--time", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.worker:
        run(args.worker, args.path)
    else:
        if args.verify or args.time:
            collect(args.path, args.verify)
        data = json.loads(args.path.read_bytes())
        if data["report"] != summary(data):
            raise ValueError("changed report")
        print(data["report"])
