"""Frozen charged 2h1p propagation in the fixed positive V^N complement."""

import argparse
import hashlib
import os
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
from scipy import linalg

from atomx.constants import HARTREE_EV as EV
from atomx.methods import neutral_df
from atomx.methods import transverse_poles as tp
from atomx.properties.transitions import ionic_response as ion
from docs.nist_causal import hg_pair as hp
from docs.nist_causal import mag_score, magnetic

ARCHIVE = Path(__file__).with_suffix(".json")
LABELS = hp.run.kl.LABELS
MODES = ("free", "resolved", "threshold", "direct", "ion")
GRIDS = (200, 160)


def identity():
    return (
        {
            "ka_worker": hashlib.sha256(
                Path(__file__).read_bytes().split(b"\n# Replay", 1)[0]
            ).hexdigest()
        }
        | hp.solver_identity()
        | {
            str(f.relative_to(hp.xes.ROOT)): hp.xes.digest(f)
            for f in (
                Path(ion.__file__),
                Path(neutral_df.__file__),
                Path(hp.__file__),
                hp.ARCHIVE,
                mag_score.OUT,
            )
        }
    )


def field_change(a, k, r, cache):
    """Remove one electron of shell a, including all nonlocal exchange blocks."""
    p, q, _ = r
    u = np.vstack([p, q])
    t, s = tp.cp._potential(a, a, 0, cache)
    d = -p.T @ t @ p - q.T @ s @ q
    direct = d.copy()
    mb = tp.cp.mbpt
    for rank in mb._allowed_k_range(k, a.k):
        w = mb.exchange_lambda(k, a.k, rank) / (4 * abs(k * a.k))
        if w:
            pp, qq, pq, qp = mb.build_slater_rk_bilinear(
                a.p, a.q, a.p, a.q, cache.bsp_data, rank, cache=cache, factored=True
            )
            d += w * (u.T @ np.block([[pp, pq], [qp, qq]]) @ u)
    if not np.max(abs(d - d.T)) < 1.0e-9:
        raise ArithmeticError("asymmetric projected field")
    return (direct + direct.T) / 2, (d + d.T) / 2


def pair_energy(b, c, same, cache):
    """Coulomb repulsion resolved in allowed coupled J sectors, in Hartree."""

    def potential(a, d, k):
        p, q = tp.cp._potential(a, d, k, cache)
        return c.p @ p @ b.p + c.q @ q @ b.q

    def direct(k):
        p, q = tp.cp._potential(b, b, k, cache)
        return c.p @ p @ c.p + c.q @ q @ c.q

    ranks = ion.mb._allowed_k_range
    v = ion.pair_elements(
        b.k,
        c.k,
        b.k,
        c.k,
        {k: direct(k) for k in ranks(b.k, b.k) if k in ranks(c.k, c.k)},
        {k: potential(b, c, k) for k in ranks(b.k, c.k)},
        same,
        same,
    )
    if not v or not all(np.isfinite(x) and x > 0 for x in v.values()):
        raise ArithmeticError("attractive hole pair")
    return v


def sources(b, c, h, k, d, x, same, scalar):
    """External shell first where applicable. q is J-independent in this order."""
    rows = [(j, y) for j, y in tp._rows(b, c, h, k, d, x) if not same or not j % 4]
    j2 = [j for j, _ in rows]
    w = np.array([j + 1 for j in j2], float)
    v = np.stack([y for _, y in rows])
    if scalar:
        if b != h or c != k:
            raise ValueError("trace requires the external donor first")
        v -= w @ v / w.sum()
    return j2, np.sqrt(w[:, None] / (2 * abs(h) * (1 + same))) * v


def kernel(e, w, t):
    """Return electron pole and width. Preserve the positive box PV convention."""
    if not np.isfinite(t) or t == 0:
        raise ValueError("zero or nonfinite threshold")
    pos = e > 0
    if t > 0:
        pv, width = tp.cp.se.box_pv(e[pos], w[pos], t)
        use = ~pos
    else:
        pv = width = 0.0
        use = slice(None)
    if np.any(abs(e[use] - t) < 1e-10):
        raise ArithmeticError("bound pole at release energy")
    return np.array([pv + np.sum(w[use] / (e[use] - t)), width])


def compute(job):
    name, ns = job
    start = time.perf_counter()
    cpu = time.process_time()
    r = magnetic.solve(name, ns)
    spin = magnetic.fast.previous.breit.spinor_hash(r.orbitals_by_subshell())
    cache = tp.pp.ProjectionCache(r._bsp_data)
    parent, stacks, gram = tp.pp.virtual_basis(r, 11, cache)
    shells = list(parent.values())
    banks = lru_cache(None)(lambda rank: tp._ordered(cache, rank))
    tables = {
        h: tp._hole_tables(parent[label], shells, stacks, cache, banks)
        for h, label in LABELS.items()
    }
    banks.cache_clear()
    source_s = time.perf_counter() - start
    stats = dict(
        gram=gram,
        trace_error=0.0,
        field_error=0.0,
        residual=0.0,
        closure=0.0,
        blocks=0,
        channels=0,
        changed=0,
        min_positive_Ha=np.inf,
    )
    totals = {h: {m: np.zeros((2, 2)) for m in MODES} for h in LABELS}
    pairs = list(combinations_with_replacement(range(len(shells)), 2))
    repulsion = {
        (i, j): pair_energy(shells[i], shells[j], i == j, cache) for i, j in pairs
    }
    for k, (p, q, e) in stacks.items():
        plan = {}
        for h, label in LABELS.items():
            index = list(parent).index(label)
            hole = shells[index]
            a, b = tables[h]
            for pair in pairs:
                i, j = pair
                if j == index:
                    i, j = j, i

                def amplitudes(u, v, a=a, b=b, k=k):
                    return tp._mix(a.get((u, v, k), {}), b.get((u, v, k), {}), 1)

                d, x = amplitudes(i, j), amplitudes(j, i)
                if not d and not x:
                    continue
                u, v = shells[i], shells[j]
                args = (u.k, v.k, hole.k, k, d, x, i == j)
                w, tr = tp._channel(*args)
                if not np.any(w):
                    continue
                scalar = i == index and v.k == k
                j2, src = sources(*args, scalar)
                if scalar:
                    w = w - tr
                err = np.max(abs(w - np.sum(src**2, axis=0)))
                stats["trace_error"] = max(stats["trace_error"], err)
                t = u.e + v.e - hole.e
                totals[h]["free"][int(t > 0)] += kernel(e, np.sum(src**2, axis=0), t)
                plan.setdefault(pair, []).append((h, t, j2, src))
        if not plan:
            continue
        local, fields = zip(
            *(field_change(a, k, stacks[k], cache) for a in shells), strict=True
        )
        zero = neutral_df.build_dirac_matrices(
            ns, k, r.Z, r._bsp_data, r._nuclear_potential
        )[0]
        y = np.vstack((p, q))
        recovered = y.T @ zero @ y - sum(
            2 * abs(a.k) * d for a, d in zip(shells, fields, strict=True)
        )
        defect = np.max(abs(recovered - np.diag(e)) / (1 + abs(e[:, None]) + abs(e)))
        stats["field_error"] = max(stats["field_error"], defect)
        for (i, j), items in plan.items():
            stats["blocks"] += 1
            for h, t, j2, src in items:
                for jj, v in zip(j2, src, strict=True):
                    target = t - repulsion[i, j][jj]
                    stats["channels"] += 1
                    stats["changed"] += int(t > 0 >= target)
                    if target > 0:
                        stats["min_positive_Ha"] = min(stats["min_positive_Ha"], target)
                    totals[h]["resolved"][int(t > 0)] += kernel(e, v * v, t)
                    totals[h]["threshold"][int(target > 0)] += kernel(e, v * v, target)
            # One factorization per field across external holes and angular sectors.
            for mode, operators in (("direct", local), ("ion", fields)):
                f = np.diag(e) + operators[i] + operators[j]
                ei, rot = linalg.eigh(f, lower=False, driver="evr")
                res = np.max(abs(f @ rot - rot * ei) / (1 + abs(ei)))
                stats["residual"] = max(stats["residual"], res)
                for h, t, j2, src in items:
                    dst = src @ rot
                    err = np.max(abs(np.sum(src**2, axis=1) - np.sum(dst**2, axis=1)))
                    stats["closure"] = max(stats["closure"], err)
                    for jj, z in zip(j2, dst, strict=True):
                        target = t - repulsion[i, j][jj]
                        totals[h][mode][int(target > 0)] += kernel(ei, z * z, target)
    cache.release_shared_banks()
    record = dict(
        job=job,
        spin=spin,
        stats=stats,
        source_s=source_s,
        counts={str(k): len(e) for k, (_, _, e) in stacks.items()},
        terms={
            h: {m: t.tolist() for m, t in terms.items()} for h, terms in totals.items()
        },
        wall_s=time.perf_counter() - start,
        cpu_s=time.process_time() - cpu,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    print(name, ns, record["wall_s"], stats, flush=True)
    return record


def solve(path):
    path.mkdir()
    src = identity()
    jobs = [(n, ns) for n in reversed(hp.PANEL) for ns in GRIDS]
    load = os.getloadavg()[0]
    before = time.perf_counter()
    with ProcessPoolExecutor(4) as pool:
        futures = [pool.submit(compute, j) for j in jobs]
        for job, f in zip(jobs, futures, strict=True):
            hp.write(path / f"{job[0]}-{job[1]}.json", f.result())
    hp.write(
        path / "timing.json",
        dict(
            source=src,
            wall_s=time.perf_counter() - before,
            load=[load, os.getloadavg()[0]],
            affinity=sorted(os.sched_getaffinity(0)),
        ),
    )
    if identity() != src:
        raise ValueError("source drift")


# Replay


def verify(row, name, ns, parent):
    # Compare the trace-free, J-resolved V^N limit before looking at a line.
    if (
        row["job"] != [name, ns]
        or row["counts"] != parent["counts"]
        or row["spin"] != parent["spinor"]
        or set(row["terms"]) != set(LABELS)
    ):
        raise ValueError("mismatched neutral state")
    stats = row["stats"]
    if not (
        0 < row["source_s"] < row["wall_s"] < np.inf
        and 0 < row["cpu_s"] < np.inf
        and 0 < row["peak_KiB"] < 3500 * 1024
        and 0 <= stats["gram"] < 1e-7
        and 0 <= stats["trace_error"] < 1e-10
        and 0 <= stats["field_error"] < 1e-7
        and 0 <= stats["closure"] < 1e-10
        and 0 <= stats["residual"] < 1e-7
        and 0 < stats["blocks"] <= stats["channels"]
        and 0 <= stats["changed"] <= stats["channels"]
        and 0 < stats["min_positive_Ha"] < np.inf
    ):
        raise ArithmeticError("state, projection or resource gate")
    drift = 0.0
    for h, v in row["terms"].items():
        if set(v) != set(MODES):
            raise ValueError("missing field control")
        for a in v.values():
            if not (
                np.shape(a) == (2, 2)
                and np.isfinite(a).all()
                and a[0][1] == 0
                and a[1][1] > 0
            ):
                raise ValueError("invalid pole or width")
        b = parent["terms"]["1"][h]
        target = np.array([[b["closed"] - b["scalar"], 0], [b["open_pv"], b["width"]]])
        drift = max(drift, np.max(abs(target - v["free"])))
    if drift >= 1e-9:
        raise ArithmeticError("V^N response not recovered")
    return drift


def evaluate(row, parent, holes):
    """Build each absolute hole energy anew. Source is already trace-free."""
    energies = {}
    for m in MODES:
        energy = {}
        for h in LABELS:
            ion_pole = sum(t[0] for t in row["terms"][h][m])
            energy[h] = (
                sum(hp.ledger(holes[h], "final").values())
                - parent["terms"]["1"][h]["particle"]
                - ion_pole
            )
        energies[m] = hp.lines(energy)
    return energies


def report(data):
    clock = data["clock"]
    if clock["source"] != identity() or not 0 < clock["wall_s"] < np.inf:
        raise ValueError("solver or timing changed")
    pairs = hp.compare.read(hp.ARCHIVE)
    ref = hp.replay(pairs)
    cases = hp.compare.read(mag_score.OUT)["cases"]
    obs = {n: raw for n, raw, *_ in mag_score.panel.rows()}
    holes = {tuple(r["job"]): r for r in pairs["rows"]}
    rows = {tuple(r["job"]): r for r in data["rows"]}
    if len(rows) != len(data["rows"]) or rows.keys() != {
        (n, s) for n in hp.PANEL for s in GRIDS
    }:
        raise ValueError("coverage mismatch")
    parsed = {m: {} for m in MODES}
    shifts = {}
    errors = {m: {} for m in MODES}
    errors["theory"] = ref["errors_eV"]["theory"]
    limit = {}
    neutral = 0.0
    for n in hp.PANEL:
        endpoint = {h: holes[n, h, 120] for h in LABELS}
        pred = {}
        for s in GRIDS:
            parent = cases[n][f"{s}_11"]
            neutral = max(neutral, verify(rows[n, s], n, s, parent))
            pred[s] = evaluate(rows[n, s], parent, endpoint)
        baseline = pred[200]["free"]
        if (
            max(abs(x - ref["states_eV"][n]["new"][k]) for k, x in baseline.items())
            >= 1.0e-8
        ):
            raise ArithmeticError("unmatched photon reference")
        direct = hp.compare.old.doublet(*(obs[n][l]["direct_eV"] for l in hp.xes.LINES))
        for m in MODES:
            parsed[m][n] = pred[200][m]
            errors[m][n] = hp.compare.combine(parsed[m][n], direct, -1)
        shifts[n] = hp.compare.combine(pred[200]["ion"], baseline, -1)
        other = hp.compare.combine(pred[160]["ion"], pred[160]["free"], -1)
        limit[n] = dict(
            absolute=hp.compare.combine(pred[200]["ion"], pred[160]["ion"], -1),
            shift=hp.compare.combine(shifts[n], other, -1),
            width={
                h: (
                    rows[n, 200]["terms"][h]["ion"][1][1]
                    - rows[n, 160]["terms"][h]["ion"][1][1]
                )
                * EV
                for h in LABELS
            },
        )
    summary = {m: hp.compare.old.score(v) for m, v in errors.items()}
    grid = {
        k: max(abs(x) for d in limit.values() for x in d[k].values())
        for k in ("absolute", "shift", "width")
    }
    wins, passes = {}, {}
    for m in ("theory", "free"):
        wins[m] = sum(
            abs(errors["ion"][n][l]) < abs(errors[m][n][l])
            for n in hp.PANEL
            for l in hp.xes.LINES
        )
        passes[m] = all(summary["ion"][k] < summary[m][k] for k in hp.compare.old.GATES)
    passes["grid"] = max(grid.values()) < 0.01
    sensitivity = hp.compare.sensitivity(
        {"unclipped": errors["ion"], "NIST": errors["theory"]},
        {n: {"lines": obs[n]} for n in hp.PANEL},
    )
    # A nonlinear PV interpolant need not commute with splitting a common
    # threshold by angular sector. Measure this numerical effect separately.
    split_change = {
        n: hp.compare.combine(parsed["resolved"][n], parsed["free"][n], -1)
        for n in hp.PANEL
    }
    interp = max(abs(x) for v in split_change.values() for x in v.values())
    passes["split_control"] = interp < 0.01
    components = {}
    for n in hp.PANEL:
        terms = rows[n, 200]["terms"]
        components[n] = {
            label: hp.compare.pair(
                {h: v["ion"][i][0] - v["free"][i][0] for h, v in terms.items()}
            )
            for i, label in enumerate(("closed", "open"))
        }
        for key, delta in shifts[n].items():
            if abs(delta - sum(x[key] for x in components[n].values())) >= 1e-8:
                raise ArithmeticError("open/closed reconstruction")
    return dict(
        summary=summary,
        matched_L_eV=hp.independent_channels(
            pairs["lm"], {n: {"new": v} for n, v in parsed["ion"].items()}, obs
        ),
        components_eV=components,
        split_control_eV=split_change,
        max_split_control_eV=interp,
        errors_eV=errors,
        lines_eV=parsed,
        shift_eV=shifts,
        grid_eV=limit,
        max_grid_eV=grid,
        max_control_Ha=neutral,
        wins=wins,
        passes=passes,
        sensitivity=sensitivity,
        cpu_s=sum(r["cpu_s"] for r in rows.values()),
        peak_bound_KiB=4 * max(r["peak_KiB"] for r in rows.values()),
    )


def replay(data):
    if report(data) != data["report"]:
        raise ValueError("report mismatch")
    return data["report"]


def collect(folder):
    data = dict(
        clock=hp.compare.read(folder / "timing.json"),
        rows=[
            hp.compare.read(folder / f"{n}-{s}.json") for n in hp.PANEL for s in GRIDS
        ],
    )
    data["report"] = report(data)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solve", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.solve:
        if not args.output or args.output.exists():
            parser.error("supply a new --output file")
        solve(args.solve)
        record = collect(args.solve)
        hp.write(args.output, record)
    else:
        if args.output:
            parser.error("--output requires --solve")
        record = hp.compare.read(ARCHIVE)
    print(replay(record)["summary"])
