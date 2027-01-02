"""Trace-free signed Kα sources propagated through all coupled two-hole targets."""

import argparse
import hashlib
import os
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import linalg

from docs.nist_causal import ka_response as ka

hp, ion, tp = ka.hp, ka.ion, ka.tp
ARCHIVE = Path(__file__).with_suffix(".json")
MODES = ("threshold", "ladder", "channel")


def identity():
    return ka.identity() | {
        "mix_sha256": hashlib.sha256(
            Path(__file__).read_bytes().split(b"\n# Replay", 1)[0].rstrip()
        ).hexdigest(),
        "ka_response": hp.xes.digest(Path(ka.__file__)),
        "ka_response_json": hp.xes.digest(ka.ARCHIVE),
    }


def source(a, b, vacancy, k, shells, tables):
    """Project in the vacancy-first order then restore canonical bra phases."""
    reverse = b == vacancy and a != b
    if reverse:
        a, b = b, a
    left, right, hole = (shells[i].k for i in (a, b, vacancy))

    def reduced(i, j):
        key = (i, j, k)
        return tp._mix(tables[0].get(key, {}), tables[1].get(key, {}), 1)

    d, x = reduced(a, b), reduced(b, a)
    if not d and not x:
        return {}
    js, signed = ka.sources(
        left, right, hole, k, d, x, a == b, a == vacancy and right == k
    )
    if reverse:
        for j, vec in zip(js, signed, strict=True):
            vec *= -((-1) ** ((tp.tj(left) + tp.tj(right) - j) // 2))
    return dict(zip(js, signed, strict=True))


def targets(shells, cache):
    """Couple every allowed pair, including pairs with a vanishing direct source."""
    for key, (pairs, v, err) in ion.ion(dict(enumerate(shells)), cache).items():
        energy = np.array([shells[a].e + shells[b].e for a, b in pairs])
        d, u, res = ion.rotate(energy, v)
        gap = np.min(np.diff(d), initial=np.inf)
        if gap < 1e-10:
            raise ArithmeticError("ambiguous ionic eigenchannel")
        counts = np.zeros((len(pairs), len(shells)))
        for row, (a, b) in zip(counts, pairs, strict=True):
            row[a] += 1
            row[b] += 1
        occupancy = u.T**2 @ counts
        if not np.max(abs(occupancy.sum(axis=1) - 2)) < 1e-10:
            raise ArithmeticError("two-hole charge changed")
        yield key, (pairs, energy - v.diagonal(), d, u, occupancy, err, res, gap)


def solve_channels(e, fields, occupancy, src, t):
    """Each column of the target rotation defines one conditional electron field."""
    f = (occupancy @ fields.reshape(len(fields), -1)).reshape(len(e), len(e))
    moment = np.einsum("hi,ij,hj->h", src, f, src)
    f.flat[:: len(e) + 1] += e
    ei, rot = linalg.eigh(f, lower=False, driver="evr")
    err = np.max(abs(f @ rot - rot * ei) / (1 + abs(ei)))
    v = src @ rot
    norm = np.max(abs((v * v).sum(axis=1) - (src * src).sum(axis=1)))
    poles = [ka.kernel(ei, z * z, target) for z, target in zip(v, t, strict=True)]
    return poles, moment, err, norm


def compute(job):
    name, ns = job
    start = time.perf_counter()
    cpu = time.process_time()
    r = ka.magnetic.solve(name, ns)
    spin = ka.magnetic.fast.previous.breit.spinor_hash(r.orbitals_by_subshell())
    cache = tp.pp.ProjectionCache(r._bsp_data)
    parent, stacks, gram = tp.pp.virtual_basis(r, 11, cache)
    shells = list(parent.values())
    vacancies = {h: list(parent).index(label) for h, label in ka.LABELS.items()}
    banks = lru_cache(None)(lambda rank: tp._ordered(cache, rank))
    tables = {
        h: tp._hole_tables(shells[i], shells, stacks, cache, banks)
        for h, i in vacancies.items()
    }
    banks.cache_clear()
    source_s = time.perf_counter() - start
    basis = dict(targets(shells, cache))
    target_s = time.perf_counter() - start - source_s
    stats = dict(
        gram=gram,
        symmetry=max(b[5] for b in basis.values()),
        target=max(b[6] for b in basis.values()),
        gap=min(b[7] for b in basis.values()),
        closure=0.0,
        residual=0.0,
        blocks=len(basis),
        largest=max(len(b[0]) for b in basis.values()),
        channels=0,
        solves=0,
        dark=0,
    )
    totals = {h: {m: np.zeros((2, 2)) for m in MODES} for h in vacancies}
    moments = {h: np.zeros(2) for h in vacancies}
    for k, (_, _, e) in stacks.items():
        fields = None
        for (j, p), (pairs, diag, d, u, occ, *_) in basis.items():
            labels, columns, origin = [], [], []
            for h, i in vacancies.items():
                hole = shells[i]
                if (
                    j not in ion.allowed(hole.k, k, False)
                    or (ion.mb.l_of_kappa(hole.k) + ion.mb.l_of_kappa(k)) % 2 != p
                ):
                    continue
                rows = np.zeros((len(pairs), len(e)))
                for row, (a, b) in zip(rows, pairs, strict=True):
                    row[:] = source(a, b, i, k, shells, tables[h]).get(j, 0.0)
                labels.append(h)
                origin.append(hole.e)
                columns.append(rows)
            if not labels:
                continue
            if fields is None:
                fields = np.stack(
                    [ka.field_change(x, k, stacks[k], cache)[1] for x in shells]
                )
            rotated = u.T @ np.array(columns)
            stats["channels"] += len(labels) * len(pairs)
            stats["solves"] += len(pairs)
            for h, x, y, t in zip(labels, columns, rotated, origin, strict=True):
                stats["dark"] += int(np.sum(~np.any(x, axis=1)))
                stats["closure"] = max(
                    stats["closure"],
                    np.max(abs(np.sum(x * x, axis=0) - np.sum(y * y, axis=0))),
                )
                for (a, b), z, target in zip(pairs, x, diag - t, strict=True):
                    moments[h][0] += z @ fields[a] @ z + z @ fields[b] @ z
                    totals[h]["threshold"][int(target > 0)] += ka.kernel(
                        e, z * z, target
                    )
                for z, target in zip(y, d - t, strict=True):
                    totals[h]["ladder"][int(target > 0)] += ka.kernel(e, z * z, target)
            for q, (shell_occ, level) in enumerate(zip(occ, d, strict=True)):
                rel = level - np.array(origin)
                terms, mu, err, norm = solve_channels(
                    e, fields, shell_occ, rotated[:, q, :], rel
                )
                stats["residual"] = max(stats["residual"], err)
                stats["closure"] = max(stats["closure"], norm)
                for h, pole, m, target in zip(labels, terms, mu, rel, strict=True):
                    totals[h]["channel"][int(target > 0)] += pole
                    moments[h][1] += m
    cache.release_shared_banks()
    record = dict(
        job=job,
        spin=spin,
        stats=stats,
        source_s=source_s,
        target_s=target_s,
        counts={str(k): len(e) for k, (_, _, e) in stacks.items()},
        terms={
            h: {m: t.tolist() for m, t in terms.items()} for h, terms in totals.items()
        },
        field_moment_Ha3={h: v.tolist() for h, v in moments.items()},
        wall_s=time.perf_counter() - start,
        cpu_s=time.process_time() - cpu,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    print(name, ns, record["wall_s"], stats, flush=True)
    return record


def solve(path):
    path.mkdir()
    src = identity()
    jobs = [(n, s) for n in reversed(hp.PANEL) for s in ka.GRIDS]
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


def verify(row, baseline):
    if any(row[k] != baseline[k] for k in ("job", "counts", "spin")):
        raise ValueError("incompatible neutral orbitals")
    s = row["stats"]
    if not (
        0 < row["target_s"] < row["wall_s"] - row["source_s"]
        and 0 < row["source_s"] < row["wall_s"] < np.inf
        and 0 < row["cpu_s"] < np.inf
        and 0 < row["peak_KiB"] < 3300 * 1024
        and 0 <= s["gram"] < 1e-7
        and 0 <= s["symmetry"] < 1e-9
        and 0 <= s["target"] < 1e-9
        and 1e-10 <= s["gap"] < np.inf
        and 0 <= s["residual"] < 1e-7
        and 0 <= s["closure"] < 1e-10
        and 0 < s["blocks"] <= s["solves"] <= s["channels"]
        and 0 <= s["dark"] < s["channels"]
        and 1 < s["largest"] < s["channels"]
        and s["channels"] >= baseline["stats"]["channels"]
    ):
        raise ArithmeticError("basis, symmetry, eigensystem or work budget")
    if not set(ka.LABELS) == set(row["terms"]) == set(row["field_moment_Ha3"]):
        raise ValueError("missing external hole")
    drift = 0.0
    for h, terms in row["terms"].items():
        mu = row["field_moment_Ha3"][h]
        if (
            set(terms) != set(MODES)
            or np.shape(mu) != (2,)
            or not np.isfinite(mu).all()
            or not max(mu) < 0
        ):
            raise ValueError("missing target controls")
        for x in terms.values():
            if not (
                np.shape(x) == (2, 2)
                and np.isfinite(x).all()
                and x[0][1] == 0
                and x[1][1] > 0
            ):
                raise ValueError("invalid pole or width")
        control = np.array(baseline["terms"][h]["threshold"])
        drift = max(drift, np.max(abs(control - terms["threshold"])))
    if drift >= 1e-9:
        raise ArithmeticError("changed diagonal limit")
    return drift


def poles(row, mode, particle, endpoint):
    """Rebuild absolute energies, replacing all previous two-hole contributions."""
    state = {
        h: sum(hp.ledger(endpoint[h], "final").values())
        - particle[h]["particle"]
        - sum(v[0] for v in row["terms"][h][mode])
        for h in ka.LABELS
    }
    return hp.lines(state)


def parts(row, mode, old, reference):
    return {
        label: hp.compare.pair(
            {
                h: row["terms"][h][mode][i][0] - old["terms"][h][reference][i][0]
                for h in ka.LABELS
            }
        )
        for i, label in enumerate(("closed", "open"))
    }


def summary(data):
    clock = data["clock"]
    if (
        clock["source"] != identity()
        or not 0 < clock["wall_s"] < np.inf
        or len(clock["load"]) != 2
        or not all(0 <= v < np.inf for v in clock["load"])
        or len(set(clock["affinity"])) != 4
    ):
        raise ValueError("solver identity or timing")
    archive = hp.compare.read(ka.ARCHIVE)
    ref = ka.replay(archive)
    old = {tuple(x["job"]): x for x in archive["rows"]}
    new = {tuple(x["job"]): x for x in data["rows"]}
    if new.keys() != old.keys() or len(new) != len(data["rows"]):
        raise ValueError("incomplete paired panel")
    control = max(verify(row, old[job]) for job, row in new.items())
    previous = hp.compare.read(hp.ARCHIVE)
    holes = {tuple(r["job"]): r for r in previous["rows"]}
    cases = hp.compare.read(ka.mag_score.OUT)["cases"]
    observed = {n: raw for n, raw, *_ in ka.mag_score.panel.rows()}
    lines = {m: {} for m in MODES}
    err = {m: ref["errors_eV"][m] for m in ("free", "ion", "theory")}
    err.update({m: {} for m in MODES})
    components = {}
    differences = {}
    for n in hp.PANEL:
        ep = {h: holes[n, h, 120] for h in ka.LABELS}
        exp = hp.compare.old.doublet(
            *(observed[n][l]["direct_eV"] for l in hp.xes.LINES)
        )
        row = new[n, 200]
        differences[n] = {}
        components[n] = {}
        for m in MODES:
            both = {
                s: poles(new[n, s], m, cases[n][f"{s}_11"]["terms"]["1"], ep)
                for s in ka.GRIDS
            }
            lines[m][n] = both[200]
            err[m][n] = hp.compare.combine(both[200], exp, -1)
            differences[n][m] = hp.compare.combine(both[200], both[160], -1)
            if m == "threshold":
                if (
                    max(
                        abs(both[200][key] - ref["lines_eV"][m][n][key])
                        for key in both[200]
                    )
                    > 1.0e-8
                ):
                    raise ArithmeticError("threshold reconstruction")
                continue
            anchor = "ion" if m == "channel" else "threshold"
            change = parts(row, m, old[n, 200], anchor)
            components[n][m] = change
            coarse = parts(new[n, 160], m, old[n, 160], anchor)
            differences[n][m + "_increment"] = {
                key: sum(change[arm][key] - coarse[arm][key] for arm in change)
                for key in both[200]
            }
            for key, val in both[200].items():
                baseline = ref["lines_eV"][anchor][n][key]
                if (
                    abs(val - baseline - sum(delta[key] for delta in change.values()))
                    > 1.0e-8
                ):
                    raise ArithmeticError("open and closed shift mismatch")
            differences[n][m + "_width"] = {
                h: (row["terms"][h][m][1][1] - new[n, 160]["terms"][h][m][1][1]) * ka.EV
                for h in ka.LABELS
            }
    grid = {
        k: max(abs(x) for v in differences.values() for x in v[k].values())
        for k in next(iter(differences.values()))
    }
    scores = {m: hp.compare.old.score(x) for m, x in err.items()}
    wins, passes = {}, {}
    for m in ("free", "ion", "theory"):
        wins[m] = sum(
            abs(err["channel"][n][l]) < abs(err[m][n][l])
            for n in hp.PANEL
            for l in hp.xes.LINES
        )
        passes[m] = all(
            scores["channel"][k] < scores[m][k] for k in hp.compare.old.GATES
        )
    passes["grid"] = bool(max(grid.values()) < 0.01)
    sensitivity = hp.compare.sensitivity(
        {"unclipped": err["channel"], "NIST": err["theory"]},
        {n: {"lines": observed[n]} for n in hp.PANEL},
    )
    return dict(
        summary=scores,
        matched_L_eV=hp.independent_channels(
            previous["lm"],
            {n: {"new": v} for n, v in lines["channel"].items()},
            observed,
        ),
        relative_field_moment_change={
            n: {
                h: projected / full - 1
                for h, (full, projected) in new[n, 200]["field_moment_Ha3"].items()
            }
            for n in hp.PANEL
        },
        lines_eV=lines,
        errors_eV=err,
        components_eV=components,
        grid_eV=differences,
        max_grid_eV=grid,
        max_control_Ha=control,
        sensitivity=sensitivity,
        wins=wins,
        passes=passes,
        cpu_s=sum(r["cpu_s"] for r in new.values()),
        peak_bound_KiB=4 * max(r["peak_KiB"] for r in new.values()),
    )


def collect(folder):
    data = dict(
        clock=hp.compare.read(folder / "timing.json"),
        rows=[
            hp.compare.read(folder / f"{n}-{s}.json")
            for n in hp.PANEL
            for s in ka.GRIDS
        ],
    )
    data["report"] = summary(data)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    path = parser.add_mutually_exclusive_group()
    path.add_argument("--solve", type=Path)
    path.add_argument("--collect", type=Path)
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    folder = a.solve or a.collect
    if folder:
        if not a.out or a.out.exists():
            parser.error("require new --out")
        if a.solve:
            solve(folder)
        data = collect(folder)
        hp.write(a.out, data)
    else:
        if a.out:
            parser.error("--out requires --solve or --collect")
        data = hp.compare.read(ARCHIVE)
        if data["report"] != summary(data):
            raise ValueError("report drift")
    for name, metrics in data["report"]["summary"].items():
        print(name, *(metrics[k] for k in hp.compare.old.GATES))


if __name__ == "__main__":
    main()
