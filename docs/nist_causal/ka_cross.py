"""High-Z Kα test of the off-diagonal outgoing field in the mixed ionic basis."""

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
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.sparse.linalg import LinearOperator, gmres

from docs.nist_causal import ka_mix as mix

ka, hp, tp, ion = mix.ka, mix.hp, mix.tp, mix.ion
ARCHIVE = Path(__file__).with_suffix(".json")
PANEL = ("Hg", "Yb")
JOBS = [(n, s) for n in PANEL for s in ka.GRIDS]
MODES = ("channel", "linear", "cross")
PARTS = ("cc", "co", "oo")


def identity():
    return mix.identity() | {
        "cross_sha256": hashlib.sha256(
            Path(__file__).read_bytes().split(b"\n# Replay", 1)[0].rstrip()
        ).hexdigest(),
        "ka_mix": hp.xes.digest(Path(mix.__file__)),
        "ka_mix_json": hp.xes.digest(mix.ARCHIVE),
    }


def resolvent(energy, release):
    """Diagonal weights of (E - release - i0)^-1 in a charged channel.

    Follow box_pv for the energy ladder and cotangent subtraction. Interpolate
    the spectral *weight* linearly so the same complex linear map acts on all
    iterates, with a positive imaginary part. Use the mean of the two finite
    one-sided limits when the release coincides with a mesh point.
    """
    e = np.asarray(energy, float)
    if not (
        e.ndim == 1
        and len(e)
        and np.all(np.isfinite(e))
        and np.all(np.diff(e) > 0)
        and np.isfinite(release)
        and release != 0
    ):
        raise ValueError("invalid ladder or threshold")
    n = len(e) if release < 0 else np.searchsorted(e, 0, side="right")
    if np.any(abs(e[:n] - release) < 1e-10):
        raise ArithmeticError("bound pole at release energy")
    result = np.empty(e.size, complex)
    result[:n] = 1 / (e[:n] - release)
    if release < 0:
        return result
    e, g = e[n:], result[n:]
    if len(e) < 5 or not e[1] < release < e[-2]:
        raise ValueError("unresolved open channel")
    x = np.arange(len(e))
    spline = CubicSpline(x, e)
    j = np.searchsorted(e, release)
    t = brentq(lambda u: spline(u) - release, j - 1, j)
    i = round(t)
    d = t - i
    seg = i if d >= 0 else i - 1
    a = spline.c[0, seg]
    b = spline.c[1, seg] + 3 * a * (i - seg)
    slope = spline(i, 1) + d * (b + a * d)
    derivative = spline(t, 1)
    if min(slope, derivative) <= 0:
        raise ValueError("nonmonotone continuum")
    outside = x != i
    g[outside] = 1 / (e[outside] - release)
    g[i] = -(b + 2 * a * d) / (slope * derivative)
    # w(t) = w_i + d * W. The finite term is W/E'(t), including at d=0.
    if d == 0:
        g[i - 1] -= 0.5 / derivative
        g[i + 1] += 0.5 / derivative
    else:
        g[seg] -= 1 / derivative
        g[seg + 1] += 1 / derivative
    u = np.pi * d
    cot = (
        -np.pi * u * (1 / 3 + u * u / 45 + 2 * u**4 / 945)
        if abs(u) < 1e-2
        else np.pi / np.tan(u) - 1 / d
    )
    coefficient = (cot + 1j * np.pi) / derivative
    g[i] += coefficient * (1 - abs(d))
    g[i + (1 if d >= 0 else -1)] += coefficient * abs(d)
    return result


def apply(blocks, z):
    """Batched real matrices on complex columns, without complex matrix copies."""
    if np.iscomplexobj(z):
        return apply(blocks, z.real) + 1j * apply(blocks, z.imag)
    return (blocks @ np.ascontiguousarray(z)[..., None])[..., 0]


def coupled(y, rotation, g, u, fields, diagonal, opened):
    """Solve (1 + G W) z = G y, and separate first-order interference."""

    def green(a):
        return apply(rotation, g * apply(rotation.transpose(0, 2, 1), a))

    def cross(a):
        return u.T @ apply(fields, u @ a) - apply(diagonal, a)

    def action(a):
        return a + green(cross(a.reshape(y.shape))).ravel()

    rhs = green(y)
    iterations = []
    op = LinearOperator((y.size, y.size), matvec=action, dtype=complex)
    z, info = gmres(
        op,
        rhs.ravel(),
        x0=rhs.ravel(),
        rtol=2e-11,
        restart=32,
        maxiter=6,
        callback=iterations.append,
        callback_type="pr_norm",
    )
    den = np.linalg.norm(rhs)
    residual = np.linalg.norm(action(z) - rhs.ravel()) / (den if den else 1)
    if info or not residual < 1e-10:
        raise ArithmeticError(f"Dyson residual {residual}, info {info}")
    # The left vector is a transpose, not an adjoint. Both resolvents carry
    # the same boundary prescription.
    c = np.where(opened[:, None], 0, rhs)
    o = rhs - c
    wc, wo = cross(c), cross(o)
    first = -np.array([np.sum(c * wc), 2 * np.sum(c * wo), np.sum(o * wo)])
    products = np.stack((y * rhs, y * z.reshape(y.shape)))
    poles = np.stack(
        [products[:, ~opened].sum((1, 2)), products[:, opened].sum((1, 2))], axis=1
    )
    return poles, first, residual, len(iterations), np.sum(y * cross(y))


def unpack(v):
    return np.stack((v.real, 2 * v.imag), axis=-1)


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
    basis = dict(mix.targets(shells, cache))
    source_s = time.perf_counter() - start
    stats = dict(
        gram=gram,
        symmetry=max(b[5] for b in basis.values()),
        target=max(b[6] for b in basis.values()),
        gap=min(b[7] for b in basis.values()),
        closure=0.0,
        residual=0.0,
        channels=0,
        solves=0,
        largest=max(len(b[0]) for b in basis.values()),
        dyson=0.0,
        iterations=0,
        blocks=0,
    )
    totals = {h: {m: np.zeros((2, 2)) for m in MODES} for h in vacancies}
    first = {h: np.zeros((3, 2)) for h in vacancies}
    moment = {h: 0.0 for h in vacancies}
    cross_s = 0.0
    for k, (_, _, e) in stacks.items():
        fields = None
        for (j, p), (pairs, _, d, u, occ, *_) in basis.items():
            rows = {}
            for h, i in vacancies.items():
                hole = shells[i]
                if (
                    j not in ion.allowed(hole.k, k, False)
                    or (ion.mb.l_of_kappa(hole.k) + ion.mb.l_of_kappa(k)) % 2 != p
                ):
                    continue
                x = np.zeros((len(pairs), len(e)))
                for row, (a, b) in zip(x, pairs, strict=True):
                    row[:] = mix.source(a, b, i, k, shells, tables[h]).get(j, 0.0)
                y = u.T @ x
                stats["closure"] = max(
                    stats["closure"], np.max(abs((x * x).sum(0) - (y * y).sum(0)))
                )
                rows[h] = (y, d - hole.e)
            if not rows:
                continue
            if fields is None:
                fields = np.stack(
                    [ka.field_change(x, k, stacks[k], cache)[1] for x in shells]
                )
            diagonal = (occ @ fields.reshape(len(fields), -1)).reshape(
                len(d), len(e), len(e)
            )
            full = np.stack([fields[a] + fields[b] for a, b in pairs])
            rotation = np.empty_like(diagonal)
            energies = np.empty((len(d), len(e)))
            stats["channels"] += len(rows) * len(d)
            stats["solves"] += len(d)
            for q, f in enumerate(diagonal):
                a = f + np.diag(e)
                ei, rot = linalg.eigh(a, lower=False, driver="evr")
                stats["residual"] = max(
                    stats["residual"], np.max(abs(a @ rot - rot * ei) / (1 + abs(ei)))
                )
                energies[q] = ei
                rotation[q] = rot
            for h, (y, t) in rows.items():
                v = apply(rotation.transpose(0, 2, 1), y)
                stats["closure"] = max(
                    stats["closure"], np.max(abs((y * y).sum(1) - (v * v).sum(1)))
                )
                for ei, vec, release in zip(energies, v, t, strict=True):
                    totals[h]["channel"][int(release > 0)] += ka.kernel(
                        ei, vec * vec, release
                    )
                before = time.perf_counter()
                g = np.stack(
                    [resolvent(ei, rel) for ei, rel in zip(energies, t, strict=True)]
                )
                poles, orders, res, it, mu = coupled(
                    y, rotation, g, u, full, diagonal, t > 0
                )
                cross_s += time.perf_counter() - before
                stats["dyson"] = max(stats["dyson"], res)
                stats["iterations"] = max(stats["iterations"], it)
                stats["blocks"] += 1
                totals[h]["linear"] += unpack(poles[0])
                totals[h]["cross"] += unpack(poles[1])
                first[h] += unpack(orders)
                moment[h] += mu
    cache.release_shared_banks()
    record = dict(
        job=job,
        spin=spin,
        stats=stats,
        source_s=source_s,
        cross_s=cross_s,
        counts={str(k): len(e) for k, (_, _, e) in stacks.items()},
        terms={
            h: {m: t.tolist() for m, t in terms.items()} for h, terms in totals.items()
        },
        first={h: t.tolist() for h, t in first.items()},
        moment_Ha3=moment,
        wall_s=time.perf_counter() - start,
        cpu_s=time.process_time() - cpu,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    print(name, ns, record["wall_s"], stats, flush=True)
    return record


def solve(path):
    path.mkdir()
    src = identity()
    load = os.getloadavg()[0]
    before = time.perf_counter()
    with ProcessPoolExecutor(4) as pool:
        futures = [pool.submit(compute, j) for j in JOBS]
        for job, f in zip(JOBS, futures, strict=True):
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


TRANSFER = [(n, s) for n in reversed(hp.PANEL) if n not in PANEL for s in ka.GRIDS]


def transfer(path):
    """A separate pool for the follow-up panel, keeping the primary worker frozen."""
    path.mkdir()
    src = identity()
    load = os.getloadavg()[0]
    before = time.perf_counter()
    with ProcessPoolExecutor(4) as pool:
        for (n, s), row in zip(TRANSFER, pool.map(compute, TRANSFER), strict=True):
            hp.write(path / f"{n}-{s}.json", row)
    if identity() != src:
        raise ValueError("source drift")
    hp.write(
        path / "timing.json",
        dict(
            source=src,
            wall_s=time.perf_counter() - before,
            load=[load, os.getloadavg()[0]],
            affinity=sorted(os.sched_getaffinity(0)),
        ),
    )


def verify(row, parent):
    if any(row[k] != parent[k] for k in ("job", "counts", "spin")):
        raise ValueError("altered neutral orbitals")
    s, prev = row["stats"], parent["stats"]
    if not (
        all(s[k] == prev[k] for k in ("channels", "solves", "largest"))
        and 0 <= s["gram"] < 1e-7
        and 0 <= s["symmetry"] < 1e-9
        and 0 <= s["target"] < 1e-9
        and 1e-10 <= s["gap"] < np.inf
        and 0 <= s["residual"] < 1e-7
        and 0 <= s["closure"] < 1e-10
        and 0 <= s["dyson"] < 1e-10
        and 0 < s["iterations"] <= 192
        and 0 < s["blocks"] <= s["channels"]
        and 0 < row["source_s"] < row["wall_s"] - row["cross_s"]
        and 0 < row["cross_s"] < row["wall_s"] < np.inf
        and 0 < row["cpu_s"] < np.inf
        and 0 < row["peak_KiB"] < 2450 * 1024
    ):
        raise ArithmeticError("eigensystem, Dyson, closure or work audit")
    if (
        not set(row["terms"])
        == set(row["moment_Ha3"])
        == set(row["first"])
        == set(ka.LABELS)
    ):
        raise ValueError("external hole missing")
    ctrl = moment = 0.0
    for h, modes in row["terms"].items():
        first = np.asarray(row["first"][h])
        if not (
            set(modes) == set(MODES)
            and first.shape == (len(PARTS), 2)
            and np.isfinite(first).all()
            and first[0, 1] == 0
        ):
            raise ValueError("missing arm or invalid interference")
        for mode, components in modes.items():
            if not (
                np.shape(components) == (2, 2)
                and np.isfinite(components).all()
                and sum(x[1] for x in components) > 0
                and (mode == "cross" or components[0][1] == 0)
            ):
                raise ValueError("invalid pole or width")
        ctrl = max(
            ctrl,
            np.max(abs(np.array(modes["channel"]) - parent["terms"][h]["channel"])),
            abs(modes["linear"][0][0] - modes["channel"][0][0]),
        )
        full, projected = parent["field_moment_Ha3"][h]
        if not np.isfinite(row["moment_Ha3"][h]):
            raise ValueError("nonfinite moment")
        moment = max(moment, abs(row["moment_Ha3"][h] + projected - full) / abs(full))
    if ctrl >= 1e-9 or moment >= 1e-10:
        raise ArithmeticError("channel control or rotated moment")
    return ctrl, moment


def components(row):
    """Line shifts are the L minus K changes in the electron poles."""
    delta = {}
    for key, final, initial in (
        ("field", "cross", "linear"),
        ("interpolation", "linear", "channel"),
    ):
        delta[key] = hp.compare.pair(
            {
                h: sum(v[0] for v in a[final]) - sum(v[0] for v in a[initial])
                for h, a in row["terms"].items()
            }
        )
    for i, k in enumerate(PARTS):
        delta[k] = hp.compare.pair({h: x[i][0] for h, x in row["first"].items()})
    delta["higher"] = {
        k: v - sum(delta[p][k] for p in PARTS) for k, v in delta["field"].items()
    }
    return delta


def verify_clock(clock):
    if (
        clock["source"] != identity()
        or not 0 < clock["wall_s"] < np.inf
        or len(clock["load"]) != 2
        or not all(0 <= v < np.inf for v in clock["load"])
        or len(set(clock["affinity"])) != 4
    ):
        raise ValueError("solver identity or timing")


def score(panel, err, grid, observed):
    errors = {m: {n: values[n] for n in panel} for m, values in err.items()}
    scores = {m: hp.compare.old.score(x) for m, x in errors.items()}
    worst = {
        k: max(abs(x) for n in panel for x in grid[n][k].values())
        for k in grid[panel[0]]
    }
    passes = {
        m: all(scores["cross"][k] < scores[m][k] for k in hp.compare.old.GATES)
        for m in scores
        if m != "cross"
    }
    passes["grid"] = bool(max(worst.values()) < 0.01)
    return dict(
        summary=scores,
        max_grid_eV=worst,
        passes=passes,
        wins={
            m: sum(
                abs(errors["cross"][n][l]) < abs(rows[n][l])
                for n in panel
                for l in hp.xes.LINES
            )
            for m, rows in errors.items()
            if m != "cross"
        },
        sensitivity=hp.compare.sensitivity(
            {"unclipped": errors["cross"], "NIST": errors["theory"]},
            {n: {"lines": observed[n]} for n in panel},
        ),
    )


def summary(data):
    for key in ("clock", "transfer_clock"):
        verify_clock(data[key])
    new = {tuple(x["job"]): x for x in data["rows"]}
    if set(new) != set(JOBS + TRANSFER) or len(new) != len(data["rows"]):
        raise ValueError("incomplete paired panel")
    archive = hp.compare.read(mix.ARCHIVE)
    ref = mix.summary(archive)
    if ref != archive["report"]:
        raise ValueError("old channel replay failed")
    old = {tuple(x["job"]): x for x in archive["rows"]}
    ctrl, moment = np.max([verify(row, old[job]) for job, row in new.items()], axis=0)
    previous = hp.compare.read(hp.ARCHIVE)
    holes = {tuple(r["job"]): r for r in previous["rows"]}
    cases = hp.compare.read(ka.mag_score.OUT)["cases"]
    observed = {n: raw for n, raw, *_ in ka.mag_score.panel.rows()}
    lines = {m: {} for m in MODES}
    err = {
        m: {n: ref["errors_eV"][m][n] for n in hp.PANEL}
        for m in ("free", "ion", "theory")
    }
    err.update({m: {} for m in MODES})
    grid, changes, experiments = {}, {}, {}
    for n in hp.PANEL:
        ep = {h: holes[n, h, 120] for h in ka.LABELS}
        exp = hp.compare.old.doublet(
            *(observed[n][l]["direct_eV"] for l in hp.xes.LINES)
        )
        experiments[n] = exp
        grid[n] = {}
        changes[n] = components(new[n, 200])
        low = components(new[n, 160])
        for k, v in changes[n].items():
            grid[n][k] = hp.compare.combine(v, low[k], -1)
        for m in MODES:
            both = {
                s: mix.poles(new[n, s], m, cases[n][f"{s}_11"]["terms"]["1"], ep)
                for s in ka.GRIDS
            }
            lines[m][n] = both[200]
            err[m][n] = hp.compare.combine(both[200], exp, -1)
            grid[n][m] = hp.compare.combine(both[200], both[160], -1)
            grid[n][m + "_width"] = {
                h: (
                    sum(v[1] for v in new[n, 200]["terms"][h][m])
                    - sum(v[1] for v in new[n, 160]["terms"][h][m])
                )
                * ka.EV
                for h in ka.LABELS
            }
        for m, mu in (
            ("channel", None),
            ("linear", "interpolation"),
            ("cross", "field"),
        ):
            for label, val in lines[m][n].items():
                expect = (
                    ref["lines_eV"]["channel"][n][label]
                    if mu is None
                    else lines["channel" if m == "linear" else "linear"][n][label]
                    + changes[n][mu][label]
                )
                if abs(val - expect) > 1e-8:
                    raise ArithmeticError("matched channel or line shift mismatch")
    return dict(
        **score(tuple(hp.PANEL), err, grid, observed),
        primary=score(PANEL, err, grid, observed),
        transfer=score(
            tuple(n for n in hp.PANEL if n not in PANEL), err, grid, observed
        ),
        experiment_eV=experiments,
        lines_eV=lines,
        errors_eV=err,
        matched_L_eV=hp.independent_channels(
            previous["lm"], {n: {"new": v} for n, v in lines["cross"].items()}, observed
        ),
        components_eV=changes,
        grid_eV=grid,
        max_control_Ha=ctrl,
        max_relative_moment=moment,
        max_dyson=max(x["stats"]["dyson"] for x in new.values()),
        cpu_s=sum(x["cpu_s"] for x in new.values()),
        peak_bound_KiB=4 * max(x["peak_KiB"] for x in new.values()),
        wall_s=data["clock"]["wall_s"] + data["transfer_clock"]["wall_s"],
    )


def collect(folder, extra):
    data = dict(
        clock=hp.compare.read(folder / "timing.json"),
        transfer_clock=hp.compare.read(extra / "timing.json"),
        rows=[
            hp.compare.read(source / f"{n}-{s}.json")
            for source, jobs in ((folder, JOBS), (extra, TRANSFER))
            for n, s in jobs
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
    parser.add_argument(
        "--transfer", type=Path, help="secondary folder, default <primary>/transfer"
    )
    a = parser.parse_args()
    folder = a.solve or a.collect
    if folder:
        if not a.out or a.out.exists():
            parser.error("require new --out")
        extra = a.transfer or folder / "transfer"
        if a.solve:
            solve(folder)
            transfer(extra)
        data = collect(folder, extra)
        hp.write(a.out, data)
    else:
        if a.out or a.transfer:
            parser.error("--out/--transfer require --solve or --collect")
        data = hp.compare.read(ARCHIVE)
        if data["report"] != summary(data):
            raise ValueError("report drift")
    for name, metrics in data["report"]["summary"].items():
        print(name, *(metrics[k] for k in hp.compare.old.GATES))


if __name__ == "__main__":
    main()
