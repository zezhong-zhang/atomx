"""Closed-shell Kα control with stationary spherical DCB and trace-free poles."""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from atomx.constants import HARTREE_EV
from atomx.corrections.stack import CorrectionStack
from docs.nist_causal import magnetic
from docs.nist_dynamics import fast, heavy
from docs.nist_next import run
from docs.nist_p0 import compare
from docs.nist_poles import blind
from docs.nist_response import field
from docs.non_xas import xes

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "hg_pair.json"
PANEL = magnetic.PANEL
HOLES = tuple(run.kl.LABELS)
GRIDS = (120, 160)


def solver_identity():
    """Bind the solver portion separately from postprocessing."""
    src = Path(__file__).read_bytes().split(b"\n# Scoring", 1)[0].rstrip()
    return (
        magnetic.sources()
        | field.worker_sources()
        | {
            "worker_sha256_hg": hashlib.sha256(src).hexdigest(),
            "docs/nist_response/field.py": xes.digest(Path(field.__file__)),
        }
    )


def operators(r, x, mass):
    """At both endpoints use the *same* DC exchange photon frequencies."""
    row = field.auxiliary(r, x, mass)
    shells = r.subshells
    waves = {(s.n, s.kappa): (p, q) for s, (p, q) in zip(shells, x, strict=True)}
    eps = {(s.n, s.kappa): r.orbital_energies[s.label] for s in shells}
    ws = r._bsp_data
    args = waves, ws, r.Z, ws["ns"], [run.kl.JJConfig(shells, 1.0)]
    trace = run.breit.breit_ci.breit_configuration_average
    row["static_Ha"] = trace(*args)
    row["finite_Ha"] = trace(*args, orbital_energies=eps)
    return row


def vacancy(n, hole, ns):
    z, m, c = PANEL[n]
    target = [
        replace(s, occupation=s.occupation - int(s.label == run.kl.LABELS[hole]))
        for s in run.kl.ke._parent(z, c)
    ]
    full = fast.shared_df.SharedDF(z, target, m, ns=ns, corrections=False)
    full.include_breit = True
    full.correction_stack = CorrectionStack(
        se_backend=None, include_vp=False, include_wk_vp=False, include_breit=True
    )
    small = fast.old.vacancy_df.VacancyDF(z, target, m, ns=44, ks=7, corrections=False)
    small._convol_cache = fast.shared_df.EqualGridCache(small.bsp_data)
    seed = small.solve(tol=1e-9, orbital_tolerance=1e-8, max_iter=160)
    full.seed_orbitals = fast.seed.project_guess(seed, full.bsp_data)
    small._convol_cache.release_shared_banks()
    r = full.solve(tol=1e-10, orbital_tolerance=1e-8, max_iter=160)
    model = field.field.MagneticResponse(r, hole)
    chart = model.chart()
    initial = operators(
        r, model.unpack(chart, np.zeros_like(chart[1]))[0], m * run.breit.U_ME
    )
    if initial["spinor_sha256"] != run.breit.spinor_hash(r.orbitals_by_subshell()):
        raise ArithmeticError("zero-rotation mismatch")
    angles, trial = model.solve()
    final = operators(r, model.unpack(chart, angles)[0], m * run.breit.U_ME)
    derivative = field.directional(model, angles)
    model.dc.cache.release_shared_banks()
    d = r.solver_diagnostics
    return dict(
        job=[n, hole, ns],
        reference_Ha=model.reference,
        initial=initial,
        final=final,
        trial=trial,
        derivative=derivative,
        occupation={s.label: s.occupation for s in r.subshells},
        orbital_Ha={s.label: r.orbital_energies[s.label] for s in r.subshells},
        residual=r.residual,
        update=d["undamped_orbital_update_norm"],
        equation=d["relative_equation_residual"],
        nucleus=d["_nuclear_profile"],
    )


def worker(job):
    start = time.perf_counter()
    cpu = time.process_time()
    try:
        row = vacancy(*job)
    except (ArithmeticError, ValueError, RuntimeError) as e:
        row = dict(job=list(job), failure=repr(e))
    row.update(
        wall_s=time.perf_counter() - start,
        cpu_s=time.process_time() - cpu,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    print(
        *job,
        row.get("failure", "OK"),
        round(row["wall_s"], 2),
        row["peak_KiB"],
        flush=True,
    )
    return row


def write(path, data):
    path.write_text(json.dumps(data, allow_nan=False, ensure_ascii=False) + "\n")


def compute(path):
    if path.exists():
        raise FileExistsError(path)
    jobs = [(n, h, ns) for ns in GRIDS for n in reversed(PANEL) for h in HOLES]
    start = time.perf_counter()
    identity = solver_identity()
    data = dict(
        solver=identity,
        panel=PANEL,
        affinity=sorted(os.sched_getaffinity(0)),
        load_before=os.getloadavg()[0],
        rows=[],
    )
    with ProcessPoolExecutor(4, mp_context=mp.get_context("spawn")) as pool:
        for row in pool.map(worker, jobs):
            data["rows"].append(row)
            write(path, data)
    if identity != solver_identity():
        raise ValueError("solver changed")
    data.update(wall_s=time.perf_counter() - start, load_after=os.getloadavg()[0])
    write(path, data)


# Scoring is separate from the worker.
def neutral(job):
    n, ns, l = job
    start = time.perf_counter()
    cpu = time.process_time()
    state = magnetic.compute(job)
    print(*job, "neutral", state["peak_KiB"], flush=True)
    return dict(
        job=[n, ns, l],
        state=state,
        wall_s=time.perf_counter() - start,
        cpu_s=time.process_time() - cpu,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def live(data):
    """New process pool and independent SCFs for all 48 states."""
    if data["solver"] != solver_identity() or len(data["rows"]) != len(PANEL) * 6:
        raise ValueError("incomplete or changed calculation")
    if "live" in data:
        raise ValueError("already timed")
    start = time.perf_counter()
    load = os.getloadavg()[0]
    jobs = [(n, h, 120) for n in reversed(PANEL) for h in HOLES]
    with ProcessPoolExecutor(4, mp_context=mp.get_context("spawn")) as pool:
        parents = list(pool.map(neutral, [(n, 200, 11) for n in reversed(PANEL)]))
        holes = list(pool.map(worker, jobs))
    out = dict(
        neutral=parents,
        holes=holes,
        wall_s=time.perf_counter() - start,
        cpu_s=sum(row["cpu_s"] for row in parents + holes),
        peak_bound_KiB=4 * max(row["peak_KiB"] for row in parents + holes),
        load=[load, os.getloadavg()[0]],
        affinity=sorted(os.sched_getaffinity(0)),
    )
    return out


# Rebuild the line positions only after all calculations have finished.
def baseline():
    """Replay all archived poles and reference identities before pairing."""
    from docs.nist_causal import mag_score

    d = compare.read(mag_score.OUT)
    if d["sources"] != mag_score.sources() or d["report"] != mag_score.report(
        d["cases"]
    ):
        raise ValueError("stale C+B controls")
    primary = {n: row["200_11"] for n, row in d["cases"].items()}
    obs = {n: ref for n, ref, *_ in mag_score.panel.rows()}
    old = (
        compare.read(fast.HERE / "fast.json")["runs"][1]["states"]
        | compare.read(heavy.OUT)["cases"]
        | compare.read(blind.RAW)["cases"]
    )
    return primary, obs, old, d["report"]


def check_row(row, prior):
    if "failure" in row:
        raise ArithmeticError(row["failure"])
    n, h, ns = row["job"]
    z, m, c = PANEL[n]
    shells = run.kl.ke._parent(z, c)
    expected = {
        s.label: s.occupation - int(s.label == run.kl.LABELS[h]) for s in shells
    }
    t = row["trial"]
    initial, final = row["initial"], row["final"]
    dc, b = row["reference_Ha"]
    kappa = next(s.kappa for s in shells if s.label == run.kl.LABELS[h])
    rotations = sum(s.kappa == kappa for s in shells) - 1
    if not (
        row["nucleus"] == (prior[h]["state"] if n in xes.PANEL else prior[h])["nucleus"]
        and row["nucleus"]["requested_mass_number"] == m
        and row["occupation"] == expected
        and row["orbital_Ha"].keys() == expected.keys()
        and all(-np.inf < x < 0 for x in row["orbital_Ha"].values())
        and 0 <= row["residual"] <= 1e-9
        and 0 <= row["update"] <= 1e-8
        and 0 <= row["equation"] <= 1e-10
        and 0 <= t["gradient_Ha"] < 1e-7
        and 0 <= t["gram"] < 1e-7
        and 0.99 <= t["minimum_retained"] <= 1 + 1e-7
        and t["occupied_rotations"] == rotations < t["dimension"]
        and 0 < t["angle_norm"] <= 0.1
        and abs(t["dc_change_Ha"] - (t["dc_Ha"] - dc)) < 1e-12
        and abs(t["breit_change_Ha"] - (t["breit_Ha"] - b)) < 1e-12
        and abs(t["response_Ha"] - t["dc_change_Ha"] - t["breit_change_Ha"]) < 1e-12
        and initial["spinor_sha256"] != final["spinor_sha256"]
        and 0 < row["peak_KiB"] < 3 * 1024**2
    ):
        raise ValueError("vacancy stationarity, identity or budget")
    for endpoint, static in ((initial, b), (final, t["breit_Ha"])):
        q = endpoint["frozen_terms_Ha"]
        if not (
            len(endpoint["spinor_sha256"]) == 64
            and set(q) == set(field.AUX)
            and all(np.isfinite(v) for v in q.values())
            and np.isfinite(endpoint["finite_Ha"])
            and 0 < q["wk"] < -q["vp"]
            and abs(static - endpoint["dbsr_Ha"]) < 1e-9
            and abs(static - endpoint["static_Ha"]) < 1e-8
        ):
            raise ValueError("inconsistent endpoint ledger")
    deriv = row["derivative"]
    fd = np.dot([1, -8, 8, -1], deriv["values_Ha"]) / (12e-4)
    if not np.allclose(fd, deriv["finite_Ha"], rtol=0, atol=1e-12):
        raise ValueError("directional records changed")
    error = abs(fd - deriv["analytic_Ha"])
    if not (
        error[0] < 2e-6
        and error[1] < 2e-8
        and abs(sum(deriv["analytic_Ha"])) <= t["gradient_Ha"] + 1e-12
    ):
        raise ValueError("stationary derivative")
    if ns == 120:
        p = prior[h]
        if n in xes.PANEL:
            s = p["state"]
            p = s | p["op"] | {"shabaev_Ha": s["se_Ha"]["shabaev"]}
        v = p["terms_Ha"]
        q = initial["frozen_terms_Ha"]
        if not (
            p["spinor_sha256"] == initial["spinor_sha256"]
            and p["orbital_Ha"] == row["orbital_Ha"]
            and p["occupation"] == expected
            and (p["J2"], p["parity"]) == run.breit.HOLES[h]
        ):
            raise ValueError("reference spinor or angular identity")
        np.testing.assert_allclose(
            [
                dc,
                b,
                q["vp"],
                q["wk"],
                q["shabaev"],
                q["nms"],
                q["sms"],
                initial["finite_Ha"],
            ],
            [
                v["DF"],
                v["Breit"],
                v["VP"],
                p["wk_Ha"],
                p["shabaev_Ha"],
                p["delta_Ha"]["nms"],
                p["delta_Ha"]["sms"],
                p["finite_Ha"],
            ],
            atol=1e-9,
            rtol=0,
        )
    return error


def ledger(row, key):
    """Hole energy, in Ha. Remove the static part of the finite trace once."""
    if key == "initial":
        dc, b = row["reference_Ha"]
    elif key == "final":
        dc, b = row["trial"]["dc_Ha"], row["trial"]["breit_Ha"]
    else:
        raise ValueError("unknown endpoint")
    terms = row[key]
    return dict(
        dc=dc,
        breit=b,
        frequency=terms["finite_Ha"] - terms["static_Ha"],
        **terms["frozen_terms_Ha"],
    )


def lines(energies):
    return compare.old.doublet(
        *((energies["K"] - energies[h]) * HARTREE_EV for h in ("L2", "L3"))
    )


def rebuild(states, parent):
    # Parent self-energies are electron poles. Their signs reverse in a hole energy.
    poles = parent["terms"]["1"]
    if set(states) != set(HOLES) or set(poles) != set(HOLES):
        raise ValueError("incomplete doublet")
    bare = {h: ledger(states[h], "initial") for h in HOLES}
    end = {h: ledger(states[h], "final") for h in HOLES}
    effects = {k: lines({h: end[h][k] - bare[h][k] for h in HOLES}) for k in bare["K"]}

    def energy(terms):
        return lines(
            {
                h: sum(terms[h].values())
                - run.kl.hole_self_energy.Pole(**poles[h]).beyond_spherical
                for h in HOLES
            }
        )

    original, new = energy(bare), energy(end)
    missing = compare.combine(new, original, -1)
    for k, v in missing.items():
        if not abs(sum(a[k] for a in effects.values()) - v) < 1e-8:
            raise ValueError("nonclosing orbital response")
    return dict(original=original, new=new, delta=missing, effects=effects)


def live_check(data, primary, batch):
    """Require the independent full chain to match the archived parents and fresh vacancies."""
    if len(data["neutral"]) != len(PANEL) or len(data["holes"]) != len(PANEL) * len(
        HOLES
    ):
        raise ValueError("incomplete timed chain")
    if set(tuple(row["job"]) for row in data["holes"]) != {
        (n, h, 120) for n in PANEL for h in HOLES
    }:
        raise ValueError("vacancy identity")
    if set(tuple(row["job"]) for row in data["neutral"]) != {
        (n, 200, 11) for n in PANEL
    }:
        raise ValueError("neutral identity")
    rows = data["neutral"] + data["holes"]
    if not (
        0 < data["wall_s"] < np.inf
        and 0 < data["cpu_s"] == sum(r["cpu_s"] for r in rows)
        and 0
        < data["peak_bound_KiB"]
        == 4 * max(r["peak_KiB"] for r in rows)
        < 12 * 1024**2
    ):
        raise ValueError("timing budget")

    def physical(r):
        return {
            k: v
            for k, v in r.items()
            if k not in ("wall_s", "cpu_s", "peak_KiB", "scf_s", "diagram_s")
        }

    for row in data["holes"]:
        if physical(row) != physical(batch[tuple(row["job"])]):
            raise ValueError("timed vacancy drift")
    for row in data["neutral"]:
        n = row["job"][0]
        if physical(row["state"]) != physical(primary[n]):
            raise ValueError("timed parent drift")


def controls():
    from docs.nist_causal import mag_score

    return {
        str(path.relative_to(xes.ROOT)): xes.digest(path)
        for path in (
            Path(__file__).resolve(),
            mag_score.OUT,
            xes.HERE / "nist.json",
            heavy.TABLE,
            Path(mag_score.panel.lab.__file__).resolve(),
            Path(compare.old.__file__).resolve(),
        )
    }


def import_pairs(read):
    """Extract a fixed family of L differences from the original tab files."""
    import csv

    from docs.nist_poles import independent

    targets = {f"L{i}M{j}" for i in (2, 3) for j in range(1, 6)}
    out = {}
    for n in blind.PANEL:
        url = xes.URL.format(n)
        blob = read(n, url)
        digest = hashlib.sha256(blob).hexdigest()
        if digest != independent.TABLES[n]:
            raise ValueError("unknown NIST export")
        records = list(csv.reader(blob.decode().splitlines(), delimiter="\t"))
        rows = {r[2]: r for r in records[5:] if len(r) > 2 and r[2] in targets}
        if set(rows) != targets:
            raise ValueError("missing NIST row")
        lines = {}
        for j in range(1, 6):
            pair = [rows[f"L{i}M{j}"] for i in (2, 3)]
            if not all(len(r) == 13 and r[0] == n and not r[1] for r in pair):
                raise ValueError("wrong transition")
            if not all(all(r[3:7]) and not r[11] and r[12] for r in pair):
                continue
            for r in pair:
                lines[r[2]] = dict(
                    theory_eV=float(r[3]),
                    theory_unc_eV=float(r[4]),
                    direct_eV=float(r[5]),
                    direct_unc_eV=float(r[6]),
                    ref=r[12],
                )
        out[n] = dict(
            sha256=digest,
            url=url,
            lines=lines,
            numeric_sha256=numeric(lines),
            direct_sha256=direct_hash(lines),
        )
    return out


def numeric(lines):
    return hashlib.sha256(
        json.dumps(lines, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def direct_hash(lines):
    """Only observations and assigned uncertainties, ordered by transition key."""
    return numeric(
        [[lines[k]["direct_eV"], lines[k]["direct_unc_eV"]] for k in sorted(lines)]
    )


def independent_channels(pairs, calculations, obs):
    """Differences cancel a common final hole and avoid the K state altogether."""
    from docs.nist_poles import independent

    out = {}
    if set(pairs) != set(blind.PANEL):
        raise ValueError("incomplete L panel")
    for n, entry in pairs.items():
        lines = entry["lines"]
        if (
            entry["url"] != xes.URL.format(n)
            or entry["sha256"] != independent.TABLES[n]
            or numeric(lines) != entry["numeric_sha256"]
            or direct_hash(lines) != entry["direct_sha256"]
            or set(lines) != {f"L{i}M{j}" for i in (2, 3) for j in range(1, 5)}
        ):
            raise ValueError("L panel identity")
        k = obs[n]
        split = k["KL3"]["direct_eV"] - k["KL2"]["direct_eV"]
        radius = k["KL3"]["direct_unc_eV"] + k["KL2"]["direct_unc_eV"]
        for j in range(1, 5):
            a, b = (lines[f"L{i}M{j}"] for i in (2, 3))
            measured = a["direct_eV"] - b["direct_eV"]
            half = a["direct_unc_eV"] + b["direct_unc_eV"]
            predicted = calculations[n]["new"]["splitting"]
            theory = a["theory_eV"] - b["theory_eV"]
            out[f"{n}-M{j}"] = dict(
                direct=measured,
                unc_sum=half,
                atomx_minus_direct=predicted - measured,
                theory_minus_direct=theory - measured,
                direct_minus_K=measured - split,
                gap=max(abs(measured - split) - radius - half, 0.0),
            )
    return out


def report(data):
    if data["solver"] != solver_identity() or data["panel"] != {
        k: list(v) for k, v in PANEL.items()
    }:
        raise ValueError("stale response calculation")
    primary, obs, old, r = baseline()
    rows = {tuple(v["job"]): v for v in data["rows"]}
    if len(rows) != len(data["rows"]) or rows.keys() != {
        (n, h, s) for n in PANEL for h in HOLES for s in GRIDS
    }:
        raise ValueError("vacancy coverage")
    live_check(data["live"], primary, rows)
    defects = [check_row(v, old[v["job"][0]]) for v in rows.values()]
    records = {}
    error = {k: r["errors_eV"][k] for k in ("C+B", "theory")}
    paired = error["paired"] = {}
    drifts = {}
    max_reference = 0.0
    for n in PANEL:
        if any(
            rows[n, h, ns]["nucleus"] != primary[n]["nucleus"]
            for ns in GRIDS
            for h in HOLES
        ):
            raise ValueError("unmatched parent")
        main, other = [
            rebuild({h: rows[n, h, s] for h in HOLES}, primary[n]) for s in GRIDS
        ]
        ref = compare.old.doublet(*(obs[n][l]["direct_eV"] for l in xes.LINES))
        base = compare.combine(main["original"], ref, -1)
        max_reference = max(
            max_reference, *(abs(v - base[k]) for k, v in error["C+B"][n].items())
        )
        records[n] = main
        paired[n] = compare.combine(main["new"], ref, -1)
        drifts[n] = {
            key: compare.combine(other[key], main[key], -1) for key in ("new", "delta")
        }
    mx = max(
        abs(a) for group in drifts.values() for d in group.values() for a in d.values()
    )
    if not (max_reference < 1e-8 and mx < 0.01):
        raise ValueError(f"reference or grid drift {max_reference}, {mx}")
    sensitivity = compare.sensitivity(
        {"unclipped": paired, "NIST": error["theory"]},
        {n: {"lines": obs[n]} for n in PANEL},
    )
    metrics = {k: compare.old.score(v) for k, v in error.items()}
    signed = [r[l] for r in paired.values() for l in xes.LINES]
    return dict(
        signed_mean_eV=np.mean(signed),
        rmse_eV=np.sqrt(np.mean(np.square(signed))),
        errors_eV=error,
        summary=metrics,
        states_eV=records,
        grid_eV=drifts,
        sensitivity=sensitivity,
        matched_L_eV=independent_channels(data["lm"], records, obs),
        max_control_eV=max_reference,
        max_grid_eV=mx,
        max_directional_error_Ha=np.max(defects, axis=0).tolist(),
        wins={
            k: sum(
                abs(paired[n][l]) < abs(error[k][n][l])
                for n in PANEL
                for l in xes.LINES
            )
            for k in ("C+B", "theory")
        },
        passes={
            k: all(metrics["paired"][j] < metrics[k][j] for j in compare.old.GATES)
            for k in ("C+B", "theory")
        },
    )


def replay(data):
    if data["controls"] != controls() or data["report"] != report(data):
        raise ValueError("source or result mismatch")
    return data["report"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", nargs="?", type=Path, default=ARCHIVE)
    p.add_argument("--solve", action="store_true")
    p.add_argument("--tables", type=Path)
    args = p.parse_args()
    if args.solve:
        if not args.tables:
            p.error("--solve requires a directory containing Hg.tsv and Yb.tsv")
        compute(args.path)
        data = compare.read(args.path)
        # The archived batch has JSON arrays, the in-memory solver also returns tuples.
        data["live"] = json.loads(json.dumps(live(data), allow_nan=False))
        data["lm"] = import_pairs(
            lambda n, url: (args.tables / f"{n}.tsv").read_bytes()
        )
        data["controls"] = controls()
        data["report"] = report(data)
        write(args.path, data)
    data = compare.read(args.path)
    if (
        args.tables
        and import_pairs(lambda n, url: (args.tables / f"{n}.tsv").read_bytes())
        != data["lm"]
    ):
        raise ValueError("independent measurements changed")
    print(replay(data)["summary"])
