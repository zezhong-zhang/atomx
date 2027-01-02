"""Fresh-process ABBA for Fe XVII absorption in the 89- and 860-CSF spaces."""

import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np

BASE = "79160958f2506d160a32a5ace1683a57c4ce4366"
HERE = Path(__file__).resolve().parent
FILES = ("atom.py", "atom_inputs.py", "physics/csf/matrix.py", "methods/csf/solver.py")
EXTRA = (
    "methods/csf/frozen.py",
    "physics/csf/static_blocks.py",
    "physics/csf/scalar_batch.py",
)
# The second solver is also historical. Pin its source independently of HEAD.
ORBITAL_DIGEST = "94a6314aed7a82d83cb5024773b55c52b1bd0ee10f3b684da7a481f0aadd8d6b"
BASE_DIGEST = "4974dc33d6fb4566e81b910df4ebaa0e01ed2dbc1434c3a43449e1ebbafa7253"
THREADS = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
)
ORDER = ("standard", "orbital", "orbital", "standard")


def source(folder, *, legacy=False):
    return {
        f: hashlib.sha256((folder / f).read_bytes()).hexdigest()
        for f in (FILES if legacy else FILES + EXTRA)
    }


def worker(engine, doubles):
    """The only instrumentation wraps whole solver calls in this child process."""
    from unittest.mock import patch

    import atomx
    from atomx import Atom, Correlation
    from atomx.methods.csf import solver
    from docs.spectra_atlas.reference_set import configs

    stages = {"df": [], "ci": []}

    def measured(fn, key):
        def run(*args, **kwargs):
            start = time.perf_counter()
            result = fn(*args, **kwargs)
            stages[key].append(time.perf_counter() - start)
            return result

        return run

    kwargs = {} if engine == "standard" else dict(exchange_contraction=engine)
    from contextlib import nullcontext

    static = nullcontext()
    if engine == "orbital":
        from atomx.methods.csf import frozen

        static = patch.object(
            frozen, "solve_static", measured(frozen.solve_static, "ci")
        )
    if doubles:
        from functools import partial

        from docs.spectra_atlas import fe_double as sd

        with (
            patch.object(
                solver.DFSolver, "solve", measured(solver.DFSolver.solve, "df")
            ),
            patch.object(solver, "ci_solve", measured(solver.ci_solve, "ci")),
            static,
            patch.object(sd, "MCDHFSolver", partial(sd.MCDHFSolver, **kwargs)),
        ):
            result = sd.run("d4")
        return dict(
            engine=engine,
            source=source(Path(atomx.__file__).parent, legacy=engine == "standard"),
            cpu=time.process_time(),
            stages=stages,
            result=result,
        )
    atom = Atom(
        Z=26,
        charge=16,
        config=configs(4),
        correlation=Correlation(
            j_resolved_csfs=True, radial_optimization="fac_frozen", **kwargs
        ),
        corrections="breit+qed",
    )
    with (
        patch.object(solver.DFSolver, "solve", measured(solver.DFSolver.solve, "df")),
        patch.object(solver, "ci_solve", measured(solver.ci_solve, "ci")),
        static,
        warnings.catch_warnings(record=True) as w,
    ):
        warnings.simplefilter("always", RuntimeWarning)
        atom.solve()
    r = atom._result
    if (
        not r.converged
        or not r.solver_diagnostics["_inner_converged"]
        or r.solver_diagnostics["_breit_mode"] != "operator"
    ):
        raise ArithmeticError("invalid structure")
    start = time.perf_counter()
    lines = atom.transitions(["E1"], gauge="both", ground_only=True)
    stages["e1"] = time.perf_counter() - start
    if any(
        t.initial_state_index or t.photon_approximation != "finite_wavelength"
        for t in lines
    ):
        raise ArithmeticError("unexpected state")
    return dict(
        engine=engine,
        source=source(Path(atomx.__file__).parent, legacy=engine == "standard"),
        stages=stages,
        cpu=time.process_time(),
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        affinity=sorted(os.sched_getaffinity(0)),
        warnings=sorted(set(str(item.message) for item in w)),
        residual=r.solver_diagnostics["_inner_residual"],
        states=r.state_energies.tolist(),
        J2=r.state_J2.tolist(),
        parity=r.state_parity.tolist(),
        lines=[
            [
                int(t.final_state_index),
                t.energy_eV,
                t.f_value,
                t.gauge_ratio,
                t.reduced_matrix_element_au,
            ]
            for t in lines
        ],
    )


def check_double(run):
    """Check both gauges, all retained signed P/Q blocks and state labels."""
    from docs.spectra_atlas import fe_double as sd

    base = json.loads((HERE / "fe_double.json").read_bytes())["runs"]["d4"]
    r = run["result"]
    left = sd.select(base, "d4")
    right = sd.select(r, "d4")
    if (
        r["warnings"] != base["warnings"]
        or r["iterations"] != base["iterations"]
        or [x["upper"] for x in left] != [x["upper"] for x in right]
    ):
        raise ValueError("changed d4 reference")
    diff = abs(r["ground_Ha"] - base["ground_Ha"])
    if not diff < 1.0e-9:
        raise ValueError("ground state changed")
    errors = [diff, 0.0, 0.0, 0.0]
    for a, b in zip(base["lines"], r["lines"], strict=True):
        if a["upper"] != b["upper"] or set(a["weights"]) != set(b["weights"]):
            raise ValueError("d4 state identity")
        errors[1] = max(errors[1], abs(a["energy"] - b["energy"]))
        errors[2] = max(
            errors[2], *(abs(a["weights"][k] - v) for k, v in b["weights"].items())
        )
        for key in ("length", "velocity"):
            errors[3] = max(
                errors[3], float(np.max(np.abs(np.subtract(a[key], b[key]))))
            )
    if not (errors[1] < 1e-8 and max(errors[2:]) < 1e-9):
        raise ValueError("d4 spectrum changed")
    return errors


def digest(src):
    return hashlib.sha256(json.dumps(src, sort_keys=True).encode()).hexdigest()


def series(data):
    runs = data["runs"]
    if data["base"] != BASE or tuple(q["engine"] for q in runs) != ORDER:
        raise ValueError("protocol")
    if (
        digest(data["sources"]["orbital"]) != ORBITAL_DIGEST
        or digest(data["sources"]["standard"]) != BASE_DIGEST
    ):
        raise ValueError("solver source")
    return metrics(data)


def metrics(data):
    """Measure both protocols against the same signed independent snapshots."""
    runs = data["runs"]
    double = data["doubles"]
    drift = np.zeros(4)
    eigen = 0.0
    peak = 0.0
    first = runs[0]
    affinity = (first["result"]["clock"] if double else first)["affinity"]
    if not double:
        base = json.loads((HERE / "reference_set.json").read_bytes())["runs"]["bq4"]
        raw = np.array(
            [
                [
                    r[k]
                    for k in (
                        "upper",
                        "energy",
                        "f",
                        "velocity_over_length",
                        "amplitude",
                    )
                ]
                for r in base["lines"]
            ]
        )
    for q in runs:
        if q["source"] != data["sources"][q["engine"]]:
            raise ValueError("source")
        if double:
            clock = q["result"]["clock"]
            if not clock["wall"] < q["wall"]:
                raise ValueError("process time")
            drift = np.maximum(drift, check_double(q))
        else:
            clock = q
            if (
                q["warnings"] != base["warnings"]
                or len(q["states"]) != 89
                or not np.isfinite(q["states"]).all()
                or q["J2"] != first["J2"]
                or q["parity"] != first["parity"]
                or not 0 <= q["residual"] < 1e-5
            ):
                raise ValueError("changed states, QED coverage or stationarity")
            z = np.array(q["lines"])
            np.testing.assert_array_equal(raw[:, 0], z[:, 0])
            np.testing.assert_allclose(raw[:, 1:], z[:, 1:], atol=1e-8, rtol=0)
            np.testing.assert_allclose(first["states"], q["states"], atol=1e-9, rtol=0)
            drift = np.maximum(drift, np.max(np.abs(raw[:, 1:] - z[:, 1:]), axis=0))
            eigen = max(
                eigen, float(np.max(np.abs(np.subtract(first["states"], q["states"]))))
            )
        s = q["stages"]
        e1 = [] if double else [s["e1"]]
        if (
            len(q["load"]) < 2
            or not all(0 <= v < np.inf for v in q["load"])
            or len(s["df"]) != 2
            or len(s["ci"]) != 3
            or clock["affinity"] != affinity
            or len(affinity) != 1
            or not all(
                0 < v < np.inf
                for v in [*s["df"], *s["ci"], *e1, q["cpu"], clock["peak_KiB"]]
            )
            or not sum(s["df"] + s["ci"] + e1) < q["wall"] < np.inf
        ):
            raise ValueError("timing scope")
        peak = max(peak, max(q["load"]))

    def ratio(values):
        a, b, c, d = values
        return [a / b, d / c, (a + d) / (b + c)]

    wall = [r["wall"] for r in runs]
    extra = (
        dict(d4_differences=drift.tolist())
        if double
        else dict(states_Ha=eigen, max_line_difference=drift.tolist())
    )
    return dict(
        wall=wall,
        ratios=ratio(wall),
        controlled=peak < 16,
        peak=peak,
        cpu=ratio([r["cpu"] for r in runs]),
        df=ratio([sum(r["stages"]["df"]) for r in runs]),
        ci=ratio([sum(r["stages"]["ci"]) for r in runs]),
        rss_MiB=[
            (r["result"]["clock"] if double else r)["peak_KiB"] / 1024 for r in runs
        ],
        **extra,
    )


def summary(data):
    if (
        data["doubles"]
        or not data["sd"]["doubles"]
        or data["sd"]["sources"] != data["sources"]
    ):
        raise ValueError("expected matched 89 and 860 CSF runs")
    return dict(single=series(data), double=series(data["sd"]))


def benchmark(before, after, diagnostic, doubles):
    roots = dict(standard=before.resolve(), orbital=after.resolve())
    data = measure(
        roots, BASE, ORDER, source, diagnostic, doubles, Path(__file__).resolve()
    )
    series(data)
    return data


def measure(roots, revision, order, identify, diagnostic, doubles, program):
    if any(os.getenv(k) != "1" for k in THREADS) or len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError("need one CPU and single thread")
    data = dict(
        doubles=doubles,
        base=revision,
        sources={
            k: identify(v / "atomx", legacy=k == "standard") for k, v in roots.items()
        },
        runs=[],
    )
    for engine in order:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "result"
            loads = [os.getloadavg()[0]]
            if max(loads) >= 16 and not diagnostic:
                raise RuntimeError("load guard")
            start = time.perf_counter()
            env = dict(
                os.environ,
                PYTHONPATH=os.pathsep.join([str(roots[engine]), str(HERE.parents[1])]),
            )
            with subprocess.Popen(
                [
                    sys.executable,
                    str(program),
                    *(["--doubles"] if doubles else []),
                    "--worker",
                    engine,
                    str(out),
                ],
                env=env,
            ) as proc:
                while proc.poll() is None:
                    try:
                        proc.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        loads.append(os.getloadavg()[0])
                if proc.returncode:
                    raise RuntimeError("worker failed")
            wall = time.perf_counter() - start
            loads.append(os.getloadavg()[0])
            if max(loads) >= 16 and not diagnostic:
                raise RuntimeError("load guard")
            q = json.loads(out.read_bytes())
            q.update(wall=wall, load=loads)
            data["runs"].append(q)
            print(engine, wall, max(loads), flush=True)
    return data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("file", nargs="?", type=Path)
    p.add_argument("--worker", choices=set(ORDER))
    p.add_argument("--before", type=Path)
    p.add_argument("--after", type=Path, default=Path("src"))
    p.add_argument("--doubles", action="store_true")
    p.add_argument("--diagnostic", action="store_true")
    p.add_argument("--combine", nargs=2, type=Path)
    a = p.parse_args()
    if a.worker:
        d = worker(a.worker, a.doubles)
    elif a.combine:
        d, sd = [json.loads(f.read_bytes()) for f in a.combine]
        d.update(sd=sd)
        d["report"] = summary(d)
    elif a.before:
        d = benchmark(a.before, a.after, a.diagnostic, a.doubles)
    else:
        d = json.loads((HERE / "fe_fast.json").read_bytes())
        assert summary(d) == d["report"]
        print(d["report"])
        return
    with a.file.open("x") as out:
        out.write(json.dumps(d, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
