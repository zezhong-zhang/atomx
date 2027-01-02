"""Cold-process fixed bath ABBA. Copy both Python trees before timing."""

import hashlib
import json
import os
import platform
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve()
SOLVER = "atomx/embedding/ed_dmft.py"
LABELS = ("dense", "components", "components", "dense")
LIMITS = dict(
    ground_eV=1e-8,
    occupation=1e-8,
    weights=1e-8,
    moment=1e-8,
    residues=1e-8,
    green=2e-8,
    sigma=1e-6,
)
MAX_LOAD = 16
AS_CAP = 5 * 1024**3


def digest(data):
    return hashlib.sha256(data).hexdigest()


def tree_hash(root):
    h = hashlib.sha256()
    for p in sorted((root / "atomx").rglob("*.py")):
        h.update(p.relative_to(root).as_posix().encode() + b"\0")
        h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def copies(source, tmp):
    """A differs from B in exactly the eigensolver call inside solve_ed.need."""
    snapshot = tree_hash(source)
    trees = {}
    for arm in ("dense", "components"):
        dest = tmp / arm
        shutil.copytree(
            source / "atomx",
            dest / "atomx",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.nbc", "*.nbi"),
        )
        if tree_hash(dest) != snapshot:
            raise ValueError("inconsistent copy")
        if arm == "dense":
            f = dest / SOLVER
            before = f.read_bytes()
            call = b"ev, vec = _sector_eigh(H)"
            if before.count(call) != 1:
                raise ValueError("review the dense control against current solve_ed")
            f.write_bytes(before.replace(call, b"ev, vec = np.linalg.eigh(H)"))
        trees[arm] = dest
    if tree_hash(source) != snapshot:
        raise ValueError("source changed during isolation")
    return trees


def worker():
    signal.alarm(300)
    resource.setrlimit(resource.RLIMIT_AS, (AS_CAP, AS_CAP))
    import numpy as np
    import scipy

    from atomx.embedding import dmft
    from atomx.embedding import ed_dmft as ed

    if Path(ed.__file__).resolve() != Path.cwd() / SOLVER:
        raise ValueError("wrong worker source")
    e = np.array([1.3, 0, 0, 1.3, 0]) - 56.0
    b = np.array([-60.0, -61.0, -61.0, -60.0, -61.0])
    v = np.array([2.0, 1.0, 1.0, 2.0, 1.0])
    t = time.perf_counter()
    sol = ed.solve_ed(e, b, v, dmft.slater_from_UJ(8.0, 1.0), -4.0, spins=(0, 1))
    solve = time.perf_counter() - t
    z = np.linspace(-70.0, 30.0, 257) + 0.5j
    residues, greens, sigmas = [], [], []

    def evaluate(poles):
        p, r = poles
        if np.any(r < 0):
            raise ArithmeticError("negative residue")
        return (r / (z[:, None] - p)).sum(axis=1)

    for i in range(5):
        for spin in range(2):
            gp = sol.poles_s[i, spin]
            residues.append(float(sum(gp[1])))
            greens.append(evaluate(gp))
            sigmas.append(
                sol.sigma_inf_s[i, spin] + evaluate(sol.sigma_poles_s[i, spin])
            )

    def real_pair(x):
        return np.stack([np.real(x), np.imag(x)]).tolist()

    arrays = dict(
        ground_eV=sol.E0,
        occupation=float(sol.n_d_imp),
        weights=[float(sol.weights.get(i, 0.0)) for i in range(11)],
        moment=float(sol.moment),
        residues=residues,
        green=real_pair(greens),
        sigma=real_pair(sigmas),
    )
    result = dict(
        solver_sha256=digest(Path(ed.__file__).read_bytes()),
        numpy=np.__version__,
        scipy=scipy.__version__,
        pid_affinity=sorted(os.sched_getaffinity(0)),
        sector=int(sol.N0),
        ties=sol.tied_sectors,
        solve_wall_s=solve,
        arrays=arrays,
    )
    print(json.dumps(result, allow_nan=False))


def compare(case, reference):
    import numpy as np

    if case.keys() != LIMITS.keys() or reference.keys() != LIMITS.keys():
        raise ValueError("incomplete comparison")
    diffs = {}
    for name, limit in LIMITS.items():
        a, b = np.array(case[name]), np.array(reference[name])
        if a.shape != b.shape or not a.size:
            raise ValueError("shape mismatch")
        delta = a - b
        if name in ("green", "sigma"):
            if delta.shape != (2, 10, 257):
                raise ValueError("frequency or spin identity")
            delta = delta[0] + 1j * delta[1]
        error = float(np.max(np.abs(delta)))
        if not error <= limit:
            raise ValueError(f"{name} changed by {error}, limit {limit}")
        diffs[name] = error
    return diffs


def check(report):
    """Recheck protocol and load gates, excluding any wall clock assertions."""
    import math

    rows = report["runs"]
    if tuple(r["arm"] for r in rows) != LABELS or report["limits"] != LIMITS:
        raise ValueError("protocol")
    for r in rows:
        if (
            r["sector"] != 17
            or r["ties"] != [17]
            or r["pid_affinity"] != report["cpu"]
            or r["solver_sha256"] != report["solvers"][r["arm"]]
            or r["delta"].keys() != LIMITS.keys()
            or any(not 0 <= r["delta"][k] <= limit for k, limit in LIMITS.items())
            or not 0 < r["solve_wall_s"] <= r["process_wall_s"]
            or not all(
                math.isfinite(r[key])
                for key in ("peak_KiB", "cpu_s", "process_wall_s", "solve_wall_s")
            )
            or r["peak_KiB"] <= 0
            or r["cpu_s"] <= 0
        ):
            raise ValueError("worker identity or accuracy")
    if any(
        len(r["loads"]) != 2 or any(not 0 <= x < MAX_LOAD for x in r["loads"])
        for r in rows
    ):
        return None
    return sum(r["process_wall_s"] for r in rows if r["arm"] == "dense") / sum(
        r["process_wall_s"] for r in rows if r["arm"] == "components"
    )


def run(tmp):
    source = HERE.parents[2] / "src"
    trees = copies(source, tmp)
    cpu = sorted(os.sched_getaffinity(0))
    if len(cpu) != 1:
        raise ValueError("pin one CPU")
    result = dict(
        cpu=cpu,
        base=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=source, text=True
        ).strip(),
        python=platform.python_version(),
        host=platform.machine(),
        sources={k: tree_hash(v) for k, v in trees.items()},
        solvers={k: digest((v / SOLVER).read_bytes()) for k, v in trees.items()},
        limits=LIMITS,
        runs=[],
    )
    for j, arm in enumerate(LABELS):
        root = trees[arm]
        env = dict(
            os.environ,
            PYTHONPATH=str(root),
            PYTHONDONTWRITEBYTECODE="1",
            NUMBA_CACHE_DIR=str(tmp / f"numba{j}"),
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            NUMBA_NUM_THREADS="1",
            BLIS_NUM_THREADS="1",
        )
        before = os.getloadavg()[0]
        t = time.perf_counter()
        proc = subprocess.Popen(
            [sys.executable, str(HERE), "--worker"],
            env=env,
            cwd=root,
            stdout=subprocess.PIPE,
        )
        try:
            # Drain stdout before wait4 so that large arrays cannot block a worker.
            with proc.stdout as pipe:
                payload = pipe.read()
            _, status, stats = os.wait4(proc.pid, 0)
            proc.returncode = os.waitstatus_to_exitcode(status)
        finally:
            if proc.returncode is None:
                proc.kill()
                proc.wait()
        wall = time.perf_counter() - t
        after = os.getloadavg()[0]
        if proc.returncode:
            raise RuntimeError(f"{arm} worker failed: {proc.returncode}")
        row = json.loads(payload)
        obs = row.pop("arrays")
        if j == 0:
            reference = obs
        row.update(
            arm=arm,
            loads=[before, after],
            process_wall_s=wall,
            cpu_s=stats.ru_utime + stats.ru_stime,
            peak_KiB=stats.ru_maxrss,
            delta=compare(obs, reference),
            data_sha256=digest(json.dumps(obs, sort_keys=True).encode()),
            ground_eV=obs["ground_eV"],
            occupation=obs["occupation"],
            moment=obs["moment"],
            residues=obs["residues"],
        )
        result["runs"].append(row)
        print(f"{arm} {wall:.4f}s", file=sys.stderr, flush=True)
    result["controlled_ratio"] = check(result)
    return result


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        worker()
    else:
        with tempfile.TemporaryDirectory() as tmp:
            print(json.dumps(run(Path(tmp)), sort_keys=True, indent=2, allow_nan=False))
