"""Fe XVII with K-shell correlation in the same n<=4 single/double space."""

from __future__ import annotations

import hashlib
import json
import os
import re
import resource
import subprocess
import time
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np

from docs.spectra_atlas import fe_double as sd

# full J count, retained 0+, 1-, maximum fixed-M determinant bound
SPACE = {
    "d4": (5627, 238, 554, 2815),
    "kl": (8889, 369, 886, 4457),
    "kk": (9114, 386, 912, 4570),
}
SPACE["dc"] = SPACE["dcb"] = SPACE["d4"]
FAC_SPACE = {**SPACE, "nomass": SPACE["d4"]}
VIRTUAL = ["3s", "3p", "3d", "4s", "4p", "4d", "4f"]


def space(name):
    """Append all CSFs for each selected hole number in the two E1 sectors."""
    _, lo, hi, _ = SPACE[name]
    csfs = sd.space("d4")
    if name in ("kl", "kk"):
        for cfg in sd.generate_sd_excitations(sd.ref.configs(4)[0], VIRTUAL, [], 2):
            k = sum(q for n, _, q in sd.parse_nr_shells(cfg) if n == 1)
            if k == 2 or (name == "kl" and k == 0):
                continue
            csfs.extend(
                c
                for c in sd.enumerate_jj_csfs(cfg)
                if (c.total_J2, c.parity) in ((0, 1), (2, -1))
            )
    labels = [(c.total_J2, c.parity) for c in csfs]
    if (labels.count((0, 1)), labels.count((2, -1))) != (lo, hi):
        raise ValueError("incomplete K-hole sector")
    return csfs


def run(name):
    load = os.getloadavg()[0]
    start = time.perf_counter()
    cpu = time.process_time()
    csfs = space(name)
    solver = sd.MCDHFSolver(
        Z=26,
        csfs=csfs,
        ns=113,
        ks=9,
        include_breit=name != "dc",
        include_qed=name not in ("dc", "dcb"),
        qed_se_method="auto",
        radial_optimization="fac_frozen",
        exchange_contraction="orbital",
        max_determinants=SPACE[name][3],
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        r = solver.solve(max_iter=40, scf_tol=1e-5)
    if not (
        r.converged
        and r.solver_diagnostics["_inner_converged"]
        and r.solver_diagnostics.get("_breit_mode")
        == (None if name == "dc" else "operator")
        and r.state_J2[0] == 0
        and r.state_parity[0] == 1
        and np.all(np.diff(r.state_energies) >= 0)
    ):
        raise ArithmeticError("invalid ground or unconverged solve")
    elapsed = time.perf_counter() - start
    result = sd.optical(r, name)
    # sd's P projector includes reference + L singles. Here Q includes K singles too.
    for line in result["lines"]:
        line["weights"]["external"] = line["weights"].pop("doubles")
    result["clock"] = dict(
        structure=elapsed,
        wall=time.perf_counter() - start,
        cpu=time.process_time() - cpu,
        load=[load, os.getloadavg()[0]],
        affinity=sorted(os.sched_getaffinity(0)),
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    result["warnings"] = sorted(set(str(x.message) for x in caught))
    return result


def deck(name):
    if name not in FAC_SPACE:
        raise ValueError("unknown FAC model")
    base = (
        sd.fac_deck("d4")
        .replace("Closed('1s')\n", "")
        .replace("Config('2*", "Config('1s2 2*")
    )
    if name in ("dc", "dcb", "nomass"):
        controls = "SetMS(0,0)\n"
        if name in ("dc", "dcb"):
            controls += "SetSE(0)\nSetVP(0)\n"
        if name == "dc":
            controls += "SetBreit(0,0)\n"
        return base.replace("OptimizeRadial", controls + "OptimizeRadial")
    if name == "d4":
        return base
    doubles = ("3*2", "3*1 4*1", "4*2")
    extra = ["1s1 2*8 3*1", "1s1 2*8 4*1"] + ["1s1 2*7 " + q for q in doubles]
    if name == "kk":
        extra += ["2*8 " + q for q in doubles]
    return base.replace(
        "SetConfigEnergyMode",
        "".join(f"Config('{q}',group='e')\n" for q in extra) + "SetConfigEnergyMode",
    )


def run_fac(name, folder, exe):
    exe = exe.resolve(strict=True)
    if sd.ref.fac_pair.sha(exe.read_bytes()) != sd.ref.fac_pair.BINARY:
        raise ValueError("FAC binary")
    folder.mkdir()
    (folder / "run.sf").write_text(deck(name))
    load = os.getloadavg()[0]
    start = time.perf_counter()
    process = subprocess.run(
        [exe, "run.sf"],
        cwd=folder,
        check=True,
        capture_output=True,
        timeout=180,
    )
    used = resource.getrusage(resource.RUSAGE_CHILDREN)
    if (process.stdout + process.stderr).strip():
        raise ArithmeticError(
            f"unexpected FAC output {process.stdout} {process.stderr}"
        )
    clock = dict(
        wall=time.perf_counter() - start,
        cpu=used.ru_utime + used.ru_stime,
        peak_KiB=used.ru_maxrss,
        load=[load, os.getloadavg()[0]],
        affinity=sorted(os.sched_getaffinity(0)),
    )
    (folder / "clock.json").write_text(json.dumps(clock, allow_nan=False))
    return clock


@lru_cache(maxsize=len(SPACE))
def signature(name):
    return sd.signatures(space(name))


def selected(case, name):
    sd.validate_clock(case["clock"])
    _, lo, hi, _ = SPACE[name]
    if (
        case["model"] != name
        or case["csf"] != signature(name)
        or case["n_csf"] != 68 + lo + hi
        or case["iterations"] < 2
        or not np.isfinite(case["ground_Ha"])
        or not 0 <= case["inner_residual"] < 1e-5
        or not 0 <= case["magnetic_error"] < 1e-11
        or not 0 <= case["ground_q"] < 0.5
        or not 0 <= case["largest_satellite_p"] < 0.5
        or not 0 < case["clock"]["structure"] < case["clock"]["wall"]
    ):
        raise ValueError("Fe CI identity or residual")
    lines = []
    for q in case["lines"]:
        parts = np.array([q["length"], q["velocity"]])
        if (
            parts.shape != (2, 2, 2)
            or not np.isfinite(parts).all()
            or not 0 <= q["weights"]["external"] < 0.5
        ):
            raise ValueError("Fe P/Q projection")
        a, b = parts.sum(axis=(1, 2))
        lines.append(
            dict(
                q,
                amplitude=float(a),
                f=float(2 * q["energy"] * a * a / (3 * sd.HARTREE_EV)),
                velocity_over_length=float((b / a) ** 2),
            )
        )
    return sd.ref.select(lines, 4, False)


def check_control(control, original):
    """Switch contractions with the physical space fixed, before scoring K holes."""
    np.testing.assert_allclose(
        control["ground_Ha"], original["ground_Ha"], atol=1e-10, rtol=0
    )
    for a, b in zip(control["lines"], original["lines"], strict=True):
        if a["upper"] != b["upper"]:
            raise ValueError("different L root")
        np.testing.assert_allclose(a["energy"], b["energy"], atol=1e-8, rtol=0)
        for operator in ("length", "velocity"):
            np.testing.assert_allclose(a[operator], b[operator], atol=1e-10, rtol=0)


def fac_record(name, folder):
    """Archive native excerpts, along with the digests of unabridged tables."""
    if (folder / "run.sf").read_text() != deck(name):
        raise ValueError("FAC deck")
    out = dict(
        binary=sd.ref.fac_pair.BINARY,
        deck=sd.ref.fac_pair.sha(deck(name).encode()),
        clock=json.loads((folder / "clock.json").read_bytes()),
    )
    ids = set()
    for label, count in (("lev", FAC_SPACE[name][0]), ("tr", FAC_SPACE[name][2])):
        raw = (folder / label).read_bytes()
        rows = raw.decode().splitlines(keepends=True)
        start = next(i for i, r in enumerate(rows) if re.match(r"^\s*\d+\s", r))
        if len(rows) - start != count:
            raise ValueError("FAC incomplete table")
        if label == "lev":
            keep = [
                r
                for r in rows[start:]
                if r.split()[3:6:2] == ["1", "2"]
                and re.fullmatch(r"1\*2\.2\*7\.[34]\*1", r.split()[6])
            ]
            ids = {r.split()[0] for r in keep}
            keep.insert(0, rows[start])
        else:
            keep = [r for r in rows[start:] if r.split()[0] in ids]
        out[label] = dict(
            header="".join(rows[:start]), rows=keep, sha256=sd.ref.fac_pair.sha(raw)
        )
    return out


def fac_lines(name, raw):
    """Check the occupied 1s pair explicitly, without applying a photon cutoff."""
    sd.validate_clock(raw["clock"])
    if raw["binary"] != sd.ref.fac_pair.BINARY or raw["deck"] != sd.ref.fac_pair.sha(
        deck(name).encode()
    ):
        raise ValueError("FAC identity")
    sessions = []
    for label, fields in (
        ("lev", dict(Type=1, NLEV=FAC_SPACE[name][0])),
        ("tr", dict(Type=2, NTRANS=FAC_SPACE[name][2], MODE=0, GAUGE=2, MULTIP=-1)),
    ):
        h = raw[label]["header"]
        if not h.startswith("FAC 1.1.5\n") or any(
            sd.ref.fac_pair._values(h, k) != [str(v)]
            for k, v in {"Fe Z": "26.0", "NELE": 10, "NBlocks": 1, **fields}.items()
        ):
            raise ValueError("FAC table")
        sessions.append(sd.ref.fac_pair._values(h, "TSess"))
    states = [r.split() for r in raw["lev"]["rows"]]
    if (
        len(sessions[0]) != 1
        or sessions[0] != sessions[1]
        or len(states) != 15
        or states[0][0] != "0"
        or float(states[0][2]) != 0
        or states[0][3:8] != ["0", "201", "0", "1*2.2*8", "2p6"]
    ):
        raise ValueError("FAC ground")
    lines = []
    for s, tr in zip(states[1:], raw["tr"]["rows"], strict=True):
        r = tr.split()
        if (
            r[:4] != [s[0], "2", "0", "0"]
            or s[3:6:2] != ["1", "2"]
            or not re.fullmatch(r"2(p5\.[34][sd]|s1\.[34]p)1", s[7])
            or s[6] != f"1*2.2*7.{s[7][4]}*1"
        ):
            raise ValueError("FAC state")
        e = float(s[2])
        np.testing.assert_allclose(float(r[4]), e, atol=0, rtol=6e-7)
        np.testing.assert_allclose(
            float(r[5]), e * float(r[7]) ** 2 / (3 * sd.HARTREE_EV), rtol=3e-6, atol=0
        )
        lines.append(
            dict(upper=int(s[0]), energy=e, f=float(r[5]), shell=s[7][4:6], jj=s[8])
        )
    return sd.ref.select(lines, 4, True)


BASE = "41169789038e397cc66bf84aa29cef04f7f3e564"


SOLVER_DIGEST = "a55f69678db4bc0b54f946944a2d85d74e4b0e8aa4aec42c627c09a59eb5721b"


def verify_solver():
    """Pin live calculations to the same solver tree, independently of current HEAD."""
    import atomx

    root = Path(atomx.__file__).parent
    h = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        h.update(path.relative_to(root).as_posix().encode() + b"\0")
        h.update(hashlib.sha256(path.read_bytes()).digest())
    if h.hexdigest() != SOLVER_DIGEST:
        raise ValueError(f"expected solver from {BASE}")


def metadata():
    return dict(
        base=BASE,
        solver_sha256=SOLVER_DIGEST,
        previous=sd.ref.fac_pair.sha((sd.HERE / "fe_double.json").read_bytes()),
        source=sd.ref.source_values(),
    )


def fac_ground(raw):
    # FAC prints E0 in eV to only 0.1 meV here. Use full line columns for shifts.
    match = re.findall(r"^E0\s*=\s*0,\s*(\S+)$", raw["lev"]["header"], re.M)
    if len(match) != 1 or not -np.inf < float(match[0]) < 0:
        raise ValueError("FAC energy origin")
    return float(match[0])


def summary(data):
    if (
        any(data[k] != v for k, v in metadata().items())
        or set(data["runs"]) != set(SPACE)
        or set(data["fac"]) != set(FAC_SPACE)
    ):
        raise ValueError("Fe input identity")
    previous = json.loads((sd.HERE / "fe_double.json").read_bytes())
    original = previous["runs"]["d4"]
    control = data["runs"]["d4"]
    check_control(control, original)
    results = {}
    ground = {}
    for name, case in data["runs"].items():
        expected_warnings = [] if name in ("dc", "dcb") else original["warnings"]
        if case["radial"] != control["radial"] or case["warnings"] != expected_warnings:
            raise ValueError("orbital snapshot or QED warnings")
        lines = selected(case, name)
        scores = sd.score(lines)
        gauge = [q["velocity_over_length"] for q in lines]
        ground[name] = case["ground_Ha"] * sd.HARTREE_EV
        results[name] = dict(
            scores,
            gauge=gauge,
            velocity_ratio=scores["ratio"] * gauge[3] / gauge[2],
            wall=case["clock"]["wall"],
        )
    for name, raw in data["fac"].items():
        rows = fac_lines(name, raw)
        if name == "d4" and rows != sd.fac_lines(previous["fac"]["d4"], "d4"):
            raise ValueError("different FAC closed and explicit 1s control")
        ground["fac" + name] = fac_ground(raw)
        results["fac" + name] = dict(sd.score(rows), wall=raw["clock"]["wall"])

    def delta(a, b):
        return np.subtract(results[a]["signed"], results[b]["signed"])

    for key, scores in results.items():
        baseline = "facd4" if key.startswith("fac") else "d4"
        dg = ground[key] - ground[baseline]
        de = delta(key, baseline)
        scores.update(
            ground_shift=dg, upper_shift=(dg + de).tolist(), shift=de.tolist()
        )
    # Ordered code-to-code decomposition on the frozen K-shell control.
    dc = delta("dc", "facdc")
    bare = delta("dcb", "facdcb")
    radiative = delta("d4", "dcb") - delta("facnomass", "facdcb")
    recoil = delta("facnomass", "facd4")
    full = delta("d4", "facd4")
    np.testing.assert_allclose(bare + radiative + recoil, full, atol=1e-12, rtol=0)
    results["gap"] = dict(
        dc=dc.tolist(),
        breit=(bare - dc).tolist(),
        dcb=bare.tolist(),
        model_qed=radiative.tolist(),
        minus_fac_mass=recoil.tolist(),
        total=full.tolist(),
        with_k=delta("kk", "fackk").tolist(),
    )
    return results


def assemble(folder):
    verify_solver()
    data = dict(
        metadata(),
        runs={
            name: json.loads((folder / (name + ".json")).read_bytes()) for name in SPACE
        },
        fac={name: fac_record(name, folder / ("fac" + name)) for name in FAC_SPACE},
    )
    return dict(data, report=summary(data))


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--atomx", choices=SPACE)
    action.add_argument("--fac", choices=FAC_SPACE)
    action.add_argument("--combine", type=Path)
    parser.add_argument("--exe", type=Path)
    args = parser.parse_args()
    if (args.atomx or args.fac or args.combine) and not args.folder:
        parser.error("a run folder is required")
    if args.fac:
        if not args.exe:
            parser.error("FAC executable is required")
        run_fac(args.fac, args.folder / ("fac" + args.fac), args.exe)
    elif args.atomx:
        verify_solver()
        (args.folder / (args.atomx + ".json")).write_text(
            json.dumps(run(args.atomx), allow_nan=False)
        )
    elif args.combine:
        args.combine.write_text(
            json.dumps(assemble(args.folder), allow_nan=False, indent=2) + "\n"
        )
    else:
        data = json.loads((sd.HERE / "fe_balance.json").read_bytes())
        result = summary(data)
        if result != data["report"]:
            raise ValueError("different archived metrics")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
