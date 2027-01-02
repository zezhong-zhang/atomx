"""Fe XVII: independent checks of six n=3 and two n=4 ground-state absorption lines."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import resource
import subprocess
import time
import warnings
from pathlib import Path

import numpy as np

from docs.spectra_atlas import fac_pair

HERE = Path(__file__).resolve().parent
SOURCE = "66c08358f036bee55772c71046eba816076f4291798aab3e65d95a7389719498"
# Shah et al. 2024, Table 1, This Work, increasing transition energy.
IDS = ("3G", "3F", "3D", "3C", "3B", "3A", "4D", "4C")
EXP = (727.073, 739.067, 812.417, 825.870, 892.496, 896.774, 1010.983, 1022.639)
UNC = (15, 15, 13, 12, 10, 10, 16, 16)  # meV
LARGE = (727.086, 739.034, 812.418, 825.852, 892.490, 896.770)
MBPT = (727.084, 739.002, 812.363, 825.765, 892.446, 896.752, 1010.921, 1022.552)
NAMES = ("3s", "3d", "3p", "4d")
MODELS = {
    "dc3": (3, "none"),
    "dc4": (4, "none"),
    "bq4": (4, "breit+qed"),
    "bq5": (5, "breit+qed"),
}


def configs(n):
    return ["1s2 2s2 2p6"] + [
        f"1s2 {c} {j}{l}1"
        for j in range(3, n + 1)
        for c in ("2s2 2p5", "2s1 2p6")
        for l in "spdfg"[:j]
    ]


def solve(name, subset=True):
    from atomx import Atom, Correlation

    before = os.getloadavg()[0]
    start = time.perf_counter()
    cpu = time.process_time()
    n, corr = MODELS[name]
    a = Atom(
        Z=26,
        charge=16,
        config=configs(n),
        correlation=Correlation(j_resolved_csfs=True, radial_optimization="fac_frozen"),
        corrections=corr,
    )
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", RuntimeWarning)
        a.solve()
    r = a._result
    if not r.converged or np.argmin(r.state_energies) != 0:
        raise ArithmeticError("ground state")
    ti = time.perf_counter()
    rows = a.transitions(["E1"], gauge="both", ground_only=subset)
    stop = time.perf_counter()
    elapsed = time.process_time() - cpu
    lines = []
    for t in rows:
        if t.initial_state_index != 0:
            if subset:
                raise ArithmeticError("unexpected lower state")
            continue
        weights = np.abs(r.mixing_coefficients[:, t.final_state_index]) ** 2
        if (
            t.gauge,
            t.multipole,
            t.photon_approximation,
            t.initial_two_J,
            t.final_two_J,
            t.resolution,
        ) != ("length", "E1", "finite_wavelength", 0, 2, "ci"):
            raise ArithmeticError("wrong transition")
        sectors = {}
        for c, p in zip(r.csfs, weights, strict=True):
            if p == 0:
                continue
            if c.parity != -1 or c.total_J2 != 2:
                raise ArithmeticError("unresolved mixing")
            (shell,) = [s for s in c.subshells if s.n > 2 and s.occupation > 0]
            key = str(shell.n) + "spdfg"[shell.l]
            sectors[key] = sectors.get(key, 0.0) + float(p)
        lines.append(
            dict(
                upper=t.final_state_index,
                energy=t.energy_eV,
                f=t.f_value,
                velocity_over_length=t.gauge_ratio,
                weights=sectors,
                amplitude=t.reduced_matrix_element_au,
            )
        )
    return dict(
        model=name,
        n_csf=len(r.csfs),
        lines=lines,
        wall=stop - start,
        transition=stop - ti,
        cpu=elapsed,
        affinity=sorted(os.sched_getaffinity(0)),
        load=[before, os.getloadavg()[0]],
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        warnings=sorted(set(str(item.message) for item in w)),
    )


FAC_RUNS = ("fac4", "fac5", "facfr4", "facfr5", "facfixed4", "facfixed5")


def deck(name):
    if name not in FAC_RUNS:
        raise ValueError("invalid comparison")
    n = int(name[-1])
    relax = (
        ["ConfigEnergy(0)", "OptimizeRadial(['g'])", "ConfigEnergy(1)"]
        if not name.startswith("facfixed")
        else ["SetConfigEnergyMode(-1)", "OptimizeRadial(['g'])"]
    )
    photon = [] if name in ("fac4", "fac5") else ["SetTransitionOptions(2,0)"]
    return "\n".join(
        ["SetAtom('Fe')", "Closed('1s')", "Config('2*8',group='g')"]
        + [f"Config('2*7 {j}*1',group='e')" for j in range(3, n + 1)]
        + relax
        + photon
        + [
            "Structure('lev.b',['g','e'])",
            "MemENTable('lev.b')",
            "PrintTable('lev.b','lev',1)",
            "TRTable('tr.b',['g'],['e'],-1)",
            "PrintTable('tr.b','tr',1)",
            "",
        ]
    )


def fac(exe, folder, name):
    exe = exe.resolve(strict=True)
    if fac_pair.sha(exe.read_bytes()) != fac_pair.BINARY:
        raise ValueError("FAC executable identity")
    folder.mkdir()
    source = deck(name)
    (folder / "run.sf").write_text(source)
    t = time.perf_counter()
    r = subprocess.run(
        [exe, "run.sf"], cwd=folder, capture_output=True, check=True, timeout=90
    )
    if (r.stdout + r.stderr).strip():
        raise ValueError(r.stdout + r.stderr)
    return dict(
        input_sha256=fac_pair.sha(source.encode()),
        binary=fac_pair.BINARY,
        levels=(folder / "lev").read_text(),
        transitions=(folder / "tr").read_text(),
        wall=time.perf_counter() - t,
    )


def verify_table(pdf):
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != SOURCE:
        raise ValueError("wrong experimental source")
    lines = subprocess.check_output(
        ["pdftotext", "-layout", "-f", "5", "-l", "5", str(pdf), "-"], text=True
    )
    parts = re.split(r"^\s*(3[GFDCBA]|4[DC])\s+", lines, flags=re.M)
    if tuple(parts[1::2]) != IDS:
        raise ValueError("line order")
    for i, chunk in enumerate(parts[2::2]):
        token = f"{EXP[i]:.3f}({UNC[i]})"
        ci = f"{LARGE[i]:.3f}" if i < 6 else "L"
        if " ".join([token, ci, f"{MBPT[i]:.3f}"]) not in " ".join(chunk.split()):
            raise ValueError("source mismatch " + IDS[i])


def source_values():
    return dict(
        doi="10.3847/1538-4357/ad454b",
        page=5,
        table=1,
        ids=list(IDS),
        pdf_sha256=SOURCE,
        exp_eV=list(EXP),
        unc_meV=list(UNC),
        large_ci_eV=list(LARGE),
        fac_mbpt_eV=list(MBPT),
        energy_sha256=fac_pair.sha(np.asarray([EXP, MBPT], dtype="<f8").tobytes()),
        strength_doi="10.1103/PhysRevLett.129.245001",
        strength_ratio=3.51,
        theory_ratio=3.55,
    )


def fac_lines(case, name):
    from atomx.constants import HARTREE_EV

    n = int(name[-1])
    if (
        case["input_sha256"] != fac_pair.sha(deck(name).encode())
        or case["binary"] != fac_pair.BINARY
    ):
        raise ValueError("FAC identity")
    a, b = case["levels"], case["transitions"]

    def parse(text, expected):
        if not text.startswith("FAC 1.1.5\n") or any(
            fac_pair._values(text, k) != [str(v)]
            for k, v in {"Fe Z": "26.0", "NELE": 10, "NBlocks": 1, **expected}.items()
        ):
            raise ValueError("wrong FAC table")
        return [r.split() for r in text.splitlines() if re.match(r"^\s*\d+\s", r)]

    size = {4: 89, 5: 157}[n]
    states = parse(a, dict(Type=1, NLEV=size))
    tr = parse(
        b,
        dict(
            Type=2,
            GAUGE=2,
            MODE=int(name in ("fac4", "fac5")),
            MULTIP=-1,
            NTRANS=7 * (n - 2),
        ),
    )
    if (
        len(states) != size
        or len(tr) != 7 * (n - 2)
        or states[0][7] != "2p6"
        or states[0][3:6] != ["0", "201", "0"]
        or float(states[0][2]) != 0.0
        or fac_pair._values(a, "TSess") != fac_pair._values(b, "TSess")
        or len(fac_pair._values(a, "TSess")) != 1
    ):
        raise ValueError("wrong FAC manifold")
    rows = []
    for r in tr:
        idx = int(r[0])
        state = states[idx]
        if (
            state[0] != r[0]
            or r[1:4] != ["2", "0", "0"]
            or state[3] != "1"
            or state[5] != "2"
            or not re.fullmatch(r"2(p5\.[345][sd]|s1\.[345]p)1", state[7])
        ):
            raise ValueError("wrong FAC E1 channel")
        energy = float(state[2])
        np.testing.assert_allclose(float(r[4]), energy, rtol=6e-7, atol=0.0)
        np.testing.assert_allclose(
            float(r[5]),
            energy * float(r[7]) ** 2 / (3 * HARTREE_EV),
            rtol=3.0e-6,
            atol=0.0,
        )
        rows.append(
            dict(
                upper=idx,
                energy=energy,
                f=float(r[5]),
                shell=state[7][4:6],
                jj=state[8],
            )
        )
    return rows


def select(rows, n, is_fac):
    from atomx.constants import HARTREE_EV

    if len(rows) != 7 * (n - 2) or len({r["upper"] for r in rows}) != len(rows):
        raise ValueError("incomplete resolved space")
    groups = {str(j) + l: [] for j in range(3, n + 1) for l in "spd"}
    for r in rows:
        if not (
            np.isfinite([r["energy"], r["f"]]).all() and r["energy"] > 0 and r["f"] > 0
        ):
            raise ArithmeticError("invalid strength")
        if is_fac:
            shell = r["shell"]
        else:
            w = r["weights"]
            shell = max(w, key=w.get)
            if (
                min(w.values()) < 0.0
                or w[shell] <= 0.5
                or not np.isclose(sum(w.values()), 1.0, rtol=0, atol=1.0e-10)
                or not np.isfinite(r["velocity_over_length"])
                or r["velocity_over_length"] <= 0
            ):
                raise ArithmeticError("mixed or ambiguous sector")
            np.testing.assert_allclose(
                r["f"],
                2 * r["energy"] * r["amplitude"] ** 2 / (3 * HARTREE_EV),
                rtol=2.0e-12,
                atol=0.0,
            )
        groups[shell].append(r)
    result = []
    for shell, block in groups.items():
        if len(block) != (3 if shell[1] == "d" else 2):
            raise ValueError("CSF group size")
        block.sort(key=lambda r: -r["f"])
        if len(block) == 3 and block[1]["f"] <= block[2]["f"]:
            raise ValueError("tied d lines")
    for shell in NAMES[: 3 if n == 3 else 4]:
        result.extend(sorted(groups[shell][:2], key=lambda r: r["energy"]))
    if not np.all(np.diff([r["energy"] for r in result]) > 0):
        raise ValueError("inverted sectors")
    if is_fac and [r["jj"] for r in result] != [
        "2p+3(3)3.3s+1(1)2",
        "2p-1(1)1.3s+1(1)2",
        "2p+3(3)3.3d+1(5)2",
        "2p-1(1)1.3d-1(3)2",
        "2s+1(1)1.3p-1(1)2",
        "2s+1(1)1.3p+1(3)2",
        "2p+3(3)3.4d+1(5)2",
        "2p-1(1)1.4d-1(3)2",
    ]:
        raise ValueError("changed FAC jj identification")
    return result


def deviations(energies):
    de = np.array(energies) - EXP[: len(energies)]
    return dict(
        signed=de.tolist(),
        mae6=float(np.mean(abs(de[:6]))),
        mae=float(np.mean(abs(de))),
        splittings=(de[1::2] - de[::2]).tolist(),
    )


def summary(data):
    if data["source"] != source_values() or set(data["runs"]) != set(MODELS) | set(
        FAC_RUNS
    ):
        raise ValueError("source or runs")
    results = {}
    for name, case in data["runs"].items():
        n = int(name[-1])
        ext = name.startswith("fac")
        if not ext and (
            case["model"] != name
            or case["n_csf"] != {3: 37, 4: 89, 5: 157}[n]
            or not 0 < case["transition"] < case["wall"]
            or not case["cpu"] > 0
        ):
            raise ValueError("AtomX model or timing")
        rows = select(fac_lines(case, name) if ext else case["lines"], n, ext)
        metrics = deviations([r["energy"] for r in rows])
        strength = [r["f"] for r in rows]
        metrics.update(f=strength, ratio=strength[3] / strength[2], wall=case["wall"])
        if not ext:
            metrics["gauge"] = [r["velocity_over_length"] for r in rows]
            metrics["velocity_ratio"] = (
                metrics["ratio"] * metrics["gauge"][3] / metrics["gauge"][2]
            )
        results[name] = metrics
    for n in ("4", "5"):
        np.testing.assert_array_equal(
            results["fac" + n]["signed"], results["facfr" + n]["signed"]
        )
    prior = json.loads((HERE / "fe17.json").read_bytes())
    np.testing.assert_allclose(
        results["dc3"]["ratio"], prior["ratio"], rtol=1.0e-9, atol=0.0
    )
    if "clocks" in data:
        paired(data["clocks"], data["runs"]["bq4"])
    results.update(large=deviations(LARGE), mbpt=deviations(MBPT))
    return results


def line_digest(rows):
    return hashlib.sha256(
        json.dumps(rows, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def benchmark():
    """Equal fresh-process work through the identical ordered absorption payload."""
    import sys
    import tempfile

    if len(os.sched_getaffinity(0)) != 1 or any(
        os.environ.get(k) != "1"
        for k in (
            "MKL_NUM_THREADS",
            "NUMBA_NUM_THREADS",
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
        )
    ):
        raise ValueError("single core required")
    clocks = []
    for full in (True, False, False, True):
        loads = [os.getloadavg()[0]]
        if max(loads) >= 16:
            raise RuntimeError("load guard")
        with tempfile.TemporaryDirectory() as tmp:
            cmd = [
                sys.executable,
                "-m",
                __name__
                if __name__ != "__main__"
                else "docs.spectra_atlas.reference_set",
                "--run",
                "bq4",
                "--folder",
                tmp,
            ]
            if full:
                cmd.append("--all-pairs")
            start = time.perf_counter()
            with subprocess.Popen(cmd) as p:
                while p.poll() is None:
                    try:
                        p.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        loads.append(os.getloadavg()[0])
                if p.returncode:
                    raise RuntimeError("Fe worker")
            fresh = time.perf_counter() - start
            loads.append(os.getloadavg()[0])
            r = json.loads((Path(tmp) / "bq4.json").read_bytes())
            r.update(
                all_pairs=full,
                load=loads,
                fresh=fresh,
                sha256=line_digest(r.pop("lines")),
            )
            clocks.append(r)
            print(full, fresh, max(loads), flush=True)
            if max(loads) >= 16:
                raise RuntimeError("load guard")
    return clocks


def paired(clocks, model):
    if [c["all_pairs"] for c in clocks] != [True, False, False, True]:
        raise ValueError("timing order")
    for c in clocks:
        if (
            c["model"] != "bq4"
            or c["n_csf"] != 89
            or c["sha256"] != line_digest(model["lines"])
            or len(c["affinity"]) != 1
            or c["affinity"] != clocks[0]["affinity"]
            or c["cpu"] <= 0
            or not 0 < c["transition"] < c["wall"] < c["fresh"]
            or len(c["load"]) < 2
            or not all(0 <= x < 16 for x in c["load"])
        ):
            raise ValueError("changed absorption or timing scope")
    a, b, c, d = clocks
    return [a["fresh"] / b["fresh"], d["fresh"] / c["fresh"]]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path)
    p.add_argument("--time", type=Path)
    p.add_argument("--clocks", type=Path)
    p.add_argument("--all-pairs", action="store_true")
    p.add_argument("--run", choices=[*MODELS, *FAC_RUNS])
    p.add_argument("--sfac", type=Path)
    p.add_argument("--folder", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.time:
        measured = benchmark()
        with a.time.open("x") as f:
            json.dump(measured, f, indent=2, allow_nan=False)
        return
    if a.source:
        verify_table(a.source)
    if a.run:
        root = a.folder
        result = (
            fac(a.sfac, root / a.run, a.run)
            if a.run.startswith("fac")
            else solve(a.run, subset=not a.all_pairs)
        )
        with (root / (a.run + ".json")).open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
        return
    if a.out:
        if not a.source or not a.folder:
            p.error("require --folder and --source")
        data = dict(
            source=source_values(),
            runs={
                n: json.loads((a.folder / (n + ".json")).read_bytes())
                for n in [*MODELS, *FAC_RUNS]
            },
        )
        if a.clocks:
            data["clocks"] = json.loads(a.clocks.read_bytes())
        data["report"] = summary(data)
        with a.out.open("x") as f:
            f.write(json.dumps(data, indent=2, allow_nan=False) + "\n")
    else:
        data = json.loads((HERE / "reference_set.json").read_bytes())
        assert data["report"] == summary(data)
    for name, r in data["report"].items():
        print(name, r["mae6"], r["mae"], r.get("ratio"))


if __name__ == "__main__":
    main()
