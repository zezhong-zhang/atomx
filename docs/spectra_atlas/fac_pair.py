"""Independent one-vacancy FAC control for the resolved NIST Direct K-alpha lines."""

import argparse
import hashlib
import json
import math
import os
import re
import resource
import subprocess
import time
from pathlib import Path

# Fill only the specified closed subshells. Pd is [Kr]4d10.
PARENTS = dict(
    Mg=12, Ar=18, Ca=20, Zn=30, Kr=36, Sr=38, Pd=46, Cd=48, Xe=54, Ba=56, Yb=70, Hg=80
)
SHELLS = [
    "1s",
    "2s",
    "2p",
    "3s",
    "3p",
    "4s",
    "3d",
    "4p",
    "5s",
    "4d",
    "5p",
    "6s",
    "4f",
    "5d",
]
GRIDS = (3200, 4800)
BINARY = "d364e867895460efb8924dbb80eccf6addae5d842c08002aff0fc58f3cc21deb"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def config(element, hole):
    if hole not in ("1s", "2p"):
        raise ValueError("invalid vacancy")
    n = PARENTS[element]
    shells = {}
    for shell in SHELLS:
        if element == "Pd" and shell == "5s":
            continue
        full = 4 * "spdf".index(shell[1]) + 2
        shells[shell] = full - int(shell == hole)
        n -= full
        if not n:
            break
    if n or sum(shells.values()) != PARENTS[element] - 1:
        raise ValueError("unexpected open shell")
    return " ".join(k + str(shells[k]) for k in shells)


def deck(element, grid):
    if grid not in GRIDS:
        raise ValueError("unknown grid")
    ratio = 1.0241136890844451 ** (3200 / grid)
    return f"""SetAtom('{element}')
SetBreit(-1,1)
SetRadialGrid({grid},{ratio:.17g},{grid // 16},-1)
SetOption('radial:scfeps',1e-9)
Config('{config(element, "1s")}',group='K')
Config('{config(element, "2p")}',group='L')
ConfigEnergy(0)
OptimizeRadial(['K'])
ConfigEnergy(1)
Structure('levels.b',['K'])
Structure('levels.b',['L'])
MemENTable('levels.b')
PrintTable('levels.b','levels.txt',1)
TRTable('tr.b',['L'],['K'],-1)
PrintTable('tr.b','tr.txt',1)
"""


def run(sfac, folder):
    folder.mkdir()
    exe = sfac.resolve(strict=True)
    identity = sha(exe.read_bytes())
    start = time.monotonic()
    cases = {}
    for element in reversed(PARENTS):
        for grid in GRIDS:
            key = f"{element}-{grid}"
            root = folder / key
            root.mkdir()
            source = deck(element, grid)
            (root / "run.sf").write_text(source)
            before = time.monotonic()
            result = subprocess.run(
                [exe, "run.sf"], cwd=root, capture_output=True, timeout=120, check=True
            )
            log = result.stdout + result.stderr
            (root / "log").write_bytes(log)
            if log.strip():
                raise ValueError(f"inspect FAC messages at {root}")
            cases[key] = dict(
                input_sha256=sha(source.encode()),
                levels=(root / "levels.txt").read_text(),
                transitions=(root / "tr.txt").read_text(),
                wall_s=time.monotonic() - before,
                load=os.getloadavg()[0],
            )
            print(key, cases[key]["wall_s"], flush=True)
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    if identity != sha(exe.read_bytes()):
        raise ValueError("binary changed")
    return dict(
        cases=cases,
        binary_sha256=identity,
        wall_s=time.monotonic() - start,
        child_cpu_s=usage.ru_utime + usage.ru_stime,
        cpu_ids=sorted(os.sched_getaffinity(0)),
        peak_KiB=usage.ru_maxrss,
    )


def principal(element, hole):
    occupations = {}
    for part in config(element, hole).split():
        n = part[0]
        occupations[n] = occupations.get(n, 0) + int(part[2:])
    return ".".join(f"{n}*{occupations[n]}" for n in sorted(occupations))


def _values(table, field):
    return re.findall(r"^" + re.escape(field) + r"\s*=\s*(\S+)", table, re.M)


def _table(table, elem, blocks, kind):
    z = PARENTS[elem]
    if (
        not table.startswith("FAC 1.1.5\n")
        or _values(table, elem + " Z") != [f"{z}.0"]
        or _values(table, "Type") != [str(kind)]
        or _values(table, "NBlocks") != [str(blocks)]
        or _values(table, "NELE") != [str(z - 1)] * blocks
    ):
        raise ValueError(f"wrong FAC identity for {elem}")
    return [line.split() for line in table.splitlines() if re.match(r"^\s*\d+\s", line)]


def energies(element, grid, case):
    """Read signed upper-minus-lower energies, verify against both E1 branches."""
    if case["input_sha256"] != sha(deck(element, grid).encode()):
        raise ValueError("input changed")
    a, b = case["levels"], case["transitions"]
    levels = _table(a, element, 2, 1)
    tr = _table(b, element, 1, 2)
    if (
        len(levels) != 3
        or len(tr) != 2
        or _values(a, "NLEV") != ["1", "2"]
        or _values(b, "NTRANS") != ["2"]
        or _values(b, "MULTIP") != ["-1"]
        or len(_values(a, "TSess")) != 1
        or _values(a, "TSess") != _values(b, "TSess")
    ):
        raise ValueError("incomplete FAC doublet")
    roles = {
        ("0", "1", "1s1", "1s+1(1)1"): "K",
        ("1", "1", "2p5", "2p-1(1)1"): "L2",
        ("1", "3", "2p5", "2p+3(3)3"): "L3",
    }
    states = {}
    for idx, _, energy, parity, _, tj, principal_shells, conf, shell in levels:
        label = roles.get((parity, tj, conf, shell))
        if not label or idx in states or not math.isfinite(float(energy)):
            raise ValueError("unknown FAC state")
        if principal_shells != principal(element, "1s" if label == "K" else "2p"):
            raise ValueError("wrong shell occupations")
        states[idx] = (label, tj, float(energy))
    out = {}
    for hi, jh, lo, jl, en, _, rate, _ in tr:
        initial, ji, upper = states[hi]
        final, jf, lower = states[lo]
        delta = upper - lower
        if (
            initial != "K"
            or final not in ("L2", "L3")
            or (jh, jl) != (ji, jf)
            or not delta > 0
            or not 0 < float(rate) < math.inf
            or not math.isclose(delta, float(en), rel_tol=0, abs_tol=0.0051)
        ):
            raise ValueError("inconsistent E1 line")
        out[initial + final] = delta
    if out.keys() != {"KL2", "KL3"}:
        raise ValueError("repeated branch")
    return out


def summary(data):
    from scripts.experimental_sources import non_xas

    if data["binary_sha256"] != BINARY:
        raise ValueError("different FAC binary")
    if set(data["cases"]) != {f"{el}-{g}" for el in PARENTS for g in GRIDS}:
        raise ValueError("incomplete FAC panel")
    records = {}
    for meta, x, _ in non_xas.iter_xes():
        if meta["element"] not in PARENTS:
            continue
        key = (meta["element"], meta["edge"])
        if (
            key in records
            or meta["channel"] != "Direct"
            or meta["axis"] != "emission_energy"
            or meta["x_unit"] != "eV"
            or len(x) != 1
        ):
            raise ValueError("invalid measurement")
        records[key] = (meta["id"], float(x[0]))
    ids, signed, drift = [], [], []
    for el in PARENTS:
        low, high = [energies(el, g, data["cases"][f"{el}-{g}"]) for g in GRIDS]
        for k in ("KL2", "KL3"):
            identity, measurement = records[el, k]
            ids.append(identity)
            drift.append(high[k] - low[k])
            signed.append(high[k] - measurement)
    if len(records) != len(set(ids)) or len(ids) != 24:
        raise ValueError("wrong matched cohort")
    max_grid = max(map(abs, drift))
    return dict(
        ids=ids,
        signed=signed,
        drift=drift,
        grid_ok=max_grid < 0.01,
        grid_max_eV=max_grid,
        mae=sum(map(abs, signed)) / len(signed),
        max_abs=max(map(abs, signed)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sfac", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    replay = run(args.sfac, args.directory)
    (args.directory / "control.json").write_text(json.dumps(replay, indent=2) + "\n")
    print(summary(replay))
