"""Frozen-field Fe XVII absorption with coherent doubles at both endpoints."""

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
from functools import lru_cache
from pathlib import Path

import numpy as np

from atomx.angular.csf_hamiltonian import csf_signature, one_body_tensor_terms
from atomx.config.csf import enumerate_jj_csfs
from atomx.config.parsing import parse_nr_shells
from atomx.constants import HARTREE_EV
from atomx.methods.mcdhf.excitations import generate_sd_excitations
from atomx.methods.mcdhf.solver import MCDHFSolver
from atomx.properties.transitions.angular import angular_eL, selection_rules
from atomx.properties.transitions.multipole import radial_eL, radial_eL_velocity
from docs.spectra_atlas import reference_set as ref

# Total retained levels, J=0+ count, J=1- count. Only these two sectors add doubles.
DIMS = {
    "s": (89, 7, 14),
    "p3": (164, 34, 62),
    "d3": (236, 56, 112),
    "d34": (600, 157, 375),
    "d4": (860, 238, 554),
}
HERE = Path(__file__).resolve().parent


def space(name):
    """Retain the complete singles orbital layout, even spectator sectors."""
    if name not in DIMS:
        raise ValueError("unknown model")
    base = ref.configs(4)
    csfs = [c for cfg in base for c in enumerate_jj_csfs(cfg)]
    if name != "s":
        virtual = ["3s", "3p", "3d"]
        if name in ("d34", "d4"):
            virtual.extend(["4s", "4p", "4d", "4f"])
        core = ["1s", "2s"] if name == "p3" else ["1s"]
        for cfg in generate_sd_excitations(base[0], virtual, core, 2):
            if cfg in base:
                continue
            n4 = sum(q for n, _, q in parse_nr_shells(cfg) if n == 4)
            if name == "d34" and n4 == 2:
                continue
            csfs.extend(
                c
                for c in enumerate_jj_csfs(cfg)
                if (c.total_J2, c.parity) in ((0, 1), (2, -1))
            )
    sectors = [(c.total_J2, c.parity) for c in csfs]
    if (len(csfs), sectors.count((0, 1)), sectors.count((2, -1))) != DIMS[name]:
        raise ArithmeticError("CSF sector size")
    return csfs


def structure(name):
    csfs = space(name)
    solver = MCDHFSolver(
        Z=26,
        csfs=csfs,
        ns=113,
        ks=9,
        include_breit=True,
        include_qed=True,
        qed_se_method="auto",
        radial_optimization="fac_frozen",
        max_determinants=3000,
    )
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", RuntimeWarning)
        r = solver.solve(max_iter=40, scf_tol=1e-5)
    if not (
        r.converged
        and r.solver_diagnostics["_inner_converged"]
        and r.solver_diagnostics["_breit_mode"] == "operator"
        and r.state_J2[0] == 0
        and r.state_parity[0] == 1
        and np.all(np.diff(r.state_energies) >= 0)
    ):
        raise ArithmeticError("invalid ground or unconverged solve")
    return r, sorted(set(str(x.message) for x in w))


def signatures(csfs):
    return hashlib.sha256(
        repr([csf_signature(c).key for c in csfs]).encode()
    ).hexdigest()


@lru_cache(maxsize=len(DIMS))
def space_digest(name):
    return signatures(space(name))


def operator(bra, ket):
    """One row per allowed angular connection. Preserve both transfer directions."""
    indices, channels, coefficients, keys = [], [], [], {}
    for i, a in enumerate(bra):
        for j, b in enumerate(ket):
            for dest, src, v in one_body_tensor_terms(a, b, 1):
                if selection_rules(src[1], dest[1], 1, "E"):
                    k = keys.setdefault((dest, src), len(keys))
                    indices.append((i, j))
                    channels.append(k)
                    coefficients.append(v)
    return (
        tuple(keys),
        np.array(indices, dtype=int).reshape(-1, 2).T,
        np.array(channels, dtype=int),
        np.array(coefficients),
    )


def project(tensor, upper, lower, pu, pl):
    """Sum over ket CSFs once. Output [root,upper P/Q,lower P/Q,orbital pair]."""
    if not np.isrealobj(upper) or not np.isrealobj(lower):
        raise ValueError("real frozen-field eigenvectors required")
    keys, (i, j), k, v = tensor
    z = np.zeros((upper.shape[0], 2, len(keys)))
    np.add.at(z, (i, (j >= pl).astype(int), k), v * lower[j])
    return np.stack(
        [
            np.einsum("ia,ibk->abk", upper[sl], z[sl])
            for sl in (slice(pu), slice(pu, None))
        ],
        axis=1,
    )


def amplitude(omega, keys, coeff, orbitals, workspace):
    out = {}
    for name, f in (("length", radial_eL), ("velocity", radial_eL_velocity)):
        radial = []
        for dest, src in keys:
            k, kk = src[1], dest[1]
            radial.append(
                angular_eL(k, kk, 1)
                * f(
                    *orbitals[src],
                    *orbitals[dest],
                    workspace,
                    1,
                    kappa_i=k,
                    kappa_f=kk,
                    omega=omega,
                )
            )
        out[name] = (coeff @ radial).tolist()
    return out


def optical(r, name):
    from atomx.angular.one_body_tensor import one_body_tensor_matrix
    from atomx.numerics.radial_workspace import workspace_arrays

    bra = [i for i, c in enumerate(r.csfs) if c.total_J2 == 2 and c.parity == -1]
    ket = [i for i, c in enumerate(r.csfs) if c.total_J2 == 0 and c.parity == 1]
    excited = np.flatnonzero((r.state_J2 == 2) & (r.state_parity == -1))
    u = r.mixing_coefficients[np.ix_(bra, excited)]
    g = r.mixing_coefficients[ket, 0]
    np.testing.assert_allclose(u.T @ u, np.eye(len(bra)), atol=1e-11, rtol=0)
    np.testing.assert_allclose(g @ g, 1, atol=1e-12, rtol=0)
    pu, pl = DIMS["s"][2], DIMS["s"][1]
    p = np.sum(u[:pu] ** 2, axis=0)
    chosen = p > 0.5
    if chosen.sum() != pu or np.any(p == 0.5):
        raise ArithmeticError("ambiguous singles manifold")
    roots = excited[chosen]
    b, k = ([csf_signature(r.csfs[i]) for i in sector] for sector in (bra, ket))
    tensor = operator(b, k)
    keys = tensor[0]
    coeff = project(tensor, u[:, chosen], g, pu, pl)
    # Independent signed magnetic determinant action, all CSF pairs in the two sectors.
    probe = np.random.default_rng(764).normal(size=len(keys))
    oracle = one_body_tensor_matrix(b, k, 1, dict(zip(keys, probe, strict=True)))
    check = np.zeros_like(oracle)
    np.add.at(check, tuple(tensor[1]), tensor[3] * probe[tensor[2]])
    np.testing.assert_allclose(check, oracle, atol=1e-11, rtol=0)
    np.testing.assert_allclose(
        (coeff @ probe).sum(axis=(1, 2)),
        u[:, chosen].T @ oracle @ g,
        atol=1e-11,
        rtol=0,
    )
    energies = r.state_energies
    lines = []
    for root, w in zip(roots, coeff, strict=True):
        omega = energies[root] - energies[0]
        sectors = {}
        for i in bra[:pu]:
            (shell,) = [s for s in r.csfs[i].subshells if s.n > 2 and s.occupation]
            tag = str(shell.n) + "spdf"[shell.l]
            sectors[tag] = sectors.get(tag, 0.0) + float(
                r.mixing_coefficients[i, root] ** 2
            )
        sectors["doubles"] = float(
            np.linalg.norm(r.mixing_coefficients[bra[pu:], root]) ** 2
        )
        terms = amplitude(omega, keys, w, r.orbitals_dict, r.bsp_data)
        lines.append(
            dict(upper=int(root), energy=omega * HARTREE_EV, weights=sectors, **terms)
        )
    h = hashlib.sha256()
    for a in workspace_arrays(r.bsp_data):
        h.update(np.asarray(a, dtype="<f8").tobytes())
    for nk, (x, y) in sorted(r.orbitals_dict.items()):
        h.update(repr(nk).encode())
        h.update(np.array([x, y], dtype="<f8").tobytes())
    return dict(
        model=name,
        csf=signatures(r.csfs),
        radial=h.hexdigest(),
        iterations=r.iterations,
        inner_residual=r.solver_diagnostics["_inner_residual"],
        n_csf=len(r.csfs),
        ground_Ha=energies[0],
        ground_q=float(g[pl:] @ g[pl:]),
        largest_satellite_p=float(p[~chosen].max(initial=0)),
        magnetic_error=float(np.max(abs(check - oracle))),
        lines=lines,
    )


def run(name):
    t = time.perf_counter()
    u = time.process_time()
    load = os.getloadavg()[0]
    r, w = structure(name)
    elapsed = time.perf_counter() - t
    result = optical(r, name)
    return dict(
        result,
        clock=dict(
            structure=elapsed,
            wall=time.perf_counter() - t,
            cpu=time.process_time() - u,
            load=[load, os.getloadavg()[0]],
            affinity=sorted(os.sched_getaffinity(0)),
            peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
        warnings=w,
    )


FAC_NLEV = {"p3": 512, "d3": 895, "d34": 3533, "d4": 5627}


def fac_deck(name):
    shells = ["2s2 2p4 3*2" if name == "p3" else "2*6 3*2"]
    if name in ("d34", "d4"):
        shells.append("2*6 3*1 4*1")
    if name == "d4":
        shells.append("2*6 4*2")
    return ref.deck("facfixed4").replace(
        "SetConfigEnergyMode",
        "".join(f"Config('{q}',group='e')\n" for q in shells) + "SetConfigEnergyMode",
    )


def fac_record(folder, name, clock):
    """Preserve native ground and single-dominated rows plus full table digests."""
    tables = {}
    if (folder / "run.sf").read_text() != fac_deck(name):
        raise ValueError("FAC input")
    for label, total in (("lev", FAC_NLEV[name]), ("tr", DIMS[name][2])):
        raw = (folder / label).read_bytes()
        rows = raw.decode().splitlines(keepends=True)
        start = next(i for i, r in enumerate(rows) if re.match(r"^\s*\d+\s", r))
        if len(rows) - start != total:
            raise ValueError("FAC incomplete space")
        if label == "lev":
            states = [
                r
                for r in rows[start:]
                if r.split()[3] == "1"
                and r.split()[5] == "2"
                and re.fullmatch(r"2(p5\.[34][sd]|s1\.[34]p)1", r.split()[7])
            ]
            ids = {q.split()[0] for q in states}
            selected = [rows[start]] + states
        else:
            selected = [r for r in rows[start:] if r.split()[0] in ids]
        tables[label] = dict(
            header="".join(rows[:start]), rows=selected, sha256=ref.fac_pair.sha(raw)
        )
    return dict(
        tables,
        clock=clock,
        binary=ref.fac_pair.BINARY,
        deck=ref.fac_pair.sha(fac_deck(name).encode()),
    )


def fac_run(exe, folder, name):
    exe = exe.resolve(strict=True)
    if ref.fac_pair.sha(exe.read_bytes()) != ref.fac_pair.BINARY:
        raise ValueError("FAC executable")
    folder.mkdir()
    (folder / "run.sf").write_text(fac_deck(name))
    t = time.perf_counter()
    load = os.getloadavg()[0]
    r = subprocess.run(
        [exe, "run.sf"], cwd=folder, capture_output=True, check=True, timeout=120
    )
    used = resource.getrusage(resource.RUSAGE_CHILDREN)
    stats = dict(
        wall=time.perf_counter() - t,
        cpu=used.ru_utime + used.ru_stime,
        peak_KiB=used.ru_maxrss,
        load=[load, os.getloadavg()[0]],
        affinity=sorted(os.sched_getaffinity(0)),
    )
    if (r.stdout + r.stderr).strip():
        raise ArithmeticError("unexpected FAC output")
    return fac_record(folder, name, stats)


def fac_lines(raw, name):
    if raw["binary"] != ref.fac_pair.BINARY or raw["deck"] != ref.fac_pair.sha(
        fac_deck(name).encode()
    ):
        raise ValueError("FAC identity")
    for label, metadata in (
        ("lev", dict(Type=1, NLEV=FAC_NLEV[name])),
        ("tr", dict(Type=2, NTRANS=DIMS[name][2], MODE=0, GAUGE=2, MULTIP=-1)),
    ):
        h = raw[label]["header"]
        if not h.startswith("FAC 1.1.5\n") or any(
            ref.fac_pair._values(h, k) != [str(v)]
            for k, v in {"Fe Z": "26.0", "NELE": 10, "NBlocks": 1, **metadata}.items()
        ):
            raise ValueError("FAC table")
    ts = [ref.fac_pair._values(raw[k]["header"], "TSess") for k in ("lev", "tr")]
    states = [r.split() for r in raw["lev"]["rows"]]
    if (
        ts[0] != ts[1]
        or len(ts[0]) != 1
        or len(states) != 15
        or states[0][0] != "0"
        or states[0][7] != "2p6"
        or states[0][3:6] != ["0", "201", "0"]
        or float(states[0][2]) != 0.0
    ):
        raise ValueError("FAC ground or order")
    out = []
    for s, tr in zip(states[1:], raw["tr"]["rows"], strict=True):
        r = tr.split()
        if (
            r[0] != s[0]
            or r[1:4] != ["2", "0", "0"]
            or s[3] != "1"
            or s[5] != "2"
            or not re.fullmatch(r"2(p5\.[34][sd]|s1\.[34]p)1", s[7])
        ):
            raise ValueError("FAC state")
        e = float(s[2])
        np.testing.assert_allclose(float(r[4]), e, atol=0, rtol=6e-7)
        np.testing.assert_allclose(
            float(r[5]), e * float(r[7]) ** 2 / (3 * HARTREE_EV), rtol=3e-6, atol=0
        )
        out.append(
            dict(upper=int(s[0]), energy=e, f=float(r[5]), shell=s[7][4:6], jj=s[8])
        )
    return ref.select(out, 4, True)


def score(rows):
    r = ref.deviations([v["energy"] for v in rows])
    f = [v["f"] for v in rows]
    return dict(r, f=f, ratio=f[3] / f[2])


def validate_clock(clock):
    if (
        len(clock["load"]) != 2
        or len(clock["affinity"]) != 1
        or not all(0 <= x < np.inf for x in clock["load"])
        or not all(0 < clock[k] < np.inf for k in ("cpu", "wall", "peak_KiB"))
    ):
        raise ValueError("timing record")


def select(case, name):
    validate_clock(case["clock"])
    if (
        case["model"] != name
        or case["csf"] != space_digest(name)
        or case["n_csf"] != DIMS[name][0]
        or case["iterations"] < 2
        or not np.isfinite(case["ground_Ha"])
        or not 0 <= case["inner_residual"] < 1e-5
        or not 0 <= case["magnetic_error"] < 1e-11
        or not 0 <= case["ground_q"] < 0.5
        or not 0 <= case["largest_satellite_p"] < 0.5
        or not 0 < case["clock"]["structure"] < case["clock"]["wall"]
    ):
        raise ValueError("Fe structure identity")
    lines = []
    for q in case["lines"]:
        parts = np.array([q["length"], q["velocity"]])
        if (
            parts.shape != (2, 2, 2)
            or not np.isfinite(parts).all()
            or not 0 <= q["weights"]["doubles"] < 0.5
        ):
            raise ValueError("bad P/Q projection")
        a, b = parts.sum(axis=(1, 2))
        lines.append(
            dict(
                q,
                amplitude=float(a),
                f=float(2 * q["energy"] * a * a / (3 * HARTREE_EV)),
                velocity_over_length=float((b / a) ** 2),
            )
        )
    return ref.select(lines, 4, False)


def summary(data):
    baseline = (HERE / "reference_set.json").read_bytes()
    if (
        data["reference_sha256"] != ref.fac_pair.sha(baseline)
        or data["source"] != ref.source_values()
        or set(data["runs"]) != set(DIMS)
        or set(data["fac"]) != set(FAC_NLEV)
    ):
        raise ValueError("Fe input mismatch")
    archive = json.loads(baseline)
    b = archive["report"]
    singles = data["runs"]["s"]
    result = dict(facs=b["facfixed4"])
    for name, case in data["runs"].items():
        if (
            case["radial"] != singles["radial"]
            or case["warnings"] != archive["runs"]["bq4"]["warnings"]
        ):
            raise ValueError("orbital snapshot mismatch")
        rows = select(case, name)
        m = score(rows)
        gauge = [v["velocity_over_length"] for v in rows]
        bare = [v["energy"] * v["length"][0][0] ** 2 for v in rows]
        dg = (case["ground_Ha"] - singles["ground_Ha"]) * HARTREE_EV
        m.update(
            gauge=gauge,
            velocity_ratio=m["ratio"] * gauge[3] / gauge[2],
            bare_ratio=bare[3] / bare[2],
            f_over_projected=[
                v["f"] * 3 * HARTREE_EV / (2 * p)
                for v, p in zip(rows, bare, strict=True)
            ],
            ground_shift=dg,
            upper_shift=(dg + np.array(m["signed"]) - b["bq4"]["signed"]).tolist(),
            wall=case["clock"]["wall"],
        )
        result[name] = m
        if name == "s":
            legacy = {r["upper"]: r for r in archive["runs"]["bq4"]["lines"]}
            for q in case["lines"]:
                other = legacy[q["upper"]]
                np.testing.assert_allclose(
                    q["energy"], other["energy"], rtol=0, atol=1e-9
                )
                np.testing.assert_allclose(
                    np.sum(q["length"]), other["amplitude"], rtol=0, atol=1e-12
                )
            for key in ("signed", "f", "gauge"):
                np.testing.assert_allclose(m[key], b["bq4"][key], rtol=1e-10, atol=1e-9)
        else:
            raw = data["fac"][name]
            validate_clock(raw["clock"])
            result["fac" + name] = dict(
                score(fac_lines(raw, name)), wall=raw["clock"]["wall"]
            )
    return result


def assemble(folder):
    data = dict(
        reference_sha256=ref.fac_pair.sha((HERE / "reference_set.json").read_bytes()),
        source=ref.source_values(),
        runs={n: json.loads((folder / (n + "_live.json")).read_bytes()) for n in DIMS},
        fac={
            n: fac_record(
                folder / ("fac" + n),
                n,
                json.loads((folder / ("fac" + n) / "clock").read_bytes()),
            )
            for n in FAC_NLEV
        },
    )
    data["report"] = summary(data)
    return data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", choices=DIMS)
    p.add_argument("--fac", choices=FAC_NLEV)
    p.add_argument("--sfac", type=Path)
    p.add_argument("--folder", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.run or a.fac:
        if not a.folder or bool(a.run) == bool(a.fac) or (a.fac and not a.sfac):
            p.error("one task, folder and FAC executable for FAC runs required")
        if a.fac:
            folder = a.folder / ("fac" + a.fac)
            rec = fac_run(a.sfac, folder, a.fac)
            fac_lines(rec, a.fac)
            (folder / "clock").write_text(json.dumps(rec["clock"], allow_nan=False))
        else:
            with (a.folder / (a.run + "_live.json")).open("x") as f:
                json.dump(run(a.run), f, allow_nan=False)
        return
    if a.out:
        if not a.folder:
            p.error("--folder required")
        data = assemble(a.folder)
        with a.out.open("x") as f:
            f.write(json.dumps(data, indent=2, allow_nan=False) + "\n")
    else:
        data = json.loads((HERE / "fe_double.json").read_bytes())
        if data["report"] != summary(data):
            raise ValueError("summary mismatch")
    for name, m in data["report"].items():
        print(name, m["mae"], m["ratio"])


if __name__ == "__main__":
    main()
