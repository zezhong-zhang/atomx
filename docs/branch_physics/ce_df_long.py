"""Half-step along q=t, s=-t. No rescaling of the original long-bond test."""

from __future__ import annotations

import inspect
import json
import os
import resource
import sys
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from docs.branch_physics import ce_df_gradient as d
from docs.branch_physics import ce_mutual as ce
from docs.branch_physics import ce_structure, ce_ygauss

GRADIENT = d.HERE / "ce_df_gradient.json"
H = ce_ygauss.sample.H / 2


def source():
    ref = json.loads(GRADIENT.read_bytes())
    old = json.loads(d.REFERENCE.read_bytes())["source"]
    s = ce_ygauss.source()
    if not (
        ref["source_sha256"] == ce_structure.sha(d.__file__)
        and ref["source"]["reference_sha256"] == ce_structure.sha(d.REFERENCE)
        and ref["source"]["threads"] == s["threads"]
        and ref["source"]["versions"] == {k: s[k] for k in ref["source"]["versions"]}
        and all(
            ce_structure.sha(ce_ygauss.ce_outer.ROOT / k) == h
            for k, h in old["sha256"].items()
        )
        and H == 0.0025
    ):
        raise ValueError("unmatched host, software, source or step")
    return dict(
        gradient_sha256=ce_structure.sha(GRADIENT),
        point_sha256=sha256(
            (inspect.getsource(point) + inspect.getsource(source)).encode()
        ).hexdigest(),
        threads=s["threads"],
        versions=ref["source"]["versions"],
    )


def point(sign):
    from pyscf import lib

    start, cpu, load = perf_counter(), process_time(), [os.getloadavg()[0]]
    identity = source()
    cpus = sorted(os.sched_getaffinity(0))
    if sign not in (-1, 1) or len(cpus) != 2:
        raise ValueError("expected one signed half-step on two CPUs")
    base, _ = ce_ygauss.ce_outer.structure("film")
    t = sign * H
    shape = ce_ygauss.sample.shift(base, t, -t)
    shift = np.linalg.norm(shape[4] - base[4], axis=1)
    np.testing.assert_allclose(
        shift, np.repeat([0.0, 2 * H, 0.0], [4, 4, 14]), rtol=0, atol=1e-13
    )
    original = ce._static

    def corrected(m, trial, outer, frame):
        h, e = original(m, trial, outer, frame)
        c, sc, g = frame
        a = c.T @ ce_ygauss.delta(m, trial, outer) @ c
        off = g[:, None] != g
        if not np.linalg.norm(a[off]) < 1e-8:
            raise ArithmeticError("broken D2 symmetry of Y correction")
        a[off] = 0
        return h + sc @ a @ sc.T, e

    with lib.temporary_env(ce, _static=corrected):
        _, _, _, host, gr = ce.solve(
            shape, "cc-pvdz", d.INNER, ce_ygauss.ce_outer.AUX, workers=2
        )
    free = gr["free"]
    ref = json.loads(GRADIENT.read_bytes())["ground"]
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if not (
        all(
            gr[k] == ref[k]
            for k in ("nao", "naux", "basis_sha256", "dipoles", "Y", "Al")
        )
        and abs(free["electrons"] - 186) < 1e-9
        and free["clamped"] == 0
        and free["retained_gradient_Ha"] < 1e-10
        and free["dipole_residual"] < 1e-10
        and abs(host.e_tot - free["energy_Ha"]) < 1e-9
        and gr["gas"]["gradient_Ha"] < 1e-10
        and gr["ghost"]["gradient_Ha"] < 1e-10
        and gr["clamped"]["retained_gradient_Ha"] < 1e-10
        and identity == source()
        and peak < 11 * 2**20
    ):
        raise ArithmeticError("failed half-step audit")
    return dict(
        source=identity,
        q_bohr=t,
        s_bohr=-t,
        ground=gr,
        affinity=cpus,
        wall_s=perf_counter() - start,
        cpu_s=process_time() - cpu,
        load=load + [os.getloadavg()[0]],
        peak_KiB=peak,
    )


def _geometry(t):
    base, _ = ce_ygauss.ce_outer.structure("film")
    shape = ce_ygauss.sample.shift(base, t, -t)
    cell, sites, q, old, new, _ = shape
    outer = ce.ce_aimp.centers(shape, 8)
    points = ce.ce_bath._centers(cell, sites, q, np.vstack([old[:8], outer]), 0.75)
    _, xyz = ce.boundary(shape, outer)
    return sha256(
        np.vstack([np.zeros(3), new[:8], outer, xyz, points]).tobytes()
    ).hexdigest()


def evaluate(pair):
    """Keep the previous rule and all three unscaled derivative estimates."""
    ref = json.loads(GRADIENT.read_bytes())
    rows = json.loads(d.REFERENCE.read_bytes())["rows"]
    if not (
        len(pair) == 2
        and {r["q_bohr"] for r in pair} == {-H, H}
        and all(r["source"] == pair[0]["source"] for r in pair)
        and pair[0]["source"]["gradient_sha256"] == ce_structure.sha(GRADIENT)
        and ref["source"]["reference_sha256"] == ce_structure.sha(d.REFERENCE)
        and ref["modes"] == ["q", "s"]
    ):
        raise ValueError("unmatched long-bond references")
    data = {}
    for r in [*pair, *(r for r in rows if r["q_bohr"] == -r["s_bohr"])]:
        t = r["q_bohr"]
        g = r["ground"]
        h = g["free"]
        if not (
            r["s_bohr"] == -t
            and t not in data
            and g["geometry_sha256"] == _geometry(t)
            and all(
                g[k] == ref["ground"][k]
                for k in ("basis_sha256", "dipoles", "nao", "naux", "Y", "Al")
            )
            and h["clamped"] == 0
            and abs(h["electrons"] - 186) < 1e-9
            and h["retained_gradient_Ha"] < 1e-10
            and h["dipole_residual"] < 1e-10
            and h["energy_residual_Ha"] < 1e-8
            and h["fock_residual_Ha"] < 1e-8
            and np.isfinite(h["energy_Ha"])
            and r["peak_KiB"] < 11 * 2**20
        ):
            raise ValueError("unmatched geometry or nonstationary long-bond energy")
        data[t] = h["energy_Ha"]
    if set(data) != {i * H for i in (-4, -2, -1, 0, 1, 2, 4)}:
        raise ValueError("expected seven matched long-bond points")
    q, s = ref["total_Ha_bohr"]
    exact = q - s
    steps = [4 * H, 2 * H, H]
    deriv = [(data[t] - data[-t]) / (2 * t) for t in steps]
    richardson = [(4 * deriv[k] - deriv[k - 1]) / 3 for k in (1, 2)]
    err = [exact - v for v in richardson]
    return dict(
        steps_bohr=steps,
        differences_Ha_bohr=deriv,
        richardson_Ha_bohr=richardson,
        analytic_Ha_bohr=exact,
        error_Ha_bohr=err,
        passed=[abs(v) < 1e-6 for v in err],
        fine_minus_coarse_Ha_bohr=richardson[1] - richardson[0],
        ratio=err[1] / err[0] if err[0] else None,
    )


if __name__ == "__main__":
    cmd, value, output = sys.argv[1:]
    if cmd == "point":
        ce_structure.dump(output, point(int(value)))
    elif cmd == "collect":
        files = [Path(value) / name for name in ("minus.json", "plus.json")]
        pair = [json.loads(p.read_bytes()) for p in files]
        if not all(r["source"] == source() for r in pair):
            raise ValueError("source, software or input drift")
        ce_structure.dump(
            output,
            dict(
                sha256=ce_structure.sha(__file__),
                point_sha256=[ce_structure.sha(p) for p in files],
                points=pair,
                comparison=evaluate(pair),
            ),
        )
    else:
        raise ValueError("expected point ±1 <path> or collect <folder> <output>")
