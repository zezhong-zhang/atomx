"""Neutral periodic SCC at fixed experimental lattice, external tblite solver.

A three-valence-electron Ce model without variational f shells. Keep all
160 sites and relax only the short and long O radii, then check
the projected and full residuals and cold electronic restart. Does not read spectra.
"""

from __future__ import annotations

import json
import os
import resource
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.optimize import minimize

from atomx.constants import BOHR_RADIUS_M, HARTREE_EV
from docs.branch_physics import ce_defect_relax as relax

A = BOHR_RADIUS_M * 1e10
base = relax.base


def max_norm(x):
    return float(np.linalg.norm(x, axis=1).max())


def electronic(c, r, idx):
    occ = r.get("orbital-occupations")
    e = r.get("orbital-energies")
    q = r.get("charges")
    orbital = c.get("orbital-map")
    sites = c.get("shell-map")
    l = c.get("angular-momenta")
    gross = np.einsum("ij,ji->i", r.get("density-matrix"), r.get("overlap-matrix"))
    shell = np.bincount(orbital, weights=gross)[sites == idx]
    if not (
        abs(q.sum()) < 1e-8
        and occ.shape == (960,)
        and abs(occ.sum() - 768) < 1e-8
        and abs(gross.sum() - 768) < 1e-7
        and abs(shell.sum() + q[idx] - 3) < 1e-6
        and sorted(l[sites == idx].tolist()) == [0, 1, 2]
    ):
        raise ArithmeticError("changed active space or net charge")
    return dict(
        ce_l=l[sites == idx].tolist(),
        ce_shell_e=shell.tolist(),
        ce_q=float(q[idx]),
        q=q.tolist(),
        overlap_trace=float(gross.sum()),
        filled_e=float(occ.sum()),
        orbitals=len(occ),
        edge_occ=occ[383:385].tolist(),
        frontier_eV=(HARTREE_EV * e[383:385]).tolist(),
    )


def radial(case):
    """Tangent for four short and four long bonds. Coordinates in angstroms."""
    x = np.asarray(case["positions_A"])
    ids = np.array(case["region"][:8]).reshape(2, 4)
    v = x[ids] - x[case["center"]]
    lengths = np.linalg.norm(v, axis=-1)
    if not (np.max(np.ptp(lengths, axis=1)) < 1e-10 and lengths[0, 0] < lengths[1, 0]):
        raise ValueError("wrong coordination")
    axes = np.zeros((2, *x.shape))
    axes[np.arange(2)[:, None], ids] = v / lengths[:, :, None]
    return axes


def geometry(case, method):
    from tblite.interface import Calculator, symbols_to_numbers

    idx = case["center"]
    x0 = np.array(case["positions_A"])
    cell = np.array(case["cell_A"])
    z = np.array(symbols_to_numbers(case["symbols"]))
    log = []

    def calculator(x):
        c = Calculator(
            method,
            z,
            x / A,
            charge=0.0,
            uhf=0,
            lattice=cell / A,
            periodic=np.ones(3, dtype=bool),
            logger=log.append,
        )
        for k, v in (
            ("accuracy", 0.1),
            ("max-iter", 300),
            ("mixer-damping", 0.15),
            ("save-integrals", 1),
        ):
            c.set(k, v)
        return c

    c = calculator(x0)
    r = None
    hist = []

    def evaluate(x, cold=False):
        nonlocal c, r
        if cold:
            c = calculator(x)
            r = None
        else:
            c.update(x / A)
        log.clear()
        r = c.singlepoint(r)
        e = float(HARTREE_EV * r.get("energy"))
        g = r.get("gradient") * (HARTREE_EV / A)
        cycles = [
            s.split() for s in log if len(s.split()) == 4 and s.split()[0].isdigit()
        ]
        hist.append(
            dict(
                eV=e,
                max_force_eV_A=max_norm(g),
                ce_q=float(r.get("charges")[idx]),
                cycles=int(cycles[-1][0]),
                density_error=float(cycles[-1][-1]),
            )
        )
        print(len(hist), hist[-1], flush=True)
        return e, g

    axes = radial(case)

    def coordinates(q):
        return x0 + np.einsum("i,ijk->jk", q, axes)

    def grad(g):
        return np.einsum("ijk,jk->i", axes, g)

    def gradient(q, cold=False):
        e, g = evaluate(coordinates(q), cold)
        hist[-1].update(q_A=q.tolist(), gradient_eV_A=grad(g).tolist())
        return e, grad(g)

    origin = np.zeros(2)
    start, gs = gradient(origin)
    initial = electronic(c, r, idx)
    initial["force_eV_A"] = (-r.get("gradient") * (HARTREE_EV / A)).tolist()
    v = np.array([1.0, -1.0]) / np.sqrt(2)
    checks = []
    for h in (0.002, 0.001):
        ep, _ = gradient(h * v)
        em, _ = gradient(-h * v)
        checks.append(
            dict(
                step_A=h,
                plus_eV=ep,
                minus_eV=em,
                fd_eV_A=float((ep - em) / (2 * h)),
                analytical_eV_A=float(v @ gs),
            )
        )
    if abs(checks[-1]["fd_eV_A"] - checks[-1]["analytical_eV_A"]) > 0.002:
        raise ArithmeticError("inadmissible electronic force")
    res = minimize(
        gradient,
        origin,
        method="L-BFGS-B",
        jac=True,
        bounds=[(-0.18, 0.18)] * 2,
        options=dict(ftol=1e-14, gtol=0.001, maxiter=20),
    )
    q = res.x
    x = coordinates(q)
    warm, g0 = gradient(q)
    qw = r.get("charges").copy()
    opt_end = len(hist)
    e, g = gradient(q, cold=True)
    final = electronic(c, r, idx)
    forces = -r.get("gradient") * (HARTREE_EV / A)
    hessian = []
    for shift in np.eye(2) * 0.001:
        ep, gp = gradient(q + shift)
        em, gm = gradient(q - shift)
        hessian.append(((gp - gm) / 0.002).tolist())
    return dict(
        key=case["key"],
        method=method,
        initial=initial,
        final=final,
        q_A=q.tolist(),
        positions_A=x.tolist(),
        forces_eV_A=forces.tolist(),
        initial_eV=start,
        final_eV=e,
        optimizer_end=opt_end,
        gradient_eV_A=g.tolist(),
        restart_eV=abs(e - warm),
        restart_q=float(np.max(abs(qw - final["q"]))),
        restart_gradient_eV_A=float(np.max(abs(g - g0))),
        history=hist,
        cycles=res.nit,
        termination=str(res.message),
        checks=checks,
        hessian_eV_A2=hessian,
    )


def run(key, method):
    from tblite import _libtblite

    t = perf_counter()
    cpu = process_time()
    s = base.sha(__file__)
    if key not in ("efg", "free") or method not in ("GFN1-xTB", "GFN2-xTB"):
        raise ValueError("unexpected model")
    inputs = relax.inputs(key)
    meta = dict(
        key=key,
        case=json.loads(json.dumps(inputs)),
        model=method,
        threads=os.environ["OPENBLAS_NUM_THREADS"],
        affinity=sorted(os.sched_getaffinity(0)),
        versions={k: version(k) for k in ["numpy", "scipy", "tblite", "cffi"]},
        tblite_sha256=base.sha(_libtblite.__file__),
        openblas_sha256=base.sha(os.environ["LD_PRELOAD"]),
        code=s,
        parent=base.sha(relax.__file__),
        load=[os.getloadavg()[0]],
    )
    row = geometry(inputs, method)
    if s != base.sha(__file__):
        raise RuntimeError("source changed")
    meta["load"].append(os.getloadavg()[0])
    row.update(
        source=meta,
        wall_s=perf_counter() - t,
        cpu_s=process_time() - cpu,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    return row


if __name__ == "__main__":
    base.dump(Path(sys.argv[3]), run(*sys.argv[1:3]))
