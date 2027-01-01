"""Periodic Y control and defect force at the *same* original crystal geometry.

The defect force is a differential diagnostic. Neither it nor a corrected
energy is added to an optical Hamiltonian or used to fit a local structure.
"""

from __future__ import annotations

import os
import resource
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from docs.branch_physics import ce_chargeforce as scc
from docs.branch_physics import ce_chargeforce_optics as optics


def difference(cell, host):
    case, _ = optics.validate(cell)
    if not (
        cell["method"] == host["method"]
        and cell["key"] == host["key"]
        and host["source"]["code"] == scc.base.sha(__file__)
        and host["source"]["force"] == scc.base.sha(scc.__file__)
        and host["source"]["binary"] == cell["source"]["tblite_sha256"]
    ):
        raise ValueError("changed host or Hamiltonian")
    axes = scc.radial(case)
    f0 = np.array(host["force_eV_A"])
    f = np.array(cell["initial"]["force_eV_A"])
    delta = f - f0

    def projection(force):
        return np.einsum("ijk,jk->i", axes, force)

    check = cell["checks"][-1]
    h = check["step_A"]
    v = np.array([1.0, -1.0]) / np.sqrt(2)
    fd = -(
        check["plus_eV"] - check["minus_eV"] - host["plus_eV"] + host["minus_eV"]
    ) / (2 * h)
    analytic = float(v @ projection(delta))
    if not (
        abs(fd - analytic) < 0.002
        and np.linalg.norm(delta.sum(axis=0)) < 1.0e-7
        and max(host["density_errors"]) < 3.0e-6
        and abs(sum(host["electronic"]["q"])) < 1.0e-8
    ):
        raise ArithmeticError("invalid differential force")
    return dict(
        ce_eV_A=projection(f).tolist(),
        host_eV_A=projection(f0).tolist(),
        delta_eV_A=projection(delta).tolist(),
        max_difference_eV_A=scc.max_norm(delta),
        fd_eV_A=fd,
        analytical_eV_A=analytic,
    )


def host_control(cell):
    from tblite import _libtblite
    from tblite.interface import Calculator, symbols_to_numbers

    t, cpu = perf_counter(), process_time()
    load = [os.getloadavg()[0]]
    case, _ = optics.validate(cell)
    idx = case["center"]
    case["symbols"][idx] = "Y"
    if case["symbols"] != scc.base.SPECIES:
        raise ValueError("not a single site substitution")
    z = np.array(symbols_to_numbers(case["symbols"]))
    x = np.array(case["positions_A"])
    cell_A = np.array(case["cell_A"])
    log = []
    c = Calculator(
        cell["method"],
        z,
        x / scc.A,
        charge=0.0,
        uhf=0,
        lattice=cell_A / scc.A,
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
    r = None
    errors = []

    def point(pos):
        nonlocal r
        c.update(pos / scc.A)
        log.clear()
        r = c.singlepoint(r)
        cycles = [
            s.split() for s in log if len(s.split()) == 4 and s.split()[0].isdigit()
        ]
        errors.append(float(cycles[-1][-1]))
        return float(scc.HARTREE_EV * r.get("energy"))

    e = point(x)
    y = scc.electronic(c, r, idx)
    for k in ("q", "l", "shell_e"):
        y["y_" + k] = y.pop("ce_" + k)
    f = -r.get("gradient") * (scc.HARTREE_EV / scc.A)
    d = cell["checks"][-1]["step_A"] * np.subtract(*scc.radial(case)) / np.sqrt(2)
    ep = point(x + d)
    em = point(x - d)
    load.append(os.getloadavg()[0])
    out = dict(
        source=dict(
            binary=scc.base.sha(_libtblite.__file__),
            tblite=version("tblite"),
            code=scc.base.sha(__file__),
            force=scc.base.sha(scc.__file__),
            affinity=sorted(os.sched_getaffinity(0)),
        ),
        key=cell["key"],
        method=cell["method"],
        electronic=y,
        force_eV_A=f.tolist(),
        density_errors=errors,
        central_eV=e,
        plus_eV=ep,
        minus_eV=em,
        load=load,
        wall_s=perf_counter() - t,
        cpu_s=process_time() - cpu,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    out["comparison"] = difference(cell, out)
    return out


if __name__ == "__main__":
    source, out = map(Path, sys.argv[1:])
    row = host_control(optics.read(source))
    print(row["comparison"])
    scc.base.dump(out, row)
