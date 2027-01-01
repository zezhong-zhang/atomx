"""Rebuild a neutral 160-site charge calculation's two-coordinate crystal geometry.

Only the nuclear positions enter the common CeO8 embedded optical Hamiltonian.
Partial charges from the geometry solver never replace or augment formal sites.
"""

from __future__ import annotations

import json
import os
import resource
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np

from docs.branch_physics import ce_chargeforce as scc
from docs.branch_physics import ce_defect_relax_optics as opt
from docs.branch_physics import ce_outer, ce_precision
from docs.branch_physics import ce_structure as base

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def validate(row):
    key = row["key"]
    case = scc.relax.inputs(key)
    src = row["source"]
    if not (
        src["case"] == json.loads(json.dumps(case))
        and src["key"] == key
        and src["model"] == row["method"]
        and src["parent"] == base.sha(scc.relax.__file__)
        and src["code"] == base.sha(scc.__file__)
        and key in ("efg", "free")
        and row["method"] in ("GFN1-xTB", "GFN2-xTB")
    ):
        raise ValueError("changed cell or self-consistent model")
    for state in ("initial", "final"):
        r = row[state]
        if not (
            r["orbitals"] == 960
            and sorted(r["ce_l"]) == [0, 1, 2]
            and abs(r["filled_e"] - 768) < 1e-8
            and abs(r["overlap_trace"] - 768) < 1e-7
            and len(r["q"]) == 160
            and abs(sum(r["q"])) < 1e-8
            and r["q"][case["center"]] == r["ce_q"]
            and abs(sum(r["ce_shell_e"]) + r["ce_q"] - 3) < 1e-6
        ):
            raise ValueError("changed charge or shell count")
    q = np.array(row["q_A"])
    axes = scc.radial(case)
    x = np.array(case["positions_A"]) + np.einsum("i,ijk->jk", q, axes)
    proj = -np.einsum("ijk,jk->i", axes, row["forces_eV_A"])
    h = np.array(row["hessian_eV_A2"])
    if not (
        np.allclose(x, row["positions_A"], rtol=0, atol=1e-10)
        and np.allclose(proj, row["gradient_eV_A"], rtol=0, atol=1e-10)
        and np.linalg.norm(x - scc.relax.symmetrize(case, x)) < 1.0e-10
        and row["final_eV"] <= row["initial_eV"]
        and np.max(abs(q)) < 0.18
        and np.max(abs(proj)) < 0.01
        and np.linalg.eigvalsh((h + h.T) / 2)[0] > 0
        and np.max(abs(h - h.T)) < 0.01 * np.linalg.norm(h)
        and row["restart_eV"] < 1.0e-5
        and row["restart_q"] < 1.0e-3
        and row["restart_gradient_eV_A"] < 2.0e-3
        and max(s["density_error"] for s in row["history"]) < 3.0e-6
        and [v["step_A"] for v in row["checks"]] == [0.002, 0.001]
        and max(abs(v["analytical_eV_A"] - v["fd_eV_A"]) for v in row["checks"]) < 0.002
        and np.linalg.norm(np.sum(row["forces_eV_A"], axis=0)) < 1e-7
    ):
        raise ArithmeticError("not an admissible two-coordinate minimum")
    return case, x


def embedding(row):
    """Preserve all outer image identities when shifting the two D2 orbits."""
    case, x = validate(row)
    original, meta, f, swap, _, _ = scc.relax.setup(row["key"])
    cell, sites, q, old = original[:4]
    if swap is not None or not np.array_equal(f, np.eye(3)):
        raise ValueError("require cubic cells without antisites")
    xyz = (x - x[case["center"]]) / scc.A
    inner = xyz[case["region"]]
    atoms = [case["symbols"][i] for i in case["region"]]
    if not (
        atoms[:8] == ["O"] * 8
        and np.min(np.linalg.norm(xyz[64:], axis=1)) > 3
        and np.max(abs(inner[8:] - old[8:])) < 1.0e-8
    ):
        raise ArithmeticError("changed particle basis")

    def move(points):
        return opt.move(points, sites[64:], xyz[64:], cell)

    bath = move(opt.ce_bath._centers(cell, sites, q, old[:8], 0.75))
    frozen = move(opt.ce_aimp.centers(original, 32))
    radii = np.linalg.norm(inner[:8], axis=1) * scc.A
    if not (
        len(bath) == 160
        and len(frozen) == 32
        and np.all((opt.cdist(frozen, bath) < 1.0e-9).sum(axis=1) == 1)
        and np.min(np.linalg.norm(bath, axis=1)) * scc.A > max(radii)
    ):
        raise ArithmeticError("changed exterior membership")
    return SimpleNamespace(
        original=original,
        shape=(cell, xyz, q, inner, inner, atoms),
        f=f,
        xyz=inner,
        bath=bath,
        frozen=frozen,
        d2=True,
        info=dict(
            geometry=meta["geometry"],
            Ce_O_A=radii.tolist(),
            max_force_eV_A=scc.max_norm(row["forces_eV_A"]),
            max_projected_eV_A=max(map(abs, row["gradient_eV_A"])),
            initial_ce_q=row["initial"]["ce_q"],
            final_ce_q=row["final"]["ce_q"],
        ),
    )


def source():
    src = opt.identity()
    for p in (scc.__file__, __file__, ce_precision.__file__, HERE / "ce_strain.json"):
        path = Path(p).resolve()
        src["sha256"][str(path.relative_to(ce_outer.ROOT))] = base.sha(path)
    return src


def spectrum(cell, gas_folder, db):
    src = source()
    if len(src["affinity"]) != 4 or set(src["threads"].values()) != {"1"}:
        raise ValueError("use four cores and one BLAS thread")
    start, cpu, load = perf_counter(), process_time(), os.getloadavg()[0]
    e = embedding(cell)
    atom, ion = ce_outer.restore(gas_folder)
    with ThreadPoolExecutor(max_workers=4) as pool:
        gas, host, ghost, audit = opt.solve(e, pool)
    row, frame = opt.ce_shells.optical(gas, host, ghost, atom)
    opt.ce_strain.polarized(atom, host.mol, row, frame["host"], None)
    old = read(HERE / "ce_strain.json")
    target = old["scores"][cell["key"]]["sample"]
    measurements = ce_outer.studies(db, ion)
    bands = row["bands"]["bands_cm1"]
    match = ce_precision.score(bands, *measurements)[target]
    if not (
        src == source()
        and all(
            audit[k]["electrons"] == n and audit[k]["gradient_Ha"] < 1e-10
            for k, n in (("host", 106), ("gas", 26), ("ghost", 26))
        )
        and audit["host"]["dipole_residual"] < 1e-10
        and audit["host"]["oxygen_count"] == 160
        and audit["exterior"]["defect"] < 1e-10
        and row["replay"]["bands_cm1"] < 1e-7
        and row["replay"]["oscillator_strength"] < 1e-10
        and match["observed_cm1"] == old["scores"][cell["key"]]["observed_cm1"]
        and all(
            measurements[1][target][j]["metadata"]["scan_id"] == old["scans"][target]
            for j in ("5d1", "5d2")
        )
    ):
        raise ArithmeticError("source, reference or optical control failed")
    return dict(
        cell=cell,
        source=src,
        geometry=e.info,
        ground=audit,
        scan_id=old["scans"][target],
        sample=target,
        database_sha256=base.sha(db),
        match=match,
        radial_sha=base.sha(gas_folder / "radial.npz"),
        ion_reference=ion["reference"],
        wall_after_gas_s=perf_counter() - start,
        cpu_after_gas_s=process_time() - cpu,
        load=[load, os.getloadavg()[0]],
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        **row,
    )


if __name__ == "__main__":
    cells, gas, db, out = map(Path, sys.argv[1:])
    result = spectrum(read(cells), gas, db)
    print(result["geometry"], result["match"], flush=True)
    base.dump(out, result)
