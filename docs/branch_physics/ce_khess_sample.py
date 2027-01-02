"""One independently solved breathing-axis point for the film Hessian.

Keep the historical ground-state, embedding and attachment implementations.
Only the displacement list changes relative to ce_exgrad_sample.
"""

from __future__ import annotations

import hashlib
import json
import os
import resource
import sys
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from docs.branch_physics import ce_exgrad_sample as sample
from docs.branch_physics import ce_mutual, ce_outer, ce_shells, ce_structure


def source():
    src = sample.source()
    p = Path(__file__).resolve()
    src["sha256"][str(p.relative_to(ce_outer.ROOT))] = ce_structure.sha(p)
    return src


def solve(i, gas_folder):
    src = source()
    if not (
        len(src["affinity"]) == 2
        and set(src["threads"].values()) == {"1"}
        and 0 <= i < len(sample.STEPS)
    ):
        raise ValueError("two cores and one BLAS thread per registered q point")
    ref = json.loads((ce_outer.HERE / "ce_exgrad_refine.json").read_bytes())["points"][
        0
    ]
    start, cpu, load = perf_counter(), process_time(), [os.getloadavg()[0]]
    radial = gas_folder / "radial.npz"
    atom, ion = ce_outer.restore(gas_folder)
    shape, meta = ce_outer.structure("film")
    if not (
        ce_structure.sha(radial) == ref["radial_sha"]
        and ion["reference"] == ref["ion_reference"]
        and atom[2].tolist() == ref["diag"]
        and meta == ref["geometry"]
    ):
        raise ValueError("incompatible radial inputs or host geometry")
    q = sample.STEPS[i]
    gas, ghost, _, host, ground = ce_mutual.solve(
        sample.probe.shift(shape, q, 0.0),
        "cc-pvdz",
        sample.probe.radial.BASIS,
        ce_outer.AUX,
        workers=2,
    )
    load.append(os.getloadavg()[0])
    free = ground["free"]
    if not (
        free["retained_gradient_Ha"] < 1e-10
        and free["dipole_residual"] < 1e-10
        and free["clamped"] == 0
        and abs(free["electrons"] - 186) < 1e-9
        and ground["ghost"]["gradient_Ha"] < 1e-10
        and ground["gas"]["gradient_Ha"] < 1e-10
        and ground["basis_sha256"] == ref["ground"]["basis_sha256"]
        and (host.mol.nelectron, ground["nao"], ground["naux"], ground["dipoles"])
        == (186, 541, 2774, 152)
        and abs(host.e_tot - free["energy_Ha"]) < 1e-9
    ):
        raise ArithmeticError("unconverged or changed SCF")
    row, _ = ce_shells.optical(gas, host, ghost, atom)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if peak >= 11 * 2**20:
        raise MemoryError("per-probe RSS over 11 GiB")
    if source() != src or ce_structure.sha(radial) != ref["radial_sha"]:
        raise RuntimeError("source or radial input changed")
    return dict(
        source=src,
        geometry=meta,
        s_bohr=0.0,
        q_bohr=q,
        ground=ground,
        basis_coords_sha256=hashlib.sha256(
            host.mol.atom_coords().tobytes()
        ).hexdigest(),
        ion_reference=ion["reference"],
        radial_sha=ref["radial_sha"],
        matrix_Ha=np.asarray(row["matrix_Ha"]).tolist(),
        diag=atom[2].tolist(),
        bands=row["bands"],
        wall_excluding_gw_s=perf_counter() - start,
        cpu_s=process_time() - cpu,
        peak_KiB=peak,
        load=load + [os.getloadavg()[0]],
    )


if __name__ == "__main__":
    ce_structure.dump(sys.argv[3], solve(int(sys.argv[1]), Path(sys.argv[2])))
