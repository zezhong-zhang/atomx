"""Independent s, short-only and long-only re-solves for the high-5d derivative diagnostic."""

from __future__ import annotations

import hashlib
import os
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from docs.branch_physics import ce_mforce_sample as probe
from docs.branch_physics import ce_mutual, ce_outer, ce_shells, ce_structure

STEPS = tuple(sign * probe.H / n for n in (2, 4) for sign in (-1, 1))


COORDS = tuple((q * t, s * t) for q, s in ((0, 1), (1, 1), (1, -1)) for t in STEPS)


def source():
    src = probe.source()
    p = Path(__file__).resolve()
    src["sha256"][str(p.relative_to(ce_outer.ROOT))] = ce_structure.sha(p)
    return src


def solve(i, gas_folder):
    src = source()
    if not (
        len(src["affinity"]) == 2
        and set(src["threads"].values()) == {"1"}
        and 0 <= i < len(COORDS)
    ):
        raise ValueError("two cores, one BLAS thread, registered fine point")
    t = perf_counter()
    before = os.getloadavg()[0]
    atom, ion = ce_outer.restore(gas_folder)
    shape, meta = ce_outer.structure("film")
    q, s = COORDS[i]
    shape = probe.shift(shape, q, s)
    gas, ghost, _, host, ground = ce_mutual.solve(
        shape, "cc-pvdz", probe.radial.BASIS, ce_outer.AUX, workers=2
    )
    if not (
        ground["free"]["retained_gradient_Ha"] < 1e-10
        and ground["free"]["dipole_residual"] < 1e-10
        and ground["ghost"]["gradient_Ha"] < 1e-10
        and ground["gas"]["gradient_Ha"] < 1e-10
        and (host.mol.nelectron, ground["nao"], ground["naux"], ground["dipoles"])
        == (186, 541, 2774, 152)
        and abs(host.e_tot - ground["free"]["energy_Ha"]) < 1e-9
    ):
        raise ArithmeticError("unconverged or changed SCF")
    row, _ = ce_shells.optical(gas, host, ghost, atom)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if peak >= 9.5 * 2**20:
        raise MemoryError("per-probe RSS over 9.5 GiB")
    if source() != src:
        raise RuntimeError("source changed")
    return dict(
        source=src,
        geometry=meta,
        s_bohr=s,
        q_bohr=q,
        ground=ground,
        basis_coords_sha256=hashlib.sha256(
            host.mol.atom_coords().tobytes()
        ).hexdigest(),
        ion_reference=ion["reference"],
        radial_sha=ce_structure.sha(gas_folder / "radial.npz"),
        matrix_Ha=np.asarray(row["matrix_Ha"]).tolist(),
        diag=atom[2].tolist(),
        bands=row["bands"],
        wall_excluding_gw_s=perf_counter() - t,
        peak_KiB=peak,
        load=[before, os.getloadavg()[0]],
    )


if __name__ == "__main__":
    ce_structure.dump(sys.argv[3], solve(int(sys.argv[1]), Path(sys.argv[2])))
