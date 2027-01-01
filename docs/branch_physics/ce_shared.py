"""Expose the actual stationary center as the q=0 frame of the same run.

The small payload is bound to the same physical inputs as the four probes.
It is never transferred across separate SCFs, sites or gauge choices.
"""

import hashlib
import os
import resource
from pathlib import Path
from time import perf_counter

import numpy as np

from docs.branch_physics import ce_transmit_sample as sample


def layout(shared):
    if not isinstance(shared, bool):
        raise TypeError("choose independent or shared center")
    return ((1, 3) if shared else (0, 1, 3)), (2, 4)


def publish(host, basis, row, frame, diag, folder, start, cpu, load):
    """Write one raw center using independent bare-operator and band checks."""
    source = sample.source()
    m = host.mol
    ground = frame["ground"]
    free = ground["free"]
    if not (
        len(source["affinity"]) == 8
        and set(source["threads"].values()) == {"1"}
        and ground["dipoles"] == 152
        and m.nelectron == 186
        and free["clamped"] == 0
        and free["retained_gradient_Ha"] < 1e-10
        and abs(host.e_tot - free["energy_Ha"]) < 1e-9
        and free["dipole_residual"] < 1e-10
        and ground["ghost"]["gradient_Ha"] < 1e-10
        and ground["gas"]["gradient_Ha"] < 1e-10
        and frame["radial_sha"] == sample.ce_structure.sha(folder / "radial.npz")
    ):
        raise ArithmeticError("invalid shared center")
    c = basis["host"]
    mu = -m.intor_symmetric("int1e_r", comp=3)
    local = (sample.ce_modes._AXES @ mu.reshape(3, -1)).reshape(mu.shape)
    dip = c.T @ local @ c
    test = sample.ce_grid128._bands(
        diag[[0, 6, 14, 18]],
        sample.ce_survey._lift(row["matrix_Ha"]),
        sample.ce_survey._lift(dip),
    )
    replay = sample.ce_survey._delta(test, row["bands"])
    path = folder / "c16_0.npz"
    with path.open("xb") as f:
        np.savez(f, c=c, mu=dip, diag=diag, matrix=row["matrix_Ha"])
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if peak >= 11 * 2**20:
        raise MemoryError("q=0 ground peak exceeds 11 GiB before optical transform")
    sample.ce_structure.dump(
        path.with_suffix(".json"),
        dict(
            source=source,
            producer="shared",
            producer_sha256=sample.ce_structure.sha(Path(__file__)),
            geometry=frame["structure"],
            cluster=16,
            q_bohr=0.0,
            ground=ground,
            mass_me=float(sample.ce_ct_vib._mass()),
            basis_coords_sha256=hashlib.sha256(m.atom_coords().tobytes()).hexdigest(),
            frame_sha256=sample.ce_structure.sha(path),
            ion_reference=frame["reference"],
            radial_sha=frame["radial_sha"],
            bands=row["bands"],
            replay=replay,
            wall_excluding_gw_s=perf_counter() - start,
            cpu_s=sum(os.times()[:2]) - cpu,
            load=[load, os.getloadavg()[0]],
            peak_KiB=peak,
        ),
    )
