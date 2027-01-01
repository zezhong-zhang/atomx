"""D2 short / long shell probes sharing the original radial coordinates."""

import hashlib
import os
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from docs.branch_physics import (
    ce_grid128,
    ce_modes,
    ce_mutual,
    ce_outer,
    ce_shells,
    ce_structure,
    ce_survey,
)
from docs.branch_physics import (
    ce_transmit_sample as radial,
)

# q is the breathing step, s increases short radii and decreases long radii.
# Both displace eight oxygen atoms by a unit length and are orthogonal.
H = radial.Q[2]
STEPS = (
    tuple((0.0, s) for s in radial.Q[1:3])
    + tuple((q, s) for q in (-H, H) for s in (-H, H))
    + tuple((0.0, s) for s in radial.Q[3:5])
    + tuple((q, s) for q in (-2 * H, 2 * H) for s in (-2 * H, 2 * H))
)


def shift(shape, q, s):
    x = shape[4].copy()
    norms = np.linalg.norm(x[:8], axis=1)
    if not (
        np.ptp(norms[:4]) < 1e-10
        and np.ptp(norms[4:]) < 1e-10
        and norms[3] + 2 * abs(s) < norms[4]
    ):
        raise ValueError("expected two ordered fourfold shells")
    x[:4] += (q + s) * x[:4] / norms[:4, None]
    x[4:8] += (q - s) * x[4:8] / norms[4:, None]
    return (*shape[:4], x, shape[5])


def source():
    s = radial.source()
    p = Path(__file__).resolve()
    s["sha256"][str(p.relative_to(ce_outer.ROOT))] = ce_structure.sha(p)
    return s


def probe(i, folder, out):
    src = source()
    if not (
        len(src["affinity"]) == 2
        and set(src["threads"].values()) == {"1"}
        and 0 <= i < len(STEPS)
    ):
        raise ValueError("use two CPUs and one thread for a registered probe")
    q, s = STEPS[i]
    t, cpu, load = perf_counter(), os.times(), [os.getloadavg()[0]]
    atom, ion = ce_outer.restore(folder)
    shape, meta = ce_outer.structure("film")
    gas, ghost, _, host, ground = ce_mutual.solve(
        shift(shape, q, s), "cc-pvdz", radial.BASIS, ce_outer.AUX, workers=2
    )
    load.append(os.getloadavg()[0])
    audit = ground["free"]
    if not (
        audit["retained_gradient_Ha"] < 1e-10
        and abs(host.e_tot - audit["energy_Ha"]) < 1e-9
        and audit["dipole_residual"] < 1e-10
        and ground["ghost"]["gradient_Ha"] < 1e-10
        and ground["gas"]["gradient_Ha"] < 1e-10
        and host.mol.nelectron == 186
        and ground["dipoles"] == 152
    ):
        raise ArithmeticError("unconverged reference")
    row, frame = ce_shells.optical(gas, host, ghost, atom)
    m, c = host.mol, frame["host"]
    mu = -m.intor_symmetric("int1e_r", comp=3)
    local = (ce_modes._AXES @ mu.reshape(3, -1)).reshape(mu.shape)
    dip = c.T @ local @ c
    test = ce_grid128._bands(
        atom[2][[0, 6, 14, 18]], ce_survey._lift(row["matrix_Ha"]), ce_survey._lift(dip)
    )
    replay = ce_survey._delta(test, row["bands"])
    path = out / f"probe{i}.npz"
    with path.open("xb") as f:
        np.savez(f, c=c, mu=dip, diag=atom[2], matrix=row["matrix_Ha"])
    wall = perf_counter() - t
    if source() != src:
        raise RuntimeError("changed source")
    result = dict(
        source=src,
        geometry=meta,
        cluster=16,
        q_bohr=q,
        s_bohr=s,
        ground=ground,
        mass_me=float(radial.ce_ct_vib._mass()),
        basis_coords_sha256=hashlib.sha256(m.atom_coords().tobytes()).hexdigest(),
        frame_sha256=ce_structure.sha(path),
        ion_reference=ion["reference"],
        radial_sha=ce_structure.sha(folder / "radial.npz"),
        bands=row["bands"],
        replay=replay,
        wall_excluding_gw_s=wall,
        cpu_s=sum(os.times()[:4]) - sum(cpu[:4]),
        load=load + [os.getloadavg()[0]],
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    ce_structure.dump(path.with_suffix(".json"), result)
    print(i, wall, row["bands"]["bands_cm1"][:2], result["peak_KiB"], flush=True)
    if result["peak_KiB"] > 9.5 * 2**20:
        raise MemoryError("per-probe RSS over 9.5 GiB")


if __name__ == "__main__":
    probe(int(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
