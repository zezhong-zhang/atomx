"""Analytic local Gaussians for the Y boundary ECP in CeO16.

Only the scalar local r^(2-2) exp(-zeta r^2) channel is exchanged. A
normalized fictitious s charge has integral one, so multiply each Gaussian
coefficient by (pi/zeta)^1.5. The Coulomb term, other radial powers, all
nonlocal channels, and the Ce pseudopotential are retained.
"""

from __future__ import annotations

import json
import os
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from docs.branch_physics import (
    ce_mforce_sample as sample,
)
from docs.branch_physics import (
    ce_mutual,
    ce_mutual_panel,
    ce_outer,
    ce_shells,
    ce_structure,
    ce_transmit_mode,
)

HERE = ce_outer.HERE
AXIS = tuple((k * sample.H, -k * sample.H) for k in range(-2, 3))
GRID = AXIS + tuple(
    pair
    for pair in (*((q, 0.0) for q in sample.radial.Q), *sample.STEPS)
    if pair not in AXIS
)


def gaussian(m, coords, terms):
    from pyscf import df, gto

    coords = np.asarray(coords)
    terms = np.asarray(terms)
    if not (
        coords.ndim == 2
        and coords.shape[1] == 3
        and len(coords) > 0
        and terms.ndim == 2
        and terms.shape[1] >= 2
        and len(terms) > 0
        and np.isfinite(terms).all()
        and np.isfinite(coords).all()
        and np.all(terms[:, 0] > 0)
        and not m.cart
    ):
        raise ValueError(
            "expected real spherical basis and positive Gaussian exponents"
        )
    z = np.tile(terms[:, 0], len(coords))
    aux = gto.fakemol_for_charges(np.repeat(coords, len(terms), axis=0), expnt=z)
    weights = np.tile(terms[:, 1], len(coords)) * (np.pi / z) ** 1.5
    g = df.incore.aux_e2(m, aux, intor="int3c1e_sph", aosym="s1")
    return g @ weights


def delta(m, shape, outer):
    tags, xyz = ce_mutual.boundary(shape, outer)
    ions = ce_mutual.ce_ground._ions(tags, xyz, False)
    keep = np.flatnonzero(np.array(tags) == "Y")
    if len(keep) != 12 or set(ions.atom_symbol(i) for i in keep) != {"Y1"}:
        raise ValueError("unexpected cation shell")
    terms = dict(ions._ecp["Y1"][1])[-1][2]
    new = gaussian(m, xyz[keep], terms)
    whole = m + ions
    b = whole._ecpbas
    # A new molecule, never mutate the quantum-region or boundary input.
    whole._ecpbas = b[
        np.isin(b[:, 0], m.natm + keep) & (b[:, 1] == -1) & (b[:, 3] == 2)
    ]
    if not np.array_equal(
        np.sort(whole._ecpbas[whole._ecpbas[:, 4] == 0, 0]), m.natm + keep
    ):
        raise ValueError("incomplete radial replacement")
    old = whole.intor("ECPscalar", hermi=1, shls_slice=(0, m.nbas, 0, m.nbas))
    diff = new - old
    if not np.isfinite(diff).all() or np.max(abs(diff - diff.T)) > 1e-11:
        raise ArithmeticError("expected symmetric local correction")
    return (diff + diff.T) * 0.5


def source():
    s = sample.source()
    for module in [
        __file__,
        sample.__file__,
        ce_transmit_mode.__file__,
        HERE / "ce_mforce.json",
        HERE / "ce_mforce_check.json",
    ]:
        path = Path(module).resolve()
        s["sha256"][str(path.relative_to(ce_outer.ROOT))] = ce_structure.sha(path)
    return s


def _point(idx, gas, out):
    """Single-job subprocess only. Install an explicit static-potential
    provider for one solve and restore it even on a failed SCF.
    """
    from pyscf import lib

    if __name__ != "__main__":
        raise RuntimeError("use one standalone Python process per point")
    s = source()
    if (
        idx not in range(len(GRID))
        or len(s["affinity"]) != 2
        or set(s["threads"].values()) != {"1"}
    ):
        raise ValueError("one registered displacement on two CPUs")
    start, cpu, load = perf_counter(), os.times(), [os.getloadavg()[0]]
    q, step = GRID[idx]
    shape, _ = ce_outer.structure("film")
    shape = sample.shift(shape, q, step)
    atom, ion = ce_outer.restore(gas)
    ref = json.loads((HERE / "ce_mforce.json").read_bytes())
    row = next(r for r in ref["rows"] if r["q_bohr"] == q and r["s_bohr"] == step)
    if (
        row["radial_sha"] != ce_structure.sha(gas / "radial.npz")
        or row["ion_reference"] != ion["reference"]
    ):
        raise ValueError("different radial parent")
    original = ce_mutual._static
    info = {}

    def corrected(m, trial, outer, frame):
        h, nuc = original(m, trial, outer, frame)
        d = delta(m, trial, outer)
        c, sc, g = frame
        a = c.T @ d @ c
        off = g[:, None] != g
        info.update(
            max_delta_Ha=float(abs(d).max()), off_block=float(np.linalg.norm(a[off]))
        )
        if not info["off_block"] < 1e-8:
            raise ArithmeticError("changed D2 symmetry")
        a[off] = 0
        return h + sc @ a @ sc.T, nuc

    with lib.temporary_env(ce_mutual, _static=corrected):
        vacuum, ghost, _, host, gr = ce_mutual.solve(
            shape, "cc-pvdz", ce_mutual_panel.INNER, ce_outer.AUX, workers=2
        )
    if not (
        ce_mutual._static is original
        and info
        and all(
            gr[k] == row["ground"][k]
            for k in ("geometry_sha256", "basis_sha256", "dipoles", "nao", "naux")
        )
        and gr["free"]["retained_gradient_Ha"] < 1e-10
        and gr["free"]["dipole_residual"] < 1e-10
        and gr["gas"]["gradient_Ha"] < 1e-10
        and gr["ghost"]["gradient_Ha"] < 1e-10
        and gr["clamped"]["retained_gradient_Ha"] < 1e-10
        and abs(gr["free"]["electrons"] - 186) < 1e-9
    ):
        raise ArithmeticError("unmatched or unconverged point")
    optical, frame = ce_shells.optical(vacuum, host, ghost, atom)
    levels = np.linalg.eigvalsh(
        np.diag(atom[2]) + sample.ce_survey._lift(optical["matrix_Ha"])
    )
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if not (
        np.max(abs(levels[::2] - levels[1::2])) < 1e-11
        and peak < 11 * 2**20
        and s == source()
    ):
        raise ArithmeticError("split doublet, high peak or changed source")
    path = out.with_suffix(".npz")
    with path.open("xb") as f:
        np.savez(f, c=frame["host"], diag=atom[2], matrix=optical["matrix_Ha"])
    return dict(
        frame_sha256=ce_structure.sha(path),
        source=s,
        radial_sha=row["radial_sha"],
        q_bohr=q,
        s_bohr=step,
        ground=gr,
        attachment_Ha=levels[:18:2].tolist(),
        bands=optical["bands"],
        correction=info,
        peak_KiB=peak,
        wall_s=perf_counter() - start,
        cpu_s=sum(os.times()[:4]) - sum(cpu[:4]),
        load=load + [os.getloadavg()[0]],
    )


if __name__ == "__main__":
    output = Path(sys.argv[3])
    ce_structure.dump(output, _point(int(sys.argv[1]), Path(sys.argv[2]), output))
