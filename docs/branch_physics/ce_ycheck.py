"""Isolate a boundary-integral change on matched 17-point CeO16 surfaces."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from atomx.constants import HARTREE_CM1
from docs.branch_physics import ce_mforce, ce_structure
from docs.branch_physics import ce_ygauss as y

HERE = y.HERE
H = y.sample.H


def summary(rows):
    """Derivatives with respect to q on the line s=-q and full two-mode tensors."""
    index = {(r["q_bohr"], r["s_bohr"]): r for r in rows}
    if len(rows) != len(index) or set(index) != set(y.GRID):
        raise ValueError("expected both nine-point grids with one common centre")
    axis = [index[p] for p in y.AXIS]

    def center(a):
        return np.subtract(a, a[2]) * HARTREE_CM1

    energies = {
        key: center([p["ground"][key]["energy_Ha"] for p in axis])
        for key in ("clamped", "free")
    }
    energies["lowest"] = energies["free"] + center(
        [p["attachment_Ha"][0] for p in axis]
    )
    line = {}
    for name, e in energies.items():
        line[name] = dict(
            fourth_cm1=float(e @ [1, -4, 6, -4, 1]),
            curvature_cm1_bohr2=[
                float((e[2 - i] + e[2 + i]) / (i * H) ** 2) for i in (1, 2)
            ],
        )
    small, large = (ce_mforce.stencil(rows, h) for h in (H, 2 * H))
    change = {
        k: float(
            np.linalg.norm(np.subtract(small[k], large[k])) / np.linalg.norm(small[k])
        )
        for k in ("hessian_cm1_bohr2", "slopes_cm1_bohr", "gap_hessian_cm1_bohr2")
    }
    omega = []
    for grid in (small, large):
        eig = np.linalg.eigvalsh(grid["hessian_cm1_bohr2"])
        if not np.all(eig > 0):
            raise ArithmeticError("unstable curvature")
        omega.append(
            np.sqrt(eig * HARTREE_CM1 / y.sample.radial.ce_ct_vib._mass()).tolist()
        )
    return dict(
        line=line,
        raw=small,
        coarse=large,
        relative_change=change,
        omega_cm1=omega,
        vertical_cm1=axis[2]["bands"]["bands_cm1"][:2],
    )


def collect(folder):
    """Check Kramers transport with the new centre and the actual AO metric."""
    from pyscf import gto

    ref = json.loads((HERE / "ce_mforce.json").read_bytes())
    old = {(r["q_bohr"], r["s_bohr"]): r for r in ref["rows"]}
    target = json.loads(json.dumps(y.source()))
    target.pop("affinity")
    base, _ = y.ce_outer.structure("film")
    rows = []
    for i in (2, *[j for j in range(17) if j != 2]):
        path = folder / f"{i}.npz"
        p = json.loads(path.with_suffix(".json").read_bytes())
        parent = old[y.GRID[i]]
        key = (p["q_bohr"], p["s_bohr"])
        src = p.pop("source")
        p["affinity"] = src.pop("affinity")
        g = p["ground"]
        if not (
            key == y.GRID[i]
            and src == target
            and len(p["affinity"]) == 2
            and p["peak_KiB"] < 11 * 2**20
            and p["frame_sha256"] == ce_structure.sha(path)
            and p["radial_sha"] == parent["radial_sha"]
            and p["correction"]["off_block"] < 1e-8
            and g["free"]["retained_gradient_Ha"] < 1e-10
            and g["free"]["dipole_residual"] < 1e-10
            and all(
                g[k] == parent["ground"][k]
                for k in ("basis_sha256", "geometry_sha256", "nao", "naux", "dipoles")
            )
            and all(
                abs(g[k]["energy_Ha"] - parent["ground"][k]["energy_Ha"]) < 1e-9
                for k in ("gas", "ghost")
            )
        ):
            raise ValueError(f"unmatched or failed probe {i}")
        shape = y.sample.shift(base, *key)
        outer = y.ce_mutual.ce_aimp.centers(shape, 8)
        m = y.ce_mutual._molecule(shape, outer, y.sample.radial.BASIS, "cc-pvdz", False)
        with np.load(path) as z:
            diag, c = z["diag"], z["c"]
            ev, v = np.linalg.eigh(
                np.diag(diag) + y.sample.ce_survey._lift(z["matrix"])
            )
        np.testing.assert_allclose(ev[:18:2], p["attachment_Ha"], rtol=0, atol=1e-11)
        np.testing.assert_allclose(ev[::2], ev[1::2], rtol=0, atol=1e-11)
        if i == 2:
            m0, c0, u, d0 = m, c, v, diag
        np.testing.assert_array_equal(diag, d0)
        cross = c0.T @ gto.intor_cross("int1e_ovlp", m0, m) @ c
        _, p["cos2"] = y.ce_transmit_mode.align(
            u, v, y.sample.ce_survey._spin_map(cross)
        )
        rows.append(p)

    target["sha256"].update(
        {
            str(Path(f).resolve().relative_to(y.ce_outer.ROOT)): ce_structure.sha(f)
            for f in (__file__, ce_mforce.__file__)
        }
    )
    return dict(
        source=target, rows=rows, original=summary(ref["rows"]), analytic=summary(rows)
    )


if __name__ == "__main__":
    ce_structure.dump(sys.argv[2], collect(Path(sys.argv[1])))
