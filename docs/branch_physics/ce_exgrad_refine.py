"""Refine the opposite stretch and both diagonals with twelve new SCFs.

No mixed displacement enters the two axial tangents. Keep the original
coarse-grid results separate from these finer-grid tests.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from atomx.constants import HARTREE_CM1
from docs.branch_physics import ce_exgrad as ex
from docs.branch_physics import ce_exgrad_sample as sample
from docs.branch_physics import ce_structure, ce_survey


def evaluate(points, q_tangent):
    """Use the same central eigenspace at three physical step sizes."""
    rows = {}
    first = points[0]
    for pt in points:
        g = pt["ground"]
        if not (
            all(
                pt[k] == first[k]
                for k in ("geometry", "radial_sha", "ion_reference", "diag")
            )
            and g["basis_sha256"] == first["ground"]["basis_sha256"]
            and (pt["q_bohr"], pt["s_bohr"]) not in rows
            and g["free"]["retained_gradient_Ha"] < 1e-10
            and g["free"]["dipole_residual"] < 1e-10
            and (g["nao"], g["naux"], g["dipoles"]) == (541, 2774, 152)
            and abs(g["free"]["electrons"] - 186) < 1e-9
        ):
            raise ValueError("different embedded state")
        m = np.asarray(pt["matrix_Ha"])
        h = np.diag(pt["diag"]) + ce_survey._lift(m)
        e, u = np.linalg.eigh(h)
        if not (
            np.max(abs(e[::2] - e[1::2])) < 1e-11 and np.min(np.diff(e[::2])) > 1e-8
        ):
            raise ArithmeticError("broken doublet")
        np.testing.assert_allclose(
            (e[14:18:2] - e[0]) * HARTREE_CM1,
            pt["bands"]["bands_cm1"][:2],
            rtol=0,
            atol=1e-7,
        )
        rows[pt["q_bohr"], pt["s_bohr"]] = (e, u, (m + m.T) * 0.5)
    original = {(0.0, s) for s in sample.probe.radial.Q}
    if set(rows) != original.union(sample.COORDS) or len(
        {r["basis_coords_sha256"] for r in points}
    ) != len(rows):
        raise ValueError("missing independent geometries")
    out = []
    e, u, _ = rows[0.0, 0.0]
    for h in (sample.probe.H, sample.probe.H / 2, sample.probe.H / 4):
        stencil = [rows[0.0, x] for x in (0, -h, h, -2 * h, 2 * h)]
        dh = ce_survey._lift(ex.derivative(np.stack([r[2] for r in stencil]), h))
        # Only the invariant pair energy gradients are needed. A pure
        # intrapair gauge changes no trace, so choose zero connection.
        grad, _, res = ex.response(e, u, dh, np.zeros_like(dh))
        direct = ex.derivative(np.stack([ex._pairs(r[0]) for r in stencil]), h)
        out.append(
            dict(
                step_bohr=h,
                residual=res,
                gradient_Ha_bohr=grad.tolist(),
                direct_Ha_bohr=direct.tolist(),
                **ex.errors(grad, direct),
            )
        )
    diagonal = []
    h = sample.probe.H / 4
    for sign in (1, -1):
        energies = np.stack(
            [ex._pairs(rows[x, sign * x][0]) for x in (0, -h, h, -2 * h, 2 * h)]
        )
        direct = ex.derivative(energies, h)
        pred = np.asarray(q_tangent) + sign * np.asarray(out[-1]["gradient_Ha_bohr"])
        diagonal.append(
            dict(
                sign=sign,
                step_bohr=h,
                direct_Ha_bohr=direct.tolist(),
                **ex.errors(pred, direct),
            )
        )
    return out, diagonal


def collect(radial, extra, folder):
    path = sample.ce_outer.HERE / "ce_exgrad.json"
    old = json.loads(path.read_bytes())
    pts = []
    for i, loc in [(0, radial / "c16_0.json")] + [
        (j + 5, extra / f"probe{j}.json") for j in (0, 1, 6, 7)
    ]:
        r = json.loads(loc.read_bytes())
        frame = loc.with_suffix(".npz")
        if not (
            ce_structure.sha(loc) == old["metadata_sha256"][i]
            and ce_structure.sha(frame) == r["frame_sha256"] == old["frame_sha256"][i]
        ):
            raise ValueError("different original frame")
        if not i:
            r["s_bohr"] = 0.0
        with np.load(frame) as f:
            r.update(diag=f["diag"].tolist(), matrix_Ha=f["matrix"].tolist())
        pts.append(r)
    src = json.loads(json.dumps(sample.source()))
    for i, (q, s) in enumerate(sample.COORDS):
        p = json.loads((folder / f"{i}.json").read_bytes())
        if not (
            (p["q_bohr"], p["s_bohr"]) == (q, s)
            and len(p["source"]["affinity"]) == 2
            and dict(p["source"], affinity=src["affinity"]) == src
        ):
            raise ValueError("unexpected new displacement or source")
        pts.append(p)
    grid, diagonal = evaluate(pts, old["directions"][0]["attachment_Ha_bohr"])
    np.testing.assert_allclose(
        grid[0]["gradient_Ha_bohr"],
        old["directions"][1]["attachment_Ha_bohr"],
        atol=1e-11,
        rtol=0,
    )
    return dict(
        sha256=ce_structure.sha(__file__),
        reference_sha256=ce_structure.sha(path),
        points=pts,
        grid=grid,
        diagonal=diagonal,
        change_Ha_bohr=[
            float(
                np.max(
                    abs(
                        np.subtract(
                            grid[i]["gradient_Ha_bohr"], grid[i - 1]["gradient_Ha_bohr"]
                        )
                    )
                )
            )
            for i in (1, 2)
        ],
    )


if __name__ == "__main__":
    ce_structure.dump(sys.argv[4], collect(*(Path(x) for x in sys.argv[1:4])))
