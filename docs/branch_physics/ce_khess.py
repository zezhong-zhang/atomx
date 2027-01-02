"""Two-axis Kramers attachment curvature on the nominal film surface.

The eigenspace response is analytic.  The reduced Hamiltonian tangents
and second partials are numerical, from 29 historical and 4 new SCFs.
Do not add the boundary-corrected Y surface or interpret gap Hessians
as total-energy force constants.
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

from atomx.constants import HARTREE_CM1
from docs.branch_physics import ce_exgrad as ex
from docs.branch_physics import ce_exgrad_refine as refine
from docs.branch_physics import ce_khess_sample as breathing
from docs.branch_physics import ce_structure, ce_survey

HERE = ex.mf.HERE
H = ex.mf.sample.H
GATE = 1e-6  # Ha/bohr^2
DIRS = ((1, 0), (0, 1), (1, 1), (1, -1))


def projected(e, u, dh, ddh):
    """Return the full two-coordinate response and the mixing contribution.

    Each 2x2 effective operator must remain scalar inside its doublet,
    including the sum of both wavefunction legs. An arbitrary intrapair
    connection cancels in the half trace, so set it to zero.
    """
    if not (
        dh.shape == (2, 24, 24)
        and ddh.shape == (2, 2, 24, 24)
        and np.linalg.norm(ddh - ddh.swapaxes(0, 1)) < 1e-10
        and np.linalg.norm(ddh - ddh.conj().swapaxes(-1, -2)) < 1e-10
    ):
        raise ValueError("expected two derivatives and a symmetric Hermitian Hessian")
    result = [ex.response(e, u, d, np.zeros_like(d)) for d in dh]
    du = np.stack([r[1] for r in result])
    fixed = u.conj().T @ ddh @ u
    one_leg = du[:, None].conj().swapaxes(-1, -2) @ dh[None] @ u
    mix = one_leg + one_leg.conj().swapaxes(-1, -2)
    full = fixed + mix
    same = np.arange(24)[:, None] // 2 == np.arange(24) // 2

    def trace(x):
        return (
            np.diagonal(x, axis1=-2, axis2=-1).real.reshape(2, 2, 12, 2).mean(axis=-1)
        )

    val = trace(full)
    split = np.linalg.norm(
        full * same - np.repeat(val, 2, axis=-1)[..., None, :] * np.eye(24)
    )
    asym = np.linalg.norm((full - full.swapaxes(0, 1)) * same)
    if not (split < 1e-9 and asym < 1e-10):
        raise ArithmeticError("curvature splits a pair or violates mixed reciprocity")
    return (
        val,
        trace(mix),
        dict(
            pair_split=float(split),
            reciprocity=float(asym),
            residual=max(r[2] for r in result),
        ),
    )


def second(values, h):
    """Fourth-order central derivative, subtracting the origin first."""
    zero, lo, hi, left, right = values
    return (16 * ((lo - zero) + (hi - zero)) - ((left - zero) + (right - zero))) / (
        12 * h * h
    )


def gap(x):
    return x - x[..., :1]


def tensor(q, s, short, long):
    cross = (short - long) / 4
    return np.array([[q, cross], [cross, s]])


def stencil(rows, h, equal):
    """Refine q only in the new equal-step experiment."""
    tangents, fixed, energy, slopes = [], [], [], []
    for a, b in DIRS:
        step = h if equal or b else H
        states = [rows[a * t, b * t] for t in (0, -step, step, -2 * step, 2 * step)]
        m = np.stack([v[0] for v in states])
        if a * b == 0:
            tangents.append(ex.derivative(m, step))
        fixed.append(second(m, step))
        levels = np.stack([v[1] for v in states])
        energy.append(second(levels, step))
        slopes.append(ex.derivative(levels, step))
    return tuple(map(np.stack, (tangents, fixed, energy, slopes)))


def analyze(rows, h, *, richardson=False, equal=False):
    """Drop leading fourth-order truncation independently on both paths."""
    derivatives = stencil(rows, h, equal)
    if richardson:
        if h not in (H / 2, H / 4):
            raise ValueError("coarser grid unavailable")
        derivatives = tuple(
            fine + (fine - coarse) / 15
            for fine, coarse in zip(
                derivatives, stencil(rows, 2 * h, equal), strict=True
            )
        )
    tangents, fixed, energy, slopes = derivatives
    e, u = rows[0, 0][2:]
    partial = ce_survey._lift(tensor(*fixed))
    dh = ce_survey._lift(tangents)
    value, mix, audit = projected(e, u, dh, partial)
    hf = np.stack([ex._pairs(np.diag(u.conj().T @ a @ u).real) for a in dh])
    slope_error = DIRS @ hf - slopes
    direct = tensor(*energy)
    err = gap(value - direct)
    # Construct the omitted directional Hessian using only the q and s
    # axes and the *other* diagonal. Directional units are per t^2 for
    # (q,s)=(t,+/-t), not per unit length along the diagonal.
    hold, same_direction = [], []
    for i in (2, 3):
        other = 2 * (fixed[0] + fixed[1]) - fixed[5 - i]
        frozen = ex._pairs(np.diag(u.conj().T @ ce_survey._lift(other) @ u).real)
        response = np.einsum("i,ijk,j->k", DIRS[i], mix, DIRS[i])
        hold.append(gap(frozen + response - energy[i]))
        own = ex._pairs(np.diag(u.conj().T @ ce_survey._lift(fixed[i]) @ u).real)
        same_direction.append(gap(own + response - energy[i]))
    hold = np.stack(hold)

    def gates(n):
        component = float(np.max(abs(err[..., :n])))
        diagonal = float(np.max(abs(hold[..., :n])))
        return dict(
            tensor_max=component,
            diagonal_max=diagonal,
            passed=max(component, diagonal) < GATE,
        )

    return dict(
        step_s_bohr=h,
        richardson=richardson,
        step_q_bohr=h if equal else H,
        tangent_Ha_bohr=hf.tolist(),
        slope_error_Ha_bohr=slope_error.tolist(),
        **audit,
        attachment_Ha_bohr2=value.tolist(),
        direct_Ha_bohr2=direct.tolist(),
        mixing_Ha_bohr2=mix.tolist(),
        gap_cm1_bohr2=(gap(value) * HARTREE_CM1).tolist(),
        gap_mixing_cm1_bohr2=(gap(mix) * HARTREE_CM1).tolist(),
        gap_error_Ha_bohr2=err.tolist(),
        held_out_Ha_bohr2=hold.tolist(),
        included_Ha_bohr2=np.stack(same_direction).tolist(),
        directional_closure_Ha_bohr2=(hold - same_direction).tolist(),
        retained_9=gates(9),
        full_12=gates(12),
    )


def sources():
    return {
        str(p.resolve().relative_to(ex.ce_outer.ROOT)): ce_structure.sha(p)
        for p in [
            Path(__file__),
            Path(ex.__file__),
            Path(ce_structure.__file__),
            Path(refine.__file__),
            Path(refine.sample.__file__),
            Path(breathing.__file__),
            Path(ce_survey.__file__),
            Path(ex.mf.__file__),
            Path(ex.tm.__file__),
            ex.ce_outer.ROOT / "src/atomx/constants.py",
            HERE / "ce_exgrad.json",
            HERE / "ce_exgrad_refine.json",
            HERE / "ce_mforce.json",
        ]
    }


def physical(state):
    """The radial and fine producers timed their common centre separately."""
    if isinstance(state, dict):
        return {
            k: physical(v)
            for k, v in state.items()
            if k
            not in {
                "wall_s",
                "scf_s",
                "auxiliary_s",
                "orbital_s",
                "ao_audit_s",
                "total_s",
            }
        }
    return state


def read_frames(radial, extra):
    """Check all original NPZ and SCF identities, then use the 12 new points."""
    old = json.loads((HERE / "ce_exgrad.json").read_bytes())
    fine = json.loads((HERE / "ce_exgrad_refine.json").read_bytes())
    prior = json.loads((HERE / "ce_mforce.json").read_bytes())
    if not (
        ce_structure.sha(HERE / "ce_exgrad.json") == fine["reference_sha256"]
        and ce_structure.sha(refine.__file__) == fine["sha256"]
        and len(prior["rows"]) == len(old["frame_sha256"]) == 17
        and all(
            ce_structure.sha(ex.ce_outer.ROOT / k) == v
            for k, v in old["sha256"].items()
        )
    ):
        raise ValueError("changed analytic or finite-difference source")
    pts = fine["points"]
    refine.evaluate(pts, old["directions"][0]["attachment_Ha_bohr"])
    indexed = {(p["q_bohr"], p["s_bohr"]): p for p in pts}
    frames = []
    for i, r in enumerate(prior["rows"]):
        path = radial / f"c16_{i}.npz" if i < 5 else extra / f"probe{i - 5}.npz"
        if not (
            ce_structure.sha(path) == old["frame_sha256"][i] == r["frame_sha256"]
            and ce_structure.sha(path.with_suffix(".json")) == old["metadata_sha256"][i]
            and min(r["cos2"]) > 0.5
        ):
            raise ValueError("mismatched original frame or doublet")
        with np.load(path) as f:
            pt = dict(r, diag=f["diag"].tolist(), matrix_Ha=f["matrix"].tolist())
        revisit = indexed.get((r["q_bohr"], r["s_bohr"]))
        if revisit and any(
            physical(pt[k]) != physical(revisit[k])
            for k in ("diag", "matrix_Ha", "basis_coords_sha256", "ground")
        ):
            raise ValueError("inconsistent common displacement")
        frames.append(pt)
    for p in pts[5:]:
        if not all(
            ce_structure.sha(ex.ce_outer.ROOT / k) == v
            for k, v in p["source"]["sha256"].items()
        ):
            raise ValueError("different fine-grid producer")
        frames.append(p)
    return frames


def read_q(folder):
    """Only CPU allocation may differ between the four registered solves."""
    src = json.loads(json.dumps(breathing.source()))
    points, digests = [], []
    for i, q in enumerate(refine.sample.STEPS):
        raw = (folder / f"{i}.json").read_bytes()
        p = json.loads(raw)
        worker = p["source"]
        if not (
            (p["q_bohr"], p["s_bohr"]) == (q, 0.0)
            and len(set(worker["affinity"])) == 2
            and set(worker["threads"].values()) == {"1"}
            and dict(worker, affinity=src["affinity"]) == src
            and 0 < p["peak_KiB"] < 11 * 2**20
            and 0 < p["wall_excluding_gw_s"] < np.inf
            and 0 < p["cpu_s"] < np.inf
            and len(p["load"]) == 3
            and all(0 <= x < np.inf for x in p["load"])
        ):
            raise ValueError("unexpected fine breathing solve")
        points.append(p)
        digests.append(hashlib.sha256(raw).hexdigest())
    return points, digests


def coordinate_hash(shape, q, s):
    """Reconstruct the non-ghost host in its original atom order, in bohr."""
    geom = refine.sample.probe.shift(shape, q, s)
    outer = breathing.ce_mutual.ce_aimp.centers(geom, 8)
    xyz = np.vstack([np.zeros(3), geom[4][:8], outer])
    return hashlib.sha256(xyz.tobytes()).hexdigest()


def spectrum(frames):
    """Track all pairs in the common scalar Ce representation.

    Coefficient-space principal angles here do not substitute for the
    physical AO cross overlaps (available for the original 17 only).
    """
    shape = ex.ce_outer.structure("film")[0]
    first = frames[0]
    rows = {}
    overlaps = []
    for p in frames:
        key = p["q_bohr"], p["s_bohr"]
        gr = p["ground"]
        if not (
            key not in rows
            and coordinate_hash(shape, *key) == p["basis_coords_sha256"]
            and all(
                p[k] == first[k]
                for k in ("radial_sha", "ion_reference", "diag", "geometry")
            )
            and (gr["nao"], gr["naux"], gr["dipoles"]) == (541, 2774, 152)
            and gr["basis_sha256"] == first["ground"]["basis_sha256"]
            and gr["free"]["retained_gradient_Ha"] < 1e-10
            and abs(gr["free"]["electrons"] - 186) < 1e-9
            and gr["free"]["dipole_residual"] < 1e-10
            and gr["ghost"]["gradient_Ha"] < 1e-10
            and gr["gas"]["gradient_Ha"] < 1e-10
        ):
            raise ValueError("different basis, radial space or nonstationary state")
        m = np.array(p["matrix_Ha"])
        ce_survey._lift(m)
        m = (m + m.T) * 0.5
        e, u = np.linalg.eigh(np.diag(p["diag"]) + ce_survey._lift(m))
        if not (
            np.max(abs(e[::2] - e[1::2])) < 1e-11 and np.min(np.diff(e[::2])) > 1e-8
        ):
            raise ArithmeticError("invalid doublets")
        levels = ex._pairs(e)
        np.testing.assert_allclose(
            gap(levels)[7:] * HARTREE_CM1, p["bands"]["bands_cm1"], atol=1e-7, rtol=0
        )
        rows[key] = (m, levels, e, u)
        _, cs = ex.tm.align(rows[0, 0][3], u, np.eye(24))
        overlaps.append(min(cs))
    if len(rows) != 33 or len({p["basis_coords_sha256"] for p in frames}) != 33:
        raise ValueError("incomplete or duplicate geometry set")
    return rows, float(min(overlaps))


def split(matrix, u):
    """Use f then d in both scalar (7+5) and spinor (14+10) spaces."""

    def blocks(a, cut):
        f = np.arange(len(a)) < cut
        return np.stack(
            [
                a * mask
                for mask in (
                    f[:, None] & f,
                    ~f[:, None] & ~f,
                    f[:, None] != f,
                )
            ]
        )

    op = ce_survey._lift(matrix)
    parts = ce_survey._lift(blocks(matrix, 7))
    np.testing.assert_allclose(parts, blocks(op, 14), atol=1e-15, rtol=0)
    np.testing.assert_allclose(parts.sum(axis=0), op, atol=1e-15, rtol=0)
    projected = np.diagonal(u.conj().T @ parts @ u, axis1=-2, axis2=-1)
    np.testing.assert_allclose(projected.imag, 0, atol=1e-15, rtol=0)
    terms = np.stack([ex._pairs(z.real) for z in projected])
    whole = ex._pairs(np.diag(u.conj().T @ op @ u).real)
    np.testing.assert_allclose(terms.sum(axis=0), whole, atol=1e-15, rtol=0)
    return terms, whole


def closure_blocks(rows, ref):
    """Partition input curvature only. Keep the physical projectors intact."""
    h = H / 4
    if not (ref["richardson"] and h == ref["step_s_bohr"] == ref["step_q_bohr"]):
        raise ValueError("require the last two equal-step stencils")
    fine, coarse = (stencil(rows, step, equal=True)[1] for step in (h, 2 * h))
    q, s, short, long = fine + (fine - coarse) / 15
    parts, total = split(2 * (q + s) - short - long, rows[0, 0][3])
    gap_parts, whole = gap(parts), gap(total)
    addition_error = float(np.max(abs(gap_parts.sum(axis=0) - whole)))
    closure_error = float(
        np.max(abs(whole - np.asarray(ref["directional_closure_Ha_bohr2"])))
    )
    if not (addition_error < 1e-15 and closure_error < 1e-13):
        raise ArithmeticError("inconsistent gap closure or sign")
    return dict(
        step_bohr=h,
        blocks=["ff", "dd", "fd+df"],
        attachment_Ha_bohr2=parts.tolist(),
        gap_Ha_bohr2=gap_parts.tolist(),
        closure_Ha_bohr2=whole.tolist(),
        max_sum_error_Ha_bohr2=addition_error,
        max_direction_error_Ha_bohr2=closure_error,
    )


def reduce_grid(data):
    curves = [analyze(data, h) for h in (H, H / 2, H / 4)]
    extrapolated = [analyze(data, h, richardson=True) for h in (H / 2, H / 4)]
    # The coarsest stencil is shared identically by both q protocols.
    matched = dict(
        grid=[analyze(data, h, equal=True) for h in (H / 2, H / 4)],
        extrapolated=[
            analyze(data, h, richardson=True, equal=True) for h in (H / 2, H / 4)
        ],
    )
    matched["closure_blocks"] = closure_blocks(data, matched["extrapolated"][-1])
    return curves, extrapolated, matched


def digest(data):
    """Same compact numeric encoding as ce_structure.dump."""
    raw = json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n"
    return hashlib.sha256(raw.encode()).hexdigest()


def replay(record):
    """Recompute from the small scalar matrices only, without local AO archives."""
    if record["sha256"] != sources():
        raise ValueError("different curvature code or upstream archive")
    prior = json.loads((HERE / "ce_mforce.json").read_bytes())["rows"]
    points = json.loads((HERE / "ce_exgrad_refine.json").read_bytes())["points"]
    # Five common frames and the twelve off-axis fine frames already exist
    # in ce_exgrad_refine. Include only the twelve missing matrices here.
    available = {p["basis_coords_sha256"]: p["matrix_Ha"] for p in points}
    extra = record["original_matrices_Ha"]
    if (
        len(extra) != 12
        or available.keys() & extra.keys()
        or digest(extra) != record["original_matrices_sha256"]
        or [digest(p) for p in record["q_points"]] != record["q_sha256"]
    ):
        raise ValueError("inconsistent scalar archive")
    available.update(extra)
    for row in prior:
        row.update(
            diag=points[0]["diag"], matrix_Ha=available[row["basis_coords_sha256"]]
        )
    frames = prior + points[5:] + record["q_points"]
    if [p["basis_coords_sha256"] for p in frames] != record["coords_sha256"]:
        raise ValueError("different ordering or coordinate identity")
    data, cos2 = spectrum(frames)
    curves, extrapolated, matched = reduce_grid(data)
    return dict(grid=curves, extrapolated=extrapolated, matched=matched, cos2_min=cos2)


def run(radial, extra, q_folder):
    if len(os.sched_getaffinity(0)) != 1 or {
        os.environ[k]
        for k in (
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OMP_NUM_THREADS",
            "NUMBA_NUM_THREADS",
        )
    } != {"1"}:
        raise ValueError("one CPU and one BLAS thread required")
    stamp = sources()
    start, cpu, load = perf_counter(), process_time(), os.getloadavg()[0]
    frames = read_frames(radial, extra)
    points, digests = read_q(q_folder)
    data, cos2 = spectrum(frames + points)
    tick = perf_counter()
    curves, extrapolated, matched = reduce_grid(data)
    elapsed, cpu_s = perf_counter() - start, process_time() - cpu
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if peak >= 3 * 2**20 or stamp != sources():
        raise RuntimeError("memory limit or source drift")
    original = {
        p["basis_coords_sha256"]: p["matrix_Ha"]
        for p in frames[:17]
        if p["q_bohr"] != 0
    }
    return dict(
        sha256=stamp,
        original_matrices_Ha=original,
        original_matrices_sha256=digest(original),
        q_points=points,
        q_sha256=digests,
        matched=matched,
        grid=curves,
        extrapolated=extrapolated,
        tolerance_Ha_bohr2=GATE,
        cos2_min=cos2,
        coords_sha256=[v["basis_coords_sha256"] for v in frames + points],
        wall_s=elapsed,
        reduction_s=elapsed - (tick - start),
        cpu_s=cpu_s,
        peak_KiB=peak,
        load=[load, os.getloadavg()[0]],
        affinity=sorted(os.sched_getaffinity(0)),
    )


if __name__ == "__main__":
    ce_structure.dump(sys.argv[4], run(*(Path(x) for x in sys.argv[1:4])))
