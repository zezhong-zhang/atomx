"""Analytic Kramers eigenspace response to two embedded CeO16 coordinates.

The electronic Hamiltonian, bare dipole and connection tangents come from
a local fourth-order stencil of individually converged geometries. Forces
are minus derivatives of the original film host energy plus each attachment
energy. Nuclear derivatives are semianalytic, without a CPHF force.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from atomx.constants import HARTREE_CM1
from docs.branch_physics import ce_mforce as mf
from docs.branch_physics import (
    ce_outer,
    ce_structure,
    ce_survey,
)
from docs.branch_physics import (
    ce_transmit_mode as tm,
)

ATTACHMENT_TOL = 1e-6  # Ha/bohr
RESIDUAL_TOL = 1e-10


def _pairs(x):
    """Half trace in each complete two-dimensional Kramers block."""
    return np.asarray(x).reshape(12, 2).mean(axis=1)


def response(e, u, dh, connection):
    """Differentiate the eigenvalue equation in parallel-transport gauge.

    Each adjacent pair must remain exactly degenerate. The diagonal
    2x2 blocks of U† dU cancel the physical basis connection. Coupling
    to every other pair uses the reduced resolvent, never a split pair.
    """
    n = len(e)
    if not (
        n == 24
        and e.shape == (n,)
        and np.isrealobj(e)
        and u.shape == dh.shape == connection.shape == (n, n)
        and np.isfinite(e).all()
        and np.max(abs(e[::2] - e[1::2])) < 1e-11
        and np.min(np.diff(e[::2])) > 1e-8
        and np.linalg.norm(u.conj().T @ u - np.eye(n)) < 1e-10
        and np.linalg.norm(dh - dh.conj().T) < 1e-10
        and np.isfinite(connection).all()
    ):
        raise ValueError("require separated complete Kramers subspaces")
    e = np.repeat(_pairs(e), 2)
    a = u.conj().T @ connection @ u
    g = u.conj().T @ dh @ u
    inside = np.arange(n)[:, None] // 2 == np.arange(n) // 2
    values = _pairs(g.diagonal().real)
    dg = np.diag(np.repeat(values, 2))
    if np.linalg.norm(g * inside - dg) > 1e-9:
        raise ArithmeticError("perturbation splits a Kramers pair")
    m = (-0.5 * (a - a.conj().T) * inside).astype(np.result_type(a, g))
    np.divide(
        g.astype(m.dtype, copy=False), e[None, :] - e[:, None], where=~inside, out=m
    )
    residual = np.linalg.norm(g + e[:, None] * m - m * e[None, :] - dg)
    if not (residual < RESIDUAL_TOL and np.linalg.norm(m + m.conj().T) < 1e-10):
        raise ArithmeticError("unconverged Sternheimer response")
    return values, u @ m, float(residual)


def transition(u, du, mu, dmu):
    """Derivative of an entire matrix, keeping both inter-doublet spinors."""
    a, b = map(ce_survey._spin_map, (mu, dmu))
    y = du.conj().T @ a @ u + u.conj().T @ a @ du + u.conj().T @ b @ u
    return (
        y[:, 14:18, :14]
        .reshape(3, 2, 2, 7, 2)
        .transpose(3, 1, 0, 2, 4)
        .reshape(7, 2, 12)
    )


def derivative(values, h):
    return ((values[2] - values[1]) * 8 - (values[4] - values[3])) / (12 * h)


def curvature(u, du, dh, ddh):
    """Half traces of H″ and the two eigenvector terms in the energy curvature."""
    fixed = u.conj().T @ ddh @ u
    leg = du.conj().T @ dh @ u
    mixing = 2 * _pairs(leg.diagonal().real)
    return _pairs(fixed.diagonal().real) + mixing, mixing


def errors(pred, ref):
    delta = pred - ref
    if delta.shape != (12,) or not np.isfinite(delta).all():
        raise ValueError("expect twelve finite Kramers derivatives")
    return dict(
        error_Ha_bohr=delta.tolist(),
        retained_max_error_Ha_bohr=float(np.max(abs(delta[:9]))),
        max_error_Ha_bohr=float(np.max(abs(delta))),
    )


def interpolant_check(pts, h, slope):
    """Step convergence on one fixed quartic matrix, not new SCF data.

    Diagonalization and finite differences do not commute. Keep the
    tangent and *all* polynomial coefficients fixed, subdivide the
    stencil and rediagonalize to isolate this part of the discrepancy.
    """
    nodes = np.array([0.0, -1.0, 1.0, -2.0, 2.0])
    delta = np.stack([p["matrix"] - pts[0]["matrix"] for p in pts])
    coeff = np.linalg.solve(np.vander(nodes, increasing=True), delta.reshape(5, -1))
    z = pts[0]["u"]
    center = (z * pts[0]["e"]) @ z.conj().T
    rows = []
    for n in (1, 2, 4, 8):
        values = (np.vander(nodes / n, increasing=True) @ coeff).reshape(delta.shape)
        ev = np.asarray(
            [np.linalg.eigvalsh(center + ce_survey._lift(x)) for x in values]
        )
        if not (
            np.max(abs(ev[:, ::2] - ev[:, 1::2])) < 1e-11
            and np.min(np.diff(ev[:, ::2], axis=1)) > 1e-8
        ):
            raise ArithmeticError("unresolved interpolated pairs")
        if n == 1:
            np.testing.assert_allclose(ev, [p["e"] for p in pts], atol=1e-11, rtol=0)
        r = errors(slope, derivative(np.array([_pairs(v) for v in ev]), h / n))
        rows.append(dict(step_bohr=h / n, **r))
    return rows


def analyze(records, axis):
    """Compare response to extrapolated energies and polar-transported E1."""
    h = mf.sample.H
    pts = [records[(q, 0.0) if axis == 0 else (0.0, q)] for q in mf.sample.radial.Q]
    dh, da, dmu = [
        derivative(np.asarray([x[k] for x in pts]), h)
        for k in ("matrix", "cross", "mu")
    ]
    p = pts[0]
    e, u = p["e"], p["u"]
    dh = ce_survey._lift(dh)
    de, du, res = response(e, u, dh, ce_survey._spin_map(da))
    analytic = transition(u, du, p["mu"], dmu)
    direct = np.asarray([x["amplitude"] for x in pts])
    check = derivative(direct, h)
    ref = derivative(np.asarray([_pairs(x["e"]) for x in pts]), h)
    first = np.asarray([x["energy"] for x in pts])
    base = derivative(first, h)

    # Derivative of the squared transition moment, including both legs.
    def pair(x):
        return 2 * (direct[0].conj() * x).real.sum(axis=-1)

    values = [r["matrix"] for r in pts]
    dd = (-values[3] - values[4] + 16 * (values[1] + values[2]) - 30 * values[0]) / (
        12 * h**2
    )
    curve, mixing = curvature(u, du, dh, ce_survey._lift(dd))

    def gap(x):
        return (x - x[0]) * HARTREE_CM1

    return dict(
        axis=("q", "s")[axis],
        host_Ha_bohr=base,
        attachment_Ha_bohr=de.tolist(),
        force_Ha_bohr=(-(base + de)).tolist(),
        gap_cm1_bohr=gap(de).tolist(),
        reference_cm1_bohr=gap(ref).tolist(),
        **errors(de, ref),
        residual=res,
        interpolant=interpolant_check(pts, h, de),
        curvature_cm1_bohr2=gap(curve).tolist(),
        mixing_cm1_bohr2=gap(mixing).tolist(),
        dipole_square_gradient=pair(analytic).tolist(),
        dipole_norm=float(np.linalg.norm(analytic)),
        dipole_error=float(np.linalg.norm(analytic - check)),
        fixed_vectors_error=float(np.linalg.norm(tm.amplitude(u, dmu) - check)),
    )


def run(radial, extra):
    from pyscf import gto

    t = perf_counter()
    ref = mf.HERE / "ce_joint_light_film.json"
    # Validate all sources and electronic states against the archived optics.
    # The reference doublets can differ by arbitrary U(2) rotations. Rebuild
    # signed amplitudes in the exact central gauge used in response().
    points, _ = mf._frames(radial, extra, json.loads(ref.read_bytes()), 12)
    rows = {}
    metadata = []
    for i, pt in enumerate(points):
        row, m, y = tm._read(radial, 16, i) if i < 5 else mf._extra(extra, i - 5)
        if row["frame_sha256"] != pt["frame_sha256"] or row["ground"] != pt["ground"]:
            raise ValueError("changed frame or stationary energy")
        path = radial / f"c16_{i}.json" if i < 5 else extra / f"probe{i - 5}.json"
        metadata.append(ce_structure.sha(path))
        e, u = np.linalg.eigh(np.diag(y["diag"]) + ce_survey._lift(y["matrix"]))
        if i == 0:
            m0, c0, u0 = m, y["c"], u
        cross = c0.T @ gto.intor_cross("int1e_ovlp", m0, m) @ y["c"]
        aligned, _ = tm.align(u0, u, ce_survey._spin_map(cross))
        key = pt["q_bohr"], pt["s_bohr"]
        rows[key] = dict(
            matrix=0.5 * (y["matrix"] + y["matrix"].T),
            mu=y["mu"],
            e=e,
            u=u,
            cross=cross,
            energy=pt["ground"]["free"]["energy_Ha"],
            amplitude=tm.amplitude(aligned, y["mu"]),
        )
    if (
        np.linalg.norm(
            rows[0.0, 0.0]["amplitude"] - tm.amplitude(u0, rows[0.0, 0.0]["mu"])
        )
        > 1e-10
    ):
        raise ArithmeticError("inconsistent central gauge")
    directions = [analyze(rows, i) for i in (0, 1)]
    # The combined directions were never used to form the two tangents.
    diagonal = []
    for sign in (1, -1):
        pts = [rows[q, sign * q] for q in mf.sample.radial.Q]
        ref_e = derivative(np.array([_pairs(x["e"]) for x in pts]), mf.sample.H)
        pred = np.array(directions[0]["attachment_Ha_bohr"]) + sign * np.array(
            directions[1]["attachment_Ha_bohr"]
        )
        diagonal.append(dict(sign=sign, **errors(pred, ref_e)))
    checks = directions + diagonal
    sources = [
        Path(__file__),
        Path(mf.__file__),
        Path(mf.sample.__file__),
        Path(mf.sample.radial.__file__),
        Path(tm.__file__),
        Path(ce_survey.__file__),
        ref,
    ]
    return dict(
        sha256={
            str(p.resolve().relative_to(ce_outer.ROOT)): ce_structure.sha(p)
            for p in sources
        },
        frame_sha256=[pt["frame_sha256"] for pt in points],
        metadata_sha256=metadata,
        step_bohr=mf.sample.H,
        gate=dict(
            tolerance_Ha_bohr=ATTACHMENT_TOL,
            residual_tolerance=RESIDUAL_TOL,
            retained_9=all(
                x["retained_max_error_Ha_bohr"] < ATTACHMENT_TOL for x in checks
            ),
            full_12=all(x["max_error_Ha_bohr"] < ATTACHMENT_TOL for x in checks),
        ),
        directions=directions,
        diagonal=diagonal,
        wall_s=perf_counter() - t,
    )


if __name__ == "__main__":
    ce_structure.dump(sys.argv[3], run(Path(sys.argv[1]), Path(sys.argv[2])))
