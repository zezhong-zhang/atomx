"""Analytic static response to boundary-cation motion at the corrected film centre.

The Ce and O basis centres, gas, ghost and auxiliary metric do not move.
The output is an attachment-gap derivative, not a total nuclear force.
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
from scipy.linalg import cholesky, solve_triangular
from scipy.sparse.linalg import LinearOperator, cg

from atomx.constants import HARTREE_CM1
from docs.branch_physics import ce_df_gradient as grad
from docs.branch_physics import ce_exgrad as ex
from docs.branch_physics import (
    ce_field_fast,
    ce_outer,
    ce_shells,
    ce_structure,
    ce_survey,
    ce_ygauss,
)

ce = grad.ce
HERE = ce_outer.HERE


def charge_field(points, site, direction):
    """Derivative of E(points) from a +3 source moving along direction."""
    r = points - site
    norm = np.linalg.norm(r, axis=1)
    if not np.min(norm) > 1e-8:
        raise ValueError("coincident source and induced dipole")
    u = r / norm[:, None]
    return (
        3 * (3 * u * (u @ direction)[:, None] - direction) / norm[:, None] ** 3
    ).ravel()


def cation(m, symbol, x, direction=None):
    """One boundary ECP and its monopole, or their nuclear derivative.

    Translation converts source motion into the sum of both electronic
    gradients. Y's corrected local Gaussian uses the same analytic integrals
    as the stationary host. Exclude the entire fixed Ce ECP.
    """
    from pyscf import df, gto

    if symbol not in ("Al", "Y"):
        raise ValueError("expected a trivalent Al or Y boundary")
    ions = ce.ce_ground._ions([symbol], [x], False)
    whole = m + ions
    b = whole._ecpbas
    take = b[:, 0] == m.natm
    if symbol == "Y":
        take &= ~((b[:, 1] == -1) & (b[:, 3] == 2))
        terms = np.asarray(dict(ions._ecp["Y1"][1])[-1][2])
    whole._ecpbas = b[take]
    ij = (0, m.nbas, 0, m.nbas)
    if direction is None:
        op = whole.intor("ECPscalar", hermi=1, shls_slice=ij)
        with m.with_rinv_origin(x):
            op -= 3 * m.intor_symmetric("int1e_rinv")
        if symbol == "Y":
            op += ce_ygauss.gaussian(m, np.array([x]), terms)
        return op
    d = whole.intor("ECPscalar_ipnuc", shls_slice=ij)
    with m.with_rinv_origin(x):
        d -= 3 * m.intor("int1e_iprinv")
    if symbol == "Y":
        aux = gto.fakemol_for_charges(
            np.repeat(x[None], len(terms), axis=0), expnt=terms[:, 0]
        )
        d += df.incore.aux_e2(m, aux, intor="int3c1e_ip1") @ (
            terms[:, 1] * (np.pi / terms[:, 0]) ** 1.5
        )
    v = np.einsum("xij,x->ij", d, direction)
    return v + v.T


def lowdin(x, dx, s):
    """Differentiate X (X' S X)^(-1/2) without eigenvector denominators."""
    e, v = np.linalg.eigh(x.T @ s @ x)
    if e[0] <= 1e-10:
        raise ValueError("rank loss in projected radial basis")
    t = np.sqrt(e)
    r = (v / t) @ v.T
    a = dx.T @ s @ x
    dr = -v @ ((v.T @ (a + a.T) @ v) / (t[:, None] * t * (t[:, None] + t))) @ v.T
    return x @ r, dx @ r + x @ dr


def endpoint(shells, s, occ, docc, f, df):
    """Tangent of occupied exclusion, radial extension and polar Ritz reduction."""
    if (
        np.linalg.norm(occ.T @ s @ occ - np.eye(occ.shape[1])) > 1e-9
        or np.linalg.norm(occ.T @ s @ docc + docc.T @ s @ occ) > 1e-9
    ):
        raise ValueError("require metric-orthonormal occupied frame and tangent")
    p, dp = occ, docc
    for b in shells:
        z = p.T @ s @ b
        x, dx = lowdin(b - p @ z, -dp @ z - p @ (dp.T @ s @ b), s)
        p, dp = np.column_stack([p, x]), np.column_stack([dp, dx])
    c, dc = p[:, occ.shape[1] :], dp[:, occ.shape[1] :]
    a = dc.T @ f @ c
    da = a + a.T + c.T @ df @ c
    r = c.T @ f @ c
    e, u = np.linalg.eigh(r)
    n = shells[0].shape[1]
    if not (n < len(e) and e[n] - e[n - 1] > 1e-8):
        raise ArithmeticError("ambiguous low Ritz projector")
    l, h = u[:, :n], u[:, n:]
    cross = h @ ((h.T @ da @ l) / (e[None, :n] - e[n:, None])) @ l.T
    # The polar frame equals the symmetric orthonormalization of P E_low.
    w, dw = lowdin((l @ l.T)[:, :n], (cross + cross.T)[:, :n], np.eye(len(e)))
    a = dw.T @ r @ w
    y, dy = c @ w, dc @ w + c @ dw
    if not (
        np.linalg.norm(y.T @ s @ dy + dy.T @ s @ y) < 1e-9
        and np.linalg.norm(docc.T @ s @ y + occ.T @ s @ dy) < 1e-9
    ):
        raise ArithmeticError("non-tangent attachment frame")
    return w.T @ r @ w, a + a.T + w.T @ da @ w, y


def gas_shells(n):
    gas = ce.ce_ground._reference(ce.ce_environment.molecule(None))
    gas.kernel()
    low = ce_shells.ce_project.project(gas, gas)[0]
    f, _ = ce_shells.ce_fd.higher_f(gas, low)
    b = [low] + [d for d, _ in ce_shells.ce_multid._channels(gas, low)] + list(f)
    if sum(x.shape[1] for x in b) != 36:
        raise ArithmeticError("wrong Ritz space")
    return [np.pad(x, ((0, n - len(x)), (0, 0))) for x in b]


def solve_response(s, f, occ, vir, drive, action):
    """Parallel occupied gauge. Invert only positive-energy OV differences."""
    eo, u = np.linalg.eigh(occ.T @ f @ occ)
    ev, v = np.linalg.eigh(vir.T @ f @ vir)
    o, w = occ @ u, vir @ v
    z = np.column_stack([o, w])
    if not (
        np.linalg.norm(z.T @ s @ z - np.eye(len(s))) < 1e-9
        and np.linalg.norm(w.T @ f @ o) < 1e-10
        and ev[0] - eo[-1] > 1e-8
    ):
        raise ArithmeticError("invalid occupied/virtual reference")
    de = ev[:, None] - eo
    root = np.sqrt(de)
    rhs = -(w.T @ drive @ o) / root
    calls = 0

    def apply(x):
        nonlocal calls
        calls += 1
        a = x.reshape(root.shape) / root
        d = action(o, w @ a)
        return ((de * a + w.T @ d @ o) / root).ravel()

    op = LinearOperator((rhs.size, rhs.size), matvec=apply, dtype=float)
    x, info = cg(op, rhs.ravel(), rtol=1e-11, atol=1e-14, maxiter=64)
    a = x.reshape(root.shape) / root
    do = w @ a
    df = drive + action(o, do)
    residual = np.linalg.norm(de * a + w.T @ df @ o)
    if info or not (residual < 1e-10 and np.linalg.norm(o.T @ s @ do) < 1e-10):
        raise ArithmeticError(f"CPHF residual {residual}, status {info}")
    return (
        do @ u.T,
        df,
        dict(calls=calls, residual=float(residual), gap_Ha=float(de.min())),
    )


def density(o, do):
    x = 2 * do @ o.T
    return x + x.T


def response_kernel(op, env, o):
    """Exact D2 kernel for the derivative of an idempotent determinant.

    X_b labels the occupied orbitals in irrep b. X_b and the directional
    first-order orbitals Y_b have identical symmetry. J sees twice each
    density leg, K sees both B X_b and B Y_b products.
    """
    p = op.sc.T @ o
    groups = []
    t = {}

    def rotate(a, b, x):
        block = op.blocks[a, b]
        return (block.reshape(-1, len(x)) @ x).reshape(len(block), -1)

    for b, sl in enumerate(op.parts):
        eig, x = np.linalg.eigh(p[sl] @ p[sl].T)
        if not np.max(abs(eig - (eig > 0.5))) < 1e-9:
            raise ValueError("reference is not D2 invariant")
        c = x[:, eig > 0.5]
        groups.append(c)
        for a in range(len(op.parts)):
            t[a, b] = rotate(a, b, c)

    def action(occ, d):
        from pyscf import lib

        dm = density(occ, d)
        r = 0.5 * op.sc.T @ dm @ op.sc
        if np.linalg.norm(r[op.off]) > 1e-9:
            raise ArithmeticError("symmetry-changing orbital variation")
        y = [r[sl, sl] @ c for sl, c in zip(op.parts, groups, strict=True)]
        rho = sum(
            np.einsum("ipj,ij->p", op.blocks[a, a], r[sl, sl])
            for a, sl in enumerate(op.parts)
        )
        out = np.zeros_like(r)
        for a, sl in enumerate(op.parts):
            val = 2 * np.einsum("ipj,p->ij", op.blocks[a, a], rho)
            for b, delta in enumerate(y):
                k = t[a, b] @ rotate(a, b, delta).T
                val -= k + k.T
            out[sl, sl] = val
        induced = -lib.unpack_tril(env.bath.T @ (env.bath @ ce.ce_bath._pair(dm)))
        return op.sc @ out @ op.sc.T + induced

    return action


def drive(m, shape, env, direction, t=None):
    """All 14 variable sites are kept. t=None returns the analytic tangent."""
    x = shape[4][8:]
    if direction.shape != x.shape or not np.isfinite(direction).all():
        raise ValueError("expected trivalent cation directions")
    a = np.zeros((m.nao, m.nao))
    b = np.zeros_like(env.const)
    for tag, r, v in zip(shape[5][8:], x, direction, strict=True):
        if np.any(v):
            if t is None:
                a += cation(m, tag, r, v)
                b += charge_field(env.points, r, v)
            else:
                a += cation(m, tag, r + t * v)
                b += ce.ce_bath._sources(env.points, (r + t * v)[None], np.array([3.0]))
    return a, b


def checkpoint():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if peak >= 12 * 2**20:
        raise MemoryError("12 GiB response budget exceeded")
    return peak


def setup(folder, frame):
    truth = json.loads((HERE / "ce_df_gradient.json").read_bytes())
    ref = json.loads((HERE / "ce_ygauss.json").read_bytes())["rows"][0]
    state = folder / "state.npz"
    if not (
        ce_structure.sha(state) == truth["state_sha256"]
        and ce_structure.sha(frame) == ref["frame_sha256"]
        and ref["q_bohr"] == ref["s_bohr"] == 0
        and abs(
            truth["ground"]["free"]["energy_Ha"] - ref["ground"]["free"]["energy_Ha"]
        )
        < 1e-9
    ):
        raise ValueError("different optical frame or closed-shell state")
    shape, _ = ce_outer.structure("film")
    outer = ce.ce_aimp.centers(shape, 8)
    m = ce._molecule(shape, outer, grad.INNER, "cc-pvdz", False)
    s = m.intor_symmetric("int1e_ovlp")
    with np.load(state) as src:
        c, f, h = src["c"], src["fock"], src["hcore"]
    occ = c[:, :93]
    dm = 2 * occ @ occ.T
    shells = gas_shells(len(s))
    q, _, y = endpoint(shells, s, occ, 0 * occ, f, 0 * f)
    with np.load(frame) as src:
        np.testing.assert_allclose(y, src["c"], rtol=0, atol=1e-10)
        matrix = src["matrix"]
        diag = src["diag"]
    e, u = np.linalg.eigh(np.diag(diag) + ce_survey._lift(matrix))
    np.testing.assert_allclose(
        ex._pairs(e)[:9], ref["attachment_Ha"], rtol=0, atol=1e-10
    )
    if not (
        np.linalg.norm(c.T @ s @ c - np.eye(len(c))) < 1e-9
        and np.linalg.norm(2 * c[:, 93:].T @ f @ occ) < 1e-10
    ):
        raise ArithmeticError("nonstationary archived host")
    return SimpleNamespace(
        m=m,
        shape=shape,
        outer=outer,
        s=s,
        c=c,
        f=f,
        h=h,
        occ=occ,
        dm=dm,
        shells=shells,
        q=q,
        e=e,
        u=u,
        matrix=matrix,
        diag=diag,
        truth=truth,
        ref=ref,
    )


def direct_ritz(shells, s, o, f):
    """Original projectors and polar SVD for the finite-displacement check."""
    c = np.empty((len(o), 0))
    for x in shells:
        y = ce_shells.ce_project._exclude(x, s, np.column_stack([o, c]))[0]
        c = np.column_stack([c, y])
    return ce_shells.ce_multid._reduce(c.T @ f @ c, 12)[0]


def stationary_check(d, h, op, env, direction, step):
    """Independent nonlinear SCF, with all occupied orbitals free."""
    from scipy.spatial.distance import cdist

    x = d.shape[4][8:]
    r = x + step * direction
    core, rhs = drive(d.m, d.shape, env, direction, step)
    shift = core - env.v0
    rhs += env.const - env.b0
    p = d.m.atom_coords()
    snuc = 3 * d.m.atom_charges() @ (1 / cdist(p, r) - 1 / cdist(p, x)).sum(axis=1)
    g = SimpleNamespace(**vars(env))
    g.h = env.h + shift
    g.const = rhs
    g.nuc = env.nuc + snuc
    g.u = solve_triangular(env.l, rhs, lower=True)
    mf, audit = ce.constrained(h, op, g, d.dm, np.empty((len(d.occ), 0)))
    if audit["retained_gradient_Ha"] >= 1e-10 or audit["dipole_residual"] >= 1e-10:
        raise ArithmeticError("failed displaced stationarity")
    o = mf.mo_coeff[:, :93]
    f = mf.get_fock()
    delta = direct_ritz(d.shells, d.s, o, f) - d.q
    lifted = np.diag(d.diag) + ce_survey._lift(d.matrix + delta)
    e, u = np.linalg.eigh(lifted)
    _, angles = ex.tm.align(d.u, u, np.eye(24))
    mu = np.linalg.solve(g.a, g.const + g.field @ ce.ce_bath._pair(mf.make_rdm1()))
    stamp = dict(step_bohr=step, cos2=float(min(angles)), **audit)
    return dict(
        core=shift,
        rhs=rhs,
        free=audit["energy_Ha"],
        dm=mf.make_rdm1(),
        mu=mu,
        fock=f,
        attachment=delta,
        levels=ex._pairs(e),
    ), stamp


def source():
    from pyscf.df import df_jk

    modules = (
        ce,
        ce_shells,
        ce_shells.ce_project,
        ce_shells.ce_multid,
        ce_shells.ce_fd,
        ce.ce_bath,
        ce.ce_ground,
        ce_field_fast,
        ce_structure,
        ce_outer,
        ce_survey,
        ce_ygauss,
        ex,
        grad,
        ex.tm,
    )
    files = [
        Path(__file__),
        *(Path(m.__file__) for m in modules),
        HERE / "ce_ygauss.json",
        HERE / "ce_df_gradient.json",
    ]
    return dict(
        sha256={p.name: ce_structure.sha(p) for p in files},
        pyscf_jk=ce_structure.sha(df_jk.__file__),
    )


def run(folder, frame):
    from pyscf import lib

    if len(os.sched_getaffinity(0)) != 1 or any(
        os.environ[k] != "1"
        for k in (
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OMP_NUM_THREADS",
            "NUMBA_NUM_THREADS",
        )
    ):
        raise ValueError("one CPU, one thread")
    code = source()
    start, cpu = perf_counter(), process_time()
    stages = {}

    def tick(k):
        stages[k] = [
            perf_counter() - start,
            process_time() - cpu,
            checkpoint(),
            os.getloadavg()[0],
        ]
        print(k, *stages[k], flush=True)

    tick("start")
    d = setup(folder, frame)
    # The first Al orbit is the two axial neighbours. Both radii expand.
    x = d.shape[4][8:]
    v = np.zeros_like(x)
    v[:2] = x[:2] / np.linalg.norm(x[:2], axis=1)[:, None]
    if list(d.shape[5][8:10]) != ["Al", "Al"] or np.linalg.norm(x[0] + x[1]) > 1e-10:
        raise ValueError("unexpected axial orbit")
    host = ce.ce_ground._reference(d.m)
    host.with_df.auxbasis = {
        "Ce": ce.ce_oxygen.AUX,
        "O1": ce_outer.AUX,
        "O2": ce_outer.AUX,
    }
    host.with_df.build()
    if host.with_df._cderi.shape != (2774, 146611):
        raise ArithmeticError("unexpected DF dimensions")
    tick("df")
    with ThreadPoolExecutor(1) as pool:
        op = ce_field_fast.Factors(host, ce.ce_ground._basis(d.m), pool)
        tick("sectors")
        env = ce._bath(d.m, d.shape, d.outer)
        env.l = cholesky(env.a, lower=True)
        mu = np.linalg.solve(env.a, env.const + env.field @ ce.ce_bath._pair(d.dm))
        pol, ind = ce.induced(env, d.dm)
        env.h = d.h - ind
        saved = d.truth["ground"]["free"]
        env.nuc = saved["energy_Ha"] - pol - np.sum((env.h + 0.5 * (d.f - d.h)) * d.dm)
        central = np.linalg.norm(op.scalar(d.dm, 186) + d.h - d.f)
        if not (
            central < 1e-8
            and abs(pol - saved["polarization_Ha"]) < 1e-10
            and len(mu) == 456
        ):
            raise ArithmeticError(f"unmatched DF reference {central}")
        tick("bath")
        bare, source_field = drive(d.m, d.shape, env, v)
        env.v0, env.b0 = drive(d.m, d.shape, env, v, 0.0)
        fixed_ind = -lib.unpack_tril(env.field.T @ np.linalg.solve(env.a, source_field))
        fixed = bare + fixed_ind
        tick("drive")
        func = response_kernel(op, env, d.occ)
        do, df, audit = solve_response(d.s, d.f, d.occ, d.c[:, 93:], fixed, func)
        del func
        dd = density(d.occ, do)
        dmfield = env.field @ ce.ce_bath._pair(dd)
        dmu = np.linalg.solve(env.a, source_field + dmfield)
        tick("cphf")
        j, k = host.with_df.get_jk(dd, hermi=1)
        check = bare + j - 0.5 * k - lib.unpack_tril(env.field.T @ dmu)
        vir = d.c[:, 93:]
        res = vir.T @ (d.f @ do + check @ d.occ - d.s @ do @ (d.occ.T @ d.f @ d.occ))
        audit.update(
            oracle_ov=float(np.linalg.norm(res)),
            oracle_fock=float(np.linalg.norm(check - df)),
            dipole_residual=float(np.linalg.norm(env.a @ dmu - source_field - dmfield)),
        )
        print("independent", audit, flush=True)
        if not (
            audit["oracle_ov"] < 1e-10
            and audit["oracle_fock"] < 1e-8
            and audit["dipole_residual"] < 1e-10
        ):
            raise ArithmeticError("unprojected PySCF response failed")
        tick("pyscf")
        dh = endpoint(d.shells, d.s, d.occ, do, d.f, df)[1]
        pieces = [
            endpoint(d.shells, d.s, d.occ, 0 * do, d.f, a)[1]
            for a in [bare, fixed_ind, df - fixed]
        ]
        pieces.append(endpoint(d.shells, d.s, d.occ, do, d.f, 0 * d.f)[1])
        np.testing.assert_allclose(sum(pieces), dh, atol=1e-12, rtol=0)

        def project(a):
            m = ce_survey._lift(a)
            de, du, r = ex.response(d.e, d.u, m, np.zeros_like(m))
            return de, r

        slopes, residual = project(dh)
        components = np.stack([project(a)[0] for a in pieces])
        np.testing.assert_allclose(components.sum(axis=0), slopes, atol=1e-12, rtol=0)
        nuc = sum(
            3
            * ce.ce_bath._sources(d.m.atom_coords(), r[None], np.ones(1))
            .reshape(-1, 3)
            .T
            @ d.m.atom_charges()
            @ w
            for r, w in zip(x, v, strict=True)
        )
        exact = dict(
            core=bare,
            rhs=source_field,
            free=np.sum(d.dm * bare) + nuc - mu @ source_field,
            dm=dd,
            mu=dmu,
            fock=df,
            attachment=dh,
            levels=slopes,
        )
        ac = []
        values = []
        step = 0.0025
        for t in (-step, step, -2 * step, 2 * step):
            point, info = stationary_check(d, host, op, env, v, t)
            ac.append(info)
            values.append(point)
            tick(f"point_{len(ac)}")
        differences = []
        for weights in (
            (-1, 1, 0, 0),
            (0, 0, -0.5, 0.5),
            (-8 / 6, 8 / 6, 1 / 6, -1 / 6),
        ):
            deriv = {
                k: sum(a * value[k] for a, value in zip(weights, values, strict=True))
                / (2 * step)
                for k in exact
            }
            errors = {k: float(np.max(abs(deriv[k] - val))) for k, val in exact.items()}
            differences.append(
                dict(
                    errors=errors,
                    levels=deriv["levels"].tolist(),
                    matrix_Ha_bohr=deriv["attachment"].tolist(),
                )
            )
    tick("finish")
    if source() != code:
        raise RuntimeError("source drift")
    return dict(
        code=code,
        state_sha256=d.truth["state_sha256"],
        frame_sha256=d.ref["frame_sha256"],
        radial_sha=d.ref["radial_sha"],
        direction=v.tolist(),
        affinity=sorted(os.sched_getaffinity(0)),
        stages=stages,
        central_df_error=float(central),
        response=audit,
        spinor_residual=residual,
        displacements=ac,
        attachment_Ha_bohr=dh.tolist(),
        levels_Ha_bohr=slopes.tolist(),
        gap_cm1_bohr=((slopes - slopes[0]) * HARTREE_CM1).tolist(),
        components_cm1_bohr=((components - components[:, :1]) * HARTREE_CM1).tolist(),
        ground_Ha_bohr=float(exact["free"]),
        differences=differences,
    )


if __name__ == "__main__":
    ce_structure.dump(sys.argv[3], run(Path(sys.argv[1]), Path(sys.argv[2])))
