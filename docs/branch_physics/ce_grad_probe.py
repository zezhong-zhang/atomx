"""Explicit nuclear derivative of a stationary embedded CeO16 Lagrangian.

Use the nominal-film Y-corrected centre. Freeze AO density, the occupied
Lagrange multiplier and all induced dipoles. Each displaced point is a
partial derivative control, never a physical trial SCF energy.
"""

from __future__ import annotations

import inspect
import json
import os
import resource
import sys
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.spatial.distance import cdist

from docs.branch_physics import ce_df_gradient as d
from docs.branch_physics import ce_df_long as long
from docs.branch_physics import ce_mutual as ce
from docs.branch_physics import ce_structure, ce_ygauss

STEPS = (0.002, 0.001, 0.0005)
LONG = d.HERE / "ce_df_long.json"


def _source(folder):
    parent = json.loads(long.GRADIENT.read_bytes())
    if not (
        parent["source"] == d._source()
        and parent["state_sha256"] == ce_structure.sha(folder / "state.npz")
        and parent["source_sha256"] == ce_structure.sha(d.__file__)
        and json.loads(LONG.read_bytes())["sha256"] == ce_structure.sha(long.__file__)
        and parent["ground"]["free"]["clamped"] == 0
        and parent["ground"]["free"]["retained_gradient_Ha"] < 1e-10
        and parent["ground"]["free"]["dipole_residual"] < 1e-10
    ):
        raise ValueError("unmatched central state or source")
    return dict(
        gradient_sha256=ce_structure.sha(long.GRADIENT),
        long_sha256=ce_structure.sha(LONG),
        state_sha256=parent["state_sha256"],
        runtime=parent["source"],
        steps=STEPS,
        calculation_sha256=sha256(
            "".join(
                inspect.getsource(f)
                for f in (_source, _molecule, _state, _two_electron, _one_point, run)
            ).encode()
        ).hexdigest(),
    )


def _molecule(t):
    base, _ = ce_ygauss.ce_outer.structure("film")
    shape = ce_ygauss.sample.shift(base, t, -t)
    outer = ce.ce_aimp.centers(shape, 8)
    return shape, outer, ce._molecule(shape, outer, d.INNER, "cc-pvdz", False)


def _state(folder):
    _, _, m = _molecule(0.0)
    with np.load(folder / "state.npz") as state:
        c, f = state["c"], state["fock"]
    occ = c[:, :93]
    dm = 2 * occ @ occ.T
    if not (
        (m.nelectron, m.nao) == (186, 541)
        and np.linalg.norm(c.T @ m.intor_symmetric("int1e_ovlp") @ c - np.eye(m.nao))
        < 1e-9
        and np.linalg.norm(2 * c[:, 93:].T @ f @ occ) < 1e-10
    ):
        raise ValueError("nonstationary orbitals")
    shape, outer, _ = _molecule(0.0)
    bath = ce._bath(m, shape, outer)
    rhs = bath.const + bath.field @ ce.ce_bath._pair(dm)
    mu = np.linalg.solve(bath.a, rhs)
    pol = json.loads(long.GRADIENT.read_bytes())["ground"]["free"]["polarization_Ha"]
    if not (
        np.linalg.norm(bath.a @ mu - rhs) < 1e-10 and abs(-0.5 * rhs @ mu - pol) < 1e-10
    ):
        raise ValueError("nonstationary bath")
    return occ, dm, 0.5 * dm @ f @ dm, bath.points, mu


def _two_electron(m, aux, occ):
    """Frozen-C orbital functional, without orbital reorthogonalization."""
    from pyscf import df, lib

    n = occ.shape[1]
    x = np.empty((aux.nao, n, n))
    a = 0
    loc = aux.ao_loc_nr()
    while a < aux.nbas:
        b = int(np.searchsorted(loc, loc[a] + 40, side="right")) - 1
        if b <= a:
            raise MemoryError("auxiliary shell exceeds budget")
        packed = df.incore.aux_e2(
            m, aux, aosym="s2ij", shls_slice=(0, m.nbas, 0, m.nbas, a, b)
        )
        x[loc[a] : loc[b]] = occ.T @ (lib.unpack_tril(packed.T) @ occ)
        a = b
    l = cholesky(aux.intor_symmetric("int2c2e"), lower=True)
    y = solve_triangular(l, x.reshape(aux.nao, -1), lower=True).reshape(x.shape)
    tr = np.trace(y, axis1=1, axis2=2)
    return float(2 * (tr @ tr) - np.einsum("pij,pij", y, y))


def _one_point(t, state):
    """Constants independent of displacement are dropped for the bath."""
    from pyscf import df
    from pyscf.gto.ft_ao import ft_aopair

    start = perf_counter()
    occ, dm, w, points, mu = state
    shape, outer, m = _molecule(t)
    cell, sites, q, old, new, _ = shape
    x, z = m.atom_coords(), m.atom_charges()
    field = ce.ewald(
        [cell] * 3,
        sites,
        q,
        np.vstack([np.zeros(3), old[:8], outer]),
        *ce.ce_environment._EWALD,
    )
    rep = ce.ce_ground._representative(field)
    # Use the actual symmetric scalar ECP and the original Gaussian replacement.
    tags, xyz = ce.boundary(shape, outer)
    ions = ce.ce_ground._ions(tags, xyz, False)
    full = (m + ions).intor("ECPscalar", hermi=1, shls_slice=(0, m.nbas, 0, m.nbas))
    ce_only = m.intor_symmetric("ECPscalar")
    correction = ce_ygauss.delta(m, shape, outer)
    grid = m.intor("int1e_grids", hermi=1, grids=np.vstack([old[8:], new[8:]]))
    cation = 3 * (grid[:14] - grid[14:]).sum(axis=0)
    e = dict(
        one_electron=float(
            np.sum(
                dm
                * (
                    m.intor_symmetric("int1e_kin")
                    + m.intor_symmetric("int1e_nuc")
                    + ce_only
                )
            )
        ),
        boundary_ecp=float(np.sum(dm * (full - ce_only + correction))),
        pulay=float(-np.sum(w * m.intor_symmetric("int1e_ovlp"))),
        nuclear=float(m.energy_nuc()),
        lattice_nuclear=float(
            z
            @ (
                field.at(x)
                + 3 * (1 / cdist(x, new[8:]) - 1 / cdist(x, old[8:])).sum(axis=1)
            )
        ),
        bath_nuclear=float(-mu @ ce.ce_bath._sources(points, x, z)),
        bath_electronic=float(
            -mu @ (ce.ce_bath._fields(m, points) @ ce.ce_bath._pair(dm))
        ),
    )
    print("core", t, perf_counter() - start, e, flush=True)
    # Isolate both halves of the same finite Ewald sum.
    real = type(rep)(
        rep.points,
        rep.charges,
        rep.omit,
        rep.reciprocal[:0],
        rep.coefficients[:0],
        rep.eta,
    )
    e["lattice_real"] = float(np.sum(dm * (cation - real.potential_matrix(m))))
    packed = ce.ce_bath._pair(dm)
    fourier = 0.0
    for i in range(0, len(rep.reciprocal), 32):
        sl = slice(i, i + 32)
        g = ft_aopair(m, rep.reciprocal[sl], aosym="s2")
        fourier -= (rep.coefficients[sl] @ g).real @ packed
    e["lattice_reciprocal"] = float(fourier)
    print("field", t, perf_counter() - start, e, flush=True)
    aux = df.addons.make_auxmol(
        m,
        {
            "Ce": ce.ce_oxygen.AUX,
            "O1": ce_ygauss.ce_outer.AUX,
            "O2": ce_ygauss.ce_outer.AUX,
        },
    )
    if aux.nao != 2774:
        raise ValueError("unexpected auxiliary basis")
    e["df"] = _two_electron(m, aux, occ)
    print("DF", t, perf_counter() - start, e["df"], flush=True)
    return dict(
        t=t, terms=e, geometry_sha256=long._geometry(t), wall_s=perf_counter() - start
    )


def run(folder, out):
    start, cpu, load = perf_counter(), process_time(), [os.getloadavg()[0]]
    src = _source(folder)
    state = _state(folder)
    order = [s * t for t in STEPS for s in (-1, 1)]
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(lambda t: _one_point(t, state), order))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if not (peak < 14 * 2**20 and _source(folder) == src):
        raise ArithmeticError("source drift or RSS cap exceeded")
    ce_structure.dump(
        out,
        dict(
            source=src,
            rows=rows,
            peak_KiB=peak,
            wall_s=perf_counter() - start,
            cpu_s=process_time() - cpu,
            load=load + [os.getloadavg()[0]],
        ),
    )


def estimate(energies, steps=STEPS):
    """D(h), fourth-order extrapolants at h/2,h/4, and a sixth-order value."""
    if set(energies) != {s * h for s in (-1, 1) for h in steps} or not (
        len(steps) == 3
        and steps[0] == 2 * steps[1] == 4 * steps[2] > 0
        and np.isfinite(list(energies.values())).all()
    ):
        raise ValueError("expected three signed pairs in a twofold refinement")
    v = [(energies[h] - energies[-h]) / (2 * h) for h in steps]
    r = [(4 * b - a) / 3 for a, b in zip(v[:-1], v[1:], strict=True)]
    return dict(central=v, fourth=r, sixth=(16 * r[1] - r[0]) / 15)


def components(rows):
    ref = json.loads(long.GRADIENT.read_bytes())
    old = ref["components_Ha_bohr"]
    analytic = {k: a - b for k, (a, b) in old.items()}
    analytic["df"] = analytic.pop("df_orbital") + analytic.pop("df_auxiliary")
    if not (
        len(rows) == len(STEPS) * 2
        and all(
            r["geometry_sha256"] == long._geometry(r["t"])
            and set(r["terms"]) == set(analytic)
            for r in rows
        )
    ):
        raise ValueError("wrong geometry or operator terms")
    out = {}
    for k, g in analytic.items():
        fd = estimate({r["t"]: r["terms"][k] for r in rows})
        out[k] = dict(analytic=g, **fd, error=g - fd["sixth"])
    return out


def contracted_bra(m, block, ket_stop):
    """Electron derivative on the bra, preserving every original contraction.

    Keep the radial exponent list and shell screening identical to the energy.
    Use Cartesian derivatives before the ordinary spherical projection.
    """
    from pyscf import gto

    def norm(l):
        return np.sqrt((2 * l + 1) / (4 * np.pi)) if l < 2 else 1.0

    first, last = block
    if not (0 <= first < last <= m.nbas and 0 < ket_stop <= m.nbas and not m.cart):
        raise ValueError("invalid spherical shell block")
    raised = m.copy()
    raised.cart = True
    cart = m.ao_loc_nr(cart=True)
    shells = []
    mapping = []
    for i in range(first, last):
        ell = m.bas_angular(i)
        original = d._powers(ell)
        for step in (-1, 1):
            k = ell + step
            if k < 0:
                continue
            shell = m._bas[i].copy()
            shell[gto.ANG_OF] = k
            shell[gto.PTR_COEFF] = len(raised._env)
            c = m._libcint_ctr_coeff(i) * (norm(ell) / norm(k))
            if step > 0:
                c *= -2 * m.bas_exp(i)[:, None]
            raised._env = np.r_[raised._env, c.T.ravel()]
            shells.append(shell)
            shifted = d._powers(k)
            for j in range(m.bas_nctr(i)):
                mat = np.zeros((3, cart[last] - cart[first], len(shifted)))
                for row, p in enumerate(original):
                    offset = cart[i] - cart[first] + j * len(original) + row
                    for axis in range(3):
                        q = list(p)
                        q[axis] += step
                        if q[axis] >= 0:
                            mat[axis, offset, shifted.index(tuple(q))] = (
                                1 if step > 0 else p[axis]
                            )
                mapping.append(mat)
    raised._bas = np.vstack([raised._bas, shells])
    x = raised.intor("ECPscalar", shls_slice=(m.nbas, raised.nbas, 0, ket_stop))
    u = m.cart2sph_coeff()
    left = u[cart[first] : cart[last], m.ao_loc[first] : m.ao_loc[last]]
    right = u[: cart[ket_stop], : m.ao_loc[ket_stop]]
    return left.T @ np.concatenate(mapping, axis=2) @ (x @ right)


def _channel_directions(atom, t, dm):
    """Four symmetry-related oxygens and both legs. Only the bra moves."""
    from pyscf import df, gto

    shape, outer, m = _molecule(0)
    tags, xyz = ce.boundary(shape, outer)
    ions = ce.ce_ground._ions(tags, xyz, False)
    moved = _molecule(t if atom == 5 else 0)[2]
    if atom == 1:
        trial = ce_ygauss.sample.shift(shape, t, t)
        moved = ce._molecule(trial, outer, d.INNER, "cc-pvdz", False)
    u = moved + m + ions
    bas = u._ecpbas
    i, j, a, b = m.aoslice_by_atom()[atom]
    direction = m.atom_coord(atom).copy()
    direction /= np.linalg.norm(direction)
    sl = (i, j, m.nbas, 2 * m.nbas)

    def contract(op):
        return float(8 * np.sum(dm[a:b] * op))

    def project(ip):
        return contract(-2 * np.einsum("x,xij->ij", direction, ip))

    result = {}
    for element in ("Y", "Al"):
        ids = np.flatnonzero(np.array(tags) == element)
        for l in (-1, 0, 1, 2) if element == "Y" else (0, 1, 2):
            mask = (
                np.isin(bas[:, 0], ids + 2 * m.natm)
                & (bas[:, 1] == l)
                & (bas[:, 4] == 0)
            )
            if l == -1:
                mask &= bas[:, 3] == 1
            u._ecpbas = bas[mask]
            name = element + ("_local_n1" if l < 0 else "_" + "spd"[l])
            if t:
                result[name] = contract(u.intor("ECPscalar", shls_slice=sl))
            else:
                old = project(u.intor("ECPscalar_ipnuc", shls_slice=sl))
                new = project(contracted_bra(u, (i, j), 2 * m.nbas)[:, :, m.nao :])
                result[name] = dict(original=old, contracted=new)
    # The Y Gaussian part is already analytic in the parent model.
    ids = np.flatnonzero(np.array(tags) == "Y")
    terms = np.asarray(dict(ions._ecp["Y1"][1])[-1][2])
    z = np.tile(terms[:, 0], len(ids))
    aux = gto.fakemol_for_charges(np.repeat(xyz[ids], len(terms), axis=0), expnt=z)
    weights = np.tile(terms[:, 1], len(ids)) * (np.pi / z) ** 1.5
    v = (
        df.incore.aux_e2(
            moved + m,
            aux,
            intor="int3c1e" if t else "int3c1e_ip1",
            shls_slice=(*sl, 0, aux.nbas),
        )
        @ weights
    )
    if t:
        result["Y_local_n2"] = contract(v)
    else:
        result["Y_local_n2"] = dict(original=project(v), contracted=project(v))
    return result


def channels(folder, out):
    start, cpu, load = perf_counter(), process_time(), [os.getloadavg()[0]]
    src = _source(folder)
    with np.load(folder / "state.npz") as state:
        c = state["c"][:, :93]
    dm = 2 * c @ c.T
    code = sha256(
        "".join(
            inspect.getsource(f)
            for f in (contracted_bra, _channel_directions, channels)
        ).encode()
    ).hexdigest()
    order = [
        (a, t) for a in (1, 5) for t in (0, *(s * h for h in STEPS for s in (-1, 1)))
    ]
    with ThreadPoolExecutor(4) as pool:
        vals = list(pool.map(lambda row: _channel_directions(*row, dm), order))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if not (peak < 14 * 2**20 and _source(folder) == src):
        raise ArithmeticError("changed source or cap exceeded")
    rows = [
        dict(atom=a, t=t, channels=item)
        for (a, t), item in zip(order, vals, strict=True)
    ]
    ce_structure.dump(
        out,
        dict(
            source=src,
            channel_sha256=code,
            rows=rows,
            peak_KiB=peak,
            wall_s=perf_counter() - start,
            cpu_s=process_time() - cpu,
            load=load + [os.getloadavg()[0]],
        ),
    )


def primitive_control(folder):
    """Signed counterexample for the nonlocal Y d projector, 2s-2p_y.

    Decompose the central contraction into primitive pairs. In a second
    evaluation only, append zero-coefficient primitives with the original
    most diffuse exponents. This leaves the Gaussian exactly unchanged
    while restoring the screening decision of the full contracted shell.
    """
    from pyscf import gto

    s, o, m = _molecule(0.0)
    labels, xyz = ce.boundary(s, o)
    u = m + ce.ce_ground._ions(labels, xyz, False)
    atoms = np.flatnonzero(np.array(labels) == "Y") + m.natm
    bas = u._ecpbas
    keep = np.isin(bas[:, 0], atoms) & (bas[:, 1] == 2) & (bas[:, 4] == 0)
    u._ecpbas = bas[keep]
    i, j = map(int, np.searchsorted(m.ao_loc, [246, 113], side="right") - 1)
    if not (
        m.bas_atom(i) == 5
        and m.bas_angular(i) == 0
        and m.ao_loc[i] == 245
        and m.bas_atom(j) == 2
        and m.bas_angular(j) == 1
        and m.ao_loc[j] == 112
    ):
        raise ValueError("unexpected s-p AO ordering")
    r = m.atom_coord(5).copy()
    r /= np.linalg.norm(r)
    xi, xj = m.atom_coord(5), m.atom_coord(2)
    ai, aj = m.bas_exp(i), m.bas_exp(j)
    ci = m._libcint_ctr_coeff(i)[:, 1]
    cj = m._libcint_ctr_coeff(j)[:, 0]
    original = (
        -2 * r @ u.intor("ECPscalar_ipnuc", shls_slice=(i, i + 1, j, j + 1))[:, 1, 1]
    )
    contracted = contracted_bra(u, (i, i + 1), j + 1)[:, 1, 113] @ (-2 * r)
    with np.load(folder / "state.npz") as f:
        occ = f["c"][:, :93]
    weight = 16 * (occ[246] @ occ[113])
    rows = []
    raw = u.copy()
    raw._bas[i, gto.ANG_OF] = 1
    raw._bas[[i, j], gto.NCTR_OF] = 1
    for site in atoms:
        raw._ecpbas = u._ecpbas[u._ecpbas[:, 0] == site]
        x = raw.atom_coord(site)
        gamma = min(raw._env[b[gto.PTR_EXP] + b[gto.NPRIM_OF] - 1] for b in raw._ecpbas)

        def distance(a, b, gamma=gamma, x=x):
            return (
                a * b * np.sum((xi - xj) ** 2)
                + a * gamma * np.sum((xi - x) ** 2)
                + b * gamma * np.sum((xj - x) ** 2)
            ) / (a + b + gamma)

        for a, ca in zip(ai, ci, strict=True):
            for b, cb in zip(aj, cj, strict=True):
                values = []
                for dummy in (0, 1):
                    raw._env = u._env.copy()
                    for index, alpha, c, least in (
                        (i, a, 4 * a * ca / np.sqrt(3), ai[-1]),
                        (j, b, cb, aj[-1]),
                    ):
                        raw._bas[index, gto.NPRIM_OF] = 1 + dummy
                        raw._bas[index, gto.PTR_EXP] = len(raw._env)
                        raw._bas[index, gto.PTR_COEFF] = len(raw._env) + 1 + dummy
                        raw._env = np.r_[
                            raw._env, [alpha, least, c, 0.0] if dummy else [alpha, c]
                        ]
                    values.append(
                        float(
                            r
                            @ raw.intor("ECPscalar", shls_slice=(i, i + 1, j, j + 1))[
                                :, 1
                            ]
                        )
                    )
                rows.append(
                    (
                        int(site),
                        float(a),
                        float(b),
                        float(distance(a, b)),
                        float(distance(ai[-1], aj[-1])),
                        *values,
                    )
                )
    worst = max(rows, key=lambda row: abs(row[-1] - row[-2]))
    group = [row for row in rows if row[3] >= 39 > row[4]]
    unaffected = max(abs(row[-1] - row[-2]) for row in rows if row not in group)
    return dict(
        ao=[246, 113],
        original=float(original),
        contracted=float(contracted),
        weight=float(weight),
        sum_plain=sum(row[-2] for row in rows),
        sum_padded=sum(row[-1] for row in rows),
        count=len(rows),
        rejected=len(group),
        max_unchanged=unaffected,
        worst=worst,
        rejected_sum=sum(row[-1] - row[-2] for row in group),
    )


def _legs(rows):
    keys = {"Y_local_n1", "Y_local_n2", "Y_s", "Y_p", "Y_d", "Al_s", "Al_p", "Al_d"}
    if not (
        len(rows) == 14
        and all(set(r["channels"]) == keys for r in rows)
        and {r["atom"] for r in rows} == {1, 5}
    ):
        raise ValueError("incomplete shell or projector set")
    out = {}
    for atom, key in ((1, "short"), (5, "long")):
        points = {r["t"]: r["channels"] for r in rows if r["atom"] == atom}
        if len(points) != 7 or 0 not in points:
            raise ValueError("expected three pairs plus one centre per shell")
        channels = {}
        for name in sorted(keys):
            e = estimate({h: v[name] for h, v in points.items() if h})
            old = points[0][name]["original"]
            new = points[0][name]["contracted"]
            channels[name] = dict(
                **e,
                original=old,
                contracted=new,
                error_original=old - e["sixth"],
                error_contracted=new - e["sixth"],
            )
        out[key] = channels
    return out


def summarize(frozen, legs):
    """Replace only the analytic boundary-ECP derivative in the same state."""
    split = components(frozen)
    single = _legs(legs)
    ref = json.loads(long.GRADIENT.read_bytes())
    base = np.asarray(ref["total_Ha_bohr"])
    boundary = np.asarray(ref["components_Ha_bohr"]["boundary_ecp"])
    transform = np.array([[1, 1], [1, -1]])
    axes = {}
    for key in ("original", "contracted"):
        b = np.array(
            [sum(v[key] for v in single[k].values()) for k in ("short", "long")]
        )
        axes[key] = 0.5 * transform @ b
    if not np.allclose(axes["original"], boundary, rtol=0, atol=1e-10):
        raise ArithmeticError(
            "D2 channels do not reconstruct the initial ECP derivative"
        )
    current = base - boundary + axes["contracted"]
    original_long = json.loads(LONG.read_bytes())["comparison"]
    old_long, new_long = transform @ base, transform @ current
    if not abs(old_long[1] - original_long["analytic_Ha_bohr"]) < 1e-12:
        raise ValueError("mismatched parent long-bond calculation")
    target = original_long["richardson_Ha_bohr"]
    rows = json.loads(d.REFERENCE.read_bytes())["rows"]
    e = {
        r["q_bohr"]: r["ground"]["free"]["energy_Ha"]
        for r in rows
        if r["q_bohr"] == r["s_bohr"]
    }
    h = ce_ygauss.sample.H
    short = (
        e[-2 * h] - e[0] - 8 * (e[-h] - e[0]) + 8 * (e[h] - e[0]) - (e[2 * h] - e[0])
    ) / (12 * h)
    extrapolated = np.asarray(d.differences(rows)["extrapolated"])
    fd_total = sum(x["sixth"] for x in split.values())
    result = dict(
        axes_Ha_bohr=current.tolist(),
        axes_error_Ha_bohr=(current - extrapolated).tolist(),
        short_Ha_bohr=float(new_long[0]),
        short_error_Ha_bohr=float(new_long[0] - short),
        long_Ha_bohr=float(new_long[1]),
        long_errors_Ha_bohr=(new_long[1] - target).tolist(),
        frozen_long_Ha_bohr=fd_total,
        frozen_long_error_Ha_bohr=float(new_long[1] - fd_total),
        boundary_Ha_bohr=axes["contracted"].tolist(),
        change_Ha_bohr=(current - base).tolist(),
        component_controls=split,
        channel_controls=single,
    )
    if not (
        np.max(np.abs(current - extrapolated)) < 1e-6
        and abs(result["short_error_Ha_bohr"]) < 1e-6
        and np.max(np.abs(result["long_errors_Ha_bohr"])) < 1e-6
        and abs(result["frozen_long_error_Ha_bohr"]) < 1e-8
        and all(
            abs(v["error_contracted"]) < 1e-8
            for block in single.values()
            for v in block.values()
        )
    ):
        raise ArithmeticError("failed component or matched-SCF derivative gate")
    return result


def collect(folder, out):
    import pyscf

    frozen, legs = (
        json.loads((out / name).read_bytes())
        for name in ("frozen.json", "channels.json")
    )
    code = sha256(
        "".join(
            inspect.getsource(f)
            for f in (contracted_bra, _channel_directions, channels)
        ).encode()
    ).hexdigest()
    if not (
        frozen["source"] == legs["source"] == json.loads(json.dumps(_source(folder)))
        and legs["channel_sha256"] == code
    ):
        raise ValueError("changed derivative, input or state")
    control = primitive_control(folder)
    if not (
        abs(control["sum_plain"] - control["original"]) < 1e-12
        and abs(control["sum_padded"] - control["contracted"]) < 1e-9
        and control["max_unchanged"] < 1e-12
        and abs(control["sum_padded"] - control["sum_plain"] - control["rejected_sum"])
        < 1e-12
    ):
        raise ArithmeticError("failed primitive screening counterexample")
    return dict(
        source_sha256=ce_structure.sha(__file__),
        ecp_sources={
            key: ce_structure.sha(Path(pyscf.__file__).parent / "lib" / "gto" / key)
            for key in ("nr_ecp.c", "nr_ecp.h", "nr_ecp_deriv.c")
        },
        frozen=frozen,
        legs=legs,
        primitive=control,
        results=summarize(frozen["rows"], legs["rows"]),
    )


if __name__ == "__main__":
    command, folder, out = sys.argv[1:4]
    if command == "frozen":
        run(Path(folder), Path(out) / "frozen.json")
    elif command == "channels":
        channels(Path(folder), Path(out) / "channels.json")
    elif command == "collect":
        ce_structure.dump(sys.argv[4], collect(Path(folder), Path(out)))
    else:
        raise ValueError("expected frozen, channels, or collect")
