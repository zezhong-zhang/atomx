"""Directional analytic derivatives for the stationary 186-electron CeO16 host.

Only the inner eight O atoms move in the two D2-preserving modes of the
nominal film. The bath, cations and exterior O positions stay fixed. No
derivative of electron attachment, transition moments or GW is implied.
"""

from __future__ import annotations

import inspect
import json
import os
import resource
import sys
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.special import erf, erfc

from docs.branch_physics import ce_mutual as ce
from docs.branch_physics import ce_structure, ce_ygauss

HERE = ce_ygauss.HERE
REFERENCE = HERE / "ce_ygauss.json"
INNER = ce_ygauss.sample.radial.BASIS


def _source():
    s = ce_ygauss.source()
    if len(s["affinity"]) != 4 or set(s["threads"].values()) != {"1"}:
        raise ValueError("use four CPUs, one thread per kernel")
    parent = json.loads(REFERENCE.read_bytes())["source"]
    for key, val in parent["sha256"].items():
        if ce_structure.sha(ce_ygauss.ce_outer.ROOT / key) != val:
            raise ValueError(f"unmatched surface source {key}")
    if parent["pyscf"] != s["pyscf"] or parent["inner"] != INNER:
        raise ValueError("unmatched integral engine or basis")
    return dict(
        reference_sha256=ce_structure.sha(REFERENCE),
        stage_sha256=sha256(
            "".join(
                inspect.getsource(f)
                for f in (_source, _usage, _modes, _pyscf_oracle, solve)
            ).encode()
        ).hexdigest(),
        affinity=s["affinity"],
        threads=s["threads"],
        versions={k: s[k] for k in ("pyscf", "python", "numpy", "scipy")},
    )


def _usage(start, cpu, load):
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if peak >= 18 * 2**20:
        raise MemoryError("gradient RSS exceeded 18 GiB")
    return dict(
        wall_s=perf_counter() - start,
        cpu_s=process_time() - cpu,
        load=load + [os.getloadavg()[0]],
        peak_KiB=peak,
    )


def _modes(m):
    # Positive q expands both shells; positive s expands the short shell.
    x = m.atom_coords()[1:9]
    lengths = np.linalg.norm(x, axis=1)
    if not (
        x.shape == (8, 3)
        and np.ptp(lengths[:4]) < 1e-10
        and np.ptp(lengths[4:]) < 1e-10
        and 0 < lengths[0] < lengths[-1]
    ):
        raise ValueError("expected ordered fourfold O shells")
    unit = x / lengths[:, None]
    return np.stack([unit, unit * np.repeat([1, -1], 4)[:, None]])


def _pyscf_oracle(host, dm):
    """Unprojected PySCF DF derivative including the auxiliary response."""
    m = host.mol
    grad = host.nuc_grad_method()
    grad.max_memory = 9000
    if not grad.auxbasis_response or host.only_dfj:
        raise ValueError("require full DF J and K gradients")
    vj, vk = grad.get_jk(m, dm, hermi=1)
    ov = grad.get_ovlp(m)
    c = host.mo_coeff[:, :93]
    weighted = 2 * c @ (c.T @ host.get_fock() @ c) @ c.T
    hcore = grad.hcore_generator(m)
    shell = np.arange(1, 9)
    ao = m.aoslice_by_atom()[shell, 2:]

    def project(op, density):
        return np.array(
            [
                2 * np.einsum("xij,ij->x", op[:, a:b], density[a:b])
                for a, b in ao
            ]
        )

    parts = dict(
        one_electron=np.array(
            [np.einsum("xij,ij->x", hcore(i), dm) for i in shell]
        ),
        nuclear=grad.grad_nuc(atmlst=shell),
        pulay=-project(ov, weighted),
        df_orbital=project(vj - 0.5 * vk, dm),
        df_auxiliary=(vj.aux - 0.5 * vk.aux)[0, 0, shell],
    )
    modes = _modes(m)
    return {k: np.einsum("ai,qai->q", x, modes).tolist() for k, x in parts.items()}


def solve(folder):
    """One coupled stationary state and PySCF oracle. Never splice displacements."""
    from pyscf import lib

    start, cpu, load = perf_counter(), process_time(), [os.getloadavg()[0]]
    src = _source()
    shape, _ = ce_ygauss.ce_outer.structure("film")
    original = ce._static

    def corrected(m, trial, outer, frame):
        h, e = original(m, trial, outer, frame)
        c, sc, g = frame
        a = c.T @ ce_ygauss.delta(m, trial, outer) @ c
        off = g[:, None] != g
        if not np.linalg.norm(a[off]) < 1e-8:
            raise ArithmeticError("broken D2 symmetry of Y correction")
        a[off] = 0
        return h + sc @ a @ sc.T, e

    with lib.temporary_env(ce, _static=corrected):
        _, _, _, host, gr = ce.solve(
            shape, "cc-pvdz", INNER, ce_ygauss.ce_outer.AUX, workers=4
        )
    row = json.loads(REFERENCE.read_bytes())["rows"][0]
    free = gr["free"]
    if not (
        row["q_bohr"] == row["s_bohr"] == 0
        and all(
            gr[k] == row["ground"][k]
            for k in ("geometry_sha256", "basis_sha256", "nao", "naux", "dipoles")
        )
        and abs(free["electrons"] - 186) < 1e-9
        and free["clamped"] == 0
        and free["retained_gradient_Ha"] < 1e-10
        and free["dipole_residual"] < 1e-10
        and abs(free["energy_Ha"] - row["ground"]["free"]["energy_Ha"]) < 1e-9
    ):
        raise ArithmeticError("unmatched or unconverged central host")
    scf = _usage(start, cpu, load)
    dm = host.make_rdm1()
    path = folder / "state.npz"
    with path.open("xb") as f:
        np.savez(f, c=host.mo_coeff, fock=host.get_fock(), hcore=host.get_hcore())
    stamp = ce_structure.sha(path)
    t1 = perf_counter()
    oracle = _pyscf_oracle(host, dm)
    if src != _source():
        raise ValueError("changed source")
    ce_structure.dump(
        folder / "state.json",
        dict(
            source=src,
            state_sha256=stamp,
            ground=gr,
            scf=scf,
            pyscf_Ha_bohr=oracle,
            pyscf_s=perf_counter() - t1,
            usage=_usage(start, cpu, load),
        ),
    )


def df_gradient(m, aux, occ, workers=1):
    """RHF DF orbital and auxiliary gradients in Ha/bohr, without an AO ERI.

    X[P,i,j] = (ij|P), Y = J^-1 X, J[P,Q] = (P|Q), i,j occupied
    spatial orbitals. The adjoint for X is A = 4 I tr(Y) - 2 Y. The
    metric adjoint is -A Y.T / 2. Each three-centre Coulomb integral
    obeys d_P = -d_bra - d_ket by translation invariance. Applying
    the symmetric adjoint thus needs only int3c2e_ip1, even for d_P.
    """
    from concurrent.futures import ThreadPoolExecutor

    from pyscf import df, lib
    from scipy.linalg import cho_factor, cho_solve

    if not (
        not m.cart
        and not aux.cart
        and np.array_equal(m.atom_coords(), aux.atom_coords())
        and occ.shape == (m.nao, m.nelectron // 2)
        and m.nelectron % 2 == m.spin == 0
        and occ.dtype == np.float64
        and np.linalg.norm(
            occ.T @ m.intor_symmetric("int1e_ovlp") @ occ - np.eye(occ.shape[1])
        )
        < 1e-9
        and 1 <= workers <= 4
    ):
        raise ValueError(
            "expected real metric-orthonormal RHF and co-moving auxiliary sites"
        )
    bounds = aux.ao_loc_nr()
    blocks = []
    first = 0
    while first < aux.nbas:
        last = int(np.searchsorted(bounds, bounds[first] + 48, side="right")) - 1
        if last <= first:
            raise MemoryError("oversized auxiliary shell")
        blocks.append((first, last, slice(bounds[first], bounds[last])))
        first = last
    n = occ.shape[1]
    x = np.empty((aux.nao, n, n))

    def project(block):
        a, b, sl = block
        packed = df.incore.aux_e2(
            m, aux, aosym="s2ij", shls_slice=(0, m.nbas, 0, m.nbas, a, b)
        )
        x[sl] = occ.T @ (lib.unpack_tril(packed.T) @ occ)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(project, blocks))
    j = aux.intor_symmetric("int2c2e")
    y = cho_solve(cho_factor(j), x.reshape(aux.nao, -1)).reshape(x.shape)
    a = -2 * y
    ii = np.arange(n)
    a[:, ii, ii] += 4 * np.trace(y, axis1=1, axis2=2)[:, None]
    metric = a.reshape(aux.nao, -1) @ y.reshape(aux.nao, -1).T
    auxiliary = np.einsum("xpq,pq->px", aux.intor("int2c2e_ip1"), metric)

    def differentiate(block):
        i, k, sl = block
        derivative = df.incore.aux_e2(
            m, aux, intor="int3c2e_ip1", shls_slice=(0, m.nbas, 0, m.nbas, i, k)
        )
        potential = (occ @ a[sl]) @ occ.T
        bra = -2 * np.einsum("xijp,pij->pix", derivative, potential)
        auxiliary[sl] -= bra.sum(axis=1)
        return bra.sum(axis=0)

    def by_atom(mol, values):
        return np.array(
            [values[i:j].sum(axis=0) for i, j in mol.aoslice_by_atom()[:, 2:]]
        )

    with ThreadPoolExecutor(workers) as pool:
        ao = sum(pool.map(differentiate, blocks))
    return by_atom(m, ao), by_atom(aux, auxiliary)


def _nuclear_field(field, xyz):
    """Gradient of Ewald.at. The omitted-site Gaussian term is regular at zero."""
    d = xyz[:, None] - field.points
    r = np.linalg.norm(d, axis=2)
    if np.any(r[:, ~field.omit] < 1e-9):
        raise ValueError("point charge at a moving nucleus")
    t = field.eta * r
    c = np.where(field.omit, -erf(t), erfc(t)) + 2 * t * np.exp(-(t**2)) / np.sqrt(
        np.pi
    )
    real = -np.einsum("ij,ijx,j->ix", c / np.where(r == 0, 1, r**3), d, field.charges)
    g = field.reciprocal
    return real + ((np.exp(-1j * xyz @ g.T) * field.coefficients) @ (-1j * g)).real


def _powers(ell):
    return [
        (x, y, ell - x - y) for x in range(ell, -1, -1) for y in range(ell - x, -1, -1)
    ]


def _fourier(m, field, shell):
    """Bra electron derivative <grad i | exp(-i G.r) | j> for a shell range.

    PySCF supplies a scalar Fourier transform. Generate Cartesian GTOs
    l-1 and l+1 on the same centre with original and -2 alpha scaled
    contractions respectively. The libcint Cartesian s,p normalization
    factors must be undone on one shell and applied on the other.
    """
    from pyscf import gto
    from pyscf.gto.ft_ao import ft_aopair

    def norm(ell):
        return np.sqrt((2 * ell + 1) / (4 * np.pi)) if ell < 2 else 1.0

    bra = m.copy()
    bra.cart = True
    shells = []
    weights = []
    offsets = m.ao_loc_nr(cart=True)
    for i in range(*shell):
        ell = m.bas_angular(i)
        for k in (ell - 1, ell + 1):
            if k < 0:
                continue
            extra = m._bas[i].copy()
            extra[gto.ANG_OF] = k
            extra[gto.PTR_COEFF] = len(bra._env)
            ctr = m._libcint_ctr_coeff(i) * (norm(ell) / norm(k))
            if k > ell:
                ctr *= -2 * m.bas_exp(i)[:, None]
            bra._env = np.r_[bra._env, ctr.T.ravel()]
            shells.append(extra)
            lower, upper = _powers(ell), _powers(k)
            for j in range(m.bas_nctr(i)):
                block = np.zeros((3, offsets[shell[1]] - offsets[shell[0]], len(upper)))
                for u, power in enumerate(lower):
                    row = offsets[i] - offsets[shell[0]] + j * len(lower) + u
                    for axis in range(3):
                        target = list(power)
                        target[axis] += k - ell
                        if target[axis] >= 0:
                            block[axis, row, upper.index(tuple(target))] = (
                                1 if k > ell else power[axis]
                            )
                weights.append(block)
    bra._bas = np.vstack([bra._bas, shells])
    w = np.concatenate(weights, axis=2)
    mat = np.zeros((w.shape[2], offsets[-1]))
    for i in range(0, len(field.reciprocal), 16):
        sl = slice(i, i + 16)
        ft = ft_aopair(
            bra, field.reciprocal[sl], shls_slice=(m.nbas, bra.nbas, 0, m.nbas)
        )
        mat += np.einsum("gij,g->ij", ft, field.coefficients[sl]).real
    u = m.cart2sph_coeff()
    left = u[
        offsets[shell[0]] : offsets[shell[1]], m.ao_loc[shell[0]] : m.ao_loc[shell[1]]
    ]
    return (left.T @ w) @ (mat @ u)


def _ecp(m, shape, outer, ij):
    """Bra electron derivative of boundary ions, omitting Ce (already in PySCF)."""
    from pyscf import df, gto

    tags, xyz = ce.boundary(shape, outer)
    ions = ce.ce_ground._ions(tags, xyz, False)
    keep = np.flatnonzero(np.array(tags) == "Y")
    whole = m + ions
    b = whole._ecpbas
    replace = np.isin(b[:, 0], m.natm + keep) & (b[:, 1] == -1) & (b[:, 3] == 2)
    if len(keep) != 12 or not np.array_equal(
        np.sort(b[replace & (b[:, 4] == 0), 0]), m.natm + keep
    ):
        raise ValueError("unexpected Y potential")
    whole._ecpbas = b[(b[:, 0] >= m.natm) & ~replace]
    deriv = whole.intor("ECPscalar_ipnuc", shls_slice=ij)
    terms = np.asarray(dict(ions._ecp["Y1"][1])[-1][2])
    z = np.tile(terms[:, 0], len(keep))
    aux = gto.fakemol_for_charges(np.repeat(xyz[keep], len(terms), axis=0), expnt=z)
    weights = np.tile(terms[:, 1], len(keep)) * (np.pi / z) ** 1.5
    return (
        deriv
        + df.incore.aux_e2(m, aux, intor="int3c1e_ip1", shls_slice=(*ij, 0, aux.nbas))
        @ weights
    )


def _real(m, field, old, new, ij):
    from pyscf import df, gto

    # Moving cations relative to the ideal lattice contribute +/-3.
    pts = np.vstack([field.points[~field.omit], old, new])
    q = np.r_[
        field.charges[~field.omit], np.full(len(old), -3.0), np.full(len(new), 3.0)
    ]
    out = 0
    for k in range(0, len(q), 16):
        sl = slice(k, k + 16)
        g = m.intor("int1e_grids_ip", grids=pts[sl], shls_slice=ij)
        out += np.einsum("xpij,p->xij", g, q[sl])
    for k in range(0, len(field.points), 16):
        sl = slice(k, k + 16)
        aux = gto.fakemol_for_charges(field.points[sl], field.eta**2)
        g = df.incore.aux_e2(m, aux, intor="int3c2e_ip1", shls_slice=(*ij, 0, aux.nbas))
        out -= np.einsum("xijp,p->xij", g, field.charges[sl])
    return out


def _dipole(m, points, mu, ij):
    """Gradient of -mu.E_electronic including both terms in the AO field."""
    out = 0
    for site, moment in zip(points, mu, strict=True):
        with m.with_rinv_origin(site):
            second = m.intor("int1e_ipiprinv", shls_slice=ij)
            second += m.intor("int1e_iprinvip", shls_slice=ij)
        out += np.einsum("xyij,y->xij", second.reshape(3, 3, *second.shape[1:]), moment)
    return out


def _dipole_nuclear(x, points, mu):
    d = points[None] - x[:, None]
    r = np.linalg.norm(d, axis=2)
    n = d / r[:, :, None]
    radial = np.einsum("ipk,pk->ip", n, mu)
    return np.sum((mu[None] - 3 * n * radial[:, :, None]) / r[:, :, None] ** 3, axis=1)


def embedding(m, shape, outer, dm, polarization):
    """Ewald, boundary ECP and induced-dipole derivatives for the two modes."""
    from concurrent.futures import ThreadPoolExecutor

    cell, sites, q, old, new, _ = shape
    omit = np.vstack([np.zeros(3), old[:8], outer])
    field = ce.ewald([cell] * 3, sites, q, omit, *ce.ce_environment._EWALD)
    rep = ce.ce_ground._representative(field)
    points = ce._bath(m, shape, outer)
    rhs = points.const + points.field @ ce.ce_bath._pair(dm)
    mu = np.linalg.solve(points.a, rhs)
    if not (
        np.linalg.norm(points.a @ mu - rhs) < 1e-10
        and abs(-0.5 * rhs @ mu - polarization) < 1e-10
    ):
        raise ArithmeticError("unmatched induced dipoles")
    mu = mu.reshape(-1, 3)
    x = m.atom_coords()[1:9]
    z = m.atom_charges()[1:9, None]
    nuc = _nuclear_field(field, x)
    nuc += ce.ce_bath._sources(x, old[8:], np.full(14, 3.0)).reshape(8, 3)
    nuc -= ce.ce_bath._sources(x, new[8:], np.full(14, 3.0)).reshape(8, 3)
    modes = _modes(m)
    parts = dict(
        lattice_nuclear=np.einsum("ix,qix->q", z * nuc, modes),
        bath_nuclear=np.einsum(
            "ix,qix->q", z * _dipole_nuclear(x, points.points, mu), modes
        ),
    )
    slices = m.aoslice_by_atom()[1:9]
    ij = (slices[0, 0], slices[-1, 1], 0, m.nbas)
    a, b = slices[0, 2], slices[-1, 3]
    w = np.repeat(modes, slices[:, 3] - slices[:, 2], axis=1)
    with ThreadPoolExecutor(4) as pool:
        # The minus sign of the lattice potential cancels the AO centre
        # derivative sign. The cation ECP enters H with a plus sign.
        tasks = dict(
            lattice_reciprocal=pool.submit(_fourier, m.copy(), rep, ij[:2]),
            lattice_real=pool.submit(_real, m.copy(), rep, old[8:], new[8:], ij),
            boundary_ecp=pool.submit(_ecp, m.copy(), shape, outer, ij),
            bath_electronic=pool.submit(_dipole, m.copy(), points.points, mu, ij),
        )
        for k, task in tasks.items():
            sign = -1 if k == "boundary_ecp" else 1
            parts[k] = sign * 2 * np.einsum("xij,ij,qix->q", task.result(), dm[a:b], w)
    return {k: x.tolist() for k, x in parts.items()}


def differences(rows):
    """Two central derivatives and their fourth-order Richardson combination."""
    data = {(r["q_bohr"], r["s_bohr"]): r["ground"]["free"]["energy_Ha"] for r in rows}
    if len(rows) != len(data) or set(data) != set(ce_ygauss.GRID):
        raise ValueError("incomplete or duplicate two-step surface")
    h = ce_ygauss.sample.H

    def derivative(x):
        return np.array(
            [
                (data[x, 0] - data[-x, 0]) / (2 * x),
                (data[0, x] - data[0, -x]) / (2 * x),
            ]
        )

    small, large = derivative(h), derivative(2 * h)
    return dict(
        h_bohr=h,
        small=small.tolist(),
        large=large.tolist(),
        extrapolated=((4 * small - large) / 3).tolist(),
    )


def _core(m, dm, fock):
    """Kinetic, internal Coulomb, Ce ECP, Pulay and nuclear terms."""
    shells = m.aoslice_by_atom()[1:9]
    x, z = m.atom_coords(), m.atom_charges()
    h = -m.intor("int1e_ipkin") - m.intor("int1e_ipnuc") - m.intor("ECPscalar_ipnuc")
    w = 0.5 * dm @ fock @ dm
    ov = m.intor("int1e_ipovlp")
    modes = _modes(m)
    grad = np.empty((8, 3, 3))
    for k, (_, _, a, b) in enumerate(shells):
        i = k + 1
        if m.atom_nelec_core(i):
            raise ValueError("moving O cores must be all electron")
        with m.with_rinv_at_nucleus(i):
            dh = -z[i] * m.intor("int1e_iprinv")
        dh[:, a:b] += h[:, a:b]
        grad[k, 0] = 2 * np.einsum("xij,ij->x", dh, dm)
        grad[k, 1] = 2 * np.einsum("xij,ij->x", ov[:, a:b], w[a:b])
        other = np.arange(m.natm) != i
        grad[k, 2] = -z[i] * ce.ce_bath._sources(x[[i]], x[other], z[other])
    keys = ["one_electron", "pulay", "nuclear"]
    return {
        k: v.tolist()
        for k, v in zip(keys, np.einsum("ikx,qix->kq", grad, modes), strict=True)
    }


def differentiate(folder):
    """Consume one audited state and compare all derivative terms before summing."""
    from pyscf import df

    start, cpu, load = perf_counter(), process_time(), [os.getloadavg()[0]]
    src = _source()
    code = ce_structure.sha(__file__)
    p = json.loads((folder / "state.json").read_bytes())
    path = folder / "state.npz"
    rows = json.loads(REFERENCE.read_bytes())["rows"]
    gr = p["ground"]
    if not (
        p["source"] == src
        and p["state_sha256"] == ce_structure.sha(path)
        and all(
            gr[k] == rows[0]["ground"][k]
            for k in ("geometry_sha256", "basis_sha256", "nao", "naux", "dipoles")
        )
        and gr["free"]["clamped"] == 0
        and gr["free"]["retained_gradient_Ha"] < 1e-10
        and abs(gr["free"]["energy_Ha"] - rows[0]["ground"]["free"]["energy_Ha"]) < 1e-9
    ):
        raise ValueError("changed central state, model or gradient source")
    with np.load(path) as state:
        c, fock, h = (state[k] for k in ("c", "fock", "hcore"))
    shape, _ = ce_ygauss.ce_outer.structure("film")
    outer = ce.ce_aimp.centers(shape, 8)
    m = ce._molecule(shape, outer, INNER, "cc-pvdz", False)
    aux = df.addons.make_auxmol(
        m,
        {
            "Ce": ce.ce_oxygen.AUX,
            "O1": ce_ygauss.ce_outer.AUX,
            "O2": ce_ygauss.ce_outer.AUX,
        },
    )
    occ = c[:, :93]
    dm = 2 * occ @ occ.T
    if not (
        (m.nao, aux.nao, m.nelectron) == (541, 2774, 186)
        and np.linalg.norm(c.T @ m.intor_symmetric("int1e_ovlp") @ c - np.eye(m.nao))
        < 1e-9
        and np.linalg.norm(2 * c[:, 93:].T @ fock @ occ) < 1e-10
        and np.linalg.norm(h - h.T) < 1e-8
    ):
        raise ArithmeticError("non-stationary or mismatched state")

    t = perf_counter()
    parts = _core(m, dm, fock)
    core_s = perf_counter() - t
    t = perf_counter()
    parts.update(embedding(m, shape, outer, dm, gr["free"]["polarization_Ha"]))
    embedding_s = perf_counter() - t
    print("embedding", embedding_s, parts, flush=True)
    t = perf_counter()
    ao, ax = df_gradient(m, aux, occ, workers=4)
    df_s = perf_counter() - t
    modes = _modes(m)
    parts.update(
        df_orbital=np.einsum("ix,qix->q", ao[1:9], modes).tolist(),
        df_auxiliary=np.einsum("ix,qix->q", ax[1:9], modes).tolist(),
    )
    total = np.sum(list(parts.values()), axis=0)
    fd = differences(rows)
    err = total - fd["extrapolated"]
    compare = {
        k: np.subtract(parts[k], v).tolist() for k, v in p["pyscf_Ha_bohr"].items()
    }
    print(
        "analytic", total, "finite difference", fd, "errors", err, compare, flush=True
    )
    if not (
        src == _source()
        and ce_structure.sha(__file__) == code
        and np.max(np.abs(err)) < 1e-6
        and np.max(np.abs(list(compare.values()))) < 1e-8
        and np.linalg.norm((ao + ax).sum(axis=0)) < 1e-8
    ):
        raise ArithmeticError(
            "failed component, translation, source or total derivative gate"
        )
    return dict(
        **p,
        source_sha256=code,
        modes=["q", "s"],
        components_Ha_bohr=parts,
        total_Ha_bohr=total.tolist(),
        difference_Ha_bohr=fd,
        error_Ha_bohr=err.tolist(),
        minus_pyscf_Ha_bohr=compare,
        translation_Ha_bohr=(ao + ax).sum(axis=0).tolist(),
        derivative=dict(
            core_s=core_s,
            embedding_s=embedding_s,
            df_s=df_s,
            **_usage(start, cpu, load),
        ),
    )


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "solve":
        solve(Path(sys.argv[2]))
    elif len(sys.argv) == 4 and sys.argv[1] == "gradient":
        ce_structure.dump(sys.argv[3], differentiate(Path(sys.argv[2])))
    else:
        raise ValueError(
            "expected solve <directory> or gradient <directory> <output.json>"
        )
