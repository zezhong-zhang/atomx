"""Opt-in CeO16 bridge from the shared SCF to the resident optical solve."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from atomx.numerics import df, df_response
from atomx.providers import pyscf_df
from docs.branch_physics import (
    ce_aimp,
    ce_bath,
    ce_df_solve,
    ce_ground,
    ce_joint_light_frame,
    ce_modes,
    ce_mutual,
    ce_outer,
    ce_structure,
)


def source():
    paths = [Path(x.__file__) for x in (df, df_response, pyscf_df, ce_df_solve)]
    return {
        str(f.resolve().relative_to(ce_outer.ROOT)): ce_structure.sha(f)
        for f in [Path(__file__), *paths]
    }


def rotate(factors, o, v, *, device, block=32):
    """Stream packed AO blocks once. Keep all three canonical factors resident."""
    import torch

    if not (
        isinstance(factors, df.DFTensor)
        and type(block) is int
        and block > 0
        and o.ndim == v.ndim == 2
        and len(o) == len(v) == factors.nao
        and o.shape[1] + v.shape[1] == factors.nao
        and min(o.shape[1], v.shape[1]) > 0
        and o.dtype == v.dtype == np.float64
        and np.isfinite(o).all()
        and np.isfinite(v).all()
    ):
        raise ValueError("invalid AO to canonical transformation")
    n, m = o.shape[1], v.shape[1]
    occ, vir = [torch.tensor(c, device=device) for c in (o, v)]
    oo, ov, vv = [
        occ.new_empty((factors.naux, i, j)) for i, j in ((n, n), (n, m), (m, m))
    ]
    i = torch.arange(factors.nao, device=device)
    row = torch.maximum(i[:, None], i)
    index = (row * (row + 1) // 2 + torch.minimum(i[:, None], i)).ravel()
    for sl, b in factors.blocks(block):
        # torch.from_numpy on read-only arrays would create a writable alias.
        a = (
            torch.tensor(b, device=device)
            .index_select(1, index)
            .view(len(b), factors.nao, factors.nao)
        )
        r = a @ vir
        oo[sl] = occ.T @ (a @ occ)
        ov[sl] = occ.T @ r
        vv[sl] = vir.T @ r
    return dict(oo=oo, ov=ov, vv=vv)


def transform(host, c, shape, workers):
    """Canonicalize once. Rebuild the physical field independently of the solve."""
    import torch
    from pyscf import lib

    if torch.cuda.mem_get_info()[0] < 36 * 2**30:
        raise MemoryError("reserve 34 GiB plus 2 GiB headroom for CeO16")
    start = perf_counter()
    o, v, labels, gap, active, audit = ce_joint_light_frame.canonical(host, c)
    mol = host.mol
    outer = ce_aimp.centers(shape, 8)
    factors = pyscf_df.from_pyscf_df(host.with_df, max_bytes=5 * 2**30)
    if not (
        gap.shape in ((93, 448), (93, 520)) and factors.naux == 2774 and workers >= 2
    ):
        raise ValueError("unregistered CeO16 response space")
    with ThreadPoolExecutor(workers) as pool:
        static = pool.submit(
            ce_mutual._static, mol.copy(), shape, outer, ce_ground._basis(mol)
        )
        bath = pool.submit(ce_mutual._bath, mol.copy(), shape, outer)
        fingerprint = pool.submit(lambda: factors.sha256)
        resident = rotate(factors, o, v, device="cuda")
        torch.cuda.synchronize()
        encoded = perf_counter() - start
        env = bath.result()
        h0, _ = static.result()
        dm = host.make_rdm1()
        pol, dh = ce_mutual.induced(env, dm)
        error = np.linalg.norm(h0 + dh - host.get_hcore())
        rhs = env.const + env.field @ ce_bath._pair(dm)
        if not (
            len(env.a) == 456
            and error < 1e-9
            and abs(2 * pol + rhs @ np.linalg.solve(env.a, rhs)) < 1e-10
        ):
            raise ArithmeticError("different static response")
        fo = np.empty((456, *gap.shape))
        ft = np.empty((456, 12, 12))

        def field(i):
            sl = slice(i, i + 8)
            b = lib.unpack_tril(env.field[sl])
            fo[sl] = o.T @ b @ v
            ft[sl] = c.T @ b @ c

        list(pool.map(field, range(0, 456, 8)))
    with mol.with_common_orig(mol.atom_coord(0)):
        mu = -mol.intor_symmetric("int1e_r", comp=3)
    local = (ce_modes._AXES @ mu.reshape(3, -1)).reshape(mu.shape)
    data = dict(
        **resident,
        labels=labels,
        gaps=gap,
        active=active,
        fo=fo,
        ft=ft,
        hessian=env.a,
        bare=c.T @ local @ c,
        dipole=o.T @ local @ v,
        cell=np.array(shape[0]),
        df=dict(
            basis_id=factors.basis_id,
            sha256=fingerprint.result(),
            packed_bytes=factors.nbytes,
            through_rotation_s=encoded,
            transform_s=perf_counter() - start,
        ),
    )
    return data, audit, float(error)


def driven(data, w):
    terms, checks = ce_df_solve.driven(data, w)
    checks["df"] = data["df"]
    return terms, checks
