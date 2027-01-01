"""Five-geometry CeO16 DF preparation and synchronized independent SCF solves.

Only three-centre *raw* integrals whose three shells are stationary are
shared. The Coulomb metric and whitening, orbital frame and both SCF
histories are local. No density cutoff or geometry interpolation.
"""

from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import Future, ThreadPoolExecutor
from queue import Queue
from threading import Lock
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from docs.branch_physics import ce_batch_gpu, ce_outer
from docs.branch_physics import ce_mutual as cm
from docs.branch_physics import ce_transmit_sample as sample


def _ordered(mol, fixed):
    """Put stationary shells first, preserving AO order inside each shell."""
    x = mol.copy()
    keep = np.array([mol.bas_atom(i) in fixed for i in range(mol.nbas)])
    order = np.argsort(~keep, kind="stable")
    x._bas = np.ascontiguousarray(mol._bas[order])
    a = mol.ao_loc_nr()
    indices = np.concatenate([np.arange(a[i], a[i + 1]) for i in order])
    return x, int(keep.sum()), np.argsort(indices)


def _signature(m, fixed):
    """Full scalar shell metadata, positions for stationary centres only."""
    if not np.all(np.isfinite(m.atom_coords())):
        raise ValueError("non-finite geometry")
    if m.cart or m.omega or any(m.bas_kappa(i) for i in range(m.nbas)):
        raise ValueError("only real spherical full Coulomb shells")
    return (
        tuple(m.atom_symbol(i) for i in range(m.natm)),
        m.atom_coords()[sorted(fixed)].tobytes(),
        tuple(
            (
                m.bas_atom(i),
                m.bas_angular(i),
                m.bas_exp(i).tobytes(),
                m.bas_ctr_coeff(i).tobytes(),
            )
            for i in range(m.nbas)
        ),
    )


def _block(mol, aux, i, j, p, q):
    from pyscf.df.incore import aux_e2

    return aux_e2(mol, aux, aosym="s2ij", shls_slice=(i, j, 0, mol.nbas, p, q)).T


class Fixed:
    """One run-local immutable Cartesian geometry contract per stencil."""

    def __init__(self, mol, aux, indices):
        self.fixed = frozenset(indices)
        if not self.fixed or not self.fixed < set(range(mol.natm)):
            raise ValueError("expected both fixed and moving atoms")
        self.key = self._key(mol, aux)
        m, i, _ = _ordered(mol, self.fixed)
        a, p, _ = _ordered(aux, self.fixed)
        self.raw = _block(m, a, 0, i, 0, p)
        self.raw.flags.writeable = False

    def _key(self, m, aux):
        if not np.array_equal(m.atom_coords(), aux.atom_coords()):
            raise ValueError("inconsistent auxiliary geometry")
        return _signature(m, self.fixed), _signature(aux, self.fixed)

    def assemble(self, mol, aux):
        """Evaluate only the complementary two rectangular integral blocks."""
        if self._key(mol, aux) != self.key:
            raise ValueError("different stationary geometry or basis")
        m, i, mo = _ordered(mol, self.fixed)
        a, p, ao = _ordered(aux, self.fixed)
        npair = mol.nao * (mol.nao + 1) // 2
        u, v = self.raw.shape
        raw = np.empty((a.nao, npair))
        raw[:u, :v] = self.raw
        raw[u:, :v] = _block(m, a, 0, i, p, a.nbas)
        # Bounded scratch even if all but a handful of centres move.
        for j in range(i, m.nbas, 12):
            end = min(j + 12, m.nbas)
            f = _block(m, a, j, end, 0, a.nbas)
            raw[:, v : v + f.shape[1]] = f
            v += f.shape[1]
        if v != npair:
            raise ValueError("missing AO pairs")
        l, r = np.tril_indices(mol.nao)
        top = np.maximum(mo[l], mo[r])
        pair = top * (top + 1) // 2 + np.minimum(mo[l], mo[r])
        return raw, ao, pair

    def whiten(self, mol, aux, lock, *, device="cuda"):
        """Restore original AO pair and auxiliary order before triangular solve."""
        import torch
        from scipy.linalg import cholesky

        raw, ao, pair = self.assemble(mol, aux)
        l = cholesky(aux.intor("int2c2e", hermi=1), lower=True)
        with lock:
            factor = torch.tensor(l, device=device)
            idx = torch.tensor(pair, device=device)
            p = torch.tensor(ao, device=device)
            # One contiguous transfer in each direction. The lock bounds
            # full-panel workspace to one geometry irrespective of batch size.
            x = torch.tensor(raw, device=device)
            panel = x.index_select(0, p).index_select(1, idx)
            del x
            out = torch.linalg.solve_triangular(factor, panel, upper=False)
            del panel
            torch.from_numpy(raw).copy_(out.contiguous())
            del out
        raw.flags.writeable = False
        return raw


def systems(shape):
    from pyscf import df

    outer = cm.ce_aimp.centers(shape, 8)

    def make(ghost):
        m = cm._molecule(shape, outer, sample.BASIS, "cc-pvdz", ghost)
        mf = cm.ce_ground._reference(m)
        prefix = "ghost-" if ghost else ""
        mf.with_df.auxbasis = {
            "Ce": cm.ce_oxygen.AUX,
            prefix + "O1": ce_outer.AUX,
            prefix + "O2": ce_outer.AUX,
        }
        mf.with_df.auxmol = df.addons.make_auxmol(m, mf.with_df.auxbasis)
        return mf

    host, trial = make(False), make(True)
    cm._validate_counterpoise(host.mol, trial.mol)
    cm._validate_counterpoise(host.with_df.auxmol, trial.with_df.auxmol)
    if (host.mol.nao, host.with_df.auxmol.nao) != (541, 2774):
        raise MemoryError("only the nominal CeO16 stencil is budgeted")
    return SimpleNamespace(shape=shape, outer=outer, host=host, trial=trial)


def prepare(d, shared, lock, pool):
    """The bath and static fields are retained for the central optics."""
    t = perf_counter()
    m = d.host.mol
    d.frame = cm.ce_ground._basis(m)
    static = pool.submit(cm._static, m.copy(), d.shape, d.outer, d.frame)
    bath = pool.submit(cm._bath, m.copy(), d.shape, d.outer)
    d.gas = cm.ce_ground._reference(cm.ce_environment.molecule(None))
    d.gas.kernel()
    d.gr = cm.ce_joint._audit(d.gas, cm.ce_oxygen.AUX)
    d.fixed, d.ion = cm.fixed_space(d.shape, d.outer, "cc-pvdz", m, d.host.get_ovlp())
    inner = cm.ce_environment.molecule(d.shape[4][:8], oxygen_basis=sample.BASIS)
    d.seed = np.pad(
        cm.ce_environment._ionic_guess(d.gas, inner, sample.BASIS),
        ((0, m.nao - inner.nao),) * 2,
    )
    d.trial.with_df._cderi = d.host.with_df._cderi = shared.whiten(
        m, d.host.with_df.auxmol, lock
    )
    fit = perf_counter()
    d.op = ce_batch_gpu.Factors(d.host, d.frame, pool, lock=lock)
    d.env = bath.result()
    d.env.h, d.env.nuc = static.result()
    d.timing = dict(through_fit_s=fit - t, prepared_s=perf_counter() - t)
    print("prepared", d.timing, d.op.report, flush=True)


class _Request:
    """Keep each worker's DIIS private and rendezvous only at the scalar action."""

    def __init__(self, op, queue, i):
        self.c, self.off, self.parts, self.sc, self.pool = (
            op.c,
            op.off,
            op.parts,
            op.sc,
            op.pool,
        )
        self.queue, self.i = queue, i

    def scalar(self, dm, ne):
        answer = Future()
        self.queue.put((self.i, dm, ne, answer))
        return answer.result()


def joint(ops, action, *, batch=ce_batch_gpu.Factors.batch):
    """Drop converged workers from later rounds. Drain all workers on error."""
    queue = Queue()

    def launch(i):
        try:
            return action(i, _Request(ops[i], queue, i))
        finally:
            queue.put((i, None, None, None))

    widths = []
    with ThreadPoolExecutor(len(ops)) as workers:
        jobs = [workers.submit(launch, i) for i in range(len(ops))]
        active = set(range(len(ops)))
        while active:
            pending = {}
            for _ in range(len(active)):
                i, dm, ne, answer = queue.get()
                if answer is None:
                    active.remove(i)
                else:
                    pending[i] = dm, ne, answer
            if not pending:
                continue
            ids = sorted(pending)
            try:
                densities, counts, futures = zip(
                    *(pending[i] for i in ids), strict=True
                )
                if len(set(counts)) != 1:
                    raise ValueError("mixed SCF stages")
                values = batch([ops[i] for i in ids], densities, counts[0])
                if len(values) != len(ids):
                    raise ValueError("incomplete SCF batch")
            except BaseException as exc:
                for i in ids:
                    pending[i][2].set_exception(exc)
            else:
                widths.append(len(ids))
                for future, val in zip(futures, values, strict=True):
                    future.set_result(val)
    return [job.result() for job in jobs], widths


def finish(d, wall):
    s = d.host.get_ovlp()
    occ = d.free.mo_coeff[:, :93]
    left, sv, _ = np.linalg.svd(occ.T @ s @ d.fixed)
    z = occ @ left
    orth = np.linalg.norm(z[:, :40].T @ s @ z[:, 40:])
    if not (
        orth < 1e-10
        and sv[-1] ** 2 > 0.5
        and sv[0] < 1 + 1e-9
        and abs(d.cf["energy_Ha"] - d.jr["initial_Ha"]) < 1e-8
        and d.jr["energy_Ha"] <= d.cf["energy_Ha"]
        and d.gg["gradient_Ha"] < 1e-10
        and d.gr["gradient_Ha"] < 1e-10
    ):
        raise ArithmeticError("counterpoise or occupied-space failure")
    labels, x = cm.boundary(d.shape, d.outer)
    m = d.host.mol
    key = [m._basis, m._ecp, d.host.with_df.auxmol._basis]
    d.ground = dict(
        Al=labels.count("Al"),
        Y=labels.count("Y"),
        dipoles=len(d.env.points),
        geometry_sha256=hashlib.sha256(
            np.vstack([m.atom_coords(), x, d.env.points]).tobytes()
        ).hexdigest(),
        basis_sha256=hashlib.sha256(
            json.dumps(key, sort_keys=True).encode()
        ).hexdigest(),
        gas=d.gr,
        ghost=d.gg,
        clamped=d.cf,
        free=d.jr,
        field=d.op.report,
        wall_s=wall,
        timing=d.timing,
        ion=d.ion,
        nao=m.nao,
        naux=d.host.with_df.auxmol.nao,
        response=dict(
            min_cos2=float(sv[-1] ** 2),
            orthogonality=float(orth),
            outside_reference_electrons=float(2 * (40 - sv @ sv)),
            energy_Ha=d.jr["energy_Ha"] - d.cf["energy_Ha"],
        ),
    )
    del d.op


def solve(shapes):
    """Five geometry lanes and seven common CPU service threads, one CUDA device."""
    import torch

    if len(shapes) != 5 or torch.cuda.mem_get_info()[0] < 36 * 2**30:
        raise MemoryError("require one five-point stencil and 36 GiB free CUDA")
    start = perf_counter()
    data = list(map(systems, shapes))
    shared = Fixed(data[0].host.mol, data[0].host.with_df.auxmol, [0, *range(9, 17)])
    lock = Lock()
    timers = {}
    with ThreadPoolExecutor(7) as pool, ThreadPoolExecutor(5) as crew:
        jobs = [crew.submit(prepare, d, shared, lock, pool) for d in data]
        for j in jobs:
            j.result()
        ops = [d.op for d in data]

        def ghost(i, op):
            d = data[i]
            d.ghost, d.gg = cm.ce_quickfield.close(
                d.trial, cm.ce_oxygen._bare(d.gas, d.trial), op
            )

        def clamp(i, op):
            d = data[i]
            d.clamp, d.cf = cm.constrained(d.host, op, d.env, d.seed, d.fixed)

        def relax(i, op):
            d = data[i]
            d.free, d.jr = cm.constrained(
                d.host, op, d.env, d.clamp.make_rdm1(), d.fixed[:, :0]
            )

        for fn in (ghost, clamp, relax):
            before = perf_counter()
            _, widths = joint(ops, fn)
            timers[fn.__name__] = dict(
                widths=widths, wall_s=perf_counter() - before, load=os.getloadavg()[0]
            )
            print(fn.__name__, timers[fn.__name__], flush=True)
    for d in data:
        finish(d, perf_counter() - start)
    return data, dict(
        shared_shape=list(shared.raw.shape),
        saved_values=4 * shared.raw.size,
        factor_peak=torch.cuda.max_memory_reserved(),
        stages=timers,
    )
