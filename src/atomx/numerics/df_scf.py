"""Resident FP64 scalar density fitting in a complete real D2 basis.

Each geometry owns its own packed factors and orthogonal transformations.
The SCF driver retains its occupied constraint, bath and independent DIIS
history. This kernel applies J and K to the closed-shell density only.
"""

from __future__ import annotations

from contextlib import nullcontext

import numpy as np

from atomx.numerics.df import DFTensor


def _parts(labels, size):
    if not (
        labels.shape == (size,)
        and np.issubdtype(labels.dtype, np.integer)
        and np.array_equal(np.unique(labels), np.arange(4))
        and np.all(labels[1:] >= labels[:-1])
    ):
        raise ValueError("require four complete, ordered D2 sectors")
    edges = np.searchsorted(labels, np.arange(5))
    return tuple(
        slice(int(i), int(j)) for i, j in zip(edges[:-1], edges[1:], strict=True)
    )


def _real(a, n):
    return (
        isinstance(a, np.ndarray)
        and a.shape == (n, n)
        and a.dtype == np.float64
        and np.isfinite(a).all()
    )


class ScalarDF:
    """One geometry with auxiliary and orbital factors in matching D2 gauges.

    frame = (C, S @ C, labels) defines a complete orthonormal frame.
    rotation maps the whitened auxiliary index into aux_labels sectors.
    Columns of C and rows of rotation must be ordered by irrep. Device
    selection is explicit, with no precision change or CPU fallback.
    """

    def __init__(self, factors, frame, rotation, aux_labels, *, device, block=48):
        import torch

        if not isinstance(factors, DFTensor) or type(block) is not int or block < 1:
            raise ValueError("expected packed DF factors and positive auxiliary block")
        n, p = factors.nao, factors.naux
        c, sc, labels = frame
        if not (
            _real(c, n)
            and _real(sc, n)
            and _real(rotation, p)
            and np.linalg.norm(c.T @ sc - np.eye(n)) < 1e-9
        ):
            raise ValueError("invalid orthonormal frame or auxiliary rotation")
        self.parts = _parts(labels, n)
        aux = _parts(aux_labels, p)
        self.off = labels[:, None] != labels
        self.c, self.sc = c.copy(), sc.copy()
        self.basis_id = factors.basis_id
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("expected CPU or CUDA")
        self.stream = None
        if self.device.type == "cuda":
            self.stream = torch.cuda.Stream(device=self.device)
        dims = np.bincount(labels)
        sizes = np.bincount(aux_labels)
        self.factor_bytes = 8 * sum(
            int(i * sizes[a ^ b] * j)
            for a, i in enumerate(dims)
            for b, j in enumerate(dims)
        )
        self.estimate_bytes = (
            factors.nbytes
            + self.factor_bytes
            + 8 * (4 * p**2 + (7 * block + 10) * n**2)
        )
        if self.stream is not None:
            free = torch.cuda.mem_get_info(self.device)[0]
            usable = (
                free
                + torch.cuda.memory_reserved(self.device)
                - torch.cuda.memory_allocated(self.device)
            )
            if self.estimate_bytes > usable - 2 * 2**30:
                raise MemoryError("insufficient GPU memory to rotate DF factors")
        # Keep construction on the default stream so a subsequent geometry
        # can reuse the packed and intermediate allocations.
        coeff = torch.tensor(c, device=self.device)
        self.device = coeff.device
        self._sc = torch.tensor(sc, device=self.device)
        t = torch.tensor(rotation, device=self.device)
        self.rotation_error = torch.linalg.vector_norm(
            t.T @ t - torch.eye(p, device=self.device, dtype=t.dtype)
        ).item()
        if not self.rotation_error < 1e-8:
            raise ValueError("nonorthogonal auxiliary rotation")
        packed = torch.tensor(factors.packed, device=self.device)
        self._blocks = {
            (a, b): packed.new_empty((int(i), int(sizes[a ^ b]), int(j)))
            for a, i in enumerate(dims)
            for b, j in enumerate(dims)
        }
        i = torch.arange(n, device=self.device)
        row = torch.maximum(i[:, None], i)
        pairs = (row * (row + 1) // 2 + torch.minimum(i[:, None], i)).ravel()
        leak = packed.new_zeros(())
        mask = labels[:, None] ^ labels
        for k, section in enumerate(aux):
            # All independent forbidden entries enter the leakage test.
            index = torch.tensor(np.flatnonzero(np.tril(mask != k)), device=self.device)
            for start in range(section.start, section.stop, block):
                end = min(start + block, section.stop)
                dest = slice(start - section.start, end - section.start)
                raw = (t[start:end] @ packed).index_select(1, pairs).view(-1, n, n)
                rotated = coeff.T @ (raw @ coeff)
                leak += rotated.flatten(1).index_select(1, index).square().sum()
                for a, ia in enumerate(self.parts):
                    b = a ^ k
                    if b > a:
                        continue
                    sub = rotated[:, ia, self.parts[b]].transpose(0, 1)
                    self._blocks[a, b][:, dest] = sub
                    if b != a:
                        self._blocks[b, a][:, dest] = sub.transpose(0, 2)
                del raw, rotated, sub
        self.df_forbidden = leak.sqrt().item()
        if not self.df_forbidden < 1e-8:
            raise ArithmeticError(f"D2 leakage {self.df_forbidden}")
        if self.stream is not None:
            self.stream.wait_stream(torch.cuda.current_stream(self.device))

    def _projectors(self, dm, ne):
        """Resolve the exact occupied rank in each sector in its native metric."""
        if not _real(dm, len(self.c)) or not np.allclose(dm, dm.T, atol=1e-10, rtol=0):
            raise ValueError("require real symmetric FP64 density")
        d = 0.5 * (self.sc.T @ dm @ self.sc)
        if not np.linalg.norm(d[self.off]) < 1e-9:
            raise ValueError("density breaks D2")
        occ = []
        for sl in self.parts:
            e, v = np.linalg.eigh(d[sl, sl])
            if not np.max(abs(e - (e > 0.5))) < 1e-9:
                raise ValueError("non-idempotent closed-shell density")
            occ.append(np.ascontiguousarray(v[:, e > 0.5]))
        if (
            not isinstance(ne, (int, np.integer))
            or 2 * sum(o.shape[1] for o in occ) != ne
        ):
            raise ValueError("changed electron count")
        return d, occ

    def _apply(self, density, occ):
        import torch

        d = torch.tensor(density, device=self.device)
        occupied = [torch.tensor(o, device=self.device) for o in occ]
        rho = sum(
            (self._blocks[a, a] * d[sl, sl][:, None, :]).sum((0, 2))
            for a, sl in enumerate(self.parts)
        )
        out = torch.zeros_like(d)
        for a, sl in enumerate(self.parts):
            v = (self._blocks[a, a] * rho[None, :, None]).sum(1).mul_(2)
            for b, o in enumerate(occupied):
                if o.shape[1]:
                    f = self._blocks[a, b]
                    y = (f.flatten(0, 1) @ o).reshape(len(v), -1)
                    v.addmm_(y, y.T, alpha=-1)
            out[sl, sl] = v
        v = self._sc @ out @ self._sc.T
        return (v + v.T) * 0.5

    @staticmethod
    def batch(ops, densities, ne):
        """Apply J - K/2 concurrently in input order, one stream per geometry.

        Each density includes both spins (ne electrons). Site counts,
        occupied irreps and metric gauges may differ. No DIIS history,
        density, resident factor or electron count is inferred by position.
        """
        import torch

        pending = []
        for op, dm in zip(ops, densities, strict=True):
            d, occ = op._projectors(dm, ne)
            stream = op.stream
            with torch.cuda.stream(stream) if stream is not None else nullcontext():
                pending.append((stream, op._apply(d, occ)))
        if not pending:
            raise ValueError("empty DF batch")
        result = []
        for stream, v in pending:
            if stream is not None:
                stream.synchronize()
            result.append(v.cpu().numpy())
        return result

    def scalar(self, dm, ne):
        """Single-geometry call for a full idempotent RHF density."""
        return self.batch([self], [dm], ne)[0]
