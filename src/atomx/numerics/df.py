"""Real molecular density-fitting factors in the AO basis (atomic units).

Each row is a whitened three-index integral B[P,i,j] in sqrt(Hartree),
packed as (0,0), (1,0), (1,1), ... without off-diagonal multiplicities.
The fitted Coulomb matrix is B.T @ B in pair coordinates. No second metric
inverse, occupation factor or AO overlap belongs in a J/K contraction.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from hashlib import sha256

import numpy as np


@dataclass(frozen=True, slots=True, eq=False)
class DFTensor:
    """Borrow an immutable packed tensor without a second factor allocation.

    The owner must keep the backing storage frozen for the entire lifetime of
    this object. Supply the identity of the ordered AO and auxiliary spaces
    (including geometry, normalization and integrals) as basis_id.
    The sha256 property additionally identifies the numerical factoring and
    auxiliary gauge. It does not identify an SCF state or one-electron model.
    """

    packed: np.ndarray = field(repr=False)
    nao: int = field(kw_only=True)
    basis_id: str = field(kw_only=True)

    def __post_init__(self) -> None:
        if type(self.nao) is not int or self.nao <= 0:
            raise ValueError("nao must be a positive integer")
        if not isinstance(self.basis_id, str) or not self.basis_id.strip():
            raise ValueError("missing ordered basis identity")
        b = self.packed
        if (
            not isinstance(b, np.ndarray)
            or b.dtype != np.float64
            or b.ndim != 2
            or b.shape[0] == 0
            or b.shape[1] != self.nao * (self.nao + 1) // 2
            or not b.flags.c_contiguous
        ):
            raise ValueError("expected C-contiguous float64 (naux, nao*(nao+1)/2)")
        owner = b
        while isinstance(owner, np.ndarray):
            if owner.flags.writeable:
                raise ValueError("packed factors and owner must be read-only")
            owner = owner.base
        object.__setattr__(self, "packed", np.asarray(b).view())
        for _, block in self.blocks():
            if not np.isfinite(block).all():
                raise ValueError("non-finite DF factors")

    @property
    def naux(self) -> int:
        """Actual rank after Coulomb metric factorization."""
        return self.packed.shape[0]

    @property
    def nbytes(self) -> int:
        return self.packed.nbytes

    @property
    def sha256(self) -> str:
        """Hash on demand, streaming the packed bytes without a full copy."""
        key = (
            f"df-s2ij-v1:{self.packed.dtype.str}:{self.nao}:{self.naux}:{self.basis_id}"
        )
        h = sha256(key.encode("utf-8"))
        h.update(self.packed)
        return h.hexdigest()

    def blocks(self, block_size: int = 8) -> Iterator[tuple[slice, np.ndarray]]:
        """Yield auxiliary slices and the corresponding read-only packed views."""
        if type(block_size) is not int or block_size < 1:
            raise ValueError("block_size must be a positive integer")
        for start in range(0, self.naux, block_size):
            sl = slice(start, min(start + block_size, self.naux))
            yield sl, self.packed[sl]

    def jk(
        self, dm: np.ndarray, *, block_size: int = 8
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply J and K to one density or a batch with final axes (nao,nao).

        Real or complex double precision D need not be Hermitian. For every
        auxiliary row, accumulate tr(B D) B and B D B respectively. Keeping
        the two orientations distinct matters for the forward and backward
        amplitudes of a response. Temporary storage scales with block_size
        times the size of the batch. No four-index tensor is materialized.
        """
        d = np.asarray(dm)
        n = self.nao
        if (
            d.dtype not in (np.float64, np.complex128)
            or d.shape[-2:] != (n, n)
            or d.size == 0
            or not np.isfinite(d).all()
        ):
            raise ValueError(
                "expected finite float64 or complex128 AO density matrices"
            )
        batch = d.reshape(-1, n, n)
        direct = np.zeros((len(batch), n * n), dtype=d.dtype)
        exchange = np.zeros(batch.shape, dtype=d.dtype)
        i = np.arange(n)
        row = np.maximum(i[:, None], i)
        pairs = row * (row + 1) // 2 + np.minimum(i[:, None], i)
        for _, block in self.blocks(block_size):
            b = np.take(block, pairs, axis=1)
            flat = b.reshape(len(block), -1)
            direct += (batch.reshape(len(batch), -1) @ flat.T) @ flat
            exchange += (b @ batch[:, None] @ b).sum(axis=1)
        return direct.reshape(d.shape), exchange.reshape(d.shape)
