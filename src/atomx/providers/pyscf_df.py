"""Public PySCF molecular DF bridge for real, scalar Coulomb factors."""

from __future__ import annotations

import json
from hashlib import sha256

import numpy as np

from atomx.numerics.df import DFTensor


def _basis(mol):
    """Fingerprint actual ordered shells, not a basis nickname or molecule ID."""
    return {
        "cart": bool(mol.cart),
        "centers_bohr": mol.atom_coords(unit="Bohr").tolist(),
        "labels": mol.ao_labels(),
        "shells": [
            (
                int(mol.bas_atom(i)),
                int(mol.bas_angular(i)),
                int(mol.bas_kappa(i)),
                mol.bas_exp(i).tolist(),
                mol.bas_ctr_coeff(i).tolist(),
            )
            for i in range(mol.nbas)
        ],
    }


def from_pyscf_df(with_df, *, max_bytes: int, copy: bool = False) -> DFTensor:
    """Read a built molecular DF object through its public loop interface.

    max_bytes caps one returned packed tensor, not the cost of PySCF
    construction. The default borrows a pre-frozen in-core buffer. For a
    writable or disk-backed source choose copy=True to stream small
    blocks into independent storage. Retain the original basis and geometry
    throughout the read. Range separation and spinor factors are unsupported.
    """
    try:
        from pyscf import df
    except ImportError as exc:
        raise ImportError("from_pyscf_df requires the 'pyscf' extra") from exc

    if type(max_bytes) is not int or max_bytes <= 0 or type(copy) is not bool:
        raise ValueError("expected a positive integer byte limit and boolean copy")
    if type(with_df) is not df.DF:
        raise TypeError("expected a scalar molecular pyscf.df.DF object")
    mol, aux = with_df.mol, with_df.auxmol
    if aux is None:
        raise ValueError("build the PySCF DF object before importing its factors")
    if mol.omega != 0 or aux.omega != 0:
        raise ValueError("require full Coulomb interaction")
    if not np.array_equal(mol.atom_coords(), aux.atom_coords()):
        raise ValueError("mismatched AO and auxiliary centers")
    nao = int(mol.nao_nr())
    naux = int(with_df.get_naoaux())
    if naux < 1 or naux > aux.nao_nr():
        raise ValueError("invalid Coulomb metric rank")
    shape = (naux, nao * (nao + 1) // 2)
    if 8 * shape[0] * shape[1] > max_bytes:
        raise MemoryError("packed DF factors exceed max_bytes")
    if copy:
        packed = np.empty(shape)
        start = 0
        for block in with_df.loop(blksize=8):
            stop = start + len(block)
            if (
                block.dtype != np.float64
                or block.shape != (stop - start, shape[1])
                or stop > naux
            ):
                raise ValueError("invalid PySCF DF block")
            packed[start:stop] = block
            start = stop
        if start != naux:
            raise ValueError("incomplete PySCF DF factors")
        packed.flags.writeable = False
    else:
        (packed,) = with_df.loop(blksize=naux)
        if packed.shape != shape:
            raise ValueError("incomplete PySCF DF factors")
        if packed.flags.writeable:
            raise ValueError("need frozen resident PySCF factors or explicit copy=True")
    metadata = json.dumps([_basis(mol), _basis(aux)], sort_keys=True, allow_nan=False)
    key = sha256(metadata.encode("utf-8")).hexdigest()
    return DFTensor(packed, nao=nao, basis_id=key)
