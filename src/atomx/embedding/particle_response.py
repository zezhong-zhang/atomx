"""Retarded propagation with a single particle in shifted spectator sectors."""

from dataclasses import dataclass, field

import numpy as np
from scipy import sparse

from atomx.embedding.core_spectra import _readonly
from atomx.embedding.ligand_response import _matrix
from atomx.embedding.projected_dyson import _adj

__all__ = ["ParticleResponse"]


def _admit(elements, limit):
    estimate = 16 * elements  # complex128 equivalents, including work arrays
    if estimate > limit:
        raise MemoryError(
            f"particle response estimate {estimate} exceeds {limit} bytes"
        )


def _reference(h, p, sites, n):
    """Validate Q without constructing a dense Q matrix or Kronecker sum."""
    eps = np.finfo(float).eps
    for i, shift in enumerate(sites):
        start = p + i * n
        row = h[start : start + n, p:]
        # No tolerance here. Even a tiny coupling changes the sector graph.
        if np.any(row.indices < i * n) or np.any(row.indices >= (i + 1) * n):
            raise ValueError("particle sectors are coupled, expected shifted copies")
        block = row[:, i * n : (i + 1) * n]
        diag = block.diagonal().real
        block.setdiag(0)
        block.eliminate_zeros()
        if not i:
            ref = block
            first = diag
            continue
        # Independent determinant assembly changes summation order. Allow
        # roundoff on the *off-diagonal* scale (never scale by a core energy)
        # and the longer diagonal sums separately. NiO needs up to 17 eps
        # on the diagonal. Both bounds retain the original 1e-11 ceiling.
        off_error = np.max(abs((block - ref).data), initial=0.0)
        off_scale = np.max(abs(ref.data), initial=0.0)
        diag_error = abs((diag - first) - (shift - sites[0]))
        diag_scale = np.maximum(np.maximum(abs(diag), abs(first)), max(shift, sites[0]))
        if off_error > min(1e-11, 8 * eps * off_scale) or np.any(
            diag_error > np.minimum(1e-11, 32 * eps * diag_scale)
        ):
            raise ValueError("particle sectors are not shifted copies")
    ref.setdiag(first - sites[0])
    return ref.toarray()


@dataclass(frozen=True, init=False, eq=False, slots=True)
class ParticleResponse:
    """Prepare sparse Hermitian H in an orthonormal [P, Q₁, …, Qₘ] basis.

    P occupies the first keep rows. Every Q block has the same ordered basis
    and Hamiltonian plus its positive particle energy from sites. No direct
    coupling between different Q blocks is allowed. Retain all eigenmodes
    of one copy, all P-Q couplings and the original sparse H for validation.
    Use the same energy unit and reference for H, sites and z.

    max_bytes caps estimated array storage during preparation and each call,
    including sparse copies, dense eigensolver and solve workspace. Excludes
    caller buffers, process overhead and concurrent calls.
    """

    keep: int
    sites: np.ndarray
    max_bytes: int
    _csr: tuple = field(repr=False)
    _hp: np.ndarray = field(repr=False)
    _hop: np.ndarray = field(repr=False)
    _u: np.ndarray = field(repr=False)
    _poles: np.ndarray = field(repr=False)

    def __init__(self, h, keep, sites, max_bytes=2**31):
        if not (
            sparse.issparse(h)
            and h.ndim == 2
            and h.shape[0] == h.shape[1]
            and h.dtype.kind in "iufc"
        ):
            raise ValueError("square numeric sparse H required")
        size = int(h.shape[0])
        for key, value in (("keep", keep), ("max_bytes", max_bytes)):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, np.integer))
                or value < 1
            ):
                raise ValueError(f"positive integer {key} required")
        p = int(keep)
        q = size - p
        sites = np.asarray(sites)
        if (
            sites.ndim != 1
            or sites.dtype.kind not in "iuf"
            or not 0 < sites.size <= q
            or q % sites.size
        ):
            raise ValueError("incompatible empty orbitals or retained size")
        n = q // len(sites)
        # CSR conversion, canonicalization and validation, one dense reference
        # with divide-and-conquer workspace, hop assembly and immutable copies.
        _admit(
            12 * int(h.nnz) + 24 * size + 12 * n * n + 6 * p * q + 6 * p * p,
            int(max_bytes),
        )
        sites = np.asarray(sites, dtype=float)
        if not np.all(np.isfinite(sites)) or np.any(sites <= 0):
            raise ValueError("expected finite positive empty orbitals")
        h = sparse.csr_matrix(h, dtype=np.complex128, copy=True)
        h.sum_duplicates()
        h.eliminate_zeros()
        if not np.isfinite(h.data).all() or (h - h.conj().T).nnz:
            raise ValueError("finite Hermitian H required")
        ref = _reference(h, p, sites, n)
        e, u = np.linalg.eigh(ref)
        poles = (sites[:, None] + e).ravel()
        hop = np.hstack(
            [h[:p, p + i * n : p + (i + 1) * n] @ u for i in range(len(sites))]
        )
        if not all(np.isfinite(x).all() for x in (u, poles, hop)):
            raise ArithmeticError("nonfinite particle representation")
        object.__setattr__(self, "keep", p)
        object.__setattr__(self, "max_bytes", int(max_bytes))
        object.__setattr__(
            self, "_csr", tuple(_readonly(x) for x in (h.data, h.indices, h.indptr))
        )
        for key, value in (
            ("sites", sites),
            ("_hp", h[:p, :p].toarray()),
            ("_hop", hop),
            ("_u", u),
            ("_poles", poles),
        ):
            object.__setattr__(self, key, _readonly(value))

    def __call__(self, z, a):
        """Return (psi, background, max absolute residual) for source columns a.

        psi = (z-H)⁻¹ a. The direct background is [0, (z-H_QQ)⁻¹ a_Q],
        already included in psi. Apply each outgoing bra to psi exactly once.
        At Im z > 0 check the lifted equation in every column, with absolute
        tolerance 1e-9 and relative tolerance 1e-9 for small sources.
        """
        z = np.asarray(z)
        if z.ndim or z.dtype.kind != "c" or not np.isfinite(z) or z.imag <= 0:
            raise ValueError("finite scalar retarded propagator required")
        z = complex(z)
        p, q = self.keep, len(self._poles)
        size = p + q
        a = _matrix(a, "incoming")
        if a.shape[0] != size:
            raise ValueError("source rows must match H")
        n = len(self._u)
        _admit(
            4 * len(self._csr[0])
            + 16 * size
            + 3 * n * n
            + 5 * p * q
            + 8 * p * p
            + 14 * size * a.shape[1],
            self.max_bytes,
        )
        a = np.asarray(a, dtype=np.complex128)
        if not np.isfinite(a).all():
            raise ValueError("finite sources required")

        def rotate(b, rot):
            return (rot @ b.reshape(len(self.sites), n, -1)).reshape(b.shape)

        aq = rotate(a[p:], _adj(self._u))
        r = 1 / (z - self._poles[:, None])
        hop = self._hop
        m = z * np.eye(p) - self._hp - (hop * r.T) @ _adj(hop)
        xp = np.linalg.solve(m, a[:p] + hop @ (r * aq))
        bg = rotate(r * aq, self._u)
        xq = bg + rotate(r * (_adj(hop) @ xp), self._u)
        psi = np.vstack((xp, xq))
        h = sparse.csr_matrix(self._csr, shape=(size, size), copy=False)
        errors = np.max(abs(z * psi - h @ psi - a), axis=0)
        scale = np.max(abs(a), axis=0)
        if (
            not np.isfinite(errors).all()
            or not np.isfinite(bg).all()
            or np.any(errors >= 1e-9)
            or np.any(errors > 1e-9 * scale)
        ):
            raise ArithmeticError("bad lifted residual in particle response")
        return psi, np.vstack((np.zeros_like(xp), bg)), float(np.max(errors))
