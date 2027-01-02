"""Complex multichannel Schur response of a finite ligand-hole Hamiltonian."""

from dataclasses import dataclass, field

import numpy as np
from scipy import linalg

from atomx.embedding.core_spectra import _readonly
from atomx.embedding.projected_dyson import _adj

__all__ = ["LigandResponse"]


def _matrix(value, name):
    a = np.asarray(value)
    if a.ndim != 2 or not a.size or a.dtype.kind not in "iufc":
        raise ValueError(f"{name} requires a nonempty numeric matrix")
    return a


def _admit(elements, max_bytes):
    estimate = 16 * elements  # complex128 equivalents
    if estimate > max_bytes:
        raise MemoryError(
            f"ligand response estimate {estimate} exceeds {max_bytes} bytes"
        )


@dataclass(frozen=True, init=False, eq=False)
class LigandResponse:
    """Prepare a dense Hermitian H with an ordered retained subspace P.

    Q consists of every remaining row. Diagonalize its complete block once
    and own the complex couplings and basis transformation. All sources are
    finite matrices of columns in the original orthonormal basis. Calls read
    them without retaining them or changing their phases. H and z use the
    same energy unit and reference. No polarization or intensity average,
    line shape, thermal weighting or energy shift is applied.

    max_bytes admits estimated dense preparation and per-call array storage,
    including the prepared arrays, excluding caller inputs and process RSS.
    """

    retained: np.ndarray
    max_bytes: int
    _q: np.ndarray = field(repr=False)
    _hpp: np.ndarray = field(repr=False)
    _poles: np.ndarray = field(repr=False)
    _project: np.ndarray = field(repr=False)
    _coupling: np.ndarray = field(repr=False)
    _coupling_h: np.ndarray = field(repr=False)

    def __init__(self, H, retained, *, max_bytes=2**31):
        if (
            isinstance(max_bytes, bool)
            or not isinstance(max_bytes, (int, np.integer))
            or max_bytes < 1
        ):
            raise ValueError("positive integer byte budget required")
        h = _matrix(H, "H")
        n = len(h)
        if h.shape != (n, n):
            raise ValueError("H must be square")
        # Allow dense eigensolver copies, divide-and-conquer workspace,
        # complete Q rotation, projected coupling and immutable copies.
        _admit(8 * n * n + 16 * n, int(max_bytes))
        p = np.asarray(retained)
        if (
            p.ndim != 1
            or not 0 < p.size <= n
            or p.dtype.kind not in "iu"
            or any(isinstance(i, (bool, np.bool_)) for i in retained)
            or np.any(p < 0)
            or np.any(p >= n)
            or np.unique(p).size != p.size
        ):
            raise ValueError("retained requires distinct in-range integer row indices")
        p = p.astype(np.intp)
        q = np.setdiff1d(np.arange(n), p, assume_unique=True)
        h = np.asarray(h, dtype=np.complex128)
        if not np.isfinite(h).all() or not np.allclose(
            h, _adj(h), rtol=1e-12, atol=1e-12
        ):
            raise ValueError("H must be finite Hermitian")
        if q.size:
            poles, u = linalg.eigh(h[np.ix_(q, q)], driver="evd")
        else:
            poles, u = np.empty(0), np.empty((0, 0), dtype=complex)
        coupling = h[np.ix_(p, q)] @ u
        values = dict(
            retained=p,
            _q=q,
            _hpp=h[np.ix_(p, p)],
            _poles=poles,
            _project=_adj(u),
            _coupling=coupling,
            _coupling_h=_adj(coupling),
        )
        for name, value in values.items():
            object.__setattr__(self, name, _readonly(value))
        object.__setattr__(self, "max_bytes", int(max_bytes))

    def _fold(self, z, incoming, outgoing):
        z = np.asarray(z)
        if z.ndim or z.dtype.kind != "c" or not np.isfinite(z) or z.imag <= 0:
            raise ValueError("z must be a finite scalar with positive imaginary part")
        z = complex(z)
        p, q = self.retained, self._q
        n = len(p) + len(q)
        a, b = _matrix(incoming, "incoming"), _matrix(outgoing, "outgoing")
        if a.shape[0] != n or b.shape[0] != n:
            raise ValueError("source rows must match H")
        ni, no = a.shape[1], b.shape[1]
        # Owned basis and couplings, P solve, channel projections, outputs.
        _admit(
            2 * n * n + 6 * len(p) ** 2 + 16 * n + 6 * n * (ni + no) + 4 * ni * no,
            self.max_bytes,
        )
        a, b = np.asarray(a, dtype=complex), np.asarray(b, dtype=complex)
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("finite optical sources required")
        ap = a[p]
        aq = self._project @ a[q]
        bq = aq if a is b else self._project @ b[q]
        # Conjugate bra coefficients, never the retarded denominator.
        delta = z - self._poles
        dressed = self._coupling / delta
        bra = _adj(bq) / delta
        m = z * np.eye(len(p)) - self._hpp - dressed @ self._coupling_h
        right = ap + dressed @ aq
        left = _adj(b[p]) + bra @ self._coupling_h
        background = bra @ aq
        terms = m, right, left, background
        if not all(np.isfinite(t).all() for t in terms):
            raise ArithmeticError("nonfinite ligand response terms")
        return terms, (z, ap, aq, delta)

    def fold(self, z, incoming, outgoing):
        """Return (M, right, left, background) at Im z > 0.

        For incoming A, outgoing B, R=(z-H_QQ)⁻¹, the vertices are
        A_P + H_PQ R A_Q and B_P† + B_Q† R H_QP. The direct Q term
        B_Q† R A_Q includes modes with no coupling to P.
        """
        return self._fold(z, incoming, outgoing)[0]

    def response(self, z, incoming, outgoing):
        """Return B†(z-H)⁻¹A, indexed by outgoing and incoming channels.

        Reject a lifted P-row residual above 1e−10 times the norm of the
        corresponding incident column. This is a numerical check on the
        eliminated system, not a forward error bound near poles.
        """
        (m, right, left, background), (z, ap, aq, delta) = self._fold(
            z, incoming, outgoing
        )
        xp = linalg.solve(m, right, assume_a="gen")
        # Near a Q pole divergent terms can cancel. Test the lifted solution
        # against the original P rows, independently for every incident column.
        xq = (aq + self._coupling_h @ xp) / delta[:, None]
        residual = z * xp - self._hpp @ xp - self._coupling @ xq - ap
        scale = np.hypot(linalg.norm(ap, axis=0), linalg.norm(aq, axis=0))
        result = left @ xp + background
        if (
            not np.isfinite(result).all()
            or not np.isfinite(residual).all()
            or np.any(linalg.norm(residual, axis=0) > 1e-10 * scale)
        ):
            raise ArithmeticError("unresolved ligand response or lifted residual")
        return result
