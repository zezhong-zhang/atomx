"""Matched finite-frequency optical probes of He-like Feshbach transitions."""

from dataclasses import dataclass

import numpy as np
from scipy import linalg as la

from atomx.methods import dyson_spinor as ds
from atomx.methods.pair_dyson import Transition

__all__ = ["PairResponse"]


class _OpticalResponse:
    """Scalar optical contractions for either representation of the same fold."""

    def dipole_resolvent(self, z):
        """Return dᵀ(z−H)⁻¹d, H measured from the even ground state in Ha.

        For the real E1 source both vertices are evaluated at the same z.
        Their analytic transpose retains the P/Q interference. The separate
        propagation between two Q sources enters exactly once.
        """
        z = ds._retarded(z)
        try:
            inverse, vertex, background = self.fold(z)
            amplitude = la.solve(inverse, vertex, assume_a="sym")
        except la.LinAlgError as error:
            raise ValueError("frequency on a full or auxiliary pole") from error
        projected = vertex @ amplitude
        total = projected + background
        # Near a Q pole two individually divergent terms may cancel. For
        # Im z > 0, -Im F = Im z ||(z-H)^(-1)d||². Reject loss of sign or
        # loss of half the working digits in that sum, without adding a width.
        scale = abs(projected.imag) + abs(background.imag)
        if not np.isfinite(total) or (
            z.imag > 0 and -total.imag < np.sqrt(np.finfo(float).eps) * scale
        ):
            raise ArithmeticError(
                "unresolved causal dipole response near an auxiliary pole"
            )
        return total

    def alpha(self, z):
        """Isotropic retarded length-gauge dipole polarizability in atomic units.

        z is a scalar photon energy in Hartree in the closed upper half plane.
        Keep real arguments away from poles of both H and H_QQ. No numerical
        width is introduced. Both time orders use the full correlated source.
        """
        z = ds._retarded(z)
        forward = self.dipole_resolvent(z)
        # For real H,d, F(-z) = conj(F(-conj(z))). On the imaginary axis
        # both retarded evaluations use the same argument.
        mirror = forward if z.real == 0 else self.dipole_resolvent(-z.conjugate())
        return -(forward + mirror.conjugate()) / 3


@dataclass(frozen=True)
class _PreparedResponse(_OpticalResponse):
    """Spectral representation of Q, local to one H, partition and source."""

    h_pp: np.ndarray
    source_p: np.ndarray
    auxiliary: ds.Block

    def fold(self, z):
        """Same inverse, vertex and background as Transition.fold."""
        z = ds._retarded(z)
        kernel = self.auxiliary.fold(z)
        inverse = z * np.eye(len(self.source_p)) - self.h_pp - kernel[:-1, :-1]
        return inverse, self.source_p + kernel[:-1, -1], kernel[-1, -1]


def _owned(array):
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


@dataclass(frozen=True)
class PairResponse(_OpticalResponse):
    """Use a solved real Transition without changing its H or optical source.

    The direct route borrows the transition. Keep its arrays fixed when in
    use. For a frequency sweep, prepare_response owns a separate immutable
    representation with all Q poles retained.
    """

    transition: Transition

    def __post_init__(self):
        if not isinstance(self.transition, Transition):
            raise TypeError("pair response requires a pair_dyson.Transition")

    def _partition(self):
        p = self.transition.primary
        h, source = self.transition.h, self.transition.source
        if (
            p.dtype.kind != "b"
            or p.ndim != 1
            or not p.any()
            or p.all()
            or source.shape != p.shape
            or h.shape != (p.size, p.size)
            or any(
                a.dtype != np.float64 or not np.isfinite(a).all() for a in (h, source)
            )
            or not np.allclose(h, h.T, atol=1e-10, rtol=1e-12)
        ):
            raise ValueError(
                "real symmetric float64 pair H, float64 E1 source and a proper P/Q partition required"
            )
        return p, ~p

    def fold(self, z):
        """Return the original inverse, dressed dipole and direct Q background."""
        self._partition()
        return self.transition.fold(z)

    def prepare_response(self, *, max_bytes=2**31):
        """Prepare repeated fold, dipole_resolvent and alpha calls at fixed H,d.

        Diagonalize the complete Q block once. The last row of each signed
        pole column is the Q dipole, so a single shared fold gives the
        self-energy, source correction and direct background. All Q poles
        remain, including modes dark in the primary space. The snapshot owns
        the projected arrays and does not follow later input changes.

        max_bytes bounds the estimated dense preparation payload including
        copies and eigensolver scratch, excluding input H and process RSS.
        """
        if type(max_bytes) is not int or max_bytes < 1:
            raise ValueError("positive integer response byte budget required")
        n = self.transition.primary.size
        # Full-size upper estimate for the Q eigensystem, temporary basis
        # transform, owned copies and divide-and-conquer workspace.
        estimate = 8 * (8 * n**2 + 16 * n)
        if estimate > max_bytes:
            raise MemoryError(
                f"response preparation estimate {estimate} exceeds {max_bytes}"
            )
        p, q = self._partition()
        h, source = self.transition.h, self.transition.source
        poles, vectors = la.eigh(h[np.ix_(q, q)], lower=False, driver="evd")
        rows = np.vstack((h[np.ix_(p, q)], source[q]))
        auxiliary = ds.Block(_owned(poles), _owned(rows @ vectors))
        return _PreparedResponse(_owned(h[np.ix_(p, p)]), _owned(source[p]), auxiliary)
