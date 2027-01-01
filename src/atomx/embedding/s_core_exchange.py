"""Unmasked electron-hole exchange for a spherical s core and scalar Bloch states."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray


class SCoreExchange:
    """Apply a supplied exchange kernel without building a dense pair matrix.

    Use an orthonormal scalar (k, band) carrier, with explicit pair spins.
    overlaps[k, b, a] is <a|kb> in a volume convention where division by
    sqrt(cell_volume_bohr3) gives the dimensionless overlap. For already
    normalized projections use unit volume. Order a by increasing l from
    zero, m=-l,...,l, then radial index fastest. Supply one real symmetric
    radial_eV[l] per l, before the angular, volume and k quadrature factors.
    Signed effective tables are retained, not certified as bare Coulomb.
    Symmetrize only roundoff (32 float64 eps relative to the largest entry).

    For an s hole only multipole l survives in channel (l,m). The two
    angular vertices together give 1/(2l+1). With P[a,kb] the above
    normalized overlap times sqrt(k_weights[k]), the spatial action is
    P† diag_l(I_(2l+1) ⊗ radial_eV[l]/(2l+1)) P. The spin trace couples
    the two equal-spin slots with no extra singlet factor. No occupation
    masks, direct attraction, screening or photon factors are applied.
    """

    def __init__(
        self,
        overlaps: ArrayLike,
        radial_eV: Sequence[ArrayLike],
        k_weights: ArrayLike,
        *,
        cell_volume_bohr3: float,
    ) -> None:
        p, w, vol = map(np.asarray, (overlaps, k_weights, cell_volume_bohr3))
        if (p.ndim != 3 or not p.size or p.dtype.kind not in "fiuc"
                or not np.isfinite(p).all()):
            raise ValueError("expected finite (k, band, projector) overlaps")
        if (w.shape != (p.shape[0],) or w.dtype.kind not in "fiu"
                or not np.isfinite(w).all() or np.any(w <= 0)
                or not np.isclose(w.sum(dtype=float), 1., rtol=0., atol=2e-12)):
            raise ValueError("positive k weights must sum to one")
        if vol.ndim or vol.dtype.kind not in "fiu" or not np.isfinite(vol) or vol <= 0:
            raise ValueError("expected positive cell volume in bohr cubed")

        self._blocks = []
        end = 0
        for ell, table in enumerate(radial_eV):
            g = np.asarray(table)
            if (g.ndim != 2 or not g.size or g.shape[0] != g.shape[1]
                    or g.dtype.kind not in "fiu" or not np.isfinite(g).all()):
                raise ValueError("expected real symmetric radial matrices in eV")
            width = 2 * ell + 1
            start, end = end, end + width * len(g)
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                g = g.astype(float)
                # Compare each transpose pair at its own scale.  A tolerance
                # based on the largest table entry would silently accept a
                # non-Hermitian small channel whenever another radial channel
                # happened to be very large.
                pair_scale = np.maximum(np.abs(g), np.abs(g.T))
                tol = 32 * np.finfo(float).eps * pair_scale
                if np.any(np.abs(g - g.T) > tol):
                    raise ValueError("radial matrix must be symmetric")
                if not np.array_equal(g, g.T):
                    g = 0.5 * g + 0.5 * g.T
                self._blocks.append((slice(start, end), g / width / float(vol)))
        if end != p.shape[2]:
            raise ValueError("radial and angular blocks do not match projector count")

        with np.errstate(over="raise", invalid="raise", divide="raise"):
            scale = np.sqrt(w.astype(float))
            weighted = np.multiply(p, scale[:, None, None], dtype=np.complex128)
        self._p = weighted.reshape(-1, end).T
        self._adjoint = self._p.conj().T

    def apply(self, vector: ArrayLike) -> NDArray[np.complex128]:
        """Return K times one vector or a block of columns, in eV times input.

        Flatten rows in C order (k, band, initial spin, electron spin),
        both spins up first as in electric_s_core. Input coefficients live
        in the symmetrized k metric (ordinary Euclidean inner product).
        """
        x = np.asarray(vector)
        if (x.ndim not in (1, 2) or x.shape[0] != 4 * self._p.shape[1]
                or not x.size or x.dtype.kind not in "fiuc" or not np.isfinite(x).all()):
            raise ValueError("expected finite pair vector or block of columns")

        with np.errstate(over="raise", invalid="raise"):
            trace = np.add(x[::4], x[3::4], dtype=np.complex128)
            projected = self._p @ trace
            for section, block in self._blocks:
                view = projected[section].reshape(-1, len(block), x.shape[1] if x.ndim == 2 else 1)
                view[...] = block @ view
            image = self._adjoint @ projected
        if not np.isfinite(image).all():
            raise FloatingPointError("nonfinite exchange action")
        result = np.zeros(x.shape, dtype=np.complex128)
        result[::4] = result[3::4] = image
        return result
