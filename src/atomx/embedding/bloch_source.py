"""Bloch-phase contraction of translated one-electron transition-source rows."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def contract_bloch_source(
    coefficients: ArrayLike,
    k_fractional: ArrayLike,
    translations: ArrayLike,
    overlap_rows: ArrayLike,
) -> NDArray[np.complex128]:
    r"""Contract cell-translated AO transition rows with periodic Bloch kets.

    Parameters
    ----------
    coefficients
        Complex ket coefficients with shape ``(nk, nao, nstate)``.
    k_fractional
        Real fractional reciprocal coordinates with shape ``(nk, 3)``, wrapped
        into an equivalent first reciprocal cell with absolute coordinate at
        most one.
    translations
        Unique integer cell translations with shape ``(nimage, 3)``.
        Each component must have absolute value at most 2**20.
    overlap_rows
        Source rows ``<source|T|AO_R>`` with shape
        ``(nimage, nsource, nao)``. Contributions from distinct atoms in
        one translated cell must first be accumulated into that cell's row.
        Use the same AO order and Bloch gauge as the coefficient array.

    Returns
    -------
    numpy.ndarray
        Complex amplitudes with shape ``(nk, nstate, nsource)`` and the
        source's units for dimensionless coefficients.

    Notes
    -----
    Uses the explicit row convention
    ``sum_R exp(+2 pi i k.R) <source|T|AO_R> C(k)``. This is a linear
    contraction, not a Fourier transform of intensities. The caller owns the
    AO metric, Hamiltonian, radial operator, spin/angular recoupling and
    normalization. Coefficients are kets and are not conjugated here.
    No source truncation, phase fitting, orthogonalization or interpolation
    is performed. Repeated translations are rejected to prevent accidental
    double counting.

    Examples
    --------
    Equal rows in adjacent cells add at Gamma and cancel at half a
    reciprocal lattice vector:

    >>> k = [[0., 0., 0.], [.5, 0., 0.]]
    >>> cells = [[0, 0, 0], [1, 0, 0]]
    >>> c = np.ones((2, 1, 1))
    >>> amp = contract_bloch_source(c, k, cells, np.ones((2, 1, 1)))
    >>> np.testing.assert_allclose(amp[:, 0, 0], [2., 0.], atol=1.e-14)
    """
    c = np.asarray(coefficients)
    k = np.asarray(k_fractional)
    r = np.asarray(translations)
    d = np.asarray(overlap_rows)

    if (
        c.ndim != 3
        or not c.size
        or k.shape != (c.shape[0], 3)
        or r.ndim != 2
        or r.shape[1:] != (3,)
        or not len(r)
        or r.dtype.kind not in "iu"
        or d.ndim != 3
        or d.shape[0] != len(r)
        or d.shape[2] != c.shape[1]
        or not d.shape[1]
        or k.dtype.kind not in "fiu"
        or any(x.dtype.kind not in "fiuc" for x in (c, d))
        or not np.isfinite(c).all()
        or not np.isfinite(k).all()
        or not np.isfinite(d).all()
        or np.unique(r, axis=0).shape[0] != len(r)
    ):
        raise ValueError("invalid Bloch coefficients, translations, or source rows")

    # Convert before taking absolute values: abs(min_signed_int) overflows.
    k = k.astype(np.float64, copy=False)
    r = r.astype(np.float64, copy=False)
    if np.max(np.abs(k)) > 1.0 or np.max(np.abs(r)) > 2**20:
        raise ValueError(
            "fractional reciprocal coordinates must lie in [-1, 1] "
            "and translations in ±2**20"
        )
    phase = np.exp(2j * np.pi * ((k - np.rint(k)) @ r.T))
    operator = np.einsum("kr,rsa->ksa", phase, d, optimize=True)
    result = np.einsum("kam,ksa->kms", c, operator, optimize=True)
    if not np.isfinite(result).all():
        raise FloatingPointError("nonfinite Bloch transition source")
    return np.asarray(result, dtype=np.complex128)
