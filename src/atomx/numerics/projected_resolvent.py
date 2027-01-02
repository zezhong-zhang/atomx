"""Shared-source Krylov projection of a Hermitian retarded resolvent."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.sparse import issparse
from scipy.sparse.linalg import aslinearoperator


@dataclass(frozen=True)
class ProjectedResolvent:
    """Source-space response and numerical evidence for a Krylov projection.

    ``response[e]`` is ``B† (z[e] I - H)⁻¹ B`` in the supplied source order.
    ``error_bound[e]`` bounds its spectral-norm error for an explicit matrix
    when the retarded imaginary part exceeds its measured anti-Hermitian
    defect bound. For matrix-free operators it remains conditional on
    Hermiticity, which finite probes cannot certify. ``residual_norm`` is the
    2-norm of the original shifted-system residual for the projected solution.
    """

    energies: NDArray[np.complex128]
    response: NDArray[np.complex128]
    residual_norm: NDArray[np.float64]
    error_bound: NDArray[np.float64]
    source_rank: int
    projected_dimension: int
    hermiticity_error: float
    hermiticity_defect_bound: float | None
    hermiticity_certified: bool
    rigorous_error_bound: bool
    estimated_peak_bytes: int


def _positive_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _frob(values: NDArray) -> float:
    return float(np.linalg.norm(values.ravel()))


def _explicit_hermiticity(operator: object) -> tuple[float, float | None, bool]:
    if isinstance(operator, np.ndarray):
        matrix = np.asarray(operator)
        delta = matrix - matrix.conj().T
        scale = max(_frob(matrix), np.finfo(float).tiny)
        return _frob(delta) / scale, 0.5 * _frob(delta), True
    if issparse(operator):
        delta = operator - operator.conj().T
        scale = max(_frob(operator.data), np.finfo(float).tiny)
        return _frob(delta.data) / scale, 0.5 * _frob(delta.data), True
    return 0.0, None, False


def projected_resolvent(
    operator: object,
    sources: ArrayLike,
    energies: ArrayLike,
    *,
    max_dimension: int,
    rank_tolerance: float | None = None,
    hermiticity_tolerance: float = 1e-11,
    max_memory_bytes: int | None = None,
) -> ProjectedResolvent:
    r"""Evaluate several coherent sources through one block-Krylov subspace.

    Parameters
    ----------
    operator
        Explicit dense/sparse Hermitian matrix, or a square SciPy
        ``LinearOperator`` with both forward and adjoint actions. Matrix-free
        Hermiticity is checked on deterministic random probes and on the
        generated subspace; those checks are not a proof of global Hermiticity.
    sources
        Complex-capable columns ``B`` with shape ``(dimension, nsource)``.
        Dependent channels are retained in the returned matrix response.
    energies
        One-dimensional retarded energies ``z`` in the same unit and energy
        reference as H, with strictly positive imaginary parts. A common H and
        Krylov space are reused across all entries.
    max_dimension
        Hard upper bound on stored Krylov vectors. At least the numerical rank
        of B is required. The estimate is checked before allocating the basis.
    rank_tolerance
        Relative cutoff used only to detect numerically new Krylov directions.
        Omitted directions remain in the reported shifted-system residual and
        therefore in the conditional error bound.
    max_memory_bytes
        Optional preflight limit for a conservative basis, image, projected
        matrix and work-array estimate.

    The returned response is the full complex source-space matrix, preserving
    interference and off-diagonal channels. For an explicit matrix, the error
    bound uses ``||A⁻¹||₂ <= 1 / (Im(z) - delta_H)`` when ``Im(z) > delta_H``.
    Here ``delta_H`` is a Frobenius-norm upper bound on
    ``||(H-H†)/2||₂``. For a matrix-free operator the bound uses ``1/Im(z)``
    and remains conditional on Hermiticity because finite probes cannot
    certify it.

    This is a numerical engine only: it constructs no crystal, transition
    source, metric, electron-hole kernel, self-energy or continuum model.
    """
    raw = operator
    if (isinstance(raw, np.ndarray) or issparse(raw)) and (
        raw.ndim != 2 or raw.shape[0] != raw.shape[1]
    ):
        raise ValueError("expected a square Hermitian operator")

    try:
        h = aslinearoperator(raw)
    except (TypeError, ValueError) as error:
        raise ValueError("expected a square matrix or LinearOperator") from error
    if h.shape[0] != h.shape[1] or h.shape[0] < 1:
        raise ValueError("expected a nonempty square Hermitian operator")
    n = h.shape[0]
    dimension = _positive_integer(max_dimension, "max_dimension")
    if dimension > n:
        raise ValueError("max_dimension cannot exceed operator dimension")
    if (
        isinstance(hermiticity_tolerance, bool)
        or not isinstance(hermiticity_tolerance, (int, float, np.integer, np.floating))
        or not np.isfinite(hermiticity_tolerance)
        or not 0 < hermiticity_tolerance <= 1e-6
    ):
        raise ValueError("hermiticity_tolerance must be finite and in (0, 1e-6]")
    if rank_tolerance is not None and (
        isinstance(rank_tolerance, bool)
        or not isinstance(rank_tolerance, (int, float, np.integer, np.floating))
        or not np.isfinite(rank_tolerance)
        or not 0 <= rank_tolerance < 1
    ):
        raise ValueError("rank_tolerance must be finite and in [0, 1)")

    b = np.asarray(sources)
    z = np.asarray(energies)
    if (
        b.ndim != 2
        or b.shape[0] != n
        or b.shape[1] < 1
        or b.dtype.kind not in "fiuc"
        or not np.isfinite(b).all()
    ):
        raise ValueError("sources must be a finite (dimension, nsource) matrix")
    if (
        z.ndim != 1
        or z.size < 1
        or z.dtype.kind not in "fiuc"
        or not np.isfinite(z).all()
    ):
        raise ValueError("energies must be a finite retarded energy vector")
    if np.any(z.imag <= 0):
        raise ValueError("retarded energies must have positive imaginary parts")

    nsource = b.shape[1]
    # Only explicit operators need a Hermiticity difference. In particular
    # a LinearOperator never forms a dense n-by-n matrix. Reserve room for
    # the probes, both Krylov images, QR/SVD and shifted-solve temporaries.
    if isinstance(raw, np.ndarray):
        check_elements = 3 * n * n
    elif issparse(raw):
        check_elements = 8 * (raw.nnz + n + 1)
    else:
        check_elements = 0
    max_block = max(min(3, n), min(nsource, dimension))
    estimated_peak_bytes = 16 * (
        7 * n * dimension
        + 6 * n * max_block
        + 5 * dimension * dimension
        + 5 * dimension * nsource
        + 4 * n * nsource
        + 2 * n * min(n, nsource)
        + nsource * nsource
        + check_elements
        + len(z) * nsource * nsource
        + 3 * len(z)
    )
    if max_memory_bytes is not None:
        budget = _positive_integer(max_memory_bytes, "max_memory_bytes")
        if estimated_peak_bytes > budget:
            raise MemoryError(
                "projected resolvent estimate exceeds max_memory_bytes: "
                f"{estimated_peak_bytes} > {budget}"
            )

    if isinstance(raw, np.ndarray) or issparse(raw):
        if issparse(raw):
            # Work on a private canonical copy: duplicate coordinates change
            # the Frobenius norm, and not every sparse format exposes .data.
            raw = raw.astype(np.complex128, copy=True).tocsr()
            raw.sum_duplicates()
            values = raw.data
        else:
            raw = np.asarray(raw, dtype=np.complex128)
            values = raw
        if not np.isfinite(values).all():
            raise ValueError("operator must be finite")
        h = aslinearoperator(raw)
    b = np.asarray(b, dtype=np.complex128)
    # Returned arrays are immutable. Never freeze a caller's energy grid.
    z = np.array(z, dtype=np.complex128, copy=True)
    relative_rank_tolerance = (
        32 * np.finfo(float).eps * max(n, nsource)
        if rank_tolerance is None
        else float(rank_tolerance)
    )
    left, singular, _ = np.linalg.svd(b, full_matrices=False)
    source_cutoff = relative_rank_tolerance * singular[0] if singular.size else 0.0
    source_rank = int(np.count_nonzero(singular > source_cutoff))
    if source_rank > dimension:
        raise ValueError("max_dimension must retain every independent source")

    (
        hermiticity_error,
        hermiticity_defect_bound,
        hermiticity_certified,
    ) = _explicit_hermiticity(raw)
    if isinstance(raw, np.ndarray):
        operator_scale = _frob(raw)
    elif issparse(raw):
        operator_scale = _frob(raw.data)
    else:
        operator_scale = np.finfo(float).tiny
    if not hermiticity_certified:
        rng = np.random.default_rng(0)
        probes = rng.standard_normal((n, min(3, n))) + 1j * rng.standard_normal(
            (n, min(3, n))
        )
        try:
            forward = h.matmat(probes)
            reverse = h.H.matmat(probes)
        except (TypeError, ValueError, NotImplementedError) as error:
            raise ValueError(
                "matrix-free operator needs forward and adjoint actions"
            ) from error
        scale = max(_frob(forward), _frob(reverse), np.finfo(float).tiny)
        hermiticity_error = _frob(forward - reverse) / scale
        operator_scale = _frob(forward) / max(_frob(probes), np.finfo(float).tiny)
        del probes, forward, reverse
    if not np.isfinite(hermiticity_error) or hermiticity_error > hermiticity_tolerance:
        raise ValueError(
            f"operator is not Hermitian within tolerance: {hermiticity_error:g}"
        )

    if source_rank == 0:
        response = np.zeros((len(z), nsource, nsource), dtype=np.complex128)
        residual_norm = np.zeros(len(z), dtype=float)
        error_bound = np.zeros(len(z), dtype=float)
        arrays = (z, response, residual_norm, error_bound)
        for array in arrays:
            array.setflags(write=False)
        return ProjectedResolvent(
            z,
            response,
            residual_norm,
            error_bound,
            0,
            0,
            float(hermiticity_error),
            hermiticity_defect_bound,
            hermiticity_certified,
            bool(
                hermiticity_certified
                and hermiticity_defect_bound is not None
                and np.all(z.imag > hermiticity_defect_bound)
            ),
            estimated_peak_bytes,
        )

    q = left[:, :source_rank].copy()
    block_start = 0
    while q.shape[1] < dimension:
        # Expanding the most recently added block yields the block Krylov space
        # K_m(H, B), while two-pass projection controls loss of orthogonality.
        if block_start >= q.shape[1]:
            break
        current = q[:, block_start:]
        # A valid operator (for example I) may return a view of current.
        candidate = np.array(h.matmat(current), dtype=np.complex128, copy=True)
        for _ in range(2):
            candidate -= q @ (q.conj().T @ candidate)
        if not np.isfinite(candidate).all():
            raise FloatingPointError("nonfinite Krylov operator action")
        u, values, _ = np.linalg.svd(candidate, full_matrices=False)
        if not values.size or values[0] == 0:
            break
        cutoff = relative_rank_tolerance * max(operator_scale, np.finfo(float).tiny)
        available = dimension - q.shape[1]
        new_rank = min(available, int(np.count_nonzero(values > cutoff)))
        if new_rank == 0:
            break
        block_start = q.shape[1]
        q = np.column_stack((q, u[:, :new_rank]))

    hq = h.matmat(q)
    if not np.isfinite(hq).all():
        raise FloatingPointError("nonfinite Krylov operator action")
    if not hermiticity_certified:
        hq_adjoint = h.H.matmat(q)
        scale = max(_frob(hq), _frob(hq_adjoint), np.finfo(float).tiny)
        hermiticity_error = max(hermiticity_error, _frob(hq - hq_adjoint) / scale)
        if hermiticity_error > hermiticity_tolerance:
            raise ValueError(
                "matrix-free operator failed Hermiticity check on Krylov space: "
                f"{hermiticity_error:g}"
            )

    projected = q.conj().T @ hq
    projected_antihermitian = _frob(projected - projected.conj().T) / max(
        _frob(projected), np.finfo(float).tiny
    )
    if projected_antihermitian > hermiticity_tolerance:
        raise ValueError(
            f"projected operator failed Hermiticity check: {projected_antihermitian:g}"
        )

    source_projection = q.conj().T @ b
    response = np.empty((len(z), nsource, nsource), dtype=np.complex128)
    residual_norm = np.empty(len(z), dtype=float)
    error_bound = np.empty(len(z), dtype=float)
    rigorous_error_bound = bool(
        hermiticity_certified
        and hermiticity_defect_bound is not None
        and np.all(z.imag > hermiticity_defect_bound)
    )
    identity = np.eye(q.shape[1], dtype=np.complex128)
    source_norm = float(np.linalg.norm(b, ord=2))
    for index, energy in enumerate(z):
        coefficients = np.linalg.solve(energy * identity - projected, source_projection)
        # Do not assume an exact projected solve, especially near a pole.
        residual = b - energy * (q @ coefficients) + hq @ coefficients
        response[index] = source_projection.conj().T @ coefficients
        residual_norm[index] = np.linalg.norm(residual, ord=2)
        inverse_bound = float(energy.imag)
        if hermiticity_defect_bound is not None:
            inverse_bound -= hermiticity_defect_bound
        error_bound[index] = (
            source_norm * residual_norm[index] / inverse_bound
            if inverse_bound > 0
            else np.inf
        )
    arrays = (z, response, residual_norm, error_bound)
    for array in arrays:
        array.setflags(write=False)
    return ProjectedResolvent(
        z,
        response,
        residual_norm,
        error_bound,
        source_rank,
        q.shape[1],
        float(hermiticity_error),
        hermiticity_defect_bound,
        hermiticity_certified,
        rigorous_error_bound,
        estimated_peak_bytes,
    )


__all__ = ["ProjectedResolvent", "projected_resolvent"]
