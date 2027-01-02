"""Directed 2p -> 3d density response of a prepared finite L-edge cluster."""

from dataclasses import dataclass, field

import numpy as np

from atomx.angular.spinor_harmonics import _Y
from atomx.embedding import charge_transfer_multiplet as ct
from atomx.embedding.core_spectra import (
    _blocks,
    _energy_axis,
    _one_body_sparse,
    _readonly,
)

__all__ = ["prepare_loss"]


def _real(value, name):
    a = np.asarray(value)
    if a.ndim or a.dtype.kind not in "iuf" or not np.isfinite(float(a)):
        raise ValueError(f"expected finite real {name}")
    return float(a)


def _components(rank, theta, phi):
    """Coefficients of Racah C^L_m in exp(+i q.r), excluding j_L(qr)."""
    m = np.arange(-rank, rank + 1)
    return (1j**rank * np.sqrt(4 * np.pi * (2 * rank + 1))) * _Y(
        rank, m, theta, phi
    ).conj()


def _density_columns(parent, q, r1, r3):
    """Act on every retained initial state, coherently across ranks and m."""
    theta = np.arctan2(np.hypot(q[0], q[1]), q[2])
    phi = np.arctan2(q[1], q[0])
    ng = len(parent.ground_weights)
    if r1:
        # Exactly the dipole channels used in this parent's XAS and RIXS.
        dip = r1 * _components(1, theta, phi)
        columns = np.einsum("m,gmn->ng", dip, np.asarray(parent._incoming))
    else:
        columns = np.zeros((parent.dims[1], ng), complex)
    if r3:
        octupole = r3 * _components(3, theta, phi)
        spherical = np.array(
            [
                [octupole[md - mp + 3] * ct.gaunt(2, md, 3, 1, mp) for mp in (-1, 0, 1)]
                for md in range(-2, 3)
            ]
        )
        # The CT convention is |a> = sum_m T[a,m]|m>. Only the d bra
        # changes basis. The p core is already in the spherical basis.
        cubic = ct.cubic_to_spherical_5().conj() @ spherical
        terms = [
            (2 * a + s, ct.core_index(mp, s), cubic[a, mp + 1])
            for s in (0, 1)
            for a in range(5)
            for mp in (-1, 0, 1)
        ]
        op = _one_body_sparse(parent._st_i, parent._st_f, terms)
        columns += op @ parent._Vi[:, :ng]
    return columns


@dataclass(frozen=True, eq=False, slots=True)
class L23Loss:
    """One projected loss channel bound to a PreparedL23 and physical q."""

    parent: ct.PreparedL23 = field(repr=False)
    q_bohr_inv: np.ndarray
    radial_l1: float
    radial_l3: float
    core_offset_eV: float
    max_bytes: int
    _loss: np.ndarray = field(repr=False)
    _weights: np.ndarray = field(repr=False)

    def eels_sticks(self):
        """Return 1D (loss_eV, dimensionless weight), initial state first.

        Weights already include the thermal ensemble. This is S(q,omega)
        in the retained core sector, without electron kinematics, aperture,
        lifetime, instrument broadening or a macroscopic dielectric factor.
        """
        return self._loss, self._weights

    def response(self, omega_eV, *, eta_eV, bare_eV):
        """Return retarded (chi [1/eV], W [eV]) on a real energy vector.

        eta_eV is a positive HWHM. For z=omega+i eta and positive gaps d,
        chi=sum w [1/(z-d)-1/(z+d)]. The negative branch has the same
        weight because only odd ranks enter the p-d density, so reversing
        q changes the sign of the whole transition. Only the parent's
        p6 states are populated. The p5 ground-state population is zero.

        bare_eV is an externally specified nonnegative interaction v in
        this single density channel. W=v+v chi v uses the *reducible*
        cluster response once. No extra RPA series, periodic local-field
        matrix, or feedback into the cluster Hamiltonian is included.
        """
        v = _real(bare_eV, "bare interaction")
        if v < 0:
            raise ValueError("nonnegative bare interaction required")
        omega = np.asarray(omega_eV)
        # Reserve axes, outputs and pole arrays, then bound both dimensions
        # of the complex kernel. No transition is dropped to meet the cap.
        free = self.max_bytes - 128 * omega.size - 48 * self._loss.size
        cells = min(2**17, free // 64)
        if cells < 1:
            raise MemoryError("loss response exceeds max_bytes")
        eta = _real(eta_eV, "HWHM")
        omega = _energy_axis(omega, eta)
        chi = np.zeros(omega.size, complex)
        npoles = min(cells, len(self._loss))
        nfreq = max(1, cells // npoles)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for rows in _blocks(len(omega), nfreq):
                w = omega[rows, None]
                imag = (2j * eta) * w
                for cols in _blocks(len(self._loss), npoles):
                    d = self._loss[cols]
                    # Keep the factors separate at each resonance. Pair
                    # the poles analytically to retain the 1/z^2 tail.
                    denom = ((w - d) * (w + d) - eta * eta) + imag
                    chi[rows] += (1 / denom) @ (2 * d * self._weights[cols])
            screened = v + v * chi * v
        if not np.isfinite(chi).all() or not np.isfinite(screened).all():
            raise ArithmeticError("nonfinite density response")
        return chi, screened


def prepare_loss(
    parent, *, q_bohr_inv, radial_l1, radial_l3, core_offset_eV, max_bytes=2**30
):
    """Project exp(+i q.r) onto a prepared cluster, with no new ground solve.

    q_bohr_inv is a nonzero Cartesian vector in the crystal-field frame.
    Supply signed, dimensionless <3d|j_L(|q|r)|2p> integrals at this same
    momentum magnitude for L=1,3 in one orbital phase convention. These
    are the only parity- and triangle-allowed ranks for 2p -> 3d. The
    caller owns the radial model and its match to the cluster.

    Add core_offset_eV to each intermediate minus initial eigenvalue.
    It restores an explicit energy reference when core energies were
    omitted in constructing the cluster. Every gap must then be positive.
    The parent determines the ensemble, including any thermal truncation.
    Only the existing RAS sectors (signed 63-bit masks) are projected.

    max_bytes bounds estimated array storage for the dense core solve,
    transformed sources and response working sets, excluding caller inputs,
    the supplied parent, runtime overhead and concurrent calls.
    """
    if not isinstance(parent, ct.PreparedL23):
        raise TypeError("expected a PreparedL23 parent")
    q = np.asarray(q_bohr_inv)
    if q.shape != (3,) or q.dtype.kind not in "iuf":
        raise ValueError("expected a real momentum vector of length three")
    q = q.astype(float)
    if not np.all(np.isfinite(q)) or not np.any(q):
        raise ValueError("expected a finite nonzero momentum")
    r1 = _real(radial_l1, "L=1 radial integral")
    r3 = _real(radial_l3, "L=3 radial integral")
    offset = _real(core_offset_eV, "core energy offset")
    if (
        isinstance(max_bytes, bool)
        or not isinstance(max_bytes, (int, np.integer))
        or max_bytes <= 0
    ):
        raise ValueError("positive integer max_bytes required")
    ni, n = parent.dims
    g = len(parent.ground_weights)
    # Complex128 equivalents, including the Hermitian eigenvectors,
    # divide-and-conquer workspace, and up to 30 spin-conserving terms.
    estimate = 16 * (12 * n * n + 16 * n * g + 256 * ni + 24 * n)
    if estimate > int(max_bytes):
        raise MemoryError(f"core loss estimate {estimate} exceeds max_bytes")
    if max(parent._st_i[-1], parent._st_f[-1]).bit_length() > 63:
        raise ValueError("expected signed 63-bit determinant masks")
    e, u = parent._core_eigenpairs
    gaps = e[None, :] - parent.ground_energies_eV[:, None] + offset
    if not np.isfinite(gaps).all() or np.any(gaps <= 0):
        raise ValueError("expected positive finite core gaps after offset")
    with np.errstate(over="raise", invalid="raise"):
        amp = u.conj().T @ _density_columns(parent, q, r1, r3)
        weights = parent.ground_weights[:, None] * abs(amp.T) ** 2
    if not np.isfinite(weights).all():
        raise ArithmeticError("nonfinite loss strengths")
    return L23Loss(
        parent,
        _readonly(q),
        r1,
        r3,
        offset,
        int(max_bytes),
        _readonly(gaps.ravel()),
        _readonly(weights.ravel()),
    )
