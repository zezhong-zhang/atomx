"""Transition-space valence BSE (TDA, singlet) for band spectra.

First-principles chain: ABACUS PW bands + static RPA screening -> BSE
Hamiltonian -> excitonic optical spectrum. Conventions follow the
exciting `m_setup_bse.f90` / `modbse.f90` source (verified line by line):

* diagonal:  de(t) = eps_c(k) - eps_v(k) + scissor        [modbse de_loc]
* singlet kernel:  K = 2*V - W  (tevecsv=false)           [buildham]
* occupation factors ofac = sqrt(occ_v - occ_c) = 1 for
  full valence -> empty transitions                       [modbse]
* screening: static RPA chi0 WITHOUT scissor              [dfq.f90]

Same-k transition density for exchange at zero external momentum:

    rho_cv(k, G) = <c,k| e^{iG.r} |v,k> = sum_G' c*_c(G'+G) c_v(G')

evaluated by FFT on the common wavefunction grid. Exchange couples
these transitions across k points. The screened direct term
requires conduction-conduction and valence-valence vertices between k
and k' with the reciprocal shift from folding k' - k included.

Internal gates (tests): W=0 and V=0 must reduce the excitonic spectrum
exactly to `band_optics.ip_epsilon2` on the same transitions (length
gauge), which pins every optical-normalization convention.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from atomx.numerics.projected_resolvent import (
    ProjectedResolvent,
    projected_resolvent,
)

FOUR_PI = 4.0 * np.pi


def scatter_psi(bands, g_signed, fft_n):
    """Place plane-wave coefficients on the FFT grid.

    bands: (nb, ng) coefficients; g_signed: (ng, 3) integer G vectors.
    Returns (nb, n1, n2, n3) complex.
    """
    nb = bands.shape[0]
    psi = np.zeros((nb,) + tuple(fft_n), dtype=np.complex128)
    idx = [g % n for g, n in zip(g_signed.T, fft_n, strict=True)]
    flat = np.ravel_multi_index(np.vstack(idx), fft_n)
    psi.reshape(nb, -1)[:, flat] = bands
    return psi


def transition_density(c_c, c_v, g_signed, fft_n, vol, g_list):
    """rho[c, v, G] = <c| e^{iG.r} |v> for integer G vectors in g_list.

    c_c/c_v: (nc/nv, ng) plane-wave coefficients (any common normalization,
    states at the same k); g_signed: (ng, 3) integer G of the coefficients.
    The transform is done on the FFT grid: scatter -> ifft to real space ->
    transition density -> ifft back to G space (e^{+iG.r} convention).
    """
    ntot = int(np.prod(fft_n))
    psi_c = scatter_psi(np.asarray(c_c, dtype=np.complex128), g_signed, fft_n)
    psi_v = scatter_psi(np.asarray(c_v, dtype=np.complex128), g_signed, fft_n)
    fac = ntot / np.sqrt(vol)
    psi_c = fac * np.fft.ifftn(psi_c, axes=(-3, -2, -1))
    psi_v = fac * np.fft.ifftn(psi_v, axes=(-3, -2, -1))
    nc, nv = psi_c.shape[0], psi_v.shape[0]
    A = np.einsum("cr,vr->cvr",
                  np.conj(psi_c.reshape(nc, -1)),
                  psi_v.reshape(nv, -1)).reshape(nc, nv, *fft_n)
    ft = np.fft.ifftn(A, axes=(-3, -2, -1))
    out = np.empty((nc, nv, len(g_list)), dtype=np.complex128)
    for i, g in enumerate(g_list):
        out[:, :, i] = ft[(slice(None), slice(None))
                          + tuple(g % n for g, n in zip(g, fft_n, strict=True))]
    return out * vol


def g_sphere(rec, q_cart, gmax):
    """Return lexicographic int64 G labels and Cartesian q+G, both (nG, 3).

    For reciprocal basis rows in rec and D = inv(rec), the label g obeys
    g = -q @ D + (q + g @ rec) @ D. Thus |q+G| <= gmax + 1e-12 bounds
    each coordinate about -q @ D by the cutoff times the corresponding
    column norm of D.
    """
    rec = np.asarray(rec, dtype=float)
    q_cart = np.asarray(q_cart, dtype=float)
    dual = np.linalg.inv(rec)
    radius = float(gmax) + 1e-12
    center = -q_cart @ dual
    extent = radius * np.linalg.norm(dual, axis=0)
    # Round outwards; only the Cartesian norm decides inclusion.
    lo = np.floor(center - extent).astype(np.int64)
    hi = np.ceil(center + extent).astype(np.int64)
    gs, qgs = [], []
    for i in range(lo[0], hi[0] + 1):
        for j in range(lo[1], hi[1] + 1):
            for k in range(lo[2], hi[2] + 1):
                g = np.array([i, j, k], dtype=np.int64)
                qg = q_cart + g @ rec
                if np.linalg.norm(qg) <= radius:
                    gs.append(g)
                    qgs.append(qg)
    return np.array(gs, dtype=np.int64).reshape(-1, 3), np.array(qgs).reshape(-1, 3)


def coulomb(qg_cart):
    """v(q+G) = 4pi/|q+G|^2; the G=0 divergence is left to the caller
    (transition densities vanish there for v != c)."""
    n = np.linalg.norm(qg_cart, axis=-1)
    return FOUR_PI / n**2


def static_chi0(rho, de, vol, spin=2):
    """Static RPA polarizability on a G-sphere.

    rho: (n_trans, nG) transition densities; de: (n_trans,) with
    de = eps_v - eps_c < 0. chi0[G,G'] = (spin/V) sum rho*G rho_G'/de.
    """
    return (spin / vol) * (np.conj(rho).T * (1.0 / de)) @ rho


def screen_w(chi0, v_diag):
    """W = (1 - v chi0)^{-1} v  with v = diag(v_diag)."""
    v = np.diag(v_diag)
    return np.linalg.solve(np.eye(len(v)) - v @ chi0, v)


def bse_hamiltonian(de, v_block=None, w_blocks=None):
    """H = diag(de) + 2V - W. v_block: full (nt, nt) exchange; w_blocks:
    dict (ik, ikp) -> ((nt_k, ntp_kp) block, sign convention W as stored).
    """
    h = np.diag(de.astype(np.complex128))
    if v_block is not None:
        h = h + 2.0 * v_block
    if w_blocks is not None:
        for (_ik, _ikp), blk in w_blocks.items():
            h[np.ix_(blk.rows, blk.cols)] -= blk.data
    return h


def exciton_epsilon2(evals, evecs, de_t, r_t, omega_ha, eta_ha, pre):
    """Excitonic epsilon2 (length gauge) on a frequency grid.

    evals/evecs: exciton eigenpairs (nS), evecs columns over transitions;
    de_t: retained for compatibility. The energy denominator is already
        included in the supplied length-gauge dipoles r_t.
    r_t: (nt,) projected dipoles including sqrt(k weight). For a rigid
        scissor shift with unchanged dipoles, use unshifted gaps in v/de.
    pre: 4*pi^2*spin/V.
    """
    r_s = evecs.T @ r_t  # (nS,)
    x = omega_ha[None, :] - evals[:, None]
    lorentz = (1.0 / np.pi) * (eta_ha / (x**2 + eta_ha**2))
    return pre * (np.abs(r_s) ** 2)[None, :] @ lorentz


def exciton_epsilon2_resolvent(
    hamiltonian: object,
    transition_dipoles: ArrayLike,
    omega_ha: ArrayLike,
    eta_ha: float,
    pre: float,
    *,
    max_dimension: int,
    max_memory_bytes: int | None = None,
) -> tuple[NDArray[np.complex128], ProjectedResolvent]:
    r"""Evaluate the full polarization response without diagonalizing H.

    ``transition_dipoles`` has shape ``(n_transition, n_polarization)`` and
    already includes the transition-space normalization and k weights. The
    result is the Hermitian absorptive tensor

        ``epsilon2 = pre/(2 pi i) * (M† - M)``

    where ``M[a,b] = d_a† (omega+i eta-H)^-1 d_b``. This anti-Hermitian-part
    convention preserves complex off-diagonal polarization coherence.

    Every polarization is included in one shared Krylov space; complex
    off-diagonal coherence is retained in the returned projected response.
    The physical BSE Hamiltonian, dipoles, units and normalization remain the
    caller's responsibility. A truncated projection returns a residual-based
    error bound in the accompanying ``ProjectedResolvent``.
    """
    dipoles = np.asarray(transition_dipoles)
    omega = np.asarray(omega_ha)
    if (
        dipoles.ndim == 1
        and dipoles.size > 0
        and dipoles.dtype.kind in "fiuc"
        and np.isfinite(dipoles).all()
    ):
        dipoles = dipoles[:, None]
    if (
        dipoles.ndim != 2
        or dipoles.shape[1] < 1
        or dipoles.dtype.kind not in "fiuc"
        or not np.isfinite(dipoles).all()
    ):
        raise ValueError("transition_dipoles must be a finite transition-by-polarization matrix")
    if (
        omega.ndim != 1
        or omega.size < 1
        or omega.dtype.kind not in "fiu"
        or not np.isfinite(omega).all()
    ):
        raise ValueError("omega_ha must be a finite real vector")
    if (
        isinstance(eta_ha, bool)
        or not isinstance(eta_ha, (int, float, np.integer, np.floating))
        or not np.isfinite(eta_ha)
        or eta_ha <= 0
    ):
        raise ValueError("eta_ha must be finite and positive")
    if (
        isinstance(pre, bool)
        or not isinstance(pre, (int, float, np.integer, np.floating))
        or not np.isfinite(pre)
        or pre <= 0
    ):
        raise ValueError("pre must be finite and positive")

    projected = projected_resolvent(
        hamiltonian,
        dipoles,
        omega.astype(np.complex128) + 1j * float(eta_ha),
        max_dimension=max_dimension,
        max_memory_bytes=max_memory_bytes,
    )
    epsilon2 = (
        float(pre)
        / (2j * np.pi)
        * (
            projected.response.conj().swapaxes(-1, -2)
            - projected.response
        )
    )
    epsilon2.setflags(write=False)
    return epsilon2, projected
