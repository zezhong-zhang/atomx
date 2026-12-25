"""Flambaum–Ginges local radiative potential.

Reference
---------
V. V. Flambaum and J. S. M. Ginges,
    "The radiative potential method for calculations of QED radiative
    corrections to energy levels and electromagnetic amplitudes in
    many-electron atoms",
    Phys. Rev. A 72, 052115 (2005).  arXiv:physics/0507067.

Equations referenced in the code below correspond to the numbering in
the arXiv preprint.

Components implemented here
---------------------------
The full FG radiative potential (eq. 11) is

    Φ_rad(r) = Φ_U(r) + Φ_g(r) + Φ_f(r) + Φ_l(r) + (2/3) Φ_WC^simple(r)

This backend evaluates the self-energy pieces

    V_SE_FG(r) = Φ_g(r) + Φ_f(r) + Φ_l(r)

with the **magnetic form factor Φ_g** included (FG eq. 7).  The Uehling
piece Φ_U already lives in
:func:`atomx.corrections.qed.uehling_potential`.  The simplified
Wichmann–Kroll piece Φ_WC is a higher-order vacuum-polarization
correction and is exposed separately via
:func:`atomx.corrections.qedmod.flambaum_ginges.V_wichmann_kroll` so
that it can be added on the VP side rather than the SE side.  Since
2026-12-25 the preferred WK implementation is the FMN (1990) analytic
approximation ported from QEDMOD v7 ``wk.f``
(:func:`atomx.corrections.qedmod.wk.V_wichmann_kroll_fmn`,
selected by ``method="fmn"`` on the VP correction); Φ_WC remains
available as ``method="flambaum_ginges"``.

Magnetic form factor (Φ_g, FG eq. 7)
------------------------------------
In the standard Dirac representation the operator is a multiplicative
(off-diagonal) potential once the small component carries the
conventional phase ``i`` (bispinor ``(P Ω_κ ; i Q Ω_{-κ})/r``):

    Φ_g(r) = i (γ·r̂) Ṽ_mag(r)

    Ṽ_mag(r) = −(α²/4π) dW/dr,
    W(r)      = (Z/r) (K(r) − 1),
    K(r)      = ∫₁^∞ dt e^{−2 c t r} / (t² √(t²−1))        (c = 1/α)

and the diagonal first-order shift of a bound orbital is

    δE_g = 2 ∫₀^∞ P(r) Q(r) Ṽ_mag(r) dr                  (RCI-Q convention)

with the factor 2 from the two symmetric P–Q cross blocks.  atomx stores
real radial functions; the phase lives in the spinor convention, so the
same real arrays enter the integral.  The overall sign follows atomx's
V = −Φ_paper convention (module docstring, "Sign convention"); it gives
a positive (level-raising) 1s shift, matching the Foldy term
ΔE_Foldy = (α/2π)(Zα)⁴mc²/n³ (Eides–Grotch–Shelyuto review,
arXiv:hep-ph/0002158, eq. (42)).

Unit note: in atomic units the prefactor is α²/4π (the anomalous-moment
scale αℏ/4πmc with c = 1/α), **not** α/4π.  This was verified against
the FGRP reference implementation
(https://github.com/benroberts999/FGRP, ``H_Magnetic``), whose bracket
integral is related to the form here by
``∫₁^∞ dt [(1+x)e^{−x}−1]/(t²√(t²−1)) = −r² dW̃/dr`` with
``W̃ = (K−1)/r`` and ``x = 2ctr`` (integration by parts, verified
numerically to 1e-5 relative).

Derivation note: FG's compact ``i γ·∇[Φ(∫−1)]`` must be read with the
derivative acting only on the scalar bracket; read as a full differential
operator its diagonal matrix element vanishes identically on real radial
spinors (the two σ_r angular blocks cancel).  The reduction above follows
the convention used by the QEDMOD-derived implementations (e.g. RCI-Q,
Atoms **14**, 35 (2026)) and the FGRP code
(https://github.com/benroberts999/FGRP), which agree on the
``2∫PQ Ṽ`` form.

Practical note: the :class:`~atomx.corrections.qedmod.shabaev.ShabaevLocalBackend`
(``"shabaev_local"``) provides a **different** decomposition that does
not require Φ_g separately — it implements the Shabaev–Tupitsyn–Yerokhin
model operator (local part), calibrated against Mohr's F(αZ), which
closes the 1s gap to ~3 % for Ne without needing the γ·∇ reduction.
Users wanting 1s precision should prefer ``"shabaev_local"`` over
``"flambaum_ginges"``.

All formulas below are written in atomic Hartree units (ℏ = m_e = e = 1,
c = 1/α).  Conversions from the paper's natural units (ℏ = c = 1,
m = 1/r_c):

    mc² (paper)  ->  1/α²  (Hartree)
    r_c (paper)  ->  α     (Bohr)
    Φ(r) = Ze/r  ->  Z/r   (Hartree)

Sign convention
---------------
The paper writes the *external scalar potential* ``Φ(r) = Z/r > 0`` and
defines the radiative potential ``Φ_rad`` as an additive correction to
that scalar potential.  atomx, by contrast, uses the electron's
*potential energy* convention ``V_nuc(r) = −Z/r < 0`` (directly what
enters the Dirac Hamiltonian).  Translation therefore involves a global
sign flip:

    V_atomx(r)  =  −Φ_paper(r)

Empirically verified against atomx's validated Uehling backend and
Mohr's tabulated SE.  Below every FG formula is written in atomx's
sign convention — i.e. already sign-flipped relative to the paper.

Accuracy
--------
Paper Table I: for H-like ions with Z = 10 … 110, the radiative
potential SE values for 5s, 5p₁/₂, 5p₃/₂ agree with the Mohr–Kim
tabulation to 0.1–3 %.  For 1s the paper warns only ~10 % accuracy
because the potential approximation overestimates short-range weight.
atomx therefore keeps Mohr as the default for 1s/2s/2p and recommends
FG for higher-n orbitals.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.integrate import quad

from atomx.constants import ALPHA, C
from atomx.corrections.qedmod.base import SEBackend, SEResult, register_backend
from atomx.data.flambaum_ginges import (
    A_CUTOFF_COEFF,
    A_HIGH_FREQ_COEFFS,
    A_HIGH_FREQ_Z_REF,
    B_LOW_FREQ_CONST,
    B_LOW_FREQ_LINEAR,
    WK_DENOM_SCALE,
    WK_LEADING,
)

# Minimum peak amplitude of the SCF large-component P(r) below which the
# orbital is treated as numerically null (skips the FG evaluation).
_SCF_ORBITAL_NULL_THRESHOLD = 1e-12


# ---------------------------------------------------------------------------
# Coefficients and local building blocks
# ---------------------------------------------------------------------------

def _B_low(Z: int) -> float:
    """Low-frequency SE coefficient (FG eq. 9): B(Z) = b0 + b1 · Zα."""
    return B_LOW_FREQ_CONST + B_LOW_FREQ_LINEAR * ALPHA * Z


def _A_scale_high(Z: int) -> float:
    """High-frequency electric form-factor scale coefficient (FG eq. 10).

    ``A(Z,r) = A_scale(Z) · r / (r + A_CUTOFF_COEFF · Z² α²)``.

    ``A_scale`` is a polynomial in ``x = (Z − Z_ref) α`` whose
    coefficients live in :mod:`atomx.data.flambaum_ginges`.
    """
    a0, a2, a3, a4 = A_HIGH_FREQ_COEFFS
    x = (Z - A_HIGH_FREQ_Z_REF) * ALPHA
    return a0 + a2 * x * x + a3 * x ** 3 + a4 * x ** 4


# ---------------------------------------------------------------------------
# Radial potentials
# ---------------------------------------------------------------------------

def V_low_freq(r, Z: int) -> np.ndarray:
    """FG eq. 9 — low-frequency contribution  V_l(r) in Hartree (atomx sign).

        V_l(r) = +B(Z) · Z⁴ α³ · e^{−Z r}          (atomic units)

    (The paper writes −B(Z)... because it works in the unsigned-potential
    convention; atomx flips the sign as documented in the module docstring.)
    """
    r = np.asarray(r, dtype=float)
    return +_B_low(Z) * (Z ** 4) * (ALPHA ** 3) * np.exp(-Z * r)


def V_wichmann_kroll(r, Z: int) -> np.ndarray:
    """FG eq. 12 (with the (2/3) prefactor of eq. 11) — simplified
    Wichmann–Kroll higher-order vacuum polarization (atomx sign convention):

        V_WK(r) = +(4α/9π) · (Z/r) · 0.092 Z²α² / (1 + (1.62·c·r)⁴)

    WK is *opposite* sign to the Uehling VP (atomx Uehling is negative;
    WK is a small repulsive correction), in agreement with the
    known literature that WK partially cancels Uehling at short range
    for heavy elements.  The contribution is ~1 % of Uehling for Z > 80
    and negligible for light atoms.
    """
    r = np.asarray(r, dtype=float)
    cr = C * r
    numer = WK_LEADING * Z * Z * ALPHA * ALPHA
    denom = 1.0 + (WK_DENOM_SCALE * cr) ** 4
    with np.errstate(divide="ignore", invalid="ignore"):
        V = +(4.0 * ALPHA / (9.0 * np.pi)) * (Z / r) * numer / denom
    V = np.where(r > 0, V, 0.0)
    return V


def _high_freq_integrand(t: float, two_cr: float, log_arg: float) -> float:
    """Integrand of FG eq. 10 (without the −A(Z,r)·(α/π)·(Z/r) prefactor).

    ``I(t; 2cr, log_arg) = (1/√(t²−1)) ·
        [(1 − 1/(2t²))·(ln(t²−1) + 4·ln(1/(Zα) + 0.5)) − 3/2 + 1/t²] ·
        exp(−2 c r t)``.
    """
    if t <= 1.0:
        return 0.0
    t2 = t * t
    t2m1 = t2 - 1.0
    ln_t2m1 = np.log(t2m1)
    bracket = (1.0 - 0.5 / t2) * (ln_t2m1 + log_arg) - 1.5 + 1.0 / t2
    return bracket / np.sqrt(t2m1) * np.exp(-two_cr * t)


def V_high_freq(r, Z: int) -> np.ndarray:
    """FG eq. 10 — high-frequency electric form-factor contribution V_f(r).

    Evaluated via :func:`scipy.integrate.quad` for each radial point.
    Vectorised over any array shape (1-D, 2-D grid, …).
    """
    r_arr = np.asarray(r, dtype=float)
    out = np.zeros_like(r_arr)

    aZ = ALPHA * Z
    log_arg = 4.0 * np.log(1.0 / aZ + 0.5)   # constant in r
    A_scale = _A_scale_high(Z)
    # Short-range cutoff of A(Z,r): paper writes mr/(mr + 0.07 Z² α²) with
    # mr = c r (r in Compton units); in Bohr units that is
    # r / (r + 0.07 Z² α³).  Confirmed against FGRP (rA = 0.07 Z² α³).
    cutoff = A_CUTOFF_COEFF * Z * Z * ALPHA ** 3

    flat_r = r_arr.reshape(-1)
    flat_V = out.reshape(-1)

    for i, ri in enumerate(flat_r):
        if ri <= 0.0:
            continue
        two_cr = 2.0 * C * ri
        A_of_r = A_scale * ri / (ri + cutoff)
        integral, _ = quad(
            _high_freq_integrand, 1.0, np.inf,
            args=(two_cr, log_arg),
            limit=100, epsabs=1e-12, epsrel=1e-8,
        )
        flat_V[i] = +A_of_r * (ALPHA / np.pi) * (Z / ri) * integral

    return out


def V_flambaum_ginges_electric(r, Z: int) -> np.ndarray:
    """Sum of electric FG self-energy pieces: ``V_l + V_f``."""
    return V_low_freq(r, Z) + V_high_freq(r, Z)


# ---------------------------------------------------------------------------
# Magnetic form factor Φ_g  (FG eq. 7)
# ---------------------------------------------------------------------------
# K(r) = ∫_1^∞ dt e^{−2 c t r} / (t² √(t²−1)) ;  u = 1/t:
#      = ∫_0^1 du u e^{−2cr/u} / √(1−u²)
# Small-x: K = 1 − (π/2) x + (x²/2) ln(1/x) + O(x²),  x = 2 c r.
# The x² ln x term is only needed below x ~ 1e-4; the table starts above it.

_MAG_X_MIN = 1.0e-8
_MAG_X_MAX = 80.0


def _K_integrand_u(u, x):
    """Integrand of K in u-form (u ∈ (0,1))."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return u * np.exp(-x / u) / np.sqrt((1.0 - u) * (1.0 + u))


def _K_exact(x: float) -> float:
    # Split [0,1]: the integrand is smooth; Gauss-friendly after the
    # sqrt(1-u) endpoint factor.  quad handles it directly.
    value, _err = quad(
        _K_integrand_u, 0.0, 1.0, args=(float(x),),
        epsabs=1e-16, epsrel=1e-13, limit=200,
        points=[0.0, 1.0] if x < 0.1 else None,
    )
    return value


@lru_cache(maxsize=1)
def _K_kernel_spline():
    """Cubic spline of K(x) on a log grid in x = 2 c r.

    K falls from 1 at x=0 to ~0 at x=80; log-sampling 900 nodes gives
    near machine precision, same pattern as the Uehling kernel table in
    :mod:`atomx.corrections.qed`.
    """
    from scipy.interpolate import CubicSpline

    log_x = np.linspace(np.log(_MAG_X_MIN), np.log(_MAG_X_MAX), 900)
    xs = np.exp(log_x)
    vals = np.array([_K_exact(x) for x in xs])
    if not np.all(np.isfinite(vals)) or np.any(vals < 0.0):
        raise RuntimeError("magnetic kernel table failed to build")
    return CubicSpline(log_x, vals)


def K_magnetic_kernel(x):
    """K(x), x = 2 c r (scalar or ndarray).  Above x_max, K < 1e-35."""
    x_arr = np.asarray(x, dtype=float)
    scalar = x_arr.ndim == 0
    xf = np.atleast_1d(x_arr).astype(float)
    out = np.zeros_like(xf)
    use = (xf > _MAG_X_MIN) & (xf <= _MAG_X_MAX)
    small = xf <= _MAG_X_MIN
    if np.any(use):
        spline = _K_kernel_spline()
        out[use] = spline(np.log(xf[use]))
    if np.any(small):
        # 1 − (π/2) x  (the x² ln x remainder is < 1e-16 here)
        out[small] = 1.0 - 0.5 * np.pi * xf[small]
    return float(out[0]) if scalar else out


def _K_kernel_deriv(x):
    """dK/dx via the spline's analytic derivative (same domain as K)."""
    spline = _K_kernel_spline()
    return spline(np.log(x), nu=1) / x


def V_magnetic_form_factor(r, Z: int) -> np.ndarray:
    """Radial function Ṽ_mag(r) of Φ_g = i(γ·r̂) Ṽ_mag, in Hartree.

        Ṽ_mag(r) = (α²/4π) dW/dr,
        W(r)     = (Z/r)(K(2cr) − 1)

    K(0) = 1 makes W finite at the origin (W(0) = −π c Z), and K(∞) = 0
    gives the anomalous-moment long-range tail W → −Z/r, Ṽ → −(α²/4π) Z/r²
    (atomx sign convention V = −Φ_paper; the paper's unsigned Φ = +Z/r
    gives the opposite tail sign).  dW/dr diverges only logarithmically at
    r → 0 (∝ ln r), which is integrable against the vanishing P Q product
    of any bound orbital.  The α²/4π prefactor (anomalous-moment scale) is
    anchored against the FGRP reference implementation; see the module
    docstring.
    """
    r_arr = np.asarray(r, dtype=float)
    x = 2.0 * C * r_arr
    K = K_magnetic_kernel(x)
    Kp = np.where(
        (x > _MAG_X_MIN) & (x <= _MAG_X_MAX),
        _K_kernel_deriv(np.clip(x, _MAG_X_MIN + 1e-30, _MAG_X_MAX)),
        np.where(x <= _MAG_X_MIN, -0.5 * np.pi, 0.0),
    )
    dW = Z * (2.0 * C * Kp / r_arr - (K - 1.0) / (r_arr * r_arr))
    return -(ALPHA * ALPHA / (4.0 * np.pi)) * dW


def magnetic_form_factor_shift(P, Q, bsp_data, Z: int) -> float:
    """δE_g of one orbital: 2 ∫ P Q Ṽ_mag dr  (RCI-Q convention).

    ``P``/``Q`` are the orbital's B-spline coefficient vectors (or grid
    tabulations); the factor 2 is the two symmetric P–Q blocks.  The
    overall sign was anchored on hydrogenic ions (see module docstring).
    """
    from atomx.numerics.radial_workspace import eval_orbital_pair, workspace_arrays

    gr, grw = workspace_arrays(bsp_data)
    fP, fQ = eval_orbital_pair(P, Q, bsp_data)
    grid = np.asarray(gr, dtype=float).ravel()
    w = np.asarray(grw, dtype=float).ravel()
    Vt = V_magnetic_form_factor(grid, Z)
    return 2.0 * float(np.sum(w * np.asarray(fP).ravel() * np.asarray(fQ).ravel() * Vt))


# ---------------------------------------------------------------------------
# Backend
# ---------------------------------------------------------------------------

@register_backend
class FlambaumGingesBackend(SEBackend):
    """Flambaum–Ginges (PRA 72, 052115, 2005) local radiative potential.

    Evaluates ⟨a | V_l + V_f | a⟩ + δE_g(magnetic) over the occupied
    orbitals.  The simplified Wichmann–Kroll piece is a *vacuum-polarization*
    contribution and is exposed separately.  The magnetic form-factor
    Φ_g enters through the off-diagonal P–Q expectation value
    ``2∫P Q Ṽ_mag dr`` (see :func:`magnetic_form_factor_shift`).
    """

    name = "flambaum_ginges"
    description = (
        "Flambaum-Ginges (PRA 72, 052115, 2005) local radiative "
        "potential: V_l (low-frequency) + V_f (high-frequency electric) "
        "+ magnetic form-factor Φ_g (2∫PQ Ṽ_mag dr)."
    )

    def compute(self, orbitals, bsp_data, Z) -> SEResult:
        if bsp_data is None:
            raise ValueError(
                "Flambaum-Ginges backend requires bsp_data to evaluate "
                "⟨a|V_FG|a⟩ on the radial grid."
            )

        from atomx.numerics.radial_workspace import eval_orbital_pair, workspace_arrays

        gr, grw = workspace_arrays(bsp_data)

        # Build the local FG potential once on the grid — same for every
        # orbital, so we pay the quad cost only once.  The magnetic form
        # factor is off-diagonal and is applied per orbital below.
        V_grid = V_flambaum_ginges_electric(gr, Z)
        Vt_grid = V_magnetic_form_factor(gr, Z)

        per_orbital = {}
        E_SE = 0.0
        for P, Q, occ, _kappa, label in orbitals:
            if np.max(np.abs(P)) < _SCF_ORBITAL_NULL_THRESHOLD:
                per_orbital[label] = 0.0
                continue

            fP, fQ = eval_orbital_pair(P, Q, bsp_data)
            rho = fP * fP + fQ * fQ

            E_a = float(np.sum(grw * rho * V_grid))
            # Magnetic form factor: 2 ∫ P Q Ṽ_mag dr (sign per module docstring).
            E_g = 2.0 * float(np.sum(grw * fP * fQ * Vt_grid))
            per_orbital[label] = E_a + E_g
            E_SE += occ * (E_a + E_g)

        return SEResult(E_SE=E_SE, per_orbital=per_orbital, method=self.name)
