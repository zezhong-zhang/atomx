"""Exact Dirac-Coulomb hydrogenic radial functions via Frobenius series.

Used as ground-truth orbitals for QED validation where the B-spline
hydrogenic solver is unreliable near the origin (κ > 0 states, see
``tests/test_qed_magnetic_form_factor.py`` module docstring).

    P(r) = ρ^γ e^{−ρ/2} Σ_k p_k ρ^k,   Q(r) = ρ^γ e^{−ρ/2} Σ_k q_k ρ^k,
    ρ = 2λr,  λ = Z/N,  N = √[(n−|κ|+γ)² + (Zα)²],  γ = √[κ²−(Zα)²]

The polynomial coefficients follow from the regular two-term recurrence
(obtained by substituting the ansatz into the radial Dirac system);
p₀ = 1 sets the normalization, q₀ = (γ+κ)/(Zα)·p₀ from the ρ^{γ−1}
regularity condition.  Verified against the ODE at <1e-4 relative
residual and against mpmath 60-digit outward integration.
"""

from __future__ import annotations

import numpy as np

from atomx.constants import ALPHA, C


def dirac_coulomb_frobenius(n: int, kappa: int, Z: int):
    """Return ``(p, q, eps, lam, gamma)`` — polynomial coefficients and
    parameters of the exact Dirac-Coulomb radial functions for a
    hydrogenic ion.

    ``P(r) = ρ^γ e^{−ρ/2} polyval(p, ρ)``, ``Q(r) = ρ^γ e^{−ρ/2}
    polyval(q, ρ)`` with ``ρ = 2λr``.  ``eps`` excludes the rest mass
    (Hartree).
    """
    g = float(np.sqrt(kappa ** 2 - (Z * ALPHA) ** 2))
    N = float(np.sqrt((n - abs(kappa) + g) ** 2 + (Z * ALPHA) ** 2))
    eps = float(C ** 2 * np.sqrt(1.0 - (Z * ALPHA / N) ** 2) - C ** 2)
    lam = Z / N
    nr = n - abs(kappa)
    A = (eps + 2.0 * C ** 2) / (2.0 * lam * C)
    B = eps / (2.0 * lam * C)
    D = Z * ALPHA
    p = np.zeros(nr + 1)
    q = np.zeros(nr + 1)
    p[0] = 1.0
    q[0] = (g + kappa) / D
    for m in range(nr):
        M2 = np.array([
            [g + m + 1.0 + kappa, -D],
            [D, g + m + 1.0 - kappa],
        ])
        rh = np.array([0.5 * p[m] + A * q[m], 0.5 * q[m] - B * p[m]])
        p[m + 1], q[m + 1] = np.linalg.solve(M2, rh)
    return p, q, eps, lam, g


def frobenius_PQ(p, q, lam, g, r):
    """Evaluate (P, Q) on a radial grid (arrays in Bohr)."""
    r = np.asarray(r, dtype=float)
    rho = 2.0 * lam * r
    env = rho ** g * np.exp(-0.5 * rho)
    return env * np.polyval(p[::-1], rho), env * np.polyval(q[::-1], rho)


def frobenius_normalize(p, q, lam, g, r_grid):
    """Rescale (p, q) so that ∫(P²+Q²)dr = 1 on the given grid."""
    P, Q = frobenius_PQ(p, q, lam, g, r_grid)
    norm = np.sqrt(np.trapezoid(P ** 2 + Q ** 2, r_grid))
    return p / norm, q / norm
