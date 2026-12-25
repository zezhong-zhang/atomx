"""Wichmann–Kroll higher-order vacuum-polarization potential (FMN 1990).

Faithful port of QEDMOD v7 ``f/potgen/wk.f`` — the analytic
approximation of

    A. G. Fainshtein, N. L. Manakov, A. A. Nekipelov,
    J. Phys. B: At. Mol. Opt. Phys. 23, 559 (1990)

for the one-loop, O(α(Zα)³) vacuum-polarization potential (the part of
the one-loop VP beyond the Uehling/leading term).

QEDMOD conventions preserved
----------------------------
* ``u_wk(x)`` in the Fortran is **not** the potential: the consuming
  code (``f/potuse/potuse1.f``) evaluates matrix elements as
  ``sint(v_wk, ...)·cl**2`` with ``sint(c,…) = ∫(P²+Q²)·c(r)/r dr`` and
  ``v_wk = u_wk·r`` — i.e. the potential in Hartree atomic units is

      V_WK(r) = c² · u_wk(c·r)

  with ``c`` the speed of light (QEDMOD uses 137.03599911; the default
  here is atomx's :data:`atomx.constants.C`).
* ``x = c·r`` with ``r`` in Bohr; ``alz = Z/c``; ``dlam = 1 − √(1−alz²)``.
* Piecewise regions for the multiplicative correction ``sum``: x ≤ 0.15
  → i = 1, x ≤ 1.5 → i = 2, x ≤ 4 → i = 3, x < 10 → i = 4; the v3
  polynomial switches at x = 4.25 (independent of the region boundary 4,
  exactly as in the source).
* The κ = 1 Bethe-log-style quirks of ``fse_dat.f`` do not apply here;
  the literal-source quirks that DO apply (kept deliberately, see
  :mod:`atomx.data.wk_coeffs`): the ``q`` series starts at n = 1
  (``q(0)``, which equals ``p(0)`` to 7 digits, is never used), and
  ``f(13..15, 2..5)`` are zero because the source assigns ``f(m, 1)``
  five times.  Both are numerically irrelevant.

Sign: in atomx's potential-energy convention V_WK is **positive**
(repulsive) — opposite to the Uehling VP — partially cancelling Uehling
at short range.

This replaces the ad-hoc Flambaum–Ginges closed-form fit
(:func:`atomx.corrections.qedmod.flambaum_ginges.V_wichmann_kroll`),
which stays available as ``method="flambaum_ginges"``.
"""

from __future__ import annotations

import numpy as np

from atomx.constants import C
from atomx.data.wk_coeffs import A, F, P, Q, S

__all__ = ["V_wichmann_kroll_fmn", "u_wk"]


def u_wk(x, Z: int, c: float = C):
    """FMN ``u_wk(x)`` — the QEDMOD-internal function (NOT the potential).

    ``x = c·r`` dimensionless, ``Z`` nuclear charge, ``c`` speed of light.
    The potential is ``c²·u_wk``; see module docstring.  Accepts scalars
    or arrays.
    """
    x = np.asarray(x, dtype=float)
    scalar = x.ndim == 0
    xf = np.atleast_1d(x).astype(float)
    alz = float(Z) / c
    dlam = 1.0 - np.sqrt(1.0 - alz) * np.sqrt(1.0 + alz)

    out = np.zeros_like(xf)

    small = xf < 10.0
    if np.any(small):
        xs = xf[small]
        # --- v3 core ---------------------------------------------------
        v3 = np.zeros_like(xs)
        lo = xs <= 4.25
        if np.any(lo):
            xl = xs[lo]
            logx = np.log(xl)
            poly = np.zeros_like(xl)
            for n in range(9):
                poly = poly + P[n] * xl ** (n - 1)
            for n in range(6):
                poly = poly + P[n + 9] * xl ** (n + 2) * logx
            for n in range(5):
                poly = poly + P[n + 15] * xl ** (n + 3) * logx ** 2
            v3[lo] = poly
        if np.any(~lo):
            xh = xs[~lo]
            inv = 1.0e1 / xh
            series = np.zeros_like(xh)
            for n in range(16):
                series = series + P[n + 20] * inv ** (2 * n)
            v3[~lo] = series / xh ** 5
        v3 = v3 / c * alz ** 3

        u = v3
        # --- q5 correction (x < 0.15) ----------------------------------
        tiny = xs < 0.15
        if np.any(tiny):
            q5 = 0.0
            for n in range(1, 16):
                q5 = q5 + Q[n] * dlam ** n
            q5 = q5 * alz ** 3 / c
            u = u.copy()
            u[tiny] = u[tiny] + q5 / xs[tiny]

        # --- multiplicative region correction --------------------------
        region = np.ones_like(xs, dtype=int)          # default i = 1
        region[xs > 0.15] = 2
        region[xs > 1.5] = 3
        region[xs > 4.0] = 4
        denom = np.ones_like(xs)
        for i in range(1, 5):
            mask = region == i
            if not np.any(mask):
                continue
            corr = np.zeros(np.count_nonzero(mask))
            xm = xs[mask]
            for n in range(1, 5):
                for m in range(8):
                    a_imn = A[i - 1][m][n - 1]
                    if a_imn != 0.0:
                        corr = corr + a_imn * dlam ** n * xm ** (m + S[i - 1][n - 1])
            denom[mask] = 1.0 + corr
        u = u / denom
        out[small] = u

    # --- x >= 10 asymptotic expansion ---------------------------------
    if np.any(~small):
        xh = xf[~small]
        alz2 = alz * alz
        u = (2.0 / 225.0 / xh ** 5
             + 59.0 / 1323.0 / xh ** 7
             + (1977.0 + 20.0 * alz2) / 4725.0 / xh ** 9
             + (1258680.0 + 34144.0 * alz2) / 190575.0 / xh ** 11
             + (1960420032.0 + 93618070.0 * alz2 + 96096.0 * alz2 ** 2)
             / 12297285.0 / xh ** 13)
        u = u * alz ** 3
        prod = 576.0 / xh ** 13
        for m in range(5, 16):
            prod = prod * m * m / (xh * xh)
            fsum = 0.0
            for n in range(1, 6):
                fsum = fsum + F[m - 1][n - 1] * alz ** (2 * n + 1)
            u = u + fsum * prod
        u = u / (np.pi * c)
        out[~small] = u

    return float(out[0]) if scalar else out


def V_wichmann_kroll_fmn(r, Z: int, c: float = C):
    """Wichmann–Kroll VP potential in Hartree (point nucleus).

        V_WK(r) = c² · u_wk(c·r)        (r in Bohr)

    Positive (repulsive) in atomx's potential-energy convention,
    partially cancelling the Uehling VP at short range.  ``r = 0``
    returns 0 (the 1/r pole is screened at nuclear radii by the finite
    extent of the nucleus; the point-nucleus value is not resolved on
    any grid the package builds).
    """
    r = np.asarray(r, dtype=float)
    scalar = r.ndim == 0
    rf = np.atleast_1d(r).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = c * c * u_wk(c * rf, Z, c=c)
    v = np.where(rf > 0.0, v, 0.0)
    return float(v[0]) if scalar else v
