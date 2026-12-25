"""FSE self-energy matrix elements ``<kappa, n1 | SE | kappa, n2>``.

Faithful port of QEDMOD v7 ``f/potgen/fse_dat.f`` (subroutines
``FSE_dat`` and ``DInterpolation``) onto the parsed tables in
:data:`atomx.data.fse_tables`.

Reference
---------
V. M. Shabaev, I. I. Tupitsyn, V. A. Yerokhin, Phys. Rev. A 88, 012513
(2013) — tabulated hydrogenic SE matrix elements (diagonal AND
off-diagonal in n) on an integer nuclear-charge grid Z = 1..120.

Conventions carried over verbatim from the Fortran
--------------------------------------------------
* ``SE_pnt`` (point nucleus) and ``SE_ext`` (extended nucleus = point
  table + finite-size correction table) are returned in the SAME units
  as the Fortran: dimensionless F multiplied by the caller's
  coefficient
  ``coef = (alpha/pi) * (Z*alpha)**4 / (n1*n2)^{3/2} * cl**2``
  (see QEDMOD ``init_se``).
* The stored point table CONTAINS the leading Bethe-logarithm term for
  ``kappa == -1``.  ``FSE_dat`` subtracts ``T(Z) = (4/3)*(-2)*ln(Z/acl)``
  at each DATA point before interpolating and adds ``T(iz)`` back after
  (smoothing choice of QEDMOD); the subtraction is skipped at hole
  points (``|Func| <= TINY``), so holes stay holes.
* ``DInterpolation`` is Newton 4-point (3-point at the edges) on the
  non-hole integer-Z points, with an exact hit when ``Func(iz)`` is
  tabulated.  It raises for out-of-range Z instead of Fortran's
  ``stop``.
* ``acl = 137.0359895`` (1995 CODATA c, hard-coded in QEDMOD v7 — kept
  for bit-level reproducibility of the tabulated chain even though
  atomx's :data:`atomx.constants.C` differs at the 1e-9 level).
"""

from __future__ import annotations

import math

from atomx.data.fse_tables import ACL, FSE_FNS, FSE_PNT

_TINY = 1e-16

#: kappa channels of the point table, from the parse statistics.
_PNT_KAPPAS = (-3, -2, -1, 1, 2)
_FNS_KAPPAS = (-2, -1, 1, 2)

_Z_MIN_PNT = min(z for z, *_ in FSE_PNT)
_Z_MAX_PNT = max(z for z, *_ in FSE_PNT)
_Z_MIN_FNS = min(z for z, *_ in FSE_FNS)
_Z_MAX_FNS = max(z for z, *_ in FSE_FNS)


def _log_term(z: int) -> float:
    """QEDMOD's kappa=-1 smoothing term ``(4/3)*(-2)*ln(z/acl)``."""
    return (4.0 / 3.0) * (-2.0) * math.log(z / ACL)


def _dinterpolation(iz: int, func: dict[int, float]) -> float:
    """Newton 4-point interpolation on the non-hole integer-Z points.

    Port of ``DInterpolation``: exact hit when ``iz`` is tabulated,
    3-point stencil at the grid edges, ``ValueError`` outside the
    tabulated range.
    """
    if abs(func.get(iz, 0.0)) > _TINY:
        return func[iz]

    indx = sorted(z for z, v in func.items() if abs(v) > _TINY)
    if not indx:
        raise ValueError("DInterpolation: nothing to interpolate")
    if iz < indx[0]:
        raise ValueError(f"DInterpolation: Z={iz} below tabulated range "
                         f"[{indx[0]}]")
    if iz > indx[-1]:
        raise ValueError(f"DInterpolation: Z={iz} above tabulated range "
                         f"[{indx[-1]}]")

    lmax = len(indx)
    imid = next(l for l in range(lmax) if indx[l] > iz)
    if imid <= 1:
        lo, hi = 0, 2
    elif imid >= lmax - 1:
        lo, hi = lmax - 3, lmax - 1
    else:
        lo, hi = imid - 2, imid + 1

    zs = indx[lo:hi + 1]
    f = [func[z] for z in zs]
    n = len(zs)
    for j in range(1, n):
        a = f[j - 1]
        b = zs[j - 1]
        for i in range(j, n):
            f[i] = (a - f[i]) / (b - zs[i])
    fff = f[-1]
    for i in range(n - 2, -1, -1):
        fff = f[i] + (iz - zs[i]) * fff
    return fff


def _table_column(table: dict, kappa: int, n1: int, n2: int) -> dict[int, float]:
    """Sparse Z-column of a table; missing keys are holes."""
    return {z: v for (z, k, a, b), v in table.items()
            if k == kappa and a == n1 and b == n2}


def fse_matrix_element(kappa: int, n1: int, n2: int, iz: int, *,
                       extended: bool = False) -> float:
    """Interpolated SE matrix element F(kappa, n1, n2; Z) in QEDMOD units.

    Parameters
    ----------
    kappa, n1, n2
        Dirac quantum number and principal quantum numbers of the
        bra/ket hydrogenic states (n1 <= n2 as stored; the table is
        symmetric and this routine mirrors it).
    iz
        Integer nuclear charge (QEDMOD rounds Z + 1/2 down: for integer
        Z this is Z itself).
    extended
        Add the finite-nuclear-size correction table (Fermi radii as
        tabulated by QEDMOD).

    Returns
    -------
    float
        The dimensionless F value (Bethe-log term included for
        kappa == -1), to be multiplied by the caller's prefactor.
    """
    if n1 > n2:
        n1, n2 = n2, n1
    if kappa not in _PNT_KAPPAS:
        raise ValueError(f"kappa={kappa} outside tabulated {_PNT_KAPPAS}")

    column = _table_column(FSE_PNT, kappa, n1, n2)
    if kappa == -1:
        func = {z: (v - _log_term(z)) if abs(v) > _TINY else 0.0
                for z, v in column.items()}
    else:
        func = dict(column)
    se_pnt = _dinterpolation(iz, func)
    if kappa == -1:
        se_pnt += _log_term(iz)

    if not extended:
        return se_pnt

    if kappa not in _FNS_KAPPAS:
        return se_pnt
    fns_column = _table_column(FSE_FNS, kappa, n1, n2)
    func_ext = {z: column.get(z, 0.0) + fns_column.get(z, 0.0)
                for z in set(column) | set(fns_column)}
    if kappa == -1:
        func_ext = {z: (v - _log_term(z)) if abs(v) > _TINY else 0.0
                    for z, v in func_ext.items()}
    se_ext = _dinterpolation(iz, func_ext)
    if kappa == -1:
        se_ext += _log_term(iz)
    return se_ext


def se_prefactor(Z: float, n1: int, n2: int) -> float:
    """QEDMOD ``init_se`` coefficient converting F to Hartree.

    ``coef = (alpha/pi) * (Z*alpha)**4 / sqrt(n1*n2)**3 * c**2``
    """
    from atomx.constants import ALPHA, C

    dn = (n1 * n2) ** 0.5
    return (ALPHA / math.pi) * (Z * ALPHA) ** 4 / dn ** 3 * C ** 2
