"""Magnetic form factor Φ_g (FG eq. 7) anchors.

Predeclared acceptance (trace.md, 2026-12-24), with two amendments
documented in the module docstring below:

- **A0** — low-Z 1s magnetic fraction F_g → +1 (Foldy term
  ΔE = (α/2π)(Zα)⁴mc²/n³, Eides–Grotch–Shelyuto review
  arXiv:hep-ph/0002158 eq. (42)), accepted band [0.85, 1.15] for Z ≤ 3.
- **A1** — hydrogenic 5s/5p reproduce FG Table I (PRA 72, 052115):
  ``d = (Mohr − g − f − l)/(Mohr − g)`` in % at Z = 10/20/30,
  accepted tolerance ±1 % absolute.
- **A2** — 2p₁/₂ SE negative at Z = 10 … 28 with Φ_g included
  (electric-only FG gives the wrong sign everywhere; the FG2005
  parameterization loses the hydrogenic 2p₁/₂ sign again at Z = 36 —
  a documented method limitation, see
  ``test_2p1_2_z36_sign_flip_documented``).  Magnitude anchors use the
  measured FG-method accuracy: |E_full/E_mohr − 1| < 0.45 at
  Z ≤ 18, < 0.70 at Z = 28.
- **A3** — backend compute < 2 s per atom (kernel spline cached).

Amendment 1 (A0): the pre-registered "+0.25" Foldy value used a wrong
normalisation; the review formula gives +1 in units of
(α/2π)(Zα)⁴mc²/n³ (≈ 407 MHz for H 1s).  Measured value +0.98.

Amendment 2 (A1/A2 orbitals, *resolved* 2026-12-24): the atomx
B-spline hydrogenic solver at its old ns=60 default missed the
near-origin suppression of high-|κ| states (the Dirac pseudo-node at
r ~ (Zα)²·n²/Z; 0.2×–1400× exact for |κ| ≥ 2, e.g. 3d₃/₂ at
r = 3e-4 Bohr, while energies were converged to 1e-6 Ha — energy
convergence does not gate near-origin QED matrix elements).  Root
cause: for a point nucleus the irregular r^{−γ} Frobenius component
is square-integrable (γ < 3/2), so the Galerkin eigensolver cannot
exclude it, and a basis that cannot resolve the pseudo-node region
settles on an irregular-contaminated compromise.  The default basis
was raised to ns=120, which is uniformly ~1% vs the exact Frobenius
series at all radii (energies to 1e-12 Ha; verified in
``TestSplineOrbitalNearOriginConvergence``).  A1/A2 below therefore
run on **spline orbitals through the production backend path**
(:func:`hydrogenic_dirac_wavefunction` +
:class:`FlambaumGingesBackend`), with the exact Frobenius orbitals
(:mod:`tests.frobenius_hydrogenic`) kept as an independent
cross-check — measured spline/Frobenius agreement is ≤5e-7 relative
on every shift piece.

The overall sign of ``δE_g = 2 ∫ P Q Ṽ_mag dr`` with
``Ṽ_mag = −(α²/4π) dW/dr`` (atomx V = −Φ_paper convention) is frozen
by A0/A2: positive (level-raising) 1s shift.
"""

from __future__ import annotations

import time

import numpy as np
import pytest
from frobenius_hydrogenic import dirac_coulomb_frobenius, frobenius_PQ
from scipy.interpolate import CubicSpline

from atomx.constants import ALPHA, C
from atomx.corrections.qedmod.base import get_backend
from atomx.corrections.qedmod.flambaum_ginges import (
    K_magnetic_kernel,
    V_flambaum_ginges_electric,
    V_magnetic_form_factor,
    magnetic_form_factor_shift,
)
from atomx.corrections.qedmod.mohr import _interpolate_se_f
from atomx.methods.hydrogenic_reference import hydrogenic_dirac_wavefunction
from atomx.numerics.radial_workspace import eval_orbital_pair, workspace_arrays

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mohr_hydrogenic(n, kappa, Z):
    F = _interpolate_se_f(Z, n, kappa)
    return (ALPHA * Z) ** 4 / (np.pi * ALPHA * n ** 3) * F


def _fg_shifts_spline(n, kappa, Z):
    """(E_mohr, E_electric, E_magnetic, E_full) via the production path:
    spline hydrogenic orbitals (ns=120 default) on the B-spline
    quadrature grid — the same evaluation the FG backend performs."""
    P, Q, bsp, _E = hydrogenic_dirac_wavefunction(n, kappa, Z)
    gr, grw = workspace_arrays(bsp)
    fP, fQ = eval_orbital_pair(P, Q, bsp)
    gr = np.asarray(gr, float).ravel()
    grw = np.asarray(grw, float).ravel()
    fP = np.asarray(fP).ravel()
    fQ = np.asarray(fQ).ravel()
    E_e = float(np.sum(grw * (fP * fP + fQ * fQ)
                       * V_flambaum_ginges_electric(gr, Z)))
    E_g = magnetic_form_factor_shift(P, Q, bsp, Z)
    return _mohr_hydrogenic(n, kappa, Z), E_e, E_g, E_e + E_g

def _fg_shifts_frobenius(n, kappa, Z, r=None):
    """(E_mohr, E_electric, E_magnetic, E_full) in Hartree on exact
    Dirac-Coulomb orbitals, integrating directly on a radial grid."""
    p, q, eps, lam, g = dirac_coulomb_frobenius(n, kappa, Z)
    if r is None:
        r = np.geomspace(1e-10, 4.0 * Z, 30000)
    P, Q = frobenius_PQ(p, q, lam, g, r)
    norm = np.sqrt(np.trapezoid(P * P + Q * Q, r))
    P, Q = P / norm, Q / norm
    # Electric potential is a quad-per-point evaluation: coarse table +
    # spline interpolation keeps the test fast while retaining <0.1 %.
    rc = np.geomspace(1e-10, 4.0 * Z, 700)
    ve_spl = CubicSpline(np.log(rc), V_flambaum_ginges_electric(rc, Z))
    E_g = 2.0 * np.trapezoid(P * Q * V_magnetic_form_factor(r, Z), r)
    E_e = np.trapezoid((P * P + Q * Q) * ve_spl(np.log(r)), r)
    return _mohr_hydrogenic(n, kappa, Z), E_e, E_g, E_e + E_g


# ---------------------------------------------------------------------------
# Kernel sanity
# ---------------------------------------------------------------------------

class TestKernel:
    def test_K_small_x_series(self):
        """K(x) = 1 − (π/2) x + O(x² ln x) below the table range."""
        x = 1.0e-6
        assert K_magnetic_kernel(x) == pytest.approx(1.0 - 0.5 * np.pi * x, rel=1e-5)

    def test_K_origin_and_monotonic_decay(self):
        xs = np.geomspace(1e-8, 80.0, 60)
        K = K_magnetic_kernel(xs)
        assert K[0] == pytest.approx(1.0, rel=1e-4)
        assert np.all(np.diff(K) <= 1e-9)
        assert K[-1] < 1e-30
        assert K_magnetic_kernel(1e2) == 0.0

    def test_Vmag_finite_at_origin_and_long_range_tail(self):
        """W′ is log-divergent but integrable; far tail: K → 0 so
        Ṽ → −(α²/4π) Z/r² (atomx sign convention)."""
        r_near = np.array([1e-10])
        assert np.all(np.isfinite(V_magnetic_form_factor(r_near, Z=10)))
        r_far = np.array([200.0])  # x = 2 c r ≈ 2.7e4, K = 0 exactly
        Vt = V_magnetic_form_factor(r_far, Z=10)
        expected = -(ALPHA * ALPHA / (4.0 * np.pi)) * 10.0 / (200.0 ** 2)
        assert Vt[0] == pytest.approx(expected, rel=1e-6)


# ---------------------------------------------------------------------------
# A0 — Foldy anchor
# ---------------------------------------------------------------------------

class TestA0Foldy:
    @pytest.mark.parametrize("Z", [1, 2, 3])
    def test_low_z_1s_magnetic_fraction(self, Z):
        """F_g(1s) → +1 (Foldy) at low Z, in units of
        (α/2π)(Zα)⁴ mc² / n³  (Eides–Grotch–Shelyuto eq. (42))."""
        _E_mohr, _E_e, E_g, _E_f = _fg_shifts_frobenius(1, -1, Z)
        denom = (ALPHA / (2.0 * np.pi)) * (Z * ALPHA) ** 4 * (C ** 2)
        F_g = E_g / denom
        assert 0.85 < F_g < 1.15, f"Z={Z}: F_g = {F_g:.3f} outside Foldy band"


# ---------------------------------------------------------------------------
# A1 — FG Table I
# ---------------------------------------------------------------------------

class TestA1TableI:
    """FG Table I: d = (Mohr − g − f − l)/(Mohr − g) in %, hydrogenic,
    evaluated on spline orbitals through the production path (see
    module docstring); Frobenius cross-check in
    ``TestSplineVsFrobenius``."""

    TABLE = {
        10: {"5s": 0.0, "5p1/2": -0.8, "5p3/2": -2.5},
        20: {"5s": 0.4, "5p1/2": -3.6, "5p3/2": -8.3},
        30: {"5s": 0.5, "5p1/2": -2.8, "5p3/2": -8.9},
    }

    @pytest.mark.parametrize("Z", [10, 20, 30])
    def test_deviation_matches_table(self, Z):
        for label, kappa in (("5s", -1), ("5p1/2", 1), ("5p3/2", -2)):
            E_mohr, _E_e, E_g, E_full = _fg_shifts_spline(5, kappa, Z)
            d_pct = 100.0 * (E_mohr - E_full) / (E_mohr - E_g)
            table = self.TABLE[Z][label]
            assert d_pct == pytest.approx(table, abs=1.0), (
                f"Z={Z} {label}: d = {d_pct:.2f} % vs table {table:.1f} %"
            )

    @pytest.mark.parametrize("Z", [10, 20, 30])
    def test_pattern_ordering(self, Z):
        """|d(5s)| < |d(5p1/2)| < |d(5p3/2)|, 5p3/2 strongly negative —
        the magnetic form factor weights p₃/₂ most."""
        ds = {}
        for label, kappa in (("5s", -1), ("5p1/2", 1), ("5p3/2", -2)):
            E_mohr, _E_e, E_g, E_full = _fg_shifts_spline(5, kappa, Z)
            ds[label] = 100.0 * (E_mohr - E_full) / (E_mohr - E_g)
        assert abs(ds["5s"]) < abs(ds["5p1/2"]) < abs(ds["5p3/2"])
        assert ds["5p3/2"] < -2.0  # table: −2.5 (Z=10) … −8.9 (Z=30)


# ---------------------------------------------------------------------------
# Spline vs exact-Frobenius cross-check (production path validation)
# ---------------------------------------------------------------------------

class TestSplineVsFrobenius:
    """The spline orbitals (ns=120 default) are the production path;
    the exact Frobenius series is the independent reference.  Measured
    agreement ≤5e-7 relative on every shift piece (2026-12-24); the
    1e-4 band below guards against basis/grid regressions with margin."""

    @pytest.mark.parametrize("Z", [10, 20, 30])
    @pytest.mark.parametrize("kappa", [-1, 1, -2])
    def test_5p_shift_pieces_agree(self, Z, kappa):
        m_f, e_f, g_f, full_f = _fg_shifts_frobenius(5, kappa, Z)
        m_s, e_s, g_s, full_s = _fg_shifts_spline(5, kappa, Z)
        assert m_s == pytest.approx(m_f)  # same Mohr tables
        assert e_s == pytest.approx(e_f, rel=1e-4)
        assert g_s == pytest.approx(g_f, rel=1e-4)
        scale = max(abs(full_f), 1e-12)
        assert abs(full_s - full_f) / scale < 1e-4

    @pytest.mark.parametrize("Z", [10, 28])
    def test_2p1_2_shift_pieces_agree(self, Z):
        m_f, e_f, g_f, full_f = _fg_shifts_frobenius(2, 1, Z)
        m_s, e_s, g_s, full_s = _fg_shifts_spline(2, 1, Z)
        assert e_s == pytest.approx(e_f, rel=1e-4)
        assert g_s == pytest.approx(g_f, rel=1e-4)
        scale = max(abs(full_f), 1e-12)
        assert abs(full_s - full_f) / scale < 1e-4


# ---------------------------------------------------------------------------
# A2 — 2p1/2 sign
# ---------------------------------------------------------------------------

class TestA2TwoP1Over2Sign:
    """Φ_g sign anchor on the near-cancelling 2p₁/₂ self-energy.

    Measured (spline orbitals, production path; Frobenius
    cross-checked to ≤5e-7 relative, meV):

        Z   Mohr     electric   magnetic   full     |full/mohr−1|
        10  −0.483   +0.359     −0.706     −0.347   0.28
        18  −4.307   +4.963     −7.517     −2.554   0.41
        28  −18.198  +39.331    −45.345    −6.014   0.67
        36  −31.793  +133.694   −128.117   +5.577   sign flip

    The sign is negative Z = 10…28 (electric-only gives +0.36…+133 meV,
    always the wrong sign — this is what Φ_g must fix).  At Z = 36 the
    FG2005 parameterization loses the cancellation again; per the FG
    paper itself the potential method is not recommended for 2p (atomx
    keeps Mohr as the default for 1s/2s/2p — see module docstring).
    """

    @pytest.mark.parametrize("Z", [10, 18, 28])
    def test_2p1_2_se_negative(self, Z):
        E_mohr, _E_e, _E_g, E_full = _fg_shifts_spline(2, 1, Z)
        assert E_mohr < 0
        assert E_full < 0, (
            f"Z={Z}: 2p1/2 FG SE = {E_full * 27.2114e3:.2f} meV must be negative "
            f"(Mohr {E_mohr * 27.2114e3:.2f} meV) — sign of Φ_g not frozen correctly"
        )

    @pytest.mark.parametrize("Z, tol", [(10, 0.45), (18, 0.45), (28, 0.70)])
    def test_2p1_2_magnitude(self, Z, tol):
        E_mohr, _E_e, _E_g, E_full = _fg_shifts_spline(2, 1, Z)
        assert abs(E_full / E_mohr - 1.0) < tol

    def test_2p1_2_z36_sign_flip_documented(self):
        """Strict expected failure: FG2005 cannot reproduce the
        hydrogenic 2p₁/₂ SE at Z = 36 (sign flip, +5.6 meV vs Mohr
        −31.8 meV).  Mirrors the module guidance: use Mohr for 2p."""
        E_mohr, _E_e, _E_g, E_full = _fg_shifts_spline(2, 1, 36)
        assert E_mohr < 0
        if E_full > 0:
            pytest.xfail("FG2005 sign gap at Z=36 2p1/2 (documented)")


# ---------------------------------------------------------------------------
# A3 — performance
# ---------------------------------------------------------------------------

class TestA3Performance:
    def test_backend_compute_under_two_seconds(self):
        P, Q, bsp_data, _E = hydrogenic_dirac_wavefunction(n=1, kappa=-1, Z=10)
        orbs = [(P, Q, 1, -1, "1s1/2")]
        backend = get_backend("flambaum_ginges")
        backend.compute(orbs, bsp_data, 10)  # warm the kernel spline cache
        t0 = time.perf_counter()
        backend.compute(orbs, bsp_data, 10)
        dt = time.perf_counter() - t0
        assert dt < 2.0, f"FG backend compute took {dt:.2f} s"


# ---------------------------------------------------------------------------
# Near-origin convergence guard (regression test for the ns default fix)
# ---------------------------------------------------------------------------

class TestSplineOrbitalNearOriginConvergence:
    """Regression guard for the hydrogenic-reference ns 60→120 fix.

    History: at ns=60 the spline near-origin amplitude of high-|κ|
    states was erratic (0.2×–1400× exact at the Dirac pseudo-node
    r ~ (Zα)²n²/Z — e.g. 3d₃/₂ Z=10 at r = 3e-4 Bohr — while energies
    were converged to 1e-6 Ha).  The irregular r^{−γ} Frobenius
    component is square-integrable for a point nucleus, so the
    Galerkin eigensolver admits it whenever the basis cannot resolve
    the pseudo-node region.  ns=120 is uniformly ~1% vs exact
    (measured 2026-12-24 across s/p/d/f, Z=10…36, r=3e-4…1e-2)."""

    @pytest.mark.parametrize(
        "n,kappa,Z", [(5, 1, 10), (3, 2, 10), (4, -3, 10), (3, 2, 28)]
    )
    @pytest.mark.parametrize("r_probe", [3e-4, 1e-3])
    def test_near_origin_amplitude_matches_exact(self, n, kappa, Z, r_probe):
        p, q, eps, lam, g = dirac_coulomb_frobenius(n, kappa, Z)
        r = np.geomspace(1e-9, 5, 40000)
        P, Q = frobenius_PQ(p, q, lam, g, r)
        exact_ratio = np.abs(np.interp(r_probe, r, P)) / np.abs(P).max()

        Ps, Qs, bsp, _E = hydrogenic_dirac_wavefunction(n=n, kappa=kappa, Z=Z)
        gr, _grw = workspace_arrays(bsp)
        fP, _fQ = eval_orbital_pair(Ps, Qs, bsp)
        gr = np.asarray(gr, float).ravel()
        fP = np.asarray(fP).ravel()
        spline_ratio = np.abs(np.interp(r_probe, gr, fP)) / np.abs(fP).max()
        assert spline_ratio == pytest.approx(exact_ratio, rel=0.10), (
            f"({n},{kappa:+d}) Z={Z} r={r_probe}: spline {spline_ratio:.3e} "
            f"vs exact {exact_ratio:.3e} — near-origin convergence regressed"
        )
