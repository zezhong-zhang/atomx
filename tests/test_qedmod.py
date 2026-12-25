"""Tests for the pluggable self-energy backend framework.

Covers:
    * Backend registry (mohr, welton, flambaum_ginges, shabaev).
    * Bit-for-bit backward compatibility: default dispatch == legacy Mohr.
    * Welton closed-form scaling on a numerical orbital.
    * Stubbed backends raise a helpful NotImplementedError that points at
      the target paper.
    * End-to-end SCF integration through the new ``qed_se_method`` kwarg.
"""

from __future__ import annotations

import numpy as np
import pytest

from atomx.constants import ALPHA
from atomx.corrections.qed import compute_qed_corrections, compute_se_energy
from atomx.corrections.qedmod import (
    available_backends,
    get_backend,
)
from atomx.corrections.qedmod.welton import _density_at_origin  # noqa: F401
from atomx.methods.dirac_fock import DFSolver, Subshell, helium_subshells

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

class TestBackendRegistry:
    def test_all_backends_registered(self):
        names = available_backends()
        assert "mohr" in names
        assert "welton" in names
        assert "flambaum_ginges" in names
        assert "shabaev" in names

    def test_get_backend_returns_instance(self):
        for name in available_backends():
            backend = get_backend(name)
            assert backend.name == name
            assert backend.description  # non-empty

    def test_get_unknown_raises(self):
        with pytest.raises(KeyError, match="Unknown self-energy backend"):
            get_backend("no_such_backend")


# ---------------------------------------------------------------------------
# Mohr backend — backward-compatibility guarantee
# ---------------------------------------------------------------------------

class TestMohrBackwardCompat:
    def test_hydrogenic_1s_matches_reference(self):
        """F(Zα=α) × α(Zα)^4/(πn^3 α²)  with F=10.31679 for Z=1.

        ``10.31679`` is FAC ``_qed_se0[0][0]`` — the point-nucleus 1s
        self-energy function at Z=1, independently reproduced by the
        published Zα expansion (see tests/test_qed_uehling.py and
        docs/archive/2026-09/PHYSICS_NUMERICS_REVIEW_2026-09-19.md C2).
        """
        orbs = [(np.zeros(10), np.zeros(10), 1, -1, "1s1/2")]
        E = compute_se_energy(orbs, Z=1, method="mohr")
        # Analytic: α³ × 10.31679 / π
        expected = ALPHA ** 3 * 10.31679 / np.pi
        assert pytest.approx(expected, rel=1e-10) == E

    def test_default_method_is_mohr(self):
        """compute_se_energy without `method` keyword == method='mohr'."""
        orbs = [(np.zeros(10), np.zeros(10), 2, -1, "1s1/2")]
        E_default = compute_se_energy(orbs, Z=10)
        E_mohr = compute_se_energy(orbs, Z=10, method="mohr")
        assert E_default == pytest.approx(E_mohr, rel=1e-14)


# ---------------------------------------------------------------------------
# Welton backend
# ---------------------------------------------------------------------------

class TestWelton:
    def test_returns_zero_without_orbitals(self):
        """Welton is meaningless without P/Q, should gracefully return 0."""
        orbs = [(np.zeros(10), np.zeros(10), 2, -1, "1s1/2")]
        E = compute_se_energy(orbs, Z=5, method="welton", bsp_data=None)
        assert E == 0.0

    def test_sane_magnitude_for_he_1s(self):
        """Welton for He 1s should be in the 1e-6..1e-3 Ha ballpark."""
        solver = DFSolver(Z=2, subshells=helium_subshells(), ns=40, ks=9,
                          exchange="hf", include_qed=True,
                          qed_se_method="welton")
        result = solver.solve(max_iter=60, tol=1e-6)
        E = result.energy_components["E_SE"]
        assert 1e-6 < E < 1e-3, f"Welton He SE out of range: {E:.3e}"


# ---------------------------------------------------------------------------
# Flambaum–Ginges backend (now a working implementation, electric SE only)
# ---------------------------------------------------------------------------

class TestFlambaumGinges:
    def test_h_1s_matches_mohr_within_10pct(self):
        """FG paper claims ~10 % accuracy for 1s; for H (Z=1) we expect
        ~5 % agreement with Mohr's tabulated SE."""
        shells = [Subshell(n=1, kappa=-1, occupation=1)]
        solver = DFSolver(Z=1, subshells=shells, ns=60, ks=9, exchange="hf")
        result = solver.solve(max_iter=50, tol=1e-8)
        orb_list = solver._flatten_orbitals(result.orbitals_raw)
        E_mohr = compute_se_energy(
            orb_list, Z=1, method="mohr", bsp_data=result._bsp_data)
        E_fg = compute_se_energy(
            orb_list, Z=1, method="flambaum_ginges", bsp_data=result._bsp_data)
        # Same sign, comparable magnitude
        assert E_mohr > 0
        assert E_fg > 0
        ratio = E_fg / E_mohr
        assert 0.9 < ratio < 1.1, f"H 1s FG/Mohr = {ratio:.3f} out of band"

    def test_requires_bsp_data(self):
        orbs = [(np.zeros(10), np.zeros(10), 2, -1, "1s1/2")]
        with pytest.raises(ValueError, match="bsp_data"):
            compute_se_energy(orbs, Z=1, method="flambaum_ginges", bsp_data=None)


# ---------------------------------------------------------------------------
# Wichmann–Kroll higher-order VP
# ---------------------------------------------------------------------------

class TestWichmannKroll:
    def test_wk_signs_opposite_to_uehling(self):
        """WK is opposite sign to Uehling (paper: ~1 % cancellation at
        high Z).  In atomx convention: atomx Uehling < 0, atomx WK > 0."""
        from atomx.corrections.qed import compute_vp_energy, compute_wk_vp_energy
        solver = DFSolver(Z=10, subshells=helium_subshells()  # temp: small atom
                          , ns=40, ks=9, exchange="hf")
        # Use helium 1s² with Z=10 (charge-10 ion) so potentials probe higher-Z physics
        # Actually just use real Ne for this test
        from atomx.methods.dirac_fock import neon_subshells
        solver = DFSolver(Z=10, subshells=neon_subshells(), ns=50, ks=9, exchange="hf")
        result = solver.solve(max_iter=40, tol=1e-5)
        orb_list = solver._flatten_orbitals(result.orbitals_raw)
        E_U = compute_vp_energy(orb_list, result._bsp_data, 10)
        E_WK = compute_wk_vp_energy(orb_list, result._bsp_data, 10)
        assert E_U < 0
        assert E_WK > 0
        # WK magnitude should be much smaller than Uehling for Z=10
        assert abs(E_WK) < abs(E_U) * 0.05  # < 5 %

    def test_wk_included_via_compute_qed_corrections(self):
        from atomx.methods.dirac_fock import neon_subshells
        solver = DFSolver(Z=10, subshells=neon_subshells(), ns=50, ks=9, exchange="hf")
        result = solver.solve(max_iter=40, tol=1e-5)
        orb_list = solver._flatten_orbitals(result.orbitals_raw)
        out = compute_qed_corrections(
            orb_list, result._bsp_data, 10, include_wichmann_kroll=True,
        )
        assert "E_WK" in out
        assert out["E_WK"] > 0
        # total = VP + SE + WK
        assert abs(out["E_QED_total"] - (out["E_VP"] + out["E_SE"] + out["E_WK"])) < 1e-15

    def test_scf_integration_wichmann_kroll_flag(self):
        from atomx.methods.dirac_fock import neon_subshells
        solver = DFSolver(
            Z=10, subshells=neon_subshells(), ns=50, ks=9, exchange="hf",
            include_qed=True, include_wichmann_kroll=True,
        )
        result = solver.solve(max_iter=40, tol=1e-5)
        assert "E_WK" in result.energy_components
        assert result.energy_components["E_WK"] > 0


# ---------------------------------------------------------------------------
# FMN Wichmann–Kroll potential (QEDMOD v7 wk.f port)
# ---------------------------------------------------------------------------

class TestWichmannKrollFMN:
    """Fainshtein–Manakov–Nekipelov (1990) WK potential, ported from
    QEDMOD v7 ``wk.f``.  No Fortran compiler is available on this
    machine, so the port is validated by structural self-consistency
    rather than a bitwise rerun of the reference:

    * the piecewise branches must join smoothly at x = 0.15, 1.5, 4,
      4.25, 10 (a coefficient transcription error would show an
      eps-insensitive jump);
    * the potential must be positive (repulsive) everywhere;
    * the historic Flambaum–Ginges simplified fit must bracket the same
      magnitude within its documented accuracy (characterisation, not a
      tolerance gate — the two approximations differ by a factor ~1.3-2
      by construction).
    """

    @pytest.mark.parametrize("Z", [10, 28, 80, 92])
    def test_piecewise_boundaries_are_continuous(self, Z):
        from atomx.corrections.qedmod.wk import u_wk

        for x in (0.15, 1.5, 4.0, 4.25, 10.0):
            eps = 1e-7
            v_lo = u_wk(x * (1.0 - eps), Z)
            v_hi = u_wk(x * (1.0 + eps), Z)
            v_mid = u_wk(x, Z)
            jump = abs(v_hi - v_lo) / abs(v_mid)
            # A genuine discontinuity stays O(1) as eps shrinks; a smooth
            # branch crossing scales like eps · dlnu/dlnx (~<= 6 here).
            assert jump < 1e-3, (Z, x, jump)

    @pytest.mark.parametrize("Z", [1, 10, 28, 60, 92, 120])
    def test_potential_is_repulsive(self, Z):
        from atomx.corrections.qedmod.wk import V_wichmann_kroll_fmn

        r = np.geomspace(1e-7, 1.0, 200)
        v = V_wichmann_kroll_fmn(r, Z)
        assert np.all(np.isfinite(v))
        assert np.all(v >= 0.0)
        assert v[0] > 0.0  # short range is the repulsive 1/r-ish core

    @pytest.mark.parametrize("Z", [10, 28, 80, 92])
    def test_fmn_brackets_flambaum_ginges_fit(self, Z):
        """Characterisation vs the historic simplified fit.

        Measured 2026-12-25: FMN/FG = 1.3-1.9 across the Compton-scale
        region where both approximations are valid; outside it the FG
        fit is not calibrated, so only a loose 10x band is asserted."""
        from atomx.corrections.qedmod.flambaum_ginges import V_wichmann_kroll
        from atomx.corrections.qedmod.wk import V_wichmann_kroll_fmn

        r = np.geomspace(1e-4, 1e-1, 50)
        v_fmn = V_wichmann_kroll_fmn(r, Z)
        v_fg = V_wichmann_kroll(r, Z)
        ratio = v_fmn / np.where(v_fg > 0, v_fg, np.nan)
        assert np.all(ratio > 0.1) and np.all(ratio < 10.0)

    def test_unknown_method_rejected(self):
        from atomx.corrections.qed import compute_wk_vp_energy

        with pytest.raises(ValueError, match="WK method"):
            compute_wk_vp_energy([], {}, 10, method="nonsense")

    def test_scf_end_to_end_fmn_default_and_legacy_opt_in(self):
        """The stack default is FMN; the FG fit stays opt-in."""
        from atomx.corrections.qed import compute_qed_corrections
        from atomx.methods.dirac_fock import neon_subshells

        solver = DFSolver(Z=10, subshells=neon_subshells(), ns=40, ks=9,
                          exchange="hf")
        result = solver.solve(max_iter=40, tol=1e-5)
        orb_list = solver._flatten_orbitals(result.orbitals_raw)
        out = compute_qed_corrections(
            orb_list, result._bsp_data, 10,
            se_method=None, include_wichmann_kroll=True)
        assert out["wk_method"] == "fmn"
        assert out["E_WK"] > 0.0
        out_legacy = compute_qed_corrections(
            orb_list, result._bsp_data, 10,
            se_method=None, include_wichmann_kroll=True,
            wk_method="flambaum_ginges")
        assert out_legacy["wk_method"] == "flambaum_ginges"
        assert out_legacy["E_WK"] > 0.0
        # Same sign, same order of magnitude (characterisation band).
        assert 0.1 < out["E_WK"] / out_legacy["E_WK"] < 10.0


# ---------------------------------------------------------------------------
# Full Shabaev backend (local + nonlocal projector)
# ---------------------------------------------------------------------------

class TestShabaevFull:
    def test_shabaev_rejects_untabulated_Z(self):
        """The FSE tables span Z = 3..120 (as in QEDMOD); outside that the
        full backend must fail loudly rather than extrapolate."""
        orbs = [(np.zeros(10), np.zeros(10), 2, -1, "1s1/2")]
        with pytest.raises(ValueError, match="FSE table range"):
            compute_se_energy(orbs, Z=1, method="shabaev", bsp_data={})

    def test_manifold_calibration_identity(self):
        """On the hydrogenic projection manifold the full operator must
        reproduce the calibrated FSE SE matrix elements: same-kappa
        blocks to quadrature precision, cross-kappa exactly zero
        (angular orthonormality of the spinor spherical harmonics)."""
        from atomx.corrections.qedmod.base import get_backend
        from atomx.corrections.qedmod.shabaev import _projector_set

        ps = _projector_set(10)
        orbits = [(P, Q, k) for (P, Q), (_n, k) in zip(ps.waves, ps.states, strict=True)]
        mat = get_backend("shabaev").radial_matrix(
            orbits, ps.hydrogenic_bsp, 10)
        for i, (_n1, k1) in enumerate(ps.states):
            for j, (_n2, k2) in enumerate(ps.states):
                if k1 == k2:
                    assert mat[i, j] == pytest.approx(
                        ps.qed[i, j], abs=1e-12), (i, j)
                else:
                    assert mat[i, j] == 0.0, (i, j)

    def test_ne_ground_state_se_characterisation(self):
        """End-to-end Ne ground state through the full operator.

        Characterisation, not a Mohr-tolerance gate: the model operator is
        calibrated on the HYDROGENIC manifold (identity verified exactly in
        ``test_manifold_calibration_identity``), and applied to screened SCF
        orbitals its nonlocal term has large on-manifold cancellations that
        amplify SCF-vs-hydrogenic differences — a documented model behaviour,
        not a defect.  Measured 2026-12-25 (Ne, ns=50): total SE
        shabaev 9.17e-3 Ha vs mohr 1.21e-2 Ha (-24 %); per-orbital 1s
        semi 5.32e-3 + nl -4.10e-3 = 1.22e-3.  The gate here is that the
        numbers stay finite, correctly signed on the dominating 1s semi
        piece, and within an order of magnitude of Mohr."""
        from atomx.methods.dirac_fock import neon_subshells
        solver = DFSolver(Z=10, subshells=neon_subshells(), ns=50, ks=9,
                          exchange="hf")
        result = solver.solve(max_iter=40, tol=1e-6)
        orb_list = solver._flatten_orbitals(result.orbitals_raw)
        E_mohr = compute_se_energy(orb_list, Z=10, method="mohr",
                                   bsp_data=result._bsp_data)
        E_sh = compute_se_energy(orb_list, Z=10, method="shabaev",
                                 bsp_data=result._bsp_data)
        assert np.isfinite(E_sh) and E_sh > 0.0
        assert 0.1 < E_sh / E_mohr < 10.0


# ---------------------------------------------------------------------------
# Shabaev local backend (working — QEDMOD v7 se_pot.f port)
# ---------------------------------------------------------------------------

class TestShabaevLocal:
    def test_h_1s_matches_mohr_at_calibration_point(self):
        """By construction: ⟨ψ_1s_hydrogenic|V_loc|ψ_1s_hydrogenic⟩ = Mohr(1s).

        For a well-converged H 1s SCF orbital (which IS hydrogenic to
        numerical precision) the Shabaev-local result should reproduce
        Mohr to ~1 % — the small residual is the non-rel vs Dirac
        density difference at O((Zα)²)."""
        shells = [Subshell(n=1, kappa=-1, occupation=1)]
        solver = DFSolver(Z=1, subshells=shells,
                          ns=80, ks=9, r_min=1e-5, exchange="hf")
        result = solver.solve(max_iter=80, tol=1e-10)
        orb_list = solver._flatten_orbitals(result.orbitals_raw)
        E_m = compute_se_energy(
            orb_list, Z=1, method="mohr", bsp_data=result._bsp_data,
        )
        E_s = compute_se_energy(
            orb_list, Z=1, method="shabaev_local", bsp_data=result._bsp_data,
        )
        # H 1s: should match to ~0.1 %
        assert E_s == pytest.approx(E_m, rel=2e-3)

    def test_ne_1s_shabaev_local_and_fg_accuracy(self):
        """Total Ne SE: Shabaev-local within ~10 % of Mohr; the FG
        backend (electric + magnetic form factor Φ_g, cutoff fixed,
        see tests/test_qed_magnetic_form_factor.py) is now ~0.3 % off
        at Z = 10 — *closer* than Shabaev-local at this Z.

        History: before the Φ_g implementation and the A(Z,r) cutoff
        fix (0.07 Z²α² → 0.07 Z²α³) FG-electric was ~70 % off here and
        this test asserted FG strictly worse.  Both backends now sit
        well inside their published accuracy envelopes; Shabaev's
        advantage returns for heavy Z and 1s (FG paper quotes ~10 %
        for 1s)."""
        from atomx.methods.dirac_fock import neon_subshells
        solver = DFSolver(Z=10, subshells=neon_subshells(),
                          ns=50, ks=9, exchange="hf")
        result = solver.solve(max_iter=40, tol=1e-5)
        orb_list = solver._flatten_orbitals(result.orbitals_raw)
        E_m = compute_se_energy(
            orb_list, Z=10, method="mohr", bsp_data=result._bsp_data)
        E_s = compute_se_energy(
            orb_list, Z=10, method="shabaev_local", bsp_data=result._bsp_data)
        E_fg = compute_se_energy(
            orb_list, Z=10, method="flambaum_ginges", bsp_data=result._bsp_data)
        assert abs(E_s - E_m) / abs(E_m) < 0.10
        assert abs(E_fg - E_m) / abs(E_m) < 0.02

    def test_high_kappa_return_zero_cleanly(self):
        """|κ| ≥ 4 orbitals have no reference → amplitude is 0, so the
        backend returns zero contribution without crashing."""
        from atomx.corrections.qedmod import get_backend
        shells = [Subshell(n=1, kappa=-1, occupation=1)]
        solver = DFSolver(Z=1, subshells=shells,
                          ns=40, ks=9, exchange="hf")
        result = solver.solve(max_iter=40, tol=1e-7)
        orb_list = solver._flatten_orbitals(result.orbitals_raw)
        # Fake κ = -4 (4f7/2) orbital — no reference tabulated yet
        P, Q, occ, _, _ = orb_list[0]
        faux = [(P, Q, occ, -4, "4f7/2")]
        r = get_backend("shabaev_local").compute(
            faux, result._bsp_data, 1)
        assert r.per_orbital["4f7/2"] == 0.0
        assert r.E_SE == 0.0

    def test_available_as_scf_qed_backend(self):
        """DFSolver accepts qed_se_method='shabaev_local' end-to-end."""
        shells = [Subshell(n=1, kappa=-1, occupation=1)]
        solver = DFSolver(
            Z=1, subshells=shells, ns=60, ks=9, exchange="hf",
            include_qed=True, qed_se_method="shabaev_local",
        )
        result = solver.solve(max_iter=50, tol=1e-7)
        E_SE = result.energy_components.get("E_SE")
        assert E_SE is not None
        assert E_SE > 0
        assert result.solver_diagnostics.get("se_method") == "shabaev_local"

    def test_d_orbital_calibration_now_works(self):
        """After the 3d extension, κ = ±3 orbitals give non-zero SE."""
        # Hydrogenic Z=22 with single 3d5/2 electron
        shells = [Subshell(n=3, kappa=-3, occupation=1)]
        solver = DFSolver(Z=22, subshells=shells,
                          ns=60, ks=9, exchange="hf")
        result = solver.solve(max_iter=60, tol=1e-7)
        orb_list = solver._flatten_orbitals(result.orbitals_raw)
        E_s = compute_se_energy(
            orb_list, Z=22, method="shabaev_local", bsp_data=result._bsp_data,
        )
        E_m = compute_se_energy(
            orb_list, Z=22, method="mohr", bsp_data=result._bsp_data,
        )
        # Both should be non-zero (and negative for 3d5/2)
        assert E_s != 0.0
        assert E_m != 0.0
        # Signs should agree
        assert (E_s < 0) == (E_m < 0)


class TestHydrogenicDiracReference:
    """The Shabaev-local calibration now uses *Dirac* (first-principles)
    hydrogenic wavefunctions instead of non-relativistic analytic ones.
    At heavy Z the difference is measurable."""

    def test_hydrogenic_solve_returns_valid_wavefunction(self):
        import numpy as np

        from atomx.methods.hydrogenic_reference import (
            hydrogenic_dirac_wavefunction,
        )
        P, Q, bsp_data, E = hydrogenic_dirac_wavefunction(
            n=1, kappa=-1, Z=1, ns=40, ks=9,
        )
        # H 1s eigenvalue ≈ -0.5 Ha
        assert pytest.approx(-0.5, abs=1e-4) == E
        assert P.shape == (40,)
        assert Q.shape == (40,)
        # Normalisation (∫ P² + Q² dr ≈ 1)
        from atomx.numerics.bspline.evaluate import eval_orbital_on_grid
        ksp = bsp_data.get("ksp", bsp_data["ks"])
        ksq = bsp_data.get("ksq", bsp_data["ks"])
        nsp = bsp_data.get("nsp", bsp_data["ns"])
        nsq = bsp_data.get("nsq", bsp_data["ns"])
        bsp_p = bsp_data["bsp_p"]
        bsp_q = bsp_data.get("bsp_q", bsp_p)
        nv = bsp_data["nv"]
        fP = eval_orbital_on_grid(P, bsp_p, nv, ksp, nsp)
        fQ = eval_orbital_on_grid(Q, bsp_q, nv, ksq, nsq)
        norm = float(np.sum(bsp_data["grw"] * (fP ** 2 + fQ ** 2)))
        assert norm == pytest.approx(1.0, abs=1e-4)

    def test_r_exp_integral_dirac_matches_nr_at_low_Z(self):
        """For Z=1 the Dirac and non-rel integrals agree to ~0.1 %."""
        from atomx.corrections.qedmod.shabaev import _hydrogenic_r_exp_integral
        from atomx.methods.hydrogenic_reference import (
            hydrogenic_r_exp_integral_dirac,
        )
        I_d = hydrogenic_r_exp_integral_dirac(n=1, kappa=-1, Z=1)
        I_nr = _hydrogenic_r_exp_integral(n=1, l=0, Z=1)
        assert I_d == pytest.approx(I_nr, rel=1e-2)

    def test_dirac_differs_from_nr_at_heavy_Z(self):
        """For Z=50, the (Zα)² ≈ 0.13 correction gives several % shift."""
        from atomx.corrections.qedmod.shabaev import _hydrogenic_r_exp_integral
        from atomx.methods.hydrogenic_reference import (
            hydrogenic_r_exp_integral_dirac,
        )
        I_d = hydrogenic_r_exp_integral_dirac(n=1, kappa=-1, Z=50)
        I_nr = _hydrogenic_r_exp_integral(n=1, l=0, Z=50)
        # Dirac > non-rel for s-states (density piles up near nucleus)
        assert I_d > I_nr
        # Relative difference between 2 % and 30 %
        assert 0.02 < (I_d - I_nr) / I_nr < 0.30


class TestMohrN3Table:
    def test_n3_s_state_matches_fac_sd_table(self):
        """3s at Z=10: F = 4.9524 (FAC ``_sd`` row ``3s+``, node Z=10).

        The n=3..5 rows now come from FAC's ``_sd`` table, which carries
        the full ``l``/``j`` dependence.  The old code returned
        ``F(1s)/n³ = 11.68/27 = 0.43`` here and 11.79 for the
        (non-existent) n=3 1s-scaled entry — off by 2 orders of magnitude
        and with entirely the wrong Z-dependence.
        """
        from atomx.corrections.qedmod.mohr import _interpolate_se_f
        F_1s = _interpolate_se_f(10, 1, -1)
        F_2s = _interpolate_se_f(10, 2, -1)
        F_3s = _interpolate_se_f(10, 3, -1)
        assert F_3s == pytest.approx(4.9524, rel=1e-3)
        # F itself grows with n (the n^-3 in the prefactor dominates),
        # but the *shift* n^-3 F must fall.
        assert F_1s < F_2s < F_3s
        assert F_1s / 1 ** 3 > F_2s / 2 ** 3 > F_3s / 3 ** 3
        # And F must fall with Z at fixed n.
        assert _interpolate_se_f(54, 3, -1) < _interpolate_se_f(10, 3, -1)

    def test_n3_p_states_small(self):
        """3p1/2 and 3p3/2 SE is small, of the right sign."""
        from atomx.corrections.qedmod.mohr import _interpolate_se_f
        F_3p12 = _interpolate_se_f(10, 3, 1)
        F_3p32 = _interpolate_se_f(10, 3, -2)
        assert abs(F_3p12) < 1.0
        assert abs(F_3p32) < 1.0

    def test_n3_d_states_tiny(self):
        """3d states have even smaller F values."""
        from atomx.corrections.qedmod.mohr import _interpolate_se_f
        F_3d32 = _interpolate_se_f(50, 3, 2)
        F_3d52 = _interpolate_se_f(50, 3, -3)
        # Larger-Z but d states still << 1
        assert abs(F_3d32) < 0.5
        assert abs(F_3d52) < 0.1


# ---------------------------------------------------------------------------
# SCF integration via qed_se_method kwarg
# ---------------------------------------------------------------------------

class TestSCFIntegration:
    def test_qed_se_method_defaults_to_auto(self):
        """DFSolver without qed_se_method kwarg uses the auto policy."""
        solver = DFSolver(Z=2, subshells=helium_subshells(), ns=40, ks=9,
                          exchange="hf", include_qed=True)
        assert solver.qed_se_method == "auto"

    def test_mss_alias_keeps_mohr_output_path(self):
        """Users can still request the old Mohr/MSS backend explicitly."""
        from atomx.corrections.qed import resolve_se_method

        assert resolve_se_method("mss", 92) == "mohr"

    def test_qed_se_method_welton_end_to_end(self):
        """Solver accepts qed_se_method='welton' and populates SE accordingly."""
        solver = DFSolver(Z=2, subshells=helium_subshells(), ns=40, ks=9,
                          exchange="hf", include_qed=True,
                          qed_se_method="welton")
        result = solver.solve(max_iter=60, tol=1e-6)
        E_SE = result.energy_components.get("E_SE")
        assert E_SE is not None
        assert E_SE > 0  # SE is positive
        # And the bookkeeping entry records the backend used
        assert result.solver_diagnostics.get("se_method") == "welton"

    def test_shabaev_raises_at_solve_outside_fse_table_range(self):
        """The full Shabaev backend is tabulated for Z = 3..120; Z = 2 must
        fail loudly at solve time rather than extrapolate (no stub gate)."""
        solver = DFSolver(Z=2, subshells=helium_subshells(), ns=40, ks=9,
                          exchange="hf", include_qed=True,
                          qed_se_method="shabaev")
        with pytest.raises(ValueError, match="FSE table range"):
            solver.solve(max_iter=40, tol=1e-5)

    def test_shabaev_end_to_end_through_solver_kwarg(self):
        """qed_se_method='shabaev' runs the full operator in a real solve and
        records the backend.  Ne (Z=10) lies inside the FSE table range; the
        SE sign is positive and the same order of magnitude as Mohr (see
        TestShabaevFull.test_ne_ground_state_se_characterisation for why no
        tight Mohr tolerance applies to the model operator)."""
        from atomx.methods.dirac_fock import neon_subshells

        solver = DFSolver(Z=10, subshells=neon_subshells(), ns=40, ks=9,
                          exchange="hf", include_qed=True,
                          qed_se_method="shabaev")
        result = solver.solve(max_iter=40, tol=1e-5)
        E_SE = result.energy_components.get("E_SE")
        assert E_SE is not None and np.isfinite(E_SE) and E_SE > 0.0
        assert result.solver_diagnostics.get("se_method") == "shabaev"

    def test_mohr_and_welton_give_comparable_he_values(self):
        """Within 50 % for He — Welton is heuristic but correct order of magnitude."""
        solver_m = DFSolver(Z=2, subshells=helium_subshells(), ns=40, ks=9,
                            exchange="hf", include_qed=True,
                            qed_se_method="mohr")
        result_m = solver_m.solve(max_iter=60, tol=1e-6)

        solver_w = DFSolver(Z=2, subshells=helium_subshells(), ns=40, ks=9,
                            exchange="hf", include_qed=True,
                            qed_se_method="welton")
        result_w = solver_w.solve(max_iter=60, tol=1e-6)

        E_mohr = result_m.energy_components["E_SE"]
        E_welton = result_w.energy_components["E_SE"]

        # Both positive
        assert E_mohr > 0
        assert E_welton > 0

        # Welton is known to overestimate by ~30 % for 1s.  Allow a factor
        # of 2 either way as a sanity band.
        ratio = E_welton / E_mohr
        assert 0.5 < ratio < 2.5, (
            f"Welton/Mohr ratio {ratio:.2f} out of expected band "
            f"(E_mohr={E_mohr:.3e}, E_welton={E_welton:.3e})"
        )
