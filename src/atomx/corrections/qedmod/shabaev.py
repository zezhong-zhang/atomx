"""Shabaev–Tupitsyn–Yerokhin model QED operator (local part).

Reference
---------
V. M. Shabaev, I. I. Tupitsyn, V. A. Yerokhin,
    "Model operator approach to the Lamb shift calculations in
    relativistic many-electron atoms",
    *Phys. Rev. A* **88**, 012513 (2013).
V. M. Shabaev, I. I. Tupitsyn, V. A. Yerokhin,
    "QEDMOD: Fortran program for calculating the model Lamb-shift
    operator", *Comput. Phys. Commun.* **189**, 175 (2015) — v7
    source at ``qedmod_v7/``.

Implementation source
---------------------
The local-operator form below is derived from QEDMOD v7
``f/potgen/se_pot.f``, subroutine ``local_se_pot``:

    vloc(i) = dexp(-r(i)*cl) * r(i)           ! line 189
    de      = sint(vloc, P, Q, P, Q, r, v)    ! overlap integral
    vloc0   = se_loc(il) / de                 ! amplitude A_κ

That is, the local potential kernel is ``r · exp(−r·c)`` (not just
``exp(−r·c)``), the overlap integral weighting is the Dirac density
``P² + Q²`` on an ``(r, dr)`` measure (no extra r factor), and the
amplitude is calibrated against the tabulated ``se_loc`` value for
the lowest-n reference of each κ.

Paper eqs. (13–14) define the structure; the explicit factor of r in
the kernel is a consequence of the Dirac-Coulomb reduction applied
inside QEDMOD.

Mohr-vs-Shabaev normalisation
-----------------------------
The Fortran ``FSE_dat`` (``f/potgen/fse_dat.f``) stores tabulated
``F_ik(Zα)`` values with the leading Bethe-logarithm term
``−(8/3)·ln(Z/c)`` **subtracted off** for smooth interpolation
(``fse_dat.f`` lines 33–50), then added back after interpolation.
This explains why Shabaev's raw tabulated ``F`` values differ from
Mohr's by a factor of ≈ 2.4 for s-states at Z=10; the Mohr
tabulation keeps the log *inside* ``F``.

Because Mohr's tabulation is what atomx already ships, we calibrate
``A_κ(Z)`` directly against it.  This is algebraically equivalent
to going through Shabaev's ``F_ik + log correction`` chain.

What this backend delivers
--------------------------
The ``"shabaev_local"`` backend implements the LOCAL piece of the
Shabaev model operator:

    V_{loc,κ}^{SE}(r) = A_κ(Z) · r · exp(−r·c)                       (1)

with ``c = 1/α = 137.036`` (speed of light in atomic units) and
``A_κ(Z)`` calibrated by

    ⟨ψ_{ref(κ)} | V_{loc,κ}^{SE} | ψ_{ref(κ)}⟩
                    =  E_SE^Mohr(n_ref, κ, Z)                       (2)

where ``ref(κ)`` is the lowest-n hydrogenic state with that κ
(1s₁/₂ for κ=−1, 2p₁/₂ for κ=+1, 2p₃/₂ for κ=−2) and
``E_SE^Mohr`` is the tabulated Mohr (1982/1992) self-energy.

For SCF orbital ``a`` the backend returns

    ⟨a | V_{loc,κ}^{SE} | a⟩
        = A_κ(Z) · ∫ [P_a²(r) + Q_a²(r)] · r · exp(−r·c) dr         (3)

Compared to the pure Mohr backend this is a systematic improvement
for any orbital that shares κ with the Mohr reference but differs
in principal quantum number or screening: the n⁻³ Mohr fallback is
replaced by the actual short-range density overlap on the SCF
wavefunction.

Deferred
--------
* The nonlocal projector term is now implemented in
  :class:`ShabaevBackend` (``"shabaev"``): a faithful port of QEDMOD v7
  ``se_pot.f:nonlocal_se_pot`` + ``fse_dat.f`` tables (see
  :mod:`atomx.corrections.qedmod.fse`).  The notes below document the
  QEDMOD v7 conventions preserved by that port.
* κ = ±2 reference integrals for hydrogenic 3d (not yet tabulated
  analytically here; κ = ±3 falls back to zero for now).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Tuple

import numpy as np

from atomx.constants import ALPHA, C
from atomx.corrections.qedmod.base import SEBackend, SEResult, register_backend
from atomx.corrections.qedmod.mohr import _interpolate_se_f

# ---------------------------------------------------------------------------
# QEDMOD projector-manifold constants (init_se)
# ---------------------------------------------------------------------------

#: ``kk_se(il)`` for il = 1..num_kappa(=5); κ = +3 exists in the array but
#: is never used (all loops stop at num_kappa).
_KK_SE = (-1, 1, -2, 2, -3)


def _l_of_kappa(kappa: int) -> int:
    """QEDMOD ``l = (|2κ+1| − 1)/2``."""
    return (abs(2 * kappa + 1) - 1) // 2


def _kappa_manifold() -> list[Tuple[int, int]]:
    """Projection manifold (n, κ): n = l+1..3 for each of ``_KK_SE``."""
    return [(n, kappa) for kappa in _KK_SE
            for n in range(_l_of_kappa(kappa) + 1, 4)]

# ---------------------------------------------------------------------------
# Non-relativistic hydrogenic ⟨r · exp(-r·c)⟩ analytic formulas
# ---------------------------------------------------------------------------

def _hydrogenic_r_exp_integral(n: int, l: int, Z: int) -> float:
    """Analytic non-rel ⟨r · exp(-r·c)⟩ for hydrogenic state (n, l) at Z.

    Computes  I(n, l, Z) = ∫₀^∞ P_{n,l}²(r) · r · exp(−c·r) dr
    with ``c = 1/α``.

    Covers the lowest-n reference for every Mohr-tabulated κ:
    1s, 2s, 2p.  Relativistic (P, Q) corrections are O((Zα)²) and
    are absorbed into the semi-empirical calibration against Mohr.
    """
    c = 1.0 / ALPHA

    if n == 1 and l == 0:
        # P_{1s}(r) = 2 Z^{3/2} r exp(-Zr)
        # ⟨r · exp(-cr)⟩ = ∫ 4 Z³ r³ exp(-(2Z+c)r) dr
        #                = 4 Z³ · 6 / (2Z+c)⁴ = 24 Z³ / (2Z+c)⁴
        denom = 2.0 * Z + c
        return 24.0 * Z ** 3 / denom ** 4

    if n == 2 and l == 0:
        # P_{2s}² = (Z³/2) r² (1 - Zr/2)² exp(-Zr)
        # ⟨r · exp(-cr)⟩ = (Z³/2) ∫ r³ (1 - Zr + Z²r²/4) exp(-β r) dr
        # with β = Z + c.
        # ∫r³·e^(-βr)dr = 6/β⁴
        # ∫r⁴·e^(-βr)dr = 24/β⁵
        # ∫r⁵·e^(-βr)dr = 120/β⁶
        beta = Z + c
        integrand = (6.0 / beta ** 4
                     - 24.0 * Z / beta ** 5
                     + 30.0 * Z ** 2 / beta ** 6)
        return 0.5 * Z ** 3 * integrand

    if n == 2 and l == 1:
        # P_{2p}²(r) = (Z⁵/24) r⁴ exp(-Zr)
        # ⟨r · exp(-cr)⟩ = (Z⁵/24) · ∫ r⁵ · exp(-β r) dr
        #                = (Z⁵/24) · 120/β⁶
        #                = 5 Z⁵ / β⁶
        beta = Z + c
        return 5.0 * Z ** 5 / beta ** 6

    if n == 3 and l == 2:
        # P_{3d}(r)  = (4/(81√30)) Z^{7/2} r³ exp(-Zr/3)
        # P_{3d}²    = (16/(81² · 30)) Z⁷ r⁶ exp(-2Zr/3)
        #            = (16/196830) Z⁷ r⁶ exp(-2Zr/3)
        # ⟨r · exp(-cr)⟩ = (16/196830) Z⁷ · ∫ r⁷ exp(-β r) dr   with β = 2Z/3 + c
        #                = (16/196830) Z⁷ · 7!/β⁸
        #                = (16 × 5040 / 196830) · Z⁷/β⁸
        #                = (80640 / 196830) · Z⁷/β⁸
        beta = (2.0 * Z) / 3.0 + c
        return (80640.0 / 196830.0) * Z ** 7 / beta ** 8

    if n == 3 and l == 1:
        # P_{3p}(r) = (4/(81√6)) Z^{3/2} (6 − Zr) (Zr) exp(-Zr/3)
        # P_{3p}²   = (16/(81²·6)) Z³ (6 − Zr)² (Zr)² exp(-2Zr/3)
        #           = (16/39366) Z⁵ r² (6 − Zr)² exp(-2Zr/3)
        # ⟨r · exp(-cr)⟩ = (16/39366) Z⁵ ∫ r³ (6 − Zr)² exp(-β r) dr
        #   with β = 2Z/3 + c,
        #   (6−Zr)² = 36 − 12Zr + Z²r²
        #   ∫r³ exp(-βr) dr = 6/β⁴
        #   ∫r⁴ exp(-βr) dr = 24/β⁵
        #   ∫r⁵ exp(-βr) dr = 120/β⁶
        beta = (2.0 * Z) / 3.0 + c
        moment = (36.0 * 6.0 / beta ** 4
                  - 12.0 * Z * 24.0 / beta ** 5
                  + Z ** 2 * 120.0 / beta ** 6)
        return (16.0 / 39366.0) * Z ** 5 * moment

    if n == 3 and l == 0:
        # P_{3s}(r) = (2/(81√3)) Z^{3/2} (27 − 18 Zr + 2 (Zr)²) exp(-Zr/3)
        # P_{3s}²   = (4/(81²·3)) Z³ (27 − 18Zr + 2 Z²r²)² exp(-2Zr/3)
        #           = (4/19683) Z³ (…)² exp(-2Zr/3)
        # Expand (27 − 18Zr + 2 Z²r²)² = 729 − 972 Zr + 432 (Zr)²
        #                                − 72 (Zr)³ + 4 (Zr)⁴.
        # ⟨r · exp(-cr)⟩ = (4/19683) Z³ ∫ r [729 − 972 Zr + …] · r² · exp(-β r) dr
        #   = (4/19683) Z³ ∫ [729 r³ − 972 Zr⁴ + 432 Z²r⁵
        #                       − 72 Z³ r⁶ + 4 Z⁴ r⁷] exp(-βr) dr
        beta = (2.0 * Z) / 3.0 + c
        moment = (
            729.0 * 6.0 / beta ** 4
            - 972.0 * Z * 24.0 / beta ** 5
            + 432.0 * Z ** 2 * 120.0 / beta ** 6
            - 72.0 * Z ** 3 * 720.0 / beta ** 7
            + 4.0 * Z ** 4 * 5040.0 / beta ** 8
        )
        return (4.0 / 19683.0) * Z ** 3 * moment

    # Higher n not implemented — caller falls back to 0
    return 0.0


def _reference_state_for_kappa(kappa: int) -> Tuple[int, int] | None:
    """Lowest-n hydrogenic reference (n, l) for κ.

    Returns ``None`` for κ without a Mohr reference + analytic integral.
    """
    if kappa == -1:
        return (1, 0)   # 1s₁/₂
    if kappa == +1:
        return (2, 1)   # 2p₁/₂ (non-rel shared with 2p)
    if kappa == -2:
        return (2, 1)   # 2p₃/₂ (non-rel shared with 2p)
    if kappa == +2:
        return (3, 2)   # 3d₃/₂ (non-rel shared with 3d)
    if kappa == -3:
        return (3, 2)   # 3d₅/₂ (non-rel shared with 3d)
    return None


@lru_cache(maxsize=128)
def _hydrogenic_r_exp_integral_dirac_cached(n: int, kappa: int, Z: int) -> float:
    """Cache the Dirac ab-initio reference integral per (n, κ, Z).

    Computes ``∫ [P² + Q²] · r · exp(−r·c) dr`` using a hydrogenic
    Dirac solve on the B-spline basis (first-principles, includes all
    (Zα)² relativistic corrections to the reference density).

    A failed solve propagates: silently substituting the non-relativistic
    analytic formula here would mis-calibrate ``A_κ(Z)`` at O((Zα)²) and
    the cache would make the degraded value permanent for the session.
    The explicit ``use_dirac_reference=False`` switch on the
    :class:`ShabaevLocalBackend` entries (forwarded to
    :func:`_amplitude_A_kappa`) remains the honest way to select the
    non-relativistic reference.
    """
    from atomx.methods.hydrogenic_reference import hydrogenic_r_exp_integral_dirac
    try:
        return hydrogenic_r_exp_integral_dirac(n, kappa, Z)
    except Exception as exc:
        raise RuntimeError(
            f"hydrogenic Dirac reference integral failed for "
            f"(n={n}, kappa={kappa}, Z={Z})"
        ) from exc


def _amplitude_A_kappa(
    Z: int, kappa: int,
    *, use_dirac_reference: bool = True,
) -> float:
    """Calibrated Shabaev amplitude ``A_κ(Z)`` per eq. (2).

    Implements the Fortran logic of QEDMOD ``local_se_pot``:

        vloc(r) = r · exp(−r·c)
        de      = ∫ [P_ref² + Q_ref²] · vloc(r) dr
        A_κ     = E_SE^Mohr(ref) / de

    By default uses the **Dirac ab-initio** reference density, which
    includes all (Zα)² corrections relative to the non-rel analytic
    form.  For heavy atoms this can differ from the non-rel value by
    ~10 % (1s at Z=92) to ~100 % (2p₁/₂ at Z=92).  Set
    ``use_dirac_reference=False`` to recover the faster non-rel form.

    Returns 0.0 for κ without a reference.
    """
    ref = _reference_state_for_kappa(kappa)
    if ref is None:
        return 0.0
    n_ref, l_ref = ref

    # Mohr SE of the reference, per electron, in Hartree.
    # E_SE = (α/π)(Zα)⁴/n³ · F · mc² = α³ Z⁴ F / (π n³)   (atomic units)
    F = _interpolate_se_f(Z, n_ref, kappa)
    E_ref = (ALPHA ** 3) * (Z ** 4) * F / (np.pi * n_ref ** 3)

    if use_dirac_reference:
        I_ref = _hydrogenic_r_exp_integral_dirac_cached(n_ref, kappa, Z)
    else:
        I_ref = _hydrogenic_r_exp_integral(n_ref, l_ref, Z)

    if I_ref <= 0:
        return 0.0
    return E_ref / I_ref


# ---------------------------------------------------------------------------
# Shabaev-local backend (working)
# ---------------------------------------------------------------------------

@register_backend
class ShabaevLocalBackend(SEBackend):
    """Local part of the Shabaev-Tupitsyn-Yerokhin model operator.

    Handles orbitals with κ ∈ {−1, +1, −2} (s₁/₂, p₁/₂, p₃/₂).
    Higher-|κ| orbitals return zero with a quiet skip; callers
    wanting d-orbital SE should use ``"mohr"`` until the non-local
    term is ported.
    """

    name = "shabaev_local"
    description = (
        "Shabaev-Tupitsyn-Yerokhin (PRA 88, 012513, 2013) LOCAL model "
        "operator V_{loc,κ}(r) = A_κ · r · exp(-r/λ_C) with A_κ "
        "Mohr-calibrated (via QEDMOD v7 se_pot.f logic).  "
        "Non-local projector term deferred."
    )

    def radial_matrix(self, orbitals, bsp_data, Z, *,
                      use_dirac_reference: bool = True):
        """Full local-model matrix for (P,Q,kappa) orbitals.

        Uses the same quadrature and calibration as ``compute``. The
        nonlocal part of the Shabaev operator remains absent.
        ``use_dirac_reference=False`` selects the non-relativistic
        analytic reference density in the ``A_κ`` calibration.
        """
        from atomx.numerics.radial_workspace import eval_orbital_pair, workspace_arrays

        gr, grw = workspace_arrays(bsp_data)
        weights = (grw * gr * np.exp(-C * gr)).ravel()
        waves = [eval_orbital_pair(p, q, bsp_data) for p, q, _ in orbitals]
        matrix = np.zeros((len(orbitals), len(orbitals)))
        for kappa in {orbital[2] for orbital in orbitals}:
            indices = [i for i, orbital in enumerate(orbitals) if orbital[2] == kappa]
            amplitude = _amplitude_A_kappa(
                Z, kappa, use_dirac_reference=use_dirac_reference)
            if amplitude == 0.:
                continue
            p = np.array([waves[i][0].ravel() for i in indices])
            q = np.array([waves[i][1].ravel() for i in indices])
            matrix[np.ix_(indices, indices)] = amplitude * (
                (p * weights) @ p.T + (q * weights) @ q.T)
        return (matrix + matrix.T) / 2

    def compute(self, orbitals, bsp_data, Z, *,
                use_dirac_reference: bool = True) -> SEResult:
        """Per-orbital local-model SE; ``use_dirac_reference=False`` selects
        the non-relativistic analytic reference density in the ``A_κ``
        calibration."""
        if bsp_data is None:
            raise ValueError(
                "shabaev_local backend requires bsp_data to evaluate "
                "⟨a|r·exp(-r/λ_C)|a⟩ on the radial grid."
            )

        from atomx.numerics.radial_workspace import eval_orbital_pair, workspace_arrays

        gr, grw = workspace_arrays(bsp_data)

        # V_loc kernel:  r · exp(−r·c),  c = 1/α
        r_exp_kernel = gr * np.exp(-C * gr)

        A_cache: Dict[int, float] = {}
        per_orbital: Dict[str, float] = {}
        E_SE = 0.0

        for P, Q, occ, kappa, label in orbitals:
            if np.max(np.abs(P)) < 1e-12:
                per_orbital[label] = 0.0
                continue

            if kappa not in A_cache:
                A_cache[kappa] = _amplitude_A_kappa(
                    Z, kappa, use_dirac_reference=use_dirac_reference)
            A_kap = A_cache[kappa]

            if A_kap == 0.0:
                per_orbital[label] = 0.0
                continue

            fP, fQ = eval_orbital_pair(P, Q, bsp_data)
            rho = fP * fP + fQ * fQ

            I_a = float(np.sum(grw * rho * r_exp_kernel))
            E_a = A_kap * I_a
            per_orbital[label] = E_a
            E_SE += occ * E_a

        return SEResult(
            E_SE=E_SE, per_orbital=per_orbital, method=self.name,
        )


# ---------------------------------------------------------------------------
# Full Shabaev operator: semi-local potential + nonlocal projector
# ---------------------------------------------------------------------------
#
# Faithful port of QEDMOD v7 f/potgen/se_pot.f:
#   * ``local_se_pot``    -> semi-local potential  vsemi_loc(r; κ) =
#                            A_semi_κ · r · e^{−r·c},  c = 1/α,
#                            A_semi_κ calibrated so that the lowest-n
#                            hydrogenic reference state of κ reproduces
#                            its FSE-tabulated SE (``se_loc``).
#   * ``nonlocal_se_pot`` -> V_nloc = Σ_{ab} |u_a⟩ D_ab ⟨u_b| with
#                            projected functions
#                              u_a,P = f_p · r·e^{−2Zr} · P_a / dn_a
#                              u_a,Q = f_q · r·e^{−2Zr} · Q_a / dn_a
#                            f_p = (1 − (−1)^{n−l})/2, f_q = 1 − f_p,
#                            dn_a = ∫(P_a u_P,a + Q_a u_Q,a) dr,
#                            S_ab = ⟨ψ_a|u_b⟩,  V_ab = ⟨ψ_a|vsemi(κ)|ψ_b⟩,
#                            G = S^{-1} (per κ block),
#                            D = G [ ½(QED + QEDᵀ) − V ] Gᵀ,
#                            QED_ab = FSE(κ, n_a, n_b; Z) × prefactor.
#
# The construction enforces ⟨ψ_a|V_semi + V_nloc|ψ_b⟩ = QED_ab exactly
# (within quadrature) on the hydrogenic projection manifold — that is
# the design property and the primary internal anchor.


@dataclass
class _ProjectorSet:
    """Precomputed hydrogenic manifold + D matrix for one Z (point nucleus)."""

    Z: int
    hydrogenic_bsp: dict            # shared B-spline workspace of the manifold
    states: list                    # [(n, kappa), ...] manifold order
    kappas: np.ndarray              # (n_states,) κ per manifold state
    waves: list                     # [(P_coeff, Q_coeff), ...] on manifold basis
    u_factors: list                 # [(factor_p, factor_q, dn), ...] per state
    semi_amplitude: Dict[int, float]  # κ -> A_semi
    qed: np.ndarray                 # (n_states, n_states) calibrated SE matrix
    D: np.ndarray                   # (n_states, n_states) κ-block-diagonal


def _manifold_waves(Z: int):
    """Solve the hydrogenic Dirac manifold on one shared workspace."""
    from atomx.methods.hydrogenic_reference import hydrogenic_dirac_wavefunction

    states = _kappa_manifold()
    waves, workspace = [], None
    for n, kappa in states:
        P, Q, bsp_data, _E = hydrogenic_dirac_wavefunction(n, kappa, Z)
        t_new = np.asarray(bsp_data["t"])
        if workspace is None:
            workspace = bsp_data
        else:
            t_old = np.asarray(workspace["t"])
            if t_new.shape != t_old.shape or not np.allclose(t_new, t_old, rtol=0, atol=1e-15):
                raise RuntimeError(
                    f"hydrogenic manifold grid mismatch at (n={n}, κ={kappa}, Z={Z})"
                )
        waves.append((np.asarray(P, dtype=float), np.asarray(Q, dtype=float)))
    return states, waves, workspace


def _eval_coeff_pair(P, Q, bsp_data, r):
    """Evaluate a (P, Q) coefficient pair on an arbitrary grid."""
    from scipy.interpolate import BSpline

    t = np.asarray(bsp_data["t"], dtype=float)
    tp = np.asarray(bsp_data.get("tp", t), dtype=float)
    ksp = bsp_data.get("ksp", bsp_data["ks"])
    ksq = bsp_data.get("ksq", bsp_data["ks"])
    nsp = bsp_data.get("nsp", bsp_data["ns"])
    nsq = bsp_data.get("nsq", bsp_data["ns"])
    spl_p = BSpline(tp, np.asarray(P[:nsp], dtype=float), ksp - 1, extrapolate=False)
    spl_q = BSpline(t, np.asarray(Q[:nsq], dtype=float), ksq - 1, extrapolate=False)
    return (np.nan_to_num(spl_p(r)), np.nan_to_num(spl_q(r)))


@lru_cache(maxsize=8)
def _projector_set(Z: int, ns: int = 120, ks: int = 9) -> _ProjectorSet:
    """Build the full projector set for nuclear charge ``Z`` (point nucleus).

    Mirrors QEDMOD ``init_se`` + ``local_se_pot`` + ``nonlocal_se_pot``.
    Requires Z in the FSE tabulated range [3, 120] (QEDMOD's tables do
    not extend below Z = 3 either).
    """
    from atomx.corrections.qedmod.fse import (
        fse_matrix_element,
        se_prefactor,
    )

    states, waves, bsp_data = _manifold_waves(Z)
    kappas = np.asarray([k for _, k in states], dtype=int)

    gr = bsp_data["gr"].ravel()
    grw = bsp_data["grw"].ravel()

    # --- calibrated QED matrix (init_se) -------------------------------
    qed = np.zeros((len(states), len(states)))
    for i, (n1, k1) in enumerate(states):
        for j, (n2, k2) in enumerate(states):
            if k2 != k1 or n2 < n1:
                continue
            F = fse_matrix_element(k1, n1, n2, Z)
            qed[i, j] = F * se_prefactor(Z, n1, n2)
            qed[j, i] = qed[i, j]

    # --- semi-local amplitudes (local_se_pot) --------------------------
    # lowest-n reference per κ: n_se = l + 1; amplitude = se_loc / ⟨r e^{-cr}⟩
    semi_amplitude: Dict[int, float] = {}
    r_exp_kernel = gr * np.exp(-C * gr)
    for kappa in _KK_SE:
        n_ref = _l_of_kappa(kappa) + 1
        idx = states.index((n_ref, kappa))
        P, Q = waves[idx]
        fP, fQ = _eval_coeff_pair(P, Q, bsp_data, gr)
        de = float(np.sum(grw * (fP * fP + fQ * fQ) * r_exp_kernel))
        if de <= 0.0:
            continue
        semi_amplitude[kappa] = qed[idx, idx] / de

    # --- projected functions u_a (nonlocal_se_pot) ---------------------
    # raw u = factor · r·e^{−2Zr} · (P or Q), factor alternates by n−l
    # parity; normalized so ⟨ψ_a|u_a⟩ = 1.  Only the scalar factors are
    # stored: u is re-evaluated on any grid as factor · r·e^{−2Zr} · ψ_a
    # through ψ_a's exact B-spline representation (no interpolation).
    u_factors = []
    u_waves = []
    for (n, kappa), (P, Q) in zip(states, waves, strict=True):
        l = _l_of_kappa(kappa)
        factor_p = (1.0 - (-1.0) ** (n - l)) / 2.0
        factor_q = (1.0 + (-1.0) ** (n - l)) / 2.0
        fP, fQ = _eval_coeff_pair(P, Q, bsp_data, gr)
        dw = gr * np.exp(-2.0 * Z * gr)
        uP = factor_p * dw * fP
        uQ = factor_q * dw * fQ
        dn = float(np.sum(grw * (fP * uP + fQ * uQ)))
        if abs(dn) < 1e-30:
            raise RuntimeError(
                f"projector normalisation vanished for (n={n}, κ={kappa}, Z={Z})"
            )
        u_factors.append((factor_p, factor_q, dn))
        u_waves.append((uP / dn, uQ / dn))

    # --- S, V, D --------------------------------------------------------
    n_states = len(states)
    S = np.zeros((n_states, n_states))
    V = np.zeros((n_states, n_states))
    for i, (_n1, k1) in enumerate(states):
        Pi, Qi = _eval_coeff_pair(*waves[i], bsp_data, gr)
        for j, (_n2, k2) in enumerate(states):
            if k2 != k1:
                continue
            Pj, Qj = _eval_coeff_pair(*waves[j], bsp_data, gr)
            S[i, j] = float(np.sum(grw * (Pi * u_waves[j][0] + Qi * u_waves[j][1])))
            A = semi_amplitude.get(k1, 0.0)
            V[i, j] = A * float(np.sum(
                grw * (Pi * Pj + Qi * Qj) * r_exp_kernel))

    D = np.zeros_like(S)
    for kappa in _KK_SE:
        idx = [i for i, k in enumerate(kappas) if k == kappa]
        if not idx:
            continue
        g_block = np.linalg.inv(S[np.ix_(idx, idx)])
        resid = 0.5 * (qed[np.ix_(idx, idx)] + qed[np.ix_(idx, idx)].T) \
            - V[np.ix_(idx, idx)]
        D[np.ix_(idx, idx)] = g_block @ resid @ g_block.T

    return _ProjectorSet(
        Z=Z,
        hydrogenic_bsp=bsp_data, states=states, kappas=kappas,
        waves=waves, u_factors=u_factors,
        semi_amplitude=semi_amplitude, qed=qed, D=D,
    )


def _u_on_grid(ps: _ProjectorSet, r: np.ndarray):
    """All projected functions on grid ``r``: (n_states, 2, len(r)).

    Exact construction: ``u = factor · r·e^{−2Zr} · (P_a or Q_a)`` with
    the hydrogenic orbital evaluated through its own B-spline expansion
    on ``r`` — no interpolation of tabulated values.
    """
    r = np.asarray(r, dtype=float)
    dw = r * np.exp(-2.0 * ps.Z * r)
    out = np.zeros((len(ps.states), 2, r.size))
    for a, ((P, Q), (factor_p, factor_q, dn)) in enumerate(
            zip(ps.waves, ps.u_factors, strict=True)):
        fP, fQ = _eval_coeff_pair(P, Q, ps.hydrogenic_bsp, r)
        out[a, 0] = factor_p * dw * fP / dn
        out[a, 1] = factor_q * dw * fQ / dn
    return out


@register_backend
class ShabaevBackend(SEBackend):
    """Full Shabaev–Tupitsyn–Yerokhin model operator (semi-local + nonlocal).

    Faithful port of QEDMOD v7 ``f/potgen/se_pot.f`` onto atomx's
    B-spline hydrogenic solver and the parsed FSE tables
    (:mod:`atomx.corrections.qedmod.fse`).  By construction the operator
    reproduces the tabulated hydrogenic SE matrix elements
    ``⟨n1κ|V|n2κ⟩`` on the projection manifold (n ≤ 3,
    κ ∈ {−1, 1, −2, 2, −3}) exactly (within quadrature); off-manifold
    and valence physics follows from the model's r·e^{−r/λ} local piece
    plus the separable rest.

    Point nucleus only (the extended-nucleus FSE correction table is
    ported but not yet wired).  Requires 3 <= Z <= 120, the FSE
    tabulated range.
    """

    name = "shabaev"
    description = (
        "Shabaev-Tupitsyn-Yerokhin model QED operator (PRA 88, 012513, "
        "2013; QEDMOD CPC 189, 175, 2015) — semi-local r*exp(-r/lam_C) "
        "potential plus nonlocal separable projector, FSE-table "
        "calibrated (point nucleus, 3 <= Z <= 120)."
    )

    def _check_Z(self, Z: int) -> int:
        Z = int(Z)
        if not (3 <= Z <= 120):
            raise ValueError(
                f"shabaev backend requires 3 <= Z <= 120 (FSE table range); "
                f"got Z={Z}. Use 'shabaev_local' or 'mohr' outside it."
            )
        return Z

    def radial_matrix(self, orbitals, bsp_data, Z):
        """Full ⟨a|V_semi + V_nloc|b⟩ matrix for (P,Q,kappa) orbitals."""
        from atomx.numerics.radial_workspace import eval_orbital_pair, workspace_arrays

        Z = self._check_Z(Z)
        ps = _projector_set(Z)
        gr, grw = workspace_arrays(bsp_data)
        weights = grw.ravel()
        waves = [eval_orbital_pair(p, q, bsp_data) for p, q, _ in orbitals]

        matrix = np.zeros((len(orbitals), len(orbitals)))

        # --- semi-local part (κ-diagonal local potential) -------------
        r_exp_kernel = gr.ravel() * np.exp(-C * gr.ravel())
        for kappa in {orb[2] for orb in orbitals}:
            idx = [i for i, orb in enumerate(orbitals) if orb[2] == kappa]
            A = ps.semi_amplitude.get(kappa, 0.0)
            if A == 0.0:
                continue
            p = np.array([waves[i][0].ravel() for i in idx])
            q = np.array([waves[i][1].ravel() for i in idx])
            matrix[np.ix_(idx, idx)] += A * (
                (p * (weights * r_exp_kernel)) @ p.T
                + (q * (weights * r_exp_kernel)) @ q.T)

        # --- nonlocal separable part ----------------------------------
        u = _u_on_grid(ps, gr.ravel())          # (n_states, 2, n_grid)
        p_all = np.array([w[0].ravel() for w in waves])
        q_all = np.array([w[1].ravel() for w in waves])
        o_p = (u[:, 0] * weights) @ p_all.T      # (n_states, n_orb)
        o_q = (u[:, 1] * weights) @ q_all.T
        O = (o_p + o_q).T                        # (n_orb, n_states)
        # Angular selection: the spinor matrix element <chi_{k}|u_{k_a}>
        # vanishes for kappa_a != kappa by orthonormality of the spinor
        # spherical harmonics.  The raw radial integral is nonzero across
        # kappa (u is just a radial function), so it must be zeroed here;
        # without this the operator spuriously couples different-kappa
        # orbitals and breaks the manifold calibration identity.
        orb_kappas = np.asarray([orb[2] for orb in orbitals])
        O[orb_kappas[:, None] != ps.kappas[None, :]] = 0.0
        matrix += O @ ps.D @ O.T
        return 0.5 * (matrix + matrix.T)

    def compute(self, orbitals, bsp_data, Z) -> SEResult:
        Z = self._check_Z(Z)
        if bsp_data is None:
            raise ValueError(
                "shabaev backend requires bsp_data to evaluate the model "
                "operator on the radial grid."
            )
        matrix = self.radial_matrix(
            [(p, q, k) for p, q, _, k, _ in orbitals], bsp_data, Z)
        per_orbital = {
            label: float(matrix[i, i])
            for i, (_p, _q, _occ, _k, label) in enumerate(orbitals)
        }
        E_SE = float(sum(
            occ * per_orbital[label]
            for _p, _q, occ, _k, label in orbitals))
        return SEResult(E_SE=E_SE, per_orbital=per_orbital, method=self.name)
