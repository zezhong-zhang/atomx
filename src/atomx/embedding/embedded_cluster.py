"""Ligand-field d-d multiplets of transition-metal ions in ionic crystals: method front end.

One call, several methods; the default is the most physical method that currently passes its
symmetry and convergence gates::

    from atomx.embedding import embedded_cluster as lf
    res = lf.d_d_excitations("NiO")                    # default method (DEFAULT_METHOD)
    res.ligand_field                                   # 10Dq, B (Tanabe-Sugano fit, d8)
    lf.d_d_excitations("NiO", method="casscf-d", basis="fast")
    lf.list_methods()

Methods (``METHODS``; all embedded [ML6] cluster wave-function methods, no DFT and no double
counting, engine :mod:`atomx.providers.pyscf_embedded_cluster`).  States are defined by symmetry:
D2h-pure components of the Oh multiplets, equal-weight SA-CASSCF over the whole high-spin
manifold, SC-NEVPT2 per pure component (state-specific NEVPT2 is not invariant under rotations
inside a degenerate manifold; Davidson mixtures shifted NiO E(3T2) by ~0.2 eV).

=============  =====================================  ==========================================
name           model                                  NiO E(3T2) (exp ~1.1 eV); spin-free, eV
=============  =====================================  ==========================================
nevpt2         SC-NEVPT2, CAS(n_d+4, 12) 3d+3d'+eg-L  default: 1.204 (X2C, ANO-RCC, with SO)
nevpt2-qd      QD-NEVPT2 diagonal, CAS(n_d+4, 12)      stage 1: common SA canonical orbitals,
                                                      all states corrected (off-diagonal H^(2): stage 2)
nevpt2-dd      SC-NEVPT2, CAS(n_d, 10) 3d + 3d'       1.070 (non-relativistic, def2 "accurate")
nevpt2-d       SC-NEVPT2, CAS(n_d, 5)                 1.196 (non-relativistic, def2 "accurate")
casscf         SA-CASSCF(n_d+4, 12)                   1.077 (non-relativistic, def2 "accurate")
casscf-d       SA-CASSCF(n_d, 5)                      0.908 (non-relativistic); ionic reference level
=============  =====================================  ==========================================

Defaults: ``relativity="x2c"`` (spin-free X2C-1e), ``spin_orbit=True`` (SOMF, all spins of d^n,
quasi-degenerate; fine structure in ``result.spin_orbit``), ``basis="relativistic"`` (ANO-RCC).
For "nevpt2" (same ANO-RCC basis): non-relativistic 1.193, X2C 1.203, X2C + average-of-
configuration orbitals 1.204 eV; the spin-orbit fine structure of 3T2g spans 1.166-1.256 eV.
``relativity="none", spin_orbit=False, basis="accurate"`` reproduces the earlier
non-relativistic numbers at about a third of the cost.

The SA-CASSCF orbital optimisation is constrained to Oh: the gradient, Hessian action and step
are projected onto the totally symmetric orbital rotations (48 operations, AO representation
built from the basis itself), and the active space is chosen as complete Oh shells.  Without the
constraint the larger spaces converged to Oh-broken solutions (CASSCF 3T2 split 2+1); the C3
guard still rejects any broken result.  The constrained solution is a stationary point within
the symmetric orbital space; whether a lower broken-symmetry SA-CASSCF solution exists is not
asserted.  The default is the most complete model ("nevpt2"), not the closest to experiment;
the 3d -> 3d+3d' -> 3d+3d'+L sequence (1.196, 1.070, 1.160 eV) is not converged to better than
~0.1 eV in the active space.

Basis presets: "relativistic" (default) = ANO-RCC [7s6p5d3f2g1h] metal / [4s3p2d1f] ligand;
"accurate" = def2-QZVPP metal / def2-TZVP ligand (non-relativistic contraction) (metal TZVP -> QZVPP
changes E(3T2) by <= 0.02 eV; the free-ion NEVPT2 Racah reduction needs the metal g functions);
"fast" = def2-SVP on both (screening and tests only).

The DFT/Wannier charge-transfer route (scripts/fp_nio_*; charge_transfer_multiplet) is a separate,
lower-accuracy route for 10Dq: its double counting and d-orbital definition leave
0.58-0.87 eV for NiO (docs/FP_XAS_L23_zh.md).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from atomx.providers.contract import ProviderContractError
from atomx.providers.pyscf_embedded_cluster import (
    BOHR_ANGSTROM,
    LigandFieldResult,
    OctahedralEmbedding,
    embedded_cluster_multiplets,
    free_ion_multiplets,
)

__all__ = [
    "BASIS_PRESETS",
    "DEFAULT_METHOD",
    "METHODS",
    "SYSTEMS",
    "LigandFieldMethod",
    "OctahedralEmbedding",
    "LigandFieldResult",
    "d_d_excitations",
    "free_ion",
    "fit_d8_triplets",
    "list_methods",
    "tanabe_sugano_d8_triplets",
]


@dataclass(frozen=True)
class LigandFieldMethod:
    name: str
    correlation: str
    active_space: str
    description: str
    recommended: bool = False


METHODS: dict[str, LigandFieldMethod] = {m.name: m for m in (
    LigandFieldMethod("nevpt2", "nevpt2", "d+d'+L",
                      "SC-NEVPT2 on Oh-constrained SA-CASSCF(3d + 3d' + eg-sigma ligands); most complete, "
                      "default", True),
    LigandFieldMethod("nevpt2-qd", "nevpt2-qd", "d+d'+L",
                      "QD-NEVPT2 diagonal (stage 1: state-averaged canonical orbitals, all states corrected) "
                      "on Oh-constrained SA-CASSCF(3d + 3d' + eg-sigma ligands)"),
    LigandFieldMethod("nevpt2-dd", "nevpt2", "d+d'", "SC-NEVPT2 on Oh-constrained SA-CASSCF(3d + 3d')"),
    LigandFieldMethod("nevpt2-qd-dd", "nevpt2-qd", "d+d'",
                      "QD-NEVPT2 diagonal (stage 1) on Oh-constrained SA-CASSCF(3d + 3d')"),
    LigandFieldMethod("nevpt2-d", "nevpt2", "d", "SC-NEVPT2 on Oh-constrained SA-CASSCF(3d)"),
    LigandFieldMethod("nevpt2-qd-d", "nevpt2-qd", "d", "QD-NEVPT2 diagonal (stage 1) on Oh-constrained SA-CASSCF(3d)"),
    LigandFieldMethod("casscf", "casscf", "d+d'+L", "Oh-constrained SA-CASSCF(3d + 3d' + eg-sigma ligands)"),
    LigandFieldMethod("casscf-d", "casscf", "d", "Oh-constrained SA-CASSCF(3d); ionic reference level"),
)}
DEFAULT_METHOD = "nevpt2"

BASIS_PRESETS: dict[str, tuple[str, str]] = {
    "accurate": ("def2-qzvpp", "def2-tzvp"),
    "fast": ("def2-svp", "def2-svp"),
    # relativistically contracted atomic natural orbitals, for relativity="x2c"
    "relativistic": ("ano-rcc[7s6p5d3f2g1h]", "ano-rcc[4s3p2d1f]"),
}

#: Validated systems.  NiO: r0 from the ABACUS cell a = 7.884 bohr (4.172 A; exp 4.177 A).
SYSTEMS: dict[str, OctahedralEmbedding] = {
    "NiO": OctahedralEmbedding(metal="Ni", ligand="O", q_metal=2.0, q_ligand=-2.0,
                               r0_angstrom=7.884 / 2 * BOHR_ANGSTROM, n_d=8, label="NiO"),
}


def list_methods() -> dict[str, str]:
    return {k: ("[default] " if k == DEFAULT_METHOD else "") + m.description for k, m in METHODS.items()}


def _method(name: str) -> LigandFieldMethod:
    if name not in METHODS:
        raise ProviderContractError(f"unknown ligand-field method {name!r}; available: {sorted(METHODS)}")
    return METHODS[name]


def _basis(basis: str | tuple[str, str]) -> tuple[str, str]:
    if isinstance(basis, str):
        if basis not in BASIS_PRESETS:
            raise ProviderContractError(f"basis preset must be one of {sorted(BASIS_PRESETS)} or a (metal, ligand) pair")
        return BASIS_PRESETS[basis]
    if len(basis) != 2:
        raise ProviderContractError("basis must be a preset name or a (metal_basis, ligand_basis) pair")
    return basis[0], basis[1]


def tanabe_sugano_d8_triplets(dq: float, b: float) -> tuple[float, float, float]:
    """Octahedral d8 spin triplets above 3A2g: E(3T2g), E(3T1g(F)), E(3T1g(P)) (eV)."""
    root = 0.5 * np.sqrt(225 * b * b - 180 * b * dq + 100 * dq * dq)
    return 10 * dq, 7.5 * b + 15 * dq - root, 7.5 * b + 15 * dq + root


def fit_d8_triplets(e_3t2: float, e_3t1f: float, e_3t1p: float) -> dict[str, float]:
    """10Dq = E(3T2) (exact for d8); B by least squares on the two 3T1 levels.

    The residuals measure how far the ab initio levels are from the one-parameter
    (B) ligand-field model (differential covalency, nephelauxetic anisotropy)."""
    from scipy.optimize import minimize_scalar

    dq = e_3t2 / 10

    def cost(b):
        _, f, p = tanabe_sugano_d8_triplets(dq, b)
        return (f - e_3t1f) ** 2 + (p - e_3t1p) ** 2

    b = float(minimize_scalar(cost, bounds=(1e-4, 0.5), method="bounded", options={"xatol": 1e-8}).x)
    _, f, p = tanabe_sugano_d8_triplets(dq, b)
    return {"tenDq_eV": 10 * dq, "B_eV": b, "residual_3T1F_eV": f - e_3t1f, "residual_3T1P_eV": p - e_3t1p}


def _attach_d8_fit(res: LigandFieldResult) -> None:
    if res.system.get("n_d") != 8:
        return
    deg = [g["degeneracy"] for g in res.groups]
    if deg != [1, 3, 3, 3]:
        res.ligand_field = {"error": f"triplet groups {deg} do not match Oh d8 (1,3,3,3)"}
        return
    e = [g["energy_eV"] - res.groups[0]["energy_eV"] for g in res.groups]
    res.ligand_field = dict({k: float(v) for k, v in fit_d8_triplets(e[1], e[2], e[3]).items()}, assignment="3A2g, 3T2g, 3T1g(F), 3T1g(P): D2h-pure groups ordered by energy",
                            E_3T2_eV=e[1], E_3T1F_eV=e[2], E_3T1P_eV=e[3])


def d_d_excitations(system: str | OctahedralEmbedding = "NiO", method: str = DEFAULT_METHOD, *,
                    basis: str | tuple[str, str] = "relativistic", nevpt2_roots: str = "representative",
                    relativity: str = "x2c", spin_orbit: bool = True, so_picture_change: bool = True,
                    qd_stage2: bool = False, threads: int | None = None, max_memory_mb: int = 60000, verbose: int = 0,
                    **overrides: Any) -> LigandFieldResult:
    """High-spin d^n multiplets of an octahedral ion in a rock-salt crystal.

    ``system``: a name from ``SYSTEMS`` or an :class:`OctahedralEmbedding`; ``overrides``
    replace its fields (e.g. ``evjen_half_edge=8``, ``tip_ecp="stuttgart"``).  For d8 the
    result carries the Tanabe-Sugano 10Dq and B in ``result.ligand_field``.

    ``relativity="x2c"``: scalar-relativistic sfX2C-1e Hamiltonian (use ``basis="relativistic"``,
    ANO-RCC; def2 contractions are non-relativistic).  ``spin_orbit=True``: all spins of the d^n
    manifold, average-of-configuration orbitals, SOMF spin-orbit coupling quasi-degenerately;
    the fine structure is in ``result.spin_orbit``.  ``so_picture_change`` folds the one-electron
    SO operator through the X2C decoupling (default; ``False`` recovers the bare Breit-Pauli 1e
    term).
    """
    spec = SYSTEMS[system] if isinstance(system, str) and system in SYSTEMS else system
    if not isinstance(spec, OctahedralEmbedding):
        raise ProviderContractError(f"unknown system {system!r}; available: {sorted(SYSTEMS)} or an OctahedralEmbedding")
    if overrides:
        spec = replace(spec, **overrides)
    m = _method(method)
    bm, bl = _basis(basis)
    res = embedded_cluster_multiplets(spec, correlation=m.correlation, active_space=m.active_space, basis_metal=bm,
                                      basis_ligand=bl, nevpt2_roots=nevpt2_roots, relativity=relativity,
                                      spin_orbit=spin_orbit, so_picture_change=so_picture_change, qd_stage2=qd_stage2,
                                      threads=threads,
                                      max_memory_mb=max_memory_mb, verbose=verbose)
    res.provenance["method"] = method
    _attach_d8_fit(res)
    return res


def free_ion(metal: str = "Ni", q: int = 2, n_d: int = 8, method: str = "nevpt2-d", *,
             basis: str = "ano-rcc[7s6p5d3f2g1h]", relativity: str = "x2c", spin_orbit: bool = True,
             so_picture_change: bool = True, qd_stage2: bool = False, threads: int | None = None,
             verbose: int = 0) -> LigandFieldResult:
    """Free-ion anchor with the same machinery (methods without ligand orbitals only)."""
    m = _method(method)
    res = free_ion_multiplets(metal, q, n_d, correlation=m.correlation, active_space=m.active_space, basis=basis,
                              relativity=relativity, spin_orbit=spin_orbit, so_picture_change=so_picture_change,
                              qd_stage2=qd_stage2, threads=threads, verbose=verbose)
    res.provenance["method"] = method
    return res
