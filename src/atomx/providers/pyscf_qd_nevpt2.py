"""QD-NEVPT2 support: state-averaged canonical orbitals and shared-integral
SC-NEVPT2 for every model state.

Physics
-------
Per-state SC-NEVPT2 canonicalises the orbitals with the density of that state
(PySCF ``mrpt.NEVPT(...).kernel()`` with ``cas_natorb=True``), so the
components of one degenerate spin-free multiplet are treated on slightly
different orbital sets and carry slightly different correlation corrections;
the spin-orbit QDPT then inherits the asymmetry (``pyscf_embedded_cluster``
symmetrises it away with a group mean, and the residual spread is reported).

QD-NEVPT2 (Angeli, Cimiraglia, Malrieu; the OpenMolcas ``QDNEVPT2`` default)
instead builds one effective Hamiltonian for the whole model space on a single
state-averaged canonical orbital set, so every multiplet component shares the
same denominators.

Stage 1 (this module): the diagonal of the QD effective Hamiltonian - one set
of state-averaged canonical orbitals, one shared transformed-integral
container (``pyscf.mrpt.nevpt2._ERIS``), and the eight strongly-contracted
classes evaluated per state on that common basis.  The (0) class
(``nevpt2.Sijrs``) depends only on the orbital energies and the shared
integrals, so it is computed once and reused for all states.

Not implemented yet (Stage 2): the off-diagonal H^(2) elements
``sum_mu <m|H|mu><mu|H|m'>/(E0 - E_mu)`` that make the model-space
Hamiltonian rotation invariant, restore exact multiplet degeneracy after
diagonalisation, and feed correlation into the spin-orbit coupling
off-diagonally.

Stage 2 (added 2026-12-24): the eight SC class contractions are
refactored into :func:`sc_class_terms`, which stops before PySCF's final
``_norm_to_energy`` collapse and keeps the per-external-index perturber
norm ``N_i``, numerator ``h_i`` and level shift ``diff_i``.  Everything
on the *norm* side is linear in the RDM inputs, so the same code on
transition RDMs (bra ≠ ket, cheap via ``fci.rdm.make_dm123``) yields the
transition perturber norms ``K_l(α,β)`` of the Hermitised QD-NEVPT2
effective Hamiltonian (Angeli, Borini, Cestari, Cimiraglia, JCP 121,
4043 (2004); the symmetrised Van Vleck form as implemented in
OpenMolcas QDNEVPT2/MPSSI-QDSC and used by DMRG-QD-NEVPT2,
arXiv:2609.09990):

    G_αα = −Σ_l,i N_li(α) / Δ_li(α)                 (stage-1 diagonal)
    G_αβ = −½ Σ_l,i K_li(α,β) [1/Δ_li(α) + 1/Δ_li(β)],   α ≠ β
    Δ_li(β) = diff_li + h_li(β)/N_li(β)
    H_eff ← ½(H_eff + H_effᵀ)

with K_li(α,β) = <Ψ_α|R_li†R_li|Ψ_β> from the transition RDMs, and the
S^{(0)} class (Sijrs, no active indices) contributing K = N·⟨Ψ_α|Ψ_β⟩
(i.e. diagonal only for orthonormal model states).  No mixed 4-RDM is
required — the design-analysis 4pdm obstruction applies to transition
*h* numerators, which the Molcas convention never needs.

The canonicalisation convention mirrors ``mcscf.casci.canonicalize(sort=True,
cas_natorb=True)`` with the state-average density: active block = natural
orbitals of the SA 1-RDM, core/virtual blocks diagonalise the SA Fock
(symmetry blocked, mergesort by rounded eigenvalue).  The CI rotation,
however, is done per state with that state's own ``nelec``: the built-in
rotation assumes one ``nelecas`` for the whole SA object, which the spin-mixed
average (triplets + singlets of d^n) violates.
"""

from __future__ import annotations

from typing import Any

import numpy as np

#: same threshold as pyscf.mcscf.casci.FRAC_OCC_THRESHOLD; fully occupied/empty
#: active natorbitals would have to be canonicalised together with the
#: core/virtual blocks (cas_natorb does that); d^n shells never get there
_FRAC_OCC_THRESHOLD = 1e-6


class QDNEVPT2Error(RuntimeError):
    """The QD-NEVPT2 reference could not be built on this state set."""


def sa_canonicalize(mc, mo: np.ndarray, states: list[dict[str, Any]]):
    """Common canonical orbitals from the state-average density.

    Parameters
    ----------
    mc
        Converged spin-mixed ``state_average_mix_`` CASSCF object.
    mo
        Its converged averaged orbitals (``mc.mo_coeff``); CI vectors in
        ``states`` refer to this basis.  Carries ``orbsym`` tags when the
        calculation is symmetry adapted.
    states
        Every model state: ``ci`` (FCI vector for ``mo``), ``nelec`` (na, nb)
        and ``weight`` (non-negative, summing to 1).

    Returns
    -------
    (mo_common, mo_energy, rotated_ci, info): the common canonical orbitals,
    the diagonal of the SA Fock in that basis (only the diagonal enters
    SC-NEVPT2 denominators), each state's CI transformed to the common active
    basis, and provenance info.
    """
    from pyscf import fci

    ncas, ncore = mc.ncas, mc.ncore
    nocc = ncore + ncas
    nmo = mo.shape[1]
    solver = fci.direct_spin1.FCISolver()
    casdm1 = np.zeros((ncas, ncas))
    for st in states:
        casdm1 += st["weight"] * solver.make_rdm1(st["ci"], ncas, st["nelec"])
    if abs(np.trace(casdm1) - sum(st["weight"] * sum(st["nelec"]) for st in states)) > 1e-8:
        raise QDNEVPT2Error("state-average 1-RDM trace does not match the weighted electron count")
    fock_ao = mc.get_fock(mo, None, None, casdm1)

    orbsym = np.copy(getattr(mo, "orbsym", np.zeros(nmo, dtype=int)))
    # active block: natural orbitals of the SA 1-RDM, descending occupation
    # (the cas_natorb convention, symmetry blocked through mc._eig)
    cas_occ, ucas = mc._eig(-casdm1, ncore, nocc, orbsym[ncore:nocc])
    order = np.argsort(cas_occ.round(9), kind="mergesort")
    cas_occ = -cas_occ[order]
    ucas = ucas[:, order]
    if np.any(2 - cas_occ < _FRAC_OCC_THRESHOLD) or np.any(cas_occ < _FRAC_OCC_THRESHOLD):
        raise QDNEVPT2Error("SA active occupations reach the fully occupied/empty threshold; the "
                            "cas_natorb core/virtual canonicalisation split is required but not implemented")
    mo1 = mo.copy()
    mo1[:, ncore:nocc] = mo[:, ncore:nocc] @ ucas
    orbsym[ncore:nocc] = orbsym[ncore:nocc][order]

    mo_energy = np.einsum("pi,pi->i", mo1.conj(), fock_ao @ mo1)

    def _diag(idx: np.ndarray) -> None:
        if idx.size > 1:
            c = mo1[:, idx]
            fock = (c.conj().T @ fock_ao) @ c
            w, u = mc._eig(fock, None, None, orbsym[idx])
            sub = np.argsort(w.round(9), kind="mergesort")
            w, u = w[sub], u[:, sub]
            mo1[:, idx] = mo1[:, idx] @ u
            mo_energy[idx] = w
            orbsym[idx] = orbsym[idx][sub]

    _diag(np.arange(ncore))
    _diag(np.arange(nocc, nmo))

    cis = [np.asarray(fci.addons.transform_ci_for_orbital_rotation(st["ci"], ncas, st["nelec"], ucas))
           for st in states]
    info = {"max_ucas_deviation_from_identity": float(np.abs(ucas - np.eye(ncas)).max()),
            "sa_active_occupations": cas_occ.tolist()}
    return mo1, mo_energy, cis, info


def shared_eris(mf_ref, mo_common: np.ndarray, ncas: int, nelec):
    """The NEVPT2 transformed-integral container on the common orbitals.

    State independent (uses only ``ncore``/``ncas``/``mo``/the AO ERIs of
    ``mf_ref``), so one container serves all model states.
    """
    from pyscf import mcscf
    from pyscf.mrpt import nevpt2

    cc = mcscf.CASCI(mf_ref, ncas, nelec)
    cc.mo_coeff = mo_common
    cc.verbose = 0
    return nevpt2._ERIS(cc, mo_common)


def state_energy(mf_ref, mo_common: np.ndarray, mo_energy: np.ndarray, ncas: int, nelec, ci,
                 eris, sijrs: float | None = None) -> tuple[float, float]:
    """SC-NEVPT2 correlation energy of one state on the common canonical basis.

    Mirrors ``pyscf.mrpt.nevpt2.NEVPT.kernel`` after the canonicalisation
    point (already satisfied by construction), sharing ``eris``.  Returns
    ``(e_corr, e_Sijrs)``; ``e_Sijrs`` is state independent on the common
    basis - pass it back in as ``sijrs`` for the remaining states to skip the
    class entirely.
    """
    from pyscf import fci, mcscf
    from pyscf.mrpt import nevpt2

    cc = mcscf.CASCI(mf_ref, ncas, nelec)
    cc.mo_coeff = mo_common
    cc.mo_energy = mo_energy
    cc.ci = ci
    cc.verbose = 0

    dm1, dm2, dm3 = fci.rdm.make_dm123("FCI3pdm_kern_sf", ci, ci, ncas, nelec)
    dms: dict[str, Any] = {"1": dm1, "2": dm2, "3": dm3, "4": None}
    ncore = cc.ncore
    nocc = ncore + ncas
    link = (fci.cistring.gen_linkstr_index(range(ncas), nelec[0]),
            fci.cistring.gen_linkstr_index(range(ncas), nelec[1]))
    aaaa = eris["ppaa"][ncore:nocc, ncore:nocc].copy()
    dms["f3ca"] = nevpt2._contract4pdm("NEVPTkern_cedf_aedf", aaaa, ci, ncas, nelec, link)
    dms["f3ac"] = nevpt2._contract4pdm("NEVPTkern_aedf_ecdf", aaaa, ci, ncas, nelec, link)

    _, e_sr = nevpt2.Sr(cc, ci, dms, eris)
    _, e_si = nevpt2.Si(cc, ci, dms, eris)
    if sijrs is None:
        _, e_sijrs = nevpt2.Sijrs(cc, eris)
    else:
        e_sijrs = sijrs
    _, e_sijr = nevpt2.Sijr(cc, dms, eris)
    _, e_srsi = nevpt2.Srsi(cc, dms, eris)
    _, e_srs = nevpt2.Srs(cc, dms, eris)
    _, e_sij = nevpt2.Sij(cc, dms, eris)
    _, e_sir = nevpt2.Sir(cc, dms, eris)
    return e_sr + e_si + e_sijrs + e_sijr + e_srsi + e_srs + e_sij + e_sir, e_sijrs


# ---------------------------------------------------------------------------
# Stage 2: per-index SC terms, transition perturber norms, QD H_eff
# ---------------------------------------------------------------------------

_NUMERICAL_ZERO = 1e-12


def state_dms(ci, ncas, nelec, ncore, eris):
    """Diagonal RDM set for one model state (dm1-3 + f3ca/f3ac).

    ``f3ca``/``f3ac`` enter only the state-own *h* numerators
    (``make_a16``/``make_a22``), never the transition norms.  ``ncore``
    must be given explicitly: it cannot be inferred from the ERIS
    container shapes (``ppaa`` is ``(nmo, nmo, ncas, ncas)``).
    """
    from pyscf import fci
    from pyscf.mrpt import nevpt2

    dm1, dm2, dm3 = fci.rdm.make_dm123("FCI3pdm_kern_sf", ci, ci, ncas, nelec)
    dms: dict[str, Any] = {"1": dm1, "2": dm2, "3": dm3, "4": None}
    nocc = ncore + ncas
    link = (fci.cistring.gen_linkstr_index(range(ncas), nelec[0]),
            fci.cistring.gen_linkstr_index(range(ncas), nelec[1]))
    aaaa = eris["ppaa"][ncore:nocc, ncore:nocc].copy()
    dms["f3ca"] = nevpt2._contract4pdm("NEVPTkern_cedf_aedf", aaaa, ci, ncas, nelec, link)
    dms["f3ac"] = nevpt2._contract4pdm("NEVPTkern_aedf_ecdf", aaaa, ci, ncas, nelec, link)
    return dms


def mixed_dms(ci_bra, ci_ket, ncas, nelec):
    """Transition RDMs dm1-3 for <bra| ... |ket>.  Cheap (C kernel,
    no 4-RDM): every SC class *norm* contraction is linear in these."""
    from pyscf import fci

    dm1, dm2, dm3 = fci.rdm.make_dm123("FCI3pdm_kern_sf", ci_bra, ci_ket, ncas, nelec)
    return {"1": dm1, "2": dm2, "3": dm3}


def sc_class_terms(cc, dms, eris):
    """Per-class ``(norm_i, h_i, diff_i)`` arrays on the common canonical basis.

    Re-derives the eight SC-NEVPT2 class subspace contractions of
    ``pyscf.mrpt.nevpt2`` (Sr, Si, Sijrs, Sijr, Srsi, Srs, Sij, Sir)
    stopping before the final ``_norm_to_energy`` collapse, so the
    strongly-contracted perturber norms stay available per external
    index.  With diagonal ``dms`` the collapse

    ``E_class = -sum(norm[abs(norm) > eps] / (diff + h/norm))``

    reproduces PySCF bit for bit (test-anchored).  With transition RDMs
    (``mixed_dms``) the *norm* output is the transition perturber norm
    K_l(α,β) = <Ψ_α|R†R|Ψ_β>; the ``h`` output is then meaningless and
    must not be used.

    Returns
    -------
    dict
        ``{"Sr": (norm, h, diff), "Si": ..., ...}`` — one entry per
        class, arrays ravelled over the external indices.  ``Sijrs``
        carries the CI-independent norm; transition weighting for it is
        applied by the caller through the model-state overlap.
    """
    import numpy as np
    from pyscf.mrpt.nevpt2 import (
        make_a3,
        make_a7,
        make_a9,
        make_a12,
        make_a13,
        make_a16,
        make_a17,
        make_a19,
        make_a22,
        make_a23,
        make_a25,
        make_hdm1,
        make_hdm2,
        make_hdm3,
        make_k27,
    )

    mo_energy = cc.mo_energy
    ncore = cc.ncore
    ncas = cc.ncas
    nocc = ncore + ncas
    nmo = mo_energy.shape[0]
    nvirt = nmo - nocc

    h1e = eris["h1eff"][ncore:nocc, ncore:nocc]
    h2e = eris["ppaa"][ncore:nocc, ncore:nocc].transpose(0, 2, 1, 3)
    dm1, dm2, dm3 = dms["1"], dms["2"], dms["3"]
    terms: dict[str, tuple] = {}

    # -- Sr: S_r^{(-1)} (one active annihilation, virtual creation)
    h2e_v = eris["ppaa"][nocc:, ncore:nocc].transpose(0, 2, 1, 3)
    h1e_v = eris["h1eff"][nocc:, ncore:nocc] - np.einsum("mbbn->mn", h2e_v)
    a17 = make_a17(h1e, h2e, dm2, dm3)
    a19 = make_a19(h1e, h2e, dm1, dm2)
    norm = np.einsum("ipqr,rpqbac,iabc->i", h2e_v, dm3, h2e_v) \
        + np.einsum("ipqr,rpqa,ia->i", h2e_v, dm2, h1e_v) * 2.0 \
        + np.einsum("ip,pa,ia->i", h1e_v, dm1, h1e_v)
    if "f3ca" in dms:                       # diagonal: h numerator meaningful
        a16 = make_a16(h1e, h2e, dms, None, ncas, cc.nelecas)
        ener = np.einsum("ipqr,pqrabc,iabc->i", h2e_v, a16, h2e_v) \
            + np.einsum("ipqr,pqra,ia->i", h2e_v, a17, h1e_v) * 2.0 \
            + np.einsum("ip,pa,ia->i", h1e_v, a19, h1e_v)
    else:                                   # transition: norm only
        ener = np.zeros_like(norm)
    terms["Sr"] = (norm, ener, mo_energy[nocc:])

    # -- Si: S_i^{(1)} (one active creation, core annihilation)
    h2e_v = eris["ppaa"][ncore:nocc, :ncore].transpose(0, 2, 1, 3)
    h1e_v = eris["h1eff"][ncore:nocc, :ncore]
    a23 = make_a23(h1e, h2e, dm1, dm2, dm3)
    a25 = make_a25(h1e, h2e, dm1, dm2)
    delta = np.eye(ncas)
    dm3_h = np.einsum("abef,cd->abcdef", dm2, delta) * 2 \
        - dm3.transpose(0, 1, 3, 2, 4, 5)
    dm2_h = np.einsum("ab,cd->abcd", dm1, delta) * 2 \
        - dm2.transpose(0, 1, 3, 2)
    dm1_h = 2 * delta - dm1.transpose(1, 0)
    norm = np.einsum("qpir,rpqbac,baic->i", h2e_v, dm3_h, h2e_v) \
        + np.einsum("qpir,rpqa,ai->i", h2e_v, dm2_h, h1e_v) * 2.0 \
        + np.einsum("pi,pa,ai->i", h1e_v, dm1_h, h1e_v)
    if "f3ca" in dms:
        a22 = make_a22(h1e, h2e, dms, None, ncas, cc.nelecas)
        ener = np.einsum("qpir,pqrabc,baic->i", h2e_v, a22, h2e_v) \
            + np.einsum("qpir,pqra,ai->i", h2e_v, a23, h1e_v) * 2.0 \
            + np.einsum("pi,pa,ai->i", h1e_v, a25, h1e_v)
    else:
        ener = np.zeros_like(norm)
    terms["Si"] = (norm, ener, -mo_energy[:ncore])

    # -- Sijrs: S_{ijrs}^{(0)} (purely inactive; CI-independent norm).
    # PySCF accumulates e = Σ g·θ/djba with djba = eia_i + eia_j < 0, which
    # is −N/Δ_μ with the positive excitation energy Δ_μ = −djba; store the
    # latter so the common collapse/denominator path applies.
    eia = mo_energy[:ncore, None] - mo_energy[None, nocc:]
    norms, diffs = [], []
    with ao2mo_load(eris["cvcv"]) as cvcv:
        for i in range(ncore):
            djba = (eia.reshape(-1, 1) + eia[i].reshape(1, -1)).ravel()
            gi = np.asarray(cvcv[i * nvirt:(i + 1) * nvirt])
            gi = gi.reshape(nvirt, ncore, nvirt).transpose(1, 2, 0)
            theta = gi * 2 - gi.transpose(0, 2, 1)
            norms.append((gi * theta).ravel())   # per (j,a,b), unsummed
            diffs.append(-djba)
    terms["Sijrs"] = (np.concatenate(norms),
                      np.zeros(len(np.concatenate(diffs))),  # h never used
                      np.concatenate(diffs))

    # -- Sijr: S_{ijr}^{(1)}
    h2e_v = eris["pacv"][:ncore].transpose(3, 1, 2, 0)
    hdm1 = dms.get("h1") or make_hdm1(dm1)
    a3 = make_a3(h1e, h2e, dm1, dm2, hdm1)
    ci_diag = np.diag_indices(ncore)
    ci_triu = np.triu_indices(ncore)
    norm = 2.0 * np.einsum("rpji,raji,pa->rji", h2e_v, h2e_v, hdm1) \
        - 1.0 * np.einsum("rpji,raij,pa->rji", h2e_v, h2e_v, hdm1)
    norm += norm.transpose(0, 2, 1)
    norm[:, ci_diag[0], ci_diag[1]] *= 0.5
    h = 2.0 * np.einsum("rpji,raji,pa->rji", h2e_v, h2e_v, a3) \
        - 1.0 * np.einsum("rpji,raij,pa->rji", h2e_v, h2e_v, a3)
    h += h.transpose(0, 2, 1)
    h[:, ci_diag[0], ci_diag[1]] *= 0.5
    diff = mo_energy[nocc:, None, None] - mo_energy[None, :ncore, None] \
        - mo_energy[None, None, :ncore]
    terms["Sijr"] = (norm[:, ci_triu[0], ci_triu[1]].ravel(),
                     h[:, ci_triu[0], ci_triu[1]].ravel(),
                     diff[:, ci_triu[0], ci_triu[1]].ravel())

    # -- Srsi: S_{rsi}^{(1)}
    h2e_v = eris["pacv"][nocc:].transpose(3, 0, 2, 1)
    k27 = make_k27(h1e, h2e, dm1, dm2)
    vi_diag = np.diag_indices(nvirt)
    vi_triu = np.triu_indices(nvirt)
    norm = 2.0 * np.einsum("rsip,rsia,pa->rsi", h2e_v, h2e_v, dm1) \
        - 1.0 * np.einsum("rsip,sria,pa->rsi", h2e_v, h2e_v, dm1)
    norm += norm.transpose(1, 0, 2)
    norm[vi_diag] *= 0.5
    h = 2.0 * np.einsum("rsip,rsia,pa->rsi", h2e_v, h2e_v, k27) \
        - 1.0 * np.einsum("rsip,sria,pa->rsi", h2e_v, h2e_v, k27)
    h += h.transpose(1, 0, 2)
    h[vi_diag] *= 0.5
    diff = mo_energy[nocc:, None, None] + mo_energy[None, nocc:, None] \
        - mo_energy[None, None, :ncore]
    terms["Srsi"] = (norm[vi_triu].ravel(), h[vi_triu].ravel(),
                     diff[vi_triu].ravel())

    # -- Srs: S_{rs}^{(-2)}
    h2e_v = eris["papa"][nocc:, :, nocc:].transpose(0, 2, 1, 3)
    rm2, a7 = make_a7(h1e, h2e, dm1, dm2, dm3)
    norm = 0.5 * np.einsum("rsqp,rsba,pqba->rs", h2e_v, h2e_v, rm2)
    h = 0.5 * np.einsum("rsqp,rsba,pqab->rs", h2e_v, h2e_v, a7)
    diff = mo_energy[nocc:, None] + mo_energy[None, nocc:]
    terms["Srs"] = (norm.ravel(), h.ravel(), diff.ravel())

    # -- Sij: S_{ij}^{(-2)}
    h2e_v = eris["papa"][:ncore, :, :ncore].transpose(1, 3, 0, 2)
    hdm2 = dms.get("h2") or make_hdm2(dm1, dm2)
    hdm3 = dms.get("h3") or make_hdm3(dm1, dm2, dm3, hdm1, hdm2)
    a9 = make_a9(h1e, h2e, hdm1, hdm2, hdm3)
    norm = 0.5 * np.einsum("qpij,baij,pqab->ij", h2e_v, h2e_v, hdm2)
    h = 0.5 * np.einsum("qpij,baij,pqab->ij", h2e_v, h2e_v, a9)
    diff = mo_energy[:ncore, None] + mo_energy[None, :ncore]
    terms["Sij"] = (norm.ravel(), h.ravel(), (-diff).ravel())

    # -- Sir: S_{ir}^{(0)}
    h2e_v1 = eris["ppaa"][nocc:, :ncore].transpose(0, 2, 1, 3)
    h2e_v2 = eris["papa"][nocc:, :, :ncore].transpose(0, 3, 1, 2)
    h1e_v = eris["h1eff"][nocc:, :ncore]
    norm = np.einsum("rpiq,raib,qpab->ir", h2e_v1, h2e_v1, dm2) * 2.0 \
        - np.einsum("rpiq,rabi,qpab->ir", h2e_v1, h2e_v2, dm2) \
        - np.einsum("rpqi,raib,qpab->ir", h2e_v2, h2e_v1, dm2) \
        + np.einsum("raqi,rabi,qb->ir", h2e_v2, h2e_v2, dm1) * 2.0 \
        - np.einsum("rpqi,rabi,qbap->ir", h2e_v2, h2e_v2, dm2) \
        + np.einsum("rpqi,raai,qp->ir", h2e_v2, h2e_v2, dm1) \
        + np.einsum("rpiq,ri,qp->ir", h2e_v1, h1e_v, dm1) * 4.0 \
        - np.einsum("rpqi,ri,qp->ir", h2e_v2, h1e_v, dm1) * 2.0 \
        + np.einsum("ri,ri->ir", h1e_v, h1e_v) * 2.0
    a12 = make_a12(h1e, h2e, dm1, dm2, dm3)
    a13 = make_a13(h1e, h2e, dm1, dm2, dm3)
    h = np.einsum("rpiq,raib,pqab->ir", h2e_v1, h2e_v1, a12) * 2.0 \
        - np.einsum("rpiq,rabi,pqab->ir", h2e_v1, h2e_v2, a12) \
        - np.einsum("rpqi,raib,pqab->ir", h2e_v2, h2e_v1, a12) \
        + np.einsum("rpqi,rabi,pqab->ir", h2e_v2, h2e_v2, a13)
    diff = mo_energy[:ncore, None] - mo_energy[None, nocc:]
    terms["Sir"] = (norm.ravel(), h.ravel(), (-diff).ravel())

    return terms


def _collapse(terms) -> float:
    """PySCF's ``_norm_to_energy``: the stage-1 diagonal class energy."""
    norm, h, diff = terms
    idx = np.abs(norm) > _NUMERICAL_ZERO
    return float(-(norm[idx] / (diff[idx] + h[idx] / norm[idx])).sum())


def _denominators(terms):
    """Full per-index Koopmans–Dyall denominators Δ_i = diff + h/N."""
    norm, h, diff = terms
    out = np.full_like(diff, np.inf)
    idx = np.abs(norm) > _NUMERICAL_ZERO
    out[idx] = diff[idx] + h[idx] / norm[idx]
    return out


def heff_offdiag(terms_a, terms_b, terms_mixed, ci_overlap,
                 classes=("Sr", "Si", "Sijrs", "Sijr", "Srsi", "Srs", "Sij", "Sir")):
    """One off-diagonal block G(A,B) of the Hermitised QD-NEVPT2 H_eff.

    ``terms_a``/``terms_b`` are the diagonal :func:`sc_class_terms` of the
    two model states; ``terms_mixed`` is :func:`sc_class_terms` run on the
    transition RDMs (:func:`mixed_dms`), whose *norm* slot is
    K_li(A,B) = <Ψ_A|R_li†R_li|Ψ_B> (linearity of the norm contractions).
    ``Sijrs`` (no active indices) instead uses ``N_i * ci_overlap`` —
    diagonal-only for orthonormal model states.  Returns a scalar in
    Hartree; the Hermiticity G(B,A) = G(A,B)* holds by construction and
    is additionally enforced by the caller's final ½(H + Hᵀ).
    """
    g = 0.0
    for name in classes:
        n_a, _, _ = terms_a[name]
        n_b, _, _ = terms_b[name]
        d_a = _denominators(terms_a[name])
        d_b = _denominators(terms_b[name])
        k = n_b * ci_overlap if name == "Sijrs" else terms_mixed[name][0]
        idx = (np.abs(n_a) > _NUMERICAL_ZERO) & (np.abs(n_b) > _NUMERICAL_ZERO) \
              & np.isfinite(d_a) & np.isfinite(d_b)
        g += float(-0.5 * (k[idx] * (1.0 / d_a[idx] + 1.0 / d_b[idx])).sum())
    return g


def qd_heff(cc, eris, e_cas, diag_terms, cis):
    """Assemble the Hermitised QD-NEVPT2 effective Hamiltonian.

    Parameters
    ----------
    cc, eris
        The CASCI-like object on the common canonical orbitals and its
        shared ``nevpt2._ERIS`` container (see :func:`shared_eris`).
    e_cas : (M,) model-state CAS energies (Hartree, common orbitals).
    diag_terms : list of per-state :func:`sc_class_terms`.
    cis : list of (ci, nelec) pairs; CI vectors must be orthonormal.

    Returns
    -------
    (M, M) Hermitian ndarray: H_eff = diag(E_CAS) + G, with
    G_αα = −Σ N/Δ (stage-1 diagonal, PySCF-bit-exact) and G_αβ from
    :func:`heff_offdiag`, finalised as ½(H + Hᵀ).  Building the full
    matrix costs one transition-RDM set per unordered state pair of
    equal particle number.
    """
    import numpy as np

    m = len(diag_terms)
    h = np.zeros((m, m))
    for a in range(m):
        g_aa = sum(_collapse(t) for t in diag_terms[a].values())
        h[a, a] = e_cas[a] + g_aa
    ncas = cc.ncas
    for a in range(m):
        ci_a, nelec_a = cis[a]
        for b in range(a + 1, m):
            ci_b, nelec_b = cis[b]
            if nelec_a != nelec_b:
                continue                      # H conserves particle number
            ov = float(np.dot(np.asarray(ci_a).ravel().conj(),
                              np.asarray(ci_b).ravel()))
            terms_mixed = sc_class_terms(cc, mixed_dms(ci_a, ci_b, ncas, nelec_a), eris)
            g_ab = heff_offdiag(diag_terms[a], diag_terms[b], terms_mixed, ov)
            h[a, b] = g_ab
            h[b, a] = np.conj(g_ab)
    return 0.5 * (h + h.conj().T)


def ao2mo_load(feri):
    from pyscf import ao2mo
    return ao2mo.load(feri)
