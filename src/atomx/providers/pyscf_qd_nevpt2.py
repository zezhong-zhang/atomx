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
