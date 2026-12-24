"""Embedded-cluster ligand-field multiplets with PySCF: SA-CASSCF + SC-NEVPT2.

Physics engine behind :mod:`atomx.embedding.embedded_cluster` (use that front end).
No DFT and no double counting: the d-d multiplets of an octahedral transition-metal
ion in a rock-salt ionic crystal come from the all-electron Coulomb Hamiltonian of an
embedded [ML6] cluster.

Model (each item is stamped into ``LigandFieldResult.approximations``):

* quantum cluster: metal at the origin + 6 ligands at ``r0`` (all-electron basis);
* total-ion potentials (TIPs): the cations next to the ligands are replaced by a
  large-core ECP of charge ``q_metal`` with no basis functions (``tip_element``/``tip_ecp``).
  A placeholder s function of exponent 1e6 was carried before 2026-12-23: its 18 virtual
  orbitals at ~1.4e7 Ha made the per-state canonicalisation inside SC-NEVPT2 ill-conditioned
  (repeat runs on identical CI and orbitals scattered by 4e-6 Ha).  Mg2+ for Ni2+ is an
  approximation (same structure, similar ionic radius);
* point charges: the rest of an Evjen cube of half edge ``evjen_half_edge * r0``
  (:func:`atomx.providers.pyscf_embedding.rocksalt_embedding`); the Madelung potential
  at the metal and ligand sites is checked against the bulk value on every run;
* active spaces (``ACTIVE_SPACES``): "d" = CAS(n_d, 5); "d+d'" adds the most metal-d-like
  complete virtual t2g + eg shells (the 3d' correlating shell); "d+d'+L" also adds the doubly
  occupied eg pair of largest metal-eg weight (the eg-sigma bonding ligand orbitals,
  ligand-to-metal charge transfer).  Sets are chosen as whole degenerate Oh shells;
* SA-CASSCF constrained to Oh (gradient, Hessian action and step projected onto the totally
  symmetric orbital rotations; 48-operation AO representation built from the basis), with
  D2h-irrep-pure states; CASCI with the averaged orbitals; SC-NEVPT2 per degenerate group;
* relativity (``relativity``): "none" or "x2c" = spin-free X2C-1e for the all-electron atoms
  (TIP ECPs and point charges non-relativistic); ``spin_orbit``: all spins of d^n,
  average-of-configuration orbitals and SOMF spin-orbit coupling over all M_S components
  (:mod:`atomx.providers.pyscf_spin_orbit`).

Validation record (NiO, docs/FP_XAS_L23_zh.md): Madelung 0.4 meV at half edge 6; free Ni2+
CASSCF 3P-3F within 0.015 eV of 15B(DF); NEVPT2/QZVPP kappa 0.813 vs NIST 0.821; free Ni2+
X2C+SOMF 3F3/3F2 within 7 meV of atomx Dirac-Coulomb CI.  (The earlier "E(3T2) 1.162 eV"
used arbitrary components of degenerate manifolds and is withdrawn.)
"""
from __future__ import annotations

import os
import re
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from math import comb
from typing import Any

import numpy as np

from atomx.providers.contract import ProviderContractError
from atomx.providers.pyscf_adapter import _require_pyscf
from atomx.providers.pyscf_embedding import rocksalt_embedding

HARTREE_EV = 27.211386245988
BOHR_ANGSTROM = 0.529177210903
MADELUNG_ROCKSALT = 1.747564594633
MADELUNG_TOLERANCE_MEV = 5.0
_TIP_LABEL = "@1"   # pyscf labels must be Symbol@<int>

ACTIVE_SPACES = {
    "d": "metal 3d (CAS(n_d,5)); not reliable for 10Dq in a cluster (NiO: +0.3-0.4 eV)",
    "d+d'": "metal 3d + 3d' correlating shell (CAS(n_d,10))",
    "d+d'+L": "metal 3d + 3d' + eg-sigma bonding ligand pair (CAS(n_d+4,12))",
}
CORRELATION = ("casscf", "nevpt2", "nevpt2-qd")


@dataclass(frozen=True)
class OctahedralEmbedding:
    """Octahedral metal site of a rock-salt ionic crystal (AX, charges +q / -q)."""

    metal: str
    ligand: str
    q_metal: float
    q_ligand: float
    r0_angstrom: float
    n_d: int
    tip_element: str = "Mg"
    tip_ecp: str = "lanl2dz"
    evjen_half_edge: int = 6
    label: str = ""

    def __post_init__(self) -> None:
        if not np.isclose(self.q_metal, -self.q_ligand):
            raise ProviderContractError("rock-salt embedding needs q_metal = -q_ligand")
        if not 0 < self.n_d < 10:
            raise ProviderContractError(f"n_d must be 1..9 (open d shell), got {self.n_d}")
        if self.r0_angstrom <= 0 or self.evjen_half_edge < 3:
            raise ProviderContractError("need r0_angstrom > 0 and evjen_half_edge >= 3")

    @property
    def spin_electrons(self) -> tuple[int, int]:
        na = min(self.n_d, 5)
        return na, self.n_d - na

    @property
    def n_high_spin_states(self) -> int:
        na, nb = self.spin_electrons
        return comb(5, na) * comb(5, nb)

    def sites(self) -> dict[str, np.ndarray]:
        """Ligand, TIP and point-charge positions (Angstrom) and point charges."""
        emb = rocksalt_embedding(self.metal, self.ligand, self.q_metal, self.q_ligand, self.r0_angstrom,
                                 quantum_shells=0, mm_shells=self.evjen_half_edge, evjen=True)
        xyz, q = emb.mm_coords, emb.mm_charges
        r0 = self.r0_angstrom
        dist0 = np.linalg.norm(xyz, axis=1)
        lig = np.isclose(dist0, r0) & (q < 0)
        tip = np.zeros(len(q), bool)
        for o in xyz[lig]:
            tip |= np.isclose(np.linalg.norm(xyz - o, axis=1), r0)
        tip &= q > 0
        if lig.sum() != 6 or tip.sum() != 18:
            raise ProviderContractError(f"octahedral partition failed: {lig.sum()} ligands, {tip.sum()} TIPs")
        pc = ~(lig | tip)
        return {"ligands": xyz[lig], "tips": xyz[tip], "pc_xyz": xyz[pc], "pc_q": q[pc],
                "all_xyz": xyz, "all_q": q}

    def madelung_check(self) -> dict[str, float]:
        """Potential of the whole embedding (ligands, TIPs as point ions, point charges) at
        the metal and ligand sites against the bulk rock-salt value; error in meV."""
        s = self.sites()
        xyz, q = s["all_xyz"] / BOHR_ANGSTROM, s["all_q"]
        r0 = self.r0_angstrom / BOHR_ANGSTROM
        bulk = MADELUNG_ROCKSALT * abs(self.q_metal) / r0
        v_m = float((q / np.linalg.norm(xyz, axis=1)).sum())
        lig = s["ligands"][0] / BOHR_ANGSTROM
        xyz_l = np.vstack([xyz, np.zeros(3)])
        q_l = np.r_[q, self.q_metal]
        d = np.linalg.norm(xyz_l - lig, axis=1)
        keep = d > 1e-8
        v_l = float((q_l[keep] / d[keep]).sum())
        err = 1e3 * HARTREE_EV * max(abs(v_m + bulk), abs(v_l - bulk))
        return {"V_metal_au": v_m, "V_ligand_au": v_l, "bulk_au": bulk, "max_error_meV": err,
                "n_point_charges": int(len(s["pc_q"]))}


@dataclass
class LigandFieldResult:
    """d^n multiplets of an embedded cluster (energies in eV relative to the lowest state)."""

    system: dict[str, Any]
    correlation: str
    active_space: str
    ncas: int
    nelecas: tuple[int, int]
    basis: dict[str, str]
    casscf_eV: np.ndarray
    energies_eV: np.ndarray
    groups: list[dict[str, Any]]
    active_populations: list[dict[str, float]]
    madelung: dict[str, float]
    approximations: tuple[str, ...]
    provenance: dict[str, Any] = field(default_factory=dict)
    ligand_field: dict[str, Any] | None = None
    spin_orbit: dict[str, Any] | None = None

    def excitations(self) -> list[tuple[int, float]]:
        """(degeneracy, energy above the ground group) for every group above the ground."""
        e0 = self.groups[0]["energy_eV"]
        return [(g["degeneracy"], g["energy_eV"] - e0) for g in self.groups[1:]]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["casscf_eV"] = self.casscf_eV.tolist()
        d["energies_eV"] = self.energies_eV.tolist()
        return d


# ---------------------------------------------------------------------------
# orbital characters
# ---------------------------------------------------------------------------


def _minao_projector_weights(mol, mo, metal: str, select) -> np.ndarray:
    from pyscf import gto

    ref = gto.M(atom=[[metal, (0.0, 0.0, 0.0)]], basis="minao", spin=None, verbose=0)
    idx = [i for i, lab in enumerate(ref.ao_labels()) if select(lab)]
    s12 = gto.intor_cross("int1e_ovlp", mol, ref)[:, idx]
    p = s12 @ np.linalg.solve(ref.intor("int1e_ovlp")[np.ix_(idx, idx)], s12.T)
    return np.einsum("pi,pq,qi->i", mo, p, mo)


def _metal_d_weights(mol, mo) -> np.ndarray:
    """Weight on all d-type functions of atom 0 in the orbital basis (3d' selection)."""
    idx = [i for i, lab in enumerate(mol.ao_labels()) if lab.split()[0] == "0" and "d" in lab.split()[2]]
    s = mol.intor("int1e_ovlp")
    sd = s[:, idx]
    p = sd @ np.linalg.solve(s[np.ix_(idx, idx)], sd.T)
    return np.einsum("pi,pq,qi->i", mo, p, mo)


def _active_populations(mol, mo_act) -> list[dict[str, float]]:
    s = mol.intor("int1e_ovlp")
    e, u = np.linalg.eigh(s)
    c = (u * np.sqrt(e)) @ u.T @ mo_act
    labs = [lab.split() for lab in mol.ao_labels()]
    out = []
    for k in range(c.shape[1]):
        d: dict[str, float] = {}
        for (iat, at, sh, *_), x in zip(labs, c[:, k] ** 2, strict=True):
            key = f"{at}_{sh.lstrip('0123456789')[0]}" if iat == "0" else at.split("@")[0]
            d[key] = d.get(key, 0.0) + float(x)
        out.append({k2: round(v, 4) for k2, v in d.items() if v > 0.005})
    return out


def _degenerate_sets(energies: np.ndarray, idx, tol: float = 1e-5) -> list[list[int]]:
    idx = sorted(idx, key=lambda i: energies[i])
    out: list[list[int]] = []
    for i in idx:
        if out and energies[i] - energies[out[-1][-1]] < tol:
            out[-1].append(int(i))
        else:
            out.append([int(i)])
    return out


def _best_shell(mf, mol, weights, idx, size: int, irreps: list[str]) -> list[int]:
    """The degenerate (Oh-invariant) set of ``size`` orbitals with the largest mean weight, whose
    D2h irreps are ``irreps`` (t2g: B1g/B2g/B3g, eg: Ag/Ag); a set is never split."""
    from pyscf import symm

    lab = symm.label_orb_symm(mol, mol.irrep_name, mol.symm_orb, mf.mo_coeff)
    cands = [g for g in _degenerate_sets(mf.mo_energy, idx) if len(g) == size
             and sorted(str(lab[i]) for i in g) == sorted(irreps)]
    if not cands:
        raise ProviderContractError(f"no complete {irreps} shell among the candidate orbitals")
    return max(cands, key=lambda g: float(np.mean(weights[g])))


def _select_active(mf, mol, metal: str, n_d: int, active_space: str, cubic: bool = False):
    """Active orbitals.  With ``cubic`` every added set is a complete Oh shell (t2g + eg), chosen
    by degenerate sets; ranking single orbitals by weight can split shells (NiO, def2-QZVPP: the
    top five 'metal d' virtuals were a t2g' triple plus two components of another t2 triple)."""
    w3d = _minao_projector_weights(mol, mf.mo_coeff, metal, lambda lab: " 3d" in lab)
    act = [int(i) for i in np.argsort(-w3d)[:5]]
    info = {"3d_weights": np.round(w3d[act], 4).tolist(), "next_3d_weight": round(float(np.sort(w3d)[-6]), 4)}
    nel = n_d
    nocc = int((mf.mo_occ > 0).sum())
    t2, eg = ["B1g", "B2g", "B3g"], ["Ag", "Ag"]
    if active_space in ("d+d'", "d+d'+L"):
        wv = _metal_d_weights(mol, mf.mo_coeff)
        if cubic:
            vidx = [i for i in range(nocc, mf.mo_coeff.shape[1]) if i not in act]
            virt = _best_shell(mf, mol, wv, vidx, 3, t2) + _best_shell(mf, mol, wv, vidx, 2, eg)
        else:
            virt = [int(i) for i in np.argsort(-wv) if i >= nocc and i not in act][:5]
        info["3dprime_metal_d_weights"] = np.round(wv[virt], 4).tolist()
        act += virt
    if active_space == "d+d'+L":
        we = _minao_projector_weights(mol, mf.mo_coeff, metal, lambda lab: "3dz^2" in lab or "3dx2-y2" in lab)
        if cubic:
            didx = [i for i in range(nocc) if mf.mo_occ[i] > 1.5 and i not in act]
            docc = _best_shell(mf, mol, we, didx, 2, eg)
        else:
            docc = [int(i) for i in np.argsort(-we) if mf.mo_occ[i] > 1.5 and i not in act][:2]
        info["ligand_eg_weights"] = np.round(we[docc], 4).tolist()
        act += docc
        nel += 4
    return np.sort(np.asarray(act, int)), nel, info


def _groups(e_ev: np.ndarray, tol: float) -> list[list[int]]:
    o = np.argsort(e_ev)
    out = [[int(o[0])]]
    for i in o[1:]:
        if e_ev[i] - e_ev[out[-1][-1]] < tol:
            out[-1].append(int(i))
        else:
            out.append([int(i)])
    return out


def _xor(ids) -> int:
    x = 0
    for i in ids:
        x ^= int(i)
    return x


def _manifold_irrep_counts(d_orbsym, n_d: int, two_s: int | None = None) -> dict[int, int]:
    """States of spin S per D2h irrep in the d^n manifold (default: high spin):
    N_det(M_S = S) - N_det(M_S = S + 1), irrep by irrep."""
    from itertools import combinations

    two_smax = 2 * min(n_d, 5) - n_d
    two_s = two_smax if two_s is None else two_s

    def ndet(two_m: int) -> dict[int, int]:
        out: dict[int, int] = {}
        if two_m > two_smax:
            return out
        na = (n_d + two_m) // 2
        for a in combinations(range(5), na):
            for b in combinations(range(5), n_d - na):
                ir = _xor(d_orbsym[list(a)]) ^ _xor(d_orbsym[list(b)])
                out[ir] = out.get(ir, 0) + 1
        return out

    hi, lo = ndet(two_s), ndet(two_s + 2)
    return {ir: n - lo.get(ir, 0) for ir, n in hi.items() if n - lo.get(ir, 0) > 0}


SPIN_PENALTY_HA = 1.0   # fix_spin_ shift for lower-spin roots; S^2 of every root is checked
# NEVPT2 is not variational: an orbital or CI error delta enters it to first order (|E_PT| delta),
# while the CASSCF energy sees delta^2.  PySCF's defaults (orbital gradient sqrt(conv_tol) ~ 3e-5,
# CI residual ~1e-5) left a run-to-run NEVPT2 scatter of 0.1-0.7 meV; these tolerances bound it.
CONV_TOL_GRAD = 1e-6    # SA-CASSCF orbital gradient (None -> PySCF default sqrt(conv_tol))
CI_CONV_TOL = 1e-12     # CASCI eigenvectors fed to NEVPT2 / spin-orbit (None -> PySCF default)


def _spin_solver(fs, two_s: int, two_smax: int):
    from pyscf import fci

    fs.spin = two_s
    if two_s < two_smax:
        s = two_s / 2.0
        fs = fci.addons.fix_spin_(fs, shift=SPIN_PENALTY_HA, ss=s * (s + 1))
    return fs


def _nevpt2(mf_ref, mo, ncas: int, nelecas, civec) -> float:
    """SC-NEVPT2 correction of one CI vector, evaluated with the non-symmetry engine
    (rotation-invariance checked; PySCF's symmetry-adapted NEVPT2 path deviates by ~0.15 mHa)."""
    from pyscf import mcscf, mrpt

    cc = mcscf.CASCI(mf_ref, ncas, nelecas)
    cc.mo_coeff = mo
    cc.ci = civec
    cc.verbose = 0
    return float(mrpt.NEVPT(cc).kernel())


def _oh_space_leak(mol, ao_ops, mo, ncore: int, ncas: int) -> float:
    """Largest mixing between the core, active and virtual spaces under the Oh operations."""
    sm = mol.intor("int1e_ovlp") @ mo
    sl = [slice(0, ncore), slice(ncore, ncore + ncas), slice(ncore + ncas, mo.shape[1])]
    leak = 0.0
    for r in ao_ops:
        u = sm.T @ r @ mo
        for i, a in enumerate(sl):
            for j, b in enumerate(sl):
                if i != j and u[a, b].size:
                    leak = max(leak, float(np.abs(u[a, b]).max()))
    return leak


def _oh_constrain(mc, mol, ao_ops) -> None:
    """Keep the SA-CASSCF orbital optimisation on the Oh-invariant manifold.

    For an Oh-invariant energy at Oh-symmetric orbitals the gradient lies in the invariant
    subspace of orbital rotations; the projector P(K) = <U_g K U_g^T>_g (U_g = C^T S R_g C) is
    applied to the gradient, its updates, both sides of the Hessian-vector product and every
    rotation step, so PySCF's (non-invariant) diagonal preconditioner cannot leave the manifold."""
    sr = [mol.intor("int1e_ovlp") @ r for r in ao_ops]
    state = {}

    def projector(mo):
        u = np.stack([mo.T @ m @ mo for m in sr])          # (g, nmo, nmo)
        ua = u.transpose(1, 0, 2).reshape(mo.shape[1], -1)   # (nmo, g*nmo): single gemm below

        def pv(v):
            k = mc.unpack_uniq_var(v)
            uk = np.einsum("gij,jk->gik", u, k)            # batched small gemm, 0.2 s
            return mc.pack_uniq_var(uk.transpose(1, 0, 2).reshape(mo.shape[1], -1) @ ua.T / len(sr))
        return pv

    gen0, upd0 = mc.gen_g_hop, mc.update_rotate_matrix

    def gen_g_hop(mo, u, casdm1, casdm2, eris):
        g, gupd, hop, hdiag = gen0(mo, u, casdm1, casdm2, eris)
        pv = state["pv"] = projector(mo)
        return pv(g), (lambda *a, **k: pv(gupd(*a, **k))), (lambda x: pv(hop(pv(x)))), hdiag

    def update_rotate_matrix(dx, u0=1):
        return upd0(state["pv"](dx) if "pv" in state else dx, u0)

    mc.gen_g_hop = gen_g_hop
    mc.update_rotate_matrix = update_rotate_matrix


def multiplets(mf, mol, mf_ref, *, metal: str, n_d: int, active_space: str = "d+d'+L",
               correlation: str = "nevpt2", nevpt2_roots: str = "representative", group_tol_eV: float = 1e-3,
               conv_tol: float = 1e-9, cubic: bool = True, ao_ops: list[np.ndarray] | None = None,
               spin_orbit: bool = False, so_one_center: bool = True,
               so_h1: np.ndarray | None = None, qd_stage2: bool = False) -> dict:
    """Symmetry-defined d^n multiplets: SA-CASSCF (+ SC-NEVPT2) on a converged high-spin ROHF.

    ``mf``/``mol`` carry D2h symmetry (metal = atom 0 at the origin); ``mf_ref`` is the same
    Hamiltonian without symmetry, used only to evaluate NEVPT2.  States are the D2h-irrep-pure
    eigenstates of the symmetry-adapted CASCI; the state average gives every component of the
    manifold equal weight, so the orbitals keep the full point-group symmetry.
    SC-NEVPT2 is state specific and not invariant under rotations inside a degenerate manifold
    (NiO 3T2: pure components 1.107 eV, (B1g+B2g)/sqrt2 1.296 eV, def2-SVP); irrep-pure
    components are the group-defined choice.  A group with two components in one D2h irrep has
    no unique pure basis: all its members are corrected and the spread is reported.
    ``correlation="nevpt2-qd"`` (:mod:`atomx.providers.pyscf_qd_nevpt2`) replaces the
    per-state canonicalisation with one state-averaged canonical orbital set and a shared
    integral container for all model states (diagonal of the QD effective Hamiltonian;
    off-diagonal H^(2) terms are stage 2), so multiplet components share denominators and
    every state is corrected, not a group representative.  With ``qd_stage2=True`` the
    Hermitised off-diagonal H^(2) is assembled per spin sector, diagonalised, and the
    model-space eigenpairs replace the per-state corrections: multiplet degeneracy is
    restored by construction (no group mean), the rotated CI vectors feed the spin-orbit
    QDPT, and the eigenvalue trace equals the stage-1 diagonal sum exactly.  Sectors of
    different spin never mix in H^(2) - the SC class operators are spin free, so
    [H, S^2] = 0 makes those blocks exactly zero, not an approximation.  Opt-in until the
    free-ion/NIST gate passes; flipping the default is bound to a scoreboard refresh.

    Without ``spin_orbit`` the states are the high-spin manifold and the orbitals are averaged
    over it.  With ``spin_orbit`` every spin of the d^n manifold is included, the orbitals are
    the average of configuration (state weights proportional to 2S+1), and the SOMF spin-orbit
    operator couples all M_S components quasi-degenerately (:mod:`atomx.providers.pyscf_spin_orbit`),
    once with CASCI and once with the correlated diagonal.  ``so_one_center`` restricts the
    two-electron SOMF term to the metal atom.
    """
    from pyscf import fci, mcscf, symm

    if active_space not in ACTIVE_SPACES:
        raise ProviderContractError(f"active_space must be one of {list(ACTIVE_SPACES)}, got {active_space!r}")
    if correlation not in CORRELATION:
        raise ProviderContractError(f"correlation must be one of {CORRELATION}, got {correlation!r}")
    if nevpt2_roots not in ("representative", "all"):
        raise ProviderContractError("nevpt2_roots must be 'representative' or 'all'")
    if qd_stage2 and correlation != "nevpt2-qd":
        raise ProviderContractError("qd_stage2 applies to correlation='nevpt2-qd' only")
    if mol.groupname != "D2h":
        raise ProviderContractError(f"multiplets needs a D2h-symmetric Mole, got {mol.groupname!r}")
    act, nel, sel = _select_active(mf, mol, metal, n_d, active_space, cubic=cubic)
    orbsym = np.asarray(symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, mf.mo_coeff))
    w3d = _minao_projector_weights(mol, mf.mo_coeff, metal, lambda lab: " 3d" in lab)
    d_idx = np.sort(np.argsort(-w3d)[:5])
    two_smax = 2 * min(n_d, 5) - n_d
    spins = list(range(two_smax, -1, -2)) if spin_orbit else [two_smax]
    counts = {ts: _manifold_irrep_counts(orbsym[d_idx], n_d, ts) for ts in spins}
    names = {ir: symm.irrep_id2name("D2h", ir) for c in counts.values() for ir in c}
    ncas = len(act)
    nelec_of = {ts: ((nel + ts) // 2, (nel - ts) // 2) for ts in spins}
    solvers, weights = [], []
    for ts in spins:
        for ir, n in sorted(counts[ts].items()):
            fs = fci.direct_spin1_symm.FCI(mol)
            fs.wfnsym = names[ir]
            fs.nroots = n
            solvers.append(_spin_solver(fs, ts, two_smax))
            weights += [float(ts + 1)] * n
    weights = list(np.asarray(weights) / np.sum(weights))
    mc = mcscf.CASSCF(mf, ncas, nelec_of[two_smax])
    mcscf.state_average_mix_(mc, solvers, weights)
    mc.conv_tol = conv_tol
    if CONV_TOL_GRAD is not None:
        mc.conv_tol_grad = CONV_TOL_GRAD
    mc.max_cycle_macro = 200
    mo0 = mc.sort_mo(act, base=0)
    oh_info = None
    if ao_ops is not None:
        oh_info = {"initial_space_leak": _oh_space_leak(mol, ao_ops, mo0, mc.ncore, ncas)}
        if oh_info["initial_space_leak"] > 1e-4:
            raise ProviderContractError(
                f"initial core/active/virtual spaces are not Oh invariant (leak {oh_info['initial_space_leak']:.2e}); "
                "the active space is not made of complete Oh shells")
        _oh_constrain(mc, mol, ao_ops)
    mc.kernel(mo0)
    if not mc.converged:
        raise ProviderContractError(f"SA-CASSCF({nel},{ncas}) did not converge")
    mo = mc.mo_coeff
    if ao_ops is not None:
        oh_info["final_space_leak"] = _oh_space_leak(mol, ao_ops, mo, mc.ncore, ncas)
    states: list[dict] = []
    for ts in spins:
        ne = nelec_of[ts]
        shape = (comb(ncas, ne[0]), comb(ncas, ne[1]))
        s = ts / 2.0
        for ir, n in sorted(counts[ts].items()):
            ci = mcscf.CASCI(mf, ncas, ne)
            ci.fcisolver.wfnsym = names[ir]
            ci.fcisolver = _spin_solver(ci.fcisolver, ts, two_smax)
            ci.fcisolver.nroots = n
            if CI_CONV_TOL is not None:
                ci.fcisolver.conv_tol = CI_CONV_TOL
                ci.fcisolver.max_cycle = 400
            ci.verbose = 0
            ci.kernel(mo)
            if CI_CONV_TOL is not None and not np.all(ci.fcisolver.converged):
                raise ProviderContractError(f"CASCI {names[ir]} (2S={ts}) did not converge to {CI_CONV_TOL}")
            vecs = [ci.ci] if n == 1 else list(ci.ci)
            for k, (e, v) in enumerate(zip(np.atleast_1d(ci.e_tot), vecs, strict=True)):
                v = np.asarray(v).reshape(shape)
                ss = fci.spin_op.spin_square(v, ncas, ne)[0]
                if abs(ss - s * (s + 1)) > 1e-4:
                    raise ProviderContractError(f"CASCI root {names[ir]}#{k} has S^2 {ss:.4f}, expected {s * (s + 1)}")
                label = f"{names[ir]}#{k}" if ts == two_smax else f"{ts + 1}{names[ir]}#{k}"
                states.append({"label": label, "two_s": ts, "irrep": names[ir], "root": k, "nelec": ne, "ci": v,
                               "e_cas": float(e)})
    if cubic:
        # Oh contains C3 (x -> y -> z), which permutes B1g -> B2g -> B3g: the k-th root of the
        # three irreps must be degenerate.  A D2h-constrained SA-CASSCF can slide to an Oh-broken
        # stationary point; that is a method artefact and is rejected, not reported.
        for ts in spins:
            by = {(st["irrep"], st["root"]): st["e_cas"] for st in states if st["two_s"] == ts}
            n_b = max([k + 1 for (irn, k) in by if irn == "B1g"], default=0)
            for k in range(n_b):
                trio = [by.get((b, k)) for b in ("B1g", "B2g", "B3g")]
                if None in trio or np.ptp(trio) * HARTREE_EV > group_tol_eV:
                    raise ProviderContractError(
                        f"SA-CASSCF({nel},{ncas}) broke cubic symmetry: 2S={ts} B1g/B2g/B3g root {k} spread "
                        f"{np.ptp([t for t in trio if t is not None]) * HARTREE_EV:.4f} eV")
    if correlation == "nevpt2-qd":
        # diagonal QD-NEVPT2 (stage 1): every model state is corrected on one common
        # state-averaged canonical orbital set with a shared integral container; the
        # per-state group-representative shortcut below does not apply.  With qd_stage2
        # the Hermitised off-diagonal H^(2) is assembled per spin sector and the
        # eigenpairs replace the per-state corrections (degeneracy restored by
        # construction; the rotated CIs feed the SO QDPT below).
        from atomx.providers import pyscf_qd_nevpt2 as qd

        wsum = float(sum(st["two_s"] + 1 for st in states))
        mo, mo_e, cis, qd_info = qd.sa_canonicalize(
            mc, mo, [dict(ci=st["ci"], nelec=st["nelec"], weight=(st["two_s"] + 1) / wsum) for st in states])
        eris = qd.shared_eris(mf_ref, mo, ncas, states[0]["nelec"])
        if not qd_stage2:
            e_sijrs = None
            for st, c in zip(states, cis, strict=True):
                st["ci"] = c
                st["e_pt"], e_sijrs = qd.state_energy(mf_ref, mo, mo_e, ncas, st["nelec"], c, eris, sijrs=e_sijrs)
            qd_info["sijrs_shared_Ha"] = e_sijrs
        else:
            cc0 = mcscf.CASCI(mf_ref, ncas, states[0]["nelec"])
            cc0.mo_coeff = mo
            cc0.mo_energy = mo_e
            cc0.verbose = 0
            sijrs_t = qd.sijrs_terms(cc0, eris)
            for st, c in zip(states, cis, strict=True):
                st["ci"] = c
                st["e_pt"] = 0.0    # replaced by the H_eff eigenvalues below
                st["terms"] = qd.state_terms(mf_ref, mo, mo_e, ncas, st["nelec"], c, eris, sijrs=sijrs_t)
            qd_info["stage2"] = {"blocks": [], "eig_spread_eV": 0.0, "trace_dev_Ha": 0.0,
                                 "hermiticity_err_Ha": 0.0, "n_pairs": 0}
            for ts in spins:
                idx = [i for i, st in enumerate(states) if st["two_s"] == ts]
                block = {"two_s": ts, "n_states": len(idx)}
                if len(idx) == 1:
                    st = states[idx[0]]
                    st["e_pt"] = sum(qd._collapse(t) for t in st["terms"].values())
                    qd_info["stage2"]["blocks"].append(block)
                    continue
                cc_b = mcscf.CASCI(mf_ref, ncas, states[idx[0]]["nelec"])
                cc_b.mo_coeff = mo
                cc_b.mo_energy = mo_e
                cc_b.verbose = 0
                h_eff = qd.qd_heff(cc_b, eris, np.array([states[i]["e_cas"] for i in idx]),
                                   [states[i]["terms"] for i in idx],
                                   [(states[i]["ci"], states[i]["nelec"]) for i in idx])
                herm = float(np.abs(h_eff - h_eff.conj().T).max())
                # Symmetrise the diagonal within e_cas-groups BEFORE
                # diagonalisation.  The within-multiplet SC noise (~0.1 meV)
                # is harmless at stage 1 (components uncoupled, killed by the
                # group mean), but once the eigenvectors mix multiplets the
                # raw-noisy diagonal breaks the J-multiplet structure of the
                # SO QDPT (measured 2026-12-24: 3F2 split 2+3 by 0.2 meV,
                # because the group-mean projector onto the rotated 3F space
                # is not J-scalar at the percent level).  Pre-symmetrisation
                # makes each multiplet block exactly degenerate, so the
                # eigenvectors stay block-pure and the J degeneracies are
                # exact; the cross-multiplet H^(2) off-diagonals (the physics
                # stage 2 adds) are untouched.  The trace is unchanged.
                e_min_b = min(states[i]["e_cas"] for i in idx)
                grp_b = _groups(np.array([(states[i]["e_cas"] - e_min_b) * HARTREE_EV for i in idx]),
                                group_tol_eV)
                for g in grp_b:
                    d = float(np.mean([h_eff[k, k] for k in g]))
                    for k in g:
                        h_eff[k, k] = d
                # trace identity: the model-space average is the stage-1 diagonal average
                diag_sum = float(sum(states[i]["e_cas"] for i in idx)
                                 + sum(sum(qd._collapse(t) for t in states[i]["terms"].values()) for i in idx))
                qd_info["stage2"]["trace_dev_Ha"] = max(qd_info["stage2"]["trace_dev_Ha"],
                                                        float(abs(np.trace(h_eff) - diag_sum)))
                qd_info["stage2"]["hermiticity_err_Ha"] = max(qd_info["stage2"]["hermiticity_err_Ha"], herm)
                qd_info["stage2"]["n_pairs"] += len(idx) * (len(idx) - 1) // 2
                w, u = np.linalg.eigh(h_eff)
                cis_b = [np.asarray(states[i]["ci"]) for i in idx]
                # Label the eigenpairs by the largest rotated-CI overlap:
                # the states list is ordered by irrep, not energy, so the raw
                # eigenvalue order cannot assign states across multiplets
                # (measured 2026-12-24: a 3F component paired with a 3P
                # eigenvalue, a fake ~2 eV in-group "spread").
                from scipy.optimize import linear_sum_assignment

                rk, cj = linear_sum_assignment(-np.abs(u))
                assign = np.empty(len(idx), dtype=int)     # position k -> eigen index
                assign[rk] = cj
                eig = {i: float(w[assign[k]]) for k, i in enumerate(idx)}
                block["eig_spread_eV"] = max(
                    (float(np.ptp([eig[idx[k]] for k in g]) * HARTREE_EV) for g in grp_b), default=0.0)
                qd_info["stage2"]["eig_spread_eV"] = max(qd_info["stage2"]["eig_spread_eV"],
                                                         block["eig_spread_eV"])
                for k, i in enumerate(idx):
                    st = states[i]
                    j = assign[k]
                    st["e_pt"] = float(w[j] - st["e_cas"])
                    st["ci"] = sum(u[m, j] * cis_b[m] for m in range(len(idx)))
                qd_info["stage2"]["blocks"].append(block)
                for i in idx:
                    del states[i]["terms"]
        sel["qd_nevpt2"] = qd_info
    e_min = min(st["e_cas"] for st in states)
    ambiguous = []
    groups_by_spin = {}
    for ts in spins:
        idx = [i for i, st in enumerate(states) if st["two_s"] == ts]
        e_rel = np.array([(states[i]["e_cas"] - e_min) * HARTREE_EV for i in idx])
        grp = [[idx[j] for j in g] for g in _groups(e_rel, group_tol_eV)]
        groups_by_spin[ts] = grp
        for g in grp:
            irs = [states[i]["irrep"] for i in g]
            unique = len(set(irs)) == len(irs)
            if not unique:
                ambiguous.append([states[i]["label"] for i in g])
            if correlation == "casscf":
                for i in g:
                    states[i]["e_pt"] = 0.0
                continue
            if correlation == "nevpt2":
                todo = g if (nevpt2_roots == "all" or not unique) else g[:1]
                corr = {i: _nevpt2(mf_ref, mo, ncas, states[i]["nelec"], states[i]["ci"]) for i in todo}
                for i in g:
                    states[i]["e_pt"] = corr.get(i, corr[todo[0]])
    group_spread_eV = 0.0
    for grp in groups_by_spin.values():
        for g in grp:
            mean_pt = float(np.mean([states[i]["e_pt"] for i in g]))
            group_spread_eV = max(group_spread_eV, float(np.ptp([states[i]["e_pt"] for i in g])) * HARTREE_EV)
            for i in g:
                states[i]["e_tot"] = states[i]["e_cas"] + states[i]["e_pt"]
                # symmetrised diagonal for spin-orbit coupling: SC-NEVPT2 is not invariant inside a
                # degenerate manifold, so each group carries its mean correction (spread reported).
                # At stage 2 the H_eff diagonal is pre-symmetrised within each group before the
                # diagonalisation (the within-multiplet SC noise would otherwise break the J-multiplet
                # structure of the SO QDPT through the multiplet-mixing eigenvectors), so this mean
                # only removes the CASSCF e_cas spread (1e-10 Ha) — measured in-group eigenvalue
                # spread at stage 2 is < 1e-9 eV (2026-12-24, free ion and NiO).
                states[i]["e_tot_sym"] = states[i]["e_cas"] + mean_pt
    hs = [i for i, st in enumerate(states) if st["two_s"] == two_smax]
    pos = {i: j for j, i in enumerate(hs)}
    pops = _active_populations(mol, mo[:, mc.ncore:mc.ncore + ncas])
    sel = dict(sel, irrep_counts={names[k]: v for k, v in counts[two_smax].items()}, nevpt2_ambiguous_groups=ambiguous,
               oh_constraint=oh_info, orbital_average="configuration" if spin_orbit else "high-spin manifold")
    raw = {"e_casscf_Ha": np.array([states[i]["e_cas"] for i in hs]),
           "e_total_Ha": np.array([states[i]["e_tot"] for i in hs]),
           "groups": [[pos[i] for i in g] for g in groups_by_spin[two_smax]],
           "labels": [states[i]["label"] for i in hs], "ncas": ncas, "nelecas": nelec_of[two_smax], "selection": sel,
           "active_populations": pops, "casscf_e_avg_Ha": float(mc.e_tot)}
    if spin_orbit:
        from atomx.providers import pyscf_spin_orbit as so

        t_so = time.time()
        m_ao = so.somf_ao(mol, mc.make_rdm1(), one_center_atom=0 if so_one_center else None, h1=so_h1)
        c_act = mo[:, mc.ncore:mc.ncore + ncas]
        w = so.active_so_integrals(m_ao, c_act)
        keys = ("e_cas", "e_tot_sym") if correlation in ("nevpt2", "nevpt2-qd") else ("e_cas",)
        fs = so.quasi_degenerate(states, w, ncas, energy_keys=keys)
        fs = fs if len(keys) > 1 else {"e_cas": fs}
        e_tot_min = min(st["e_tot"] for st in states)
        if correlation == "nevpt2-qd":
            if qd_stage2:
                st2 = sel["qd_nevpt2"]["stage2"]
                diag = (f"Hermitised QD-NEVPT2 H_eff per spin sector (stage 2: off-diagonal "
                        f"H^(2) + diagonalisation, {st2['n_pairs']} transition-norm pairs; "
                        f"eigenvalue in-group spread {st2['eig_spread_eV']:.2e} eV = the stage-1 "
                        f"SC diagonal noise, symmetrised by the group mean; "
                        f"trace dev {st2['trace_dev_Ha']:.1e} Ha)")
            else:
                diag = ("per-state SC-NEVPT2 diagonal on state-averaged canonical orbitals (QD-NEVPT2 "
                        f"stage 1, Sijrs shared; max in-group spread {group_spread_eV:.4f} eV); "
                        "off-diagonal H^(2) not yet implemented")
        elif correlation == "nevpt2":
            diag = ("group-mean SC-NEVPT2 correction per degenerate spin-free group (per-state "
                    f"canonicalisation); max in-group spread {group_spread_eV:.4f} eV")
        else:
            diag = None
        raw["spin_orbit"] = {
            "casscf": fs["e_cas"], "correlated": fs.get("e_tot_sym", fs["e_cas"]),
            "correlated_diagonal": diag,
            "nevpt2_group_spread_eV": group_spread_eV,
            "spin_free_states": [{"label": st["label"], "two_s": st["two_s"],
                                  "casscf_eV": (st["e_cas"] - e_min) * HARTREE_EV,
                                  "energy_eV": (st["e_tot"] - e_tot_min) * HARTREE_EV} for st in states],
            "zeta_3d_eV": (so.zeta_from_w(w, c_act, mol)[0] * HARTREE_EV if ncas == 5 else None),
            "two_electron_term": "one-centre (metal)" if so_one_center else "all-centre",
            "seconds": round(time.time() - t_so, 1)}
    return raw


def _package(raw: dict, system: dict, correlation: str, active_space: str, basis: dict, madelung: dict,
             approximations: tuple[str, ...], provenance: dict) -> LigandFieldResult:
    e_cas = (raw["e_casscf_Ha"] - raw["e_casscf_Ha"].min()) * HARTREE_EV
    e_tot = (raw["e_total_Ha"] - raw["e_total_Ha"].min()) * HARTREE_EV
    groups = []
    for g in raw["groups"]:
        groups.append({"degeneracy": len(g), "roots": g, "irreps": [raw["labels"][i] for i in g],
                       "casscf_eV": float(e_cas[g].mean()),
                       "energy_eV": float(e_tot[g].mean()), "spread_eV": float(np.ptp(e_tot[g]))})
    groups.sort(key=lambda x: x["energy_eV"])
    provenance = dict(provenance, active_selection=raw["selection"], casscf_e_avg_Ha=raw["casscf_e_avg_Ha"])
    return LigandFieldResult(system=system, correlation=correlation, active_space=active_space, ncas=raw["ncas"],
                             nelecas=tuple(raw["nelecas"]), basis=basis, casscf_eV=e_cas, energies_eV=e_tot,
                             groups=groups, active_populations=raw["active_populations"], madelung=madelung,
                             approximations=approximations, provenance=provenance,
                             spin_orbit=raw.get("spin_orbit"))


def _provenance(t0: float, threads: int) -> dict:
    import pyscf

    return {"backend": "pyscf", "pyscf_version": pyscf.__version__, "threads": threads,
            "wall_s": round(time.time() - t0, 1), "load_average_1min": round(os.getloadavg()[0], 1)}


@contextmanager
def _thread_budget(threads: int | None):
    """One thread budget for every pool the calculation touches: PySCF's OpenMP kernels and
    the OpenBLAS/OpenMP pools of NumPy and SciPy.  Two measured failure modes when pools are
    left unbounded or differently sized (2026-12-23, this machine, 32 cores):

    * oversubscription: a 400x400 eigh in the FCI pspace ran 300x slower at load avg ~30;
    * a data race in scipy's threaded expm inside the CASSCF rotation step (pade_UV_calc ->
      parallel dgetrs/dtrsm in scipy's OpenBLAS) segfaults when it overlaps PySCF's OpenMP
      kernels (reproduced under gdb; single-thread BLAS + the OpenMP budget is stable.

    So BLAS is pinned to 1 thread (it is never the bottleneck: measured 400x400 eigh 12 ms
    at 1 thread vs 21 ms at 10 under load) and only PySCF gets the omp budget."""
    from pyscf import lib
    from threadpoolctl import threadpool_limits

    n = int(threads or os.environ.get("OMP_NUM_THREADS", 0) or lib.num_threads())
    old = lib.num_threads()
    lib.num_threads(n)
    try:
        with threadpool_limits(limits=1):
            yield n
    finally:
        lib.num_threads(old)


RELATIVITY = ("none", "x2c")


def resolve_basis(name: str, element: str):
    """PySCF basis for ``element``.  ``"ano-rcc[7s6p5d3f2g1h]"`` keeps the first n contracted
    functions of each angular momentum of ANO-RCC (atomic natural orbitals are ordered by
    occupation, so leading columns are the standard truncation); other names go to PySCF."""
    from pyscf import gto

    m = re.fullmatch(r"ano-rcc\[((?:\d+[spdfghi])+)\]", name.strip().lower())
    if not m:
        return name
    want = {"spdfghi".index(l): int(n) for n, l in re.findall(r"(\d+)([spdfghi])", m.group(1))}
    out = []
    for shell in gto.basis.load("ano-rcc", element):
        l, rows = shell[0], shell[1:]
        k = want.get(l, 0)
        if k == 0:
            continue
        if k > len(rows[0]) - 1:
            raise ProviderContractError(f"ANO-RCC {element} has {len(rows[0]) - 1} contracted l={l} functions, "
                                        f"{k} requested")
        out.append([l] + [[r[0]] + list(r[1:1 + k]) for r in rows])
    if set(want) - {sh[0] for sh in out}:
        raise ProviderContractError(f"ANO-RCC {element} lacks some requested angular momenta {sorted(want)}")
    return out


class _FixedHcore:
    """Stands in for PySCF's spin-free X2C helper: returns a precomputed one-electron Hamiltonian
    (so wrappers such as QM/MM point charges still add their terms on top)."""

    def __init__(self, h: np.ndarray):
        self.h = h

    def get_hcore(self, mol=None) -> np.ndarray:
        return self.h.copy()   # callers (QM/MM) add their terms in place

    def dump_flags(self, verbose=None):
        return self

    def reset(self, mol=None):
        return self


def x2c_hcore(mol, ghost_mol=None) -> np.ndarray:
    """Spin-free X2C-1e one-electron Hamiltonian.  PySCF's sfX2C rejects ECPs; with ECP centres
    the decoupling is done for the all-electron nuclei (``ghost_mol``: same AO basis, ECP
    centres without charge or ECP) and the ECP centres' effective nuclear charge and ECP are
    added non-relativistically, as the external point charges are."""
    from pyscf.x2c import sfx2c1e

    if not mol.has_ecp():
        return sfx2c1e.SpinFreeX2CHelper(mol).get_hcore(mol)
    if ghost_mol is None or ghost_mol.nao != mol.nao or ghost_mol.has_ecp():
        raise ProviderContractError("x2c with ECP centres needs a ghost-centre Mole with the same AO basis")
    if not np.allclose(ghost_mol.intor("int1e_ovlp"), mol.intor("int1e_ovlp"), atol=1e-12):
        raise ProviderContractError("ghost-centre Mole does not reproduce the AO basis")
    h = sfx2c1e.SpinFreeX2CHelper(ghost_mol).get_hcore(ghost_mol)
    return h + mol.intor("int1e_nuc") - ghost_mol.intor("int1e_nuc") + mol.intor_symmetric("ECPscalar")


def _scf(mol, relativity: str, hcore: np.ndarray | None = None):
    from pyscf import scf

    if relativity not in RELATIVITY:
        raise ProviderContractError(f"relativity must be one of {RELATIVITY}, got {relativity!r}")
    mf = scf.ROHF(mol)
    if relativity == "none":
        return mf
    mf = mf.sfx2c1e()
    mf.with_x2c = _FixedHcore(x2c_hcore(mol) if hcore is None else hcore)
    return mf


def build_cluster_mol(spec: OctahedralEmbedding, basis_metal: str, basis_ligand: str, *, max_memory_mb: int = 60000,
                      verbose: int = 0, ghost_tips: bool = False):
    """PySCF Mole of the [ML6] cluster with TIPs, plus the point charges (Angstrom).

    TIP centres carry an ECP and its effective charge only, no basis functions (PySCF's MINAO
    guess cannot handle them: use ``init_guess="atom"``).  ``ghost_tips``: the TIP centres
    carry neither charge nor ECP (same AO basis); used to build the scalar-relativistic
    Hamiltonian of the all-electron atoms."""
    _require_pyscf()
    from pyscf import gto

    s = spec.sites()
    tip = ("ghost-" if ghost_tips else "") + spec.tip_element + _TIP_LABEL
    atoms = [[spec.metal, (0.0, 0.0, 0.0)]] + [[spec.ligand, tuple(x)] for x in s["ligands"]] + \
        [[tip, tuple(x)] for x in s["tips"]]
    z_m, z_l = gto.charge(spec.metal), gto.charge(spec.ligand)
    n_elec = (z_m - spec.q_metal) + 6 * (z_l - spec.q_ligand)
    charge = int(round(z_m + 6 * z_l + 18 * spec.q_metal - n_elec))
    na, nb = spec.spin_electrons
    mol = gto.M(atom=atoms, basis={spec.metal: resolve_basis(basis_metal, spec.metal),
                                   spec.ligand: resolve_basis(basis_ligand, spec.ligand)},
                ecp={} if ghost_tips else {tip: spec.tip_ecp}, charge=charge - (18 * spec.q_metal if ghost_tips else 0),
                spin=na - nb, verbose=verbose, max_memory=max_memory_mb)
    if ghost_tips:
        return mol, s["pc_xyz"], s["pc_q"]
    zeff = mol.atom_charges()[7:]
    if not np.allclose(zeff, spec.q_metal):
        raise ProviderContractError(f"TIP ECP {spec.tip_element}/{spec.tip_ecp} has Zeff {zeff[0]}, "
                                    f"need the cation charge {spec.q_metal}")
    return mol, s["pc_xyz"], s["pc_q"]


def oh_operations() -> list[np.ndarray]:
    """The 48 operations of Oh about the origin: all 3x3 signed permutation matrices."""
    from itertools import permutations, product

    ops = []
    for perm in permutations(range(3)):
        for sg in product((1.0, -1.0), repeat=3):
            m = np.zeros((3, 3))
            for i, j in enumerate(perm):
                m[i, j] = sg[i]
            ops.append(m)
    return ops


def _real_harmonic_rotation(l: int, op: np.ndarray) -> np.ndarray:
    """D with Y(op^-1 x) = Y(x) @ D for PySCF's real solid harmonics of angular momentum l,
    fitted on random points (inherits PySCF's ordering, normalisation and phase conventions)."""
    from pyscf import gto

    m = gto.M(atom=[["H", (0.0, 0.0, 0.0)]], basis={"H": [[l, [1.0, 1.0]]]}, spin=1, verbose=0)
    x = np.random.default_rng(l).normal(size=(64, 3))
    y = m.eval_gto("GTOval_sph", x)
    y_rot = m.eval_gto("GTOval_sph", x @ op)            # rows: (op^T x_i)^T = (op^-1 x_i)^T
    d, *_ = np.linalg.lstsq(y, y_rot, rcond=None)
    if np.abs(y @ d - y_rot).max() > 1e-10 * max(1.0, np.abs(y_rot).max()):
        raise ProviderContractError(f"real-harmonic rotation fit failed for l={l}")
    return d


def oh_ao_representation(mol, ops: list[np.ndarray] | None = None, tol: float = 1e-6) -> list[np.ndarray]:
    """AO matrices R_g of the Oh operations: coefficients of g(phi) are R_g @ c for phi = chi @ c.

    Atom A maps to the atom at g(R_A) (same element/label, hence the same shells); each shell
    block is kron(I_nctr, D_l(g)).  Raises when the molecule is not mapped onto itself."""
    ops = oh_operations() if ops is None else ops
    xyz = mol.atom_coords()
    ao_loc = mol.ao_loc_nr()
    shells = [[ib for ib in range(mol.nbas) if mol.bas_atom(ib) == a] for a in range(mol.natm)]
    cache: dict[tuple[int, int], np.ndarray] = {}
    out = []
    for k, op in enumerate(ops):
        r = np.zeros((mol.nao, mol.nao))
        for a in range(mol.natm):
            d = np.linalg.norm(xyz - op @ xyz[a], axis=1)
            b = int(np.argmin(d))
            if d[b] > tol or mol.atom_symbol(a) != mol.atom_symbol(b) or len(shells[a]) != len(shells[b]):
                raise ProviderContractError(f"atom {a} has no symmetry image under Oh operation {k}")
            for ia, ib in zip(shells[a], shells[b], strict=True):
                lq = mol.bas_angular(ia)
                if lq != mol.bas_angular(ib) or mol.bas_nctr(ia) != mol.bas_nctr(ib):
                    raise ProviderContractError("symmetry-equivalent atoms carry different shells")
                if (lq, k) not in cache:
                    cache[(lq, k)] = _real_harmonic_rotation(lq, op)
                blk = np.kron(np.eye(mol.bas_nctr(ia)), cache[(lq, k)])
                r[ao_loc[ib]:ao_loc[ib + 1], ao_loc[ia]:ao_loc[ia + 1]] = blk
        out.append(r)
    return out


def _d2h_copy(mol):
    """The same Mole with D2h symmetry; the frame must stay the input frame (point charges)."""
    m = mol.copy()
    m.symmetry = "D2h"
    m.build()
    if not np.allclose(m.atom_coords(), mol.atom_coords()):
        raise ProviderContractError("PySCF reoriented the cluster for symmetry; point charges would not follow")
    return m


def _check_pc_oh(xyz: np.ndarray, q: np.ndarray) -> None:
    key = {tuple(np.round(x, 6)): c for x, c in zip(xyz, q, strict=True)}
    for op in oh_operations():
        for x, c in zip(xyz, q, strict=True):
            if abs(key.get(tuple(np.round(op @ x, 6)), np.inf) - c) > 1e-12:
                raise ProviderContractError("point charges are not Oh invariant")


def _ref_scf(mf_sym, mol_nosym, wrap=None):
    """Non-symmetry SCF object with the same Hamiltonian (and ERIs) as ``mf_sym``."""
    from pyscf import scf

    mf = scf.ROHF(mol_nosym)
    if wrap is not None:
        mf = wrap(mf)
    mf._eri = getattr(mf_sym, "_eri", None)
    mf.mo_coeff, mf.mo_occ, mf.mo_energy, mf.e_tot = mf_sym.mo_coeff, mf_sym.mo_occ, mf_sym.mo_energy, mf_sym.e_tot
    mf.converged = True
    return mf


def _rel_approximations(relativity: str, spin_orbit: bool, one_center: bool,
                        picture_change: bool = True) -> tuple[str, ...]:
    out = ("scalar-relativistic sfX2C-1e (point charges non-relativistic)" if relativity == "x2c"
           else "non-relativistic",)
    if spin_orbit:
        pc = ", one-electron picture change (X2C fold)" if (relativity == "x2c" and picture_change) \
            else (", picture change not applied" if relativity == "x2c" else "")
        out += ("spin-orbit: Breit-Pauli SOMF (SSO+SOO) quasi-degenerate over all spins of d^n"
                + (", two-electron term one-centre (metal)" if one_center else "")
                + pc,
                "orbitals: average of configuration over all spins")
    else:
        out += ("no spin-orbit",)
    return out


def embedded_cluster_multiplets(spec: OctahedralEmbedding, *, correlation: str = "nevpt2",
                                active_space: str = "d+d'+L", basis_metal: str = "def2-qzvpp",
                                basis_ligand: str = "def2-tzvp", nevpt2_roots: str = "representative",
                                relativity: str = "none", spin_orbit: bool = False, so_one_center: bool = True,
                                so_picture_change: bool = True, qd_stage2: bool = False,
                                threads: int | None = None,
                                max_memory_mb: int = 60000, verbose: int = 0) -> LigandFieldResult:
    """d^n multiplets of the embedded [ML6] cluster (see the module docstring for the model).

    ``so_picture_change``: with relativity="x2c", fold the one-electron spin-orbit operator
    through the X2C decoupling (:func:`atomx.providers.pyscf_spin_orbit.so_h1_x2c`); the
    two-electron SOMF term stays Breit-Pauli.  ``qd_stage2``: with
    ``correlation="nevpt2-qd"``, build the Hermitised off-diagonal H^(2) per spin sector,
    diagonalise, and feed the rotated model states to the spin-orbit QDPT (opt-in; see
    :func:`multiplets`)."""
    _require_pyscf()
    from pyscf import qmmm

    t0 = time.time()
    with _thread_budget(threads) as nthr:
        mad = spec.madelung_check()
        if mad["max_error_meV"] > MADELUNG_TOLERANCE_MEV:
            raise ProviderContractError(f"Madelung check failed ({mad['max_error_meV']:.2f} meV); enlarge evjen_half_edge")
        mol0, xyz, q = build_cluster_mol(spec, basis_metal, basis_ligand, max_memory_mb=max_memory_mb, verbose=verbose)
        _check_pc_oh(xyz, q)
        mol = _d2h_copy(mol0)
        ao_ops = oh_ao_representation(mol)
        hcore = None
        if relativity == "x2c":
            ghost, _, _ = build_cluster_mol(spec, basis_metal, basis_ligand, max_memory_mb=max_memory_mb, ghost_tips=True)
            hcore = x2c_hcore(mol0, ghost)
        mf = qmmm.mm_charge(_scf(mol, relativity, hcore), xyz, q)
        mf.conv_tol = 1e-10
        mf.max_cycle = 200
        mf.init_guess = "atom"     # MINAO has no entry for basis-free ECP centres
        mf.kernel()
        if not mf.converged:
            mf = mf.newton().run()
        if not mf.converged:
            raise ProviderContractError("embedded ROHF did not converge")
        mf_ref = _ref_scf(mf, mol0, lambda m: qmmm.mm_charge(_scf(m.mol, relativity, hcore), xyz, q))
        so_h1 = None
        if spin_orbit and relativity == "x2c" and so_picture_change:
            from atomx.providers import pyscf_spin_orbit as so

            so_h1 = so.so_h1_x2c(mol)
        raw = multiplets(mf, mol, mf_ref, metal=spec.metal, n_d=spec.n_d, active_space=active_space,
                         correlation=correlation, nevpt2_roots=nevpt2_roots, ao_ops=ao_ops, spin_orbit=spin_orbit,
                         so_one_center=so_one_center, so_h1=so_h1, qd_stage2=qd_stage2)
        approximations = ("embedded-cluster-ML6", "D2h-symmetry-defined-states", "Oh-constrained-SA-CASSCF", f"TIP-{spec.tip_element}-{spec.tip_ecp}",
                          f"evjen-point-charges-N{spec.evjen_half_edge}", f"SA-CASSCF-{active_space}"
                          ) + _rel_approximations(relativity, spin_orbit, so_one_center, so_picture_change)
        if relativity == "x2c" and not all(b.lower().startswith("ano-rcc") for b in (basis_metal, basis_ligand)):
            approximations += ("X2C with a non-relativistically contracted basis",)
        if relativity == "x2c" and spin_orbit and so_picture_change:
            approximations += ("SO-1e-picture-change-X2C",)
        if correlation == "nevpt2":
            approximations += ("SC-NEVPT2" + ("-representative-root-per-group" if nevpt2_roots == "representative" else ""),)
        elif correlation == "nevpt2-qd":
            approximations += ("QD-NEVPT2-Hermitised-H_eff-stage2",) if qd_stage2 else ("QD-NEVPT2-diagonal-stage1",)
        system = {k: v for k, v in asdict(spec).items()}
        return _package(raw, system, correlation, active_space, {spec.metal: basis_metal, spec.ligand: basis_ligand},
                        mad, approximations, dict(_provenance(t0, nthr), nao=mol.nao, rohf_energy_Ha=float(mf.e_tot),
                                                  relativity=relativity))


def free_ion_multiplets(metal: str, q: int, n_d: int, *, correlation: str = "nevpt2", active_space: str = "d",
                        basis: str = "def2-qzvpp", nevpt2_roots: str = "representative", relativity: str = "none",
                        spin_orbit: bool = False, so_picture_change: bool = True, qd_stage2: bool = False,
                        threads: int | None = None,
                        max_memory_mb: int = 60000, verbose: int = 0) -> LigandFieldResult:
    """Free-ion d^n multiplets with the same machinery (the anchor of the cluster method).

    ``qd_stage2``: see :func:`embedded_cluster_multiplets` (QD-NEVPT2 stage-2 H_eff)."""
    _require_pyscf()
    from pyscf import gto

    if active_space == "d+d'+L":
        raise ProviderContractError("a free ion has no ligand orbitals; use 'd' or \"d+d'\"")
    t0 = time.time()
    with _thread_budget(threads) as nthr:
        na = min(n_d, 5)
        mol0 = gto.M(atom=[[metal, (0.0, 0.0, 0.0)]], basis={metal: resolve_basis(basis, metal)}, charge=q,
                     spin=2 * na - n_d, verbose=verbose, max_memory=max_memory_mb)
        if mol0.nelectron != gto.charge(metal) - q:
            raise ProviderContractError("inconsistent free-ion charge")
        mol = _d2h_copy(mol0)
        hcore = x2c_hcore(mol0) if relativity == "x2c" else None
        mf = _scf(mol, relativity, hcore).run()
        if not mf.converged:
            raise ProviderContractError("free-ion ROHF did not converge")
        mf_ref = _ref_scf(mf, mol0, lambda m: _scf(m.mol, relativity, hcore))
        so_h1 = None
        if spin_orbit and relativity == "x2c" and so_picture_change:
            from atomx.providers import pyscf_spin_orbit as so

            so_h1 = so.so_h1_x2c(mol)
        raw = multiplets(mf, mol, mf_ref, metal=metal, n_d=n_d, active_space=active_space, correlation=correlation,
                         nevpt2_roots=nevpt2_roots, cubic=False, spin_orbit=spin_orbit, so_one_center=False,
                         so_h1=so_h1, qd_stage2=qd_stage2)
        return _package(raw, {"metal": metal, "q_metal": q, "n_d": n_d, "label": f"free {metal}{q}+"}, correlation,
                        active_space, {metal: basis}, {},
                        ("free-ion", f"SA-CASSCF-{active_space}")
                        + _rel_approximations(relativity, spin_orbit, False, so_picture_change)
                        + (("SO-1e-picture-change-X2C",) if spin_orbit and relativity == "x2c" and so_picture_change else ())
                        + (("QD-NEVPT2-Hermitised-H_eff-stage2",) if correlation == "nevpt2-qd" and qd_stage2 else ()),
                        dict(_provenance(t0, nthr), nao=mol.nao, relativity=relativity))
