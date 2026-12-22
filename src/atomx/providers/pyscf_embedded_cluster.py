"""Embedded-cluster ligand-field multiplets with PySCF: SA-CASSCF + SC-NEVPT2.

Physics engine behind :mod:`atomx.embedding.embedded_cluster` (use that front end).
No DFT and no double counting: the d-d multiplets of an octahedral transition-metal
ion in a rock-salt ionic crystal come from the all-electron Coulomb Hamiltonian of an
embedded [ML6] cluster.

Model (each item is stamped into ``LigandFieldResult.approximations``):

* quantum cluster: metal at the origin + 6 ligands at ``r0`` (all-electron basis);
* total-ion potentials (TIPs): the cations next to the ligands are replaced by a
  large-core ECP of charge ``q_metal`` without valence basis (``tip_element``/``tip_ecp``;
  one s function of exponent 1e6 is carried because PySCF needs a basis, its occupation
  is ~1e-7).  Mg2+ for Ni2+ is an approximation (same structure, similar ionic radius);
* point charges: the rest of an Evjen cube of half edge ``evjen_half_edge * r0``
  (:func:`atomx.providers.pyscf_embedding.rocksalt_embedding`); the Madelung potential
  at the metal and ligand sites is checked against the bulk value on every run;
* active spaces (``ACTIVE_SPACES``): "d" = CAS(n_d, 5); "d+d'" adds the 5 most metal-d-like
  virtuals (the 3d' correlating shell); "d+d'+L" also adds the 2 doubly occupied orbitals
  of largest metal-eg weight (the eg-sigma bonding ligand pair, ligand-to-metal charge
  transfer in the reference);
* state-averaged CASSCF over all states of the high-spin d^n manifold (the whole
  M_S = S_max sector of CAS(n_d, 5)), CASCI with the averaged orbitals, SC-NEVPT2 per root.
  With ``nevpt2_roots="representative"`` one root per degenerate group is corrected and the
  correction is applied to the group (exact by symmetry up to the state-specific
  numerical spread, <= 0.012 eV for NiO where all roots were computed).

Validation record (NiO, docs/FP_XAS_L23_zh.md "嵌入 NiO6 簇的波函数计算"): Madelung
0.4 meV at half edge 6; free Ni2+ CASSCF 3P-3F within 0.015 eV of 15B(DF); NEVPT2/QZVPP
kappa 0.813 vs NIST 0.821; cluster NEVPT2 E(3T2) 1.162 eV with "d+d'+L" (exp 1.1).
"""
from __future__ import annotations

import os
import time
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
_TIGHT_S = [[0, [1.0e6, 1.0]]]

ACTIVE_SPACES = {
    "d": "metal 3d (CAS(n_d,5)); not reliable for 10Dq in a cluster (NiO: +0.3-0.4 eV)",
    "d+d'": "metal 3d + 3d' correlating shell (CAS(n_d,10))",
    "d+d'+L": "metal 3d + 3d' + eg-sigma bonding ligand pair (CAS(n_d+4,12))",
}
CORRELATION = ("casscf", "nevpt2")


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


def _manifold_irrep_counts(d_orbsym, n_d: int) -> dict[int, int]:
    """States per D2h irrep of the high-spin d^n manifold (= M_S = S_max determinants per irrep)."""
    from itertools import combinations

    na = min(n_d, 5)
    out: dict[int, int] = {}
    for a in combinations(range(5), na):
        for b in combinations(range(5), n_d - na):
            ir = _xor(d_orbsym[list(a)]) ^ _xor(d_orbsym[list(b)])
            out[ir] = out.get(ir, 0) + 1
    return out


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
        us = [mo.T @ m @ mo for m in sr]

        def pv(v):
            k = mc.unpack_uniq_var(v)
            return mc.pack_uniq_var(sum(u @ k @ u.T for u in us) / len(us))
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
               conv_tol: float = 1e-9, cubic: bool = True, ao_ops: list[np.ndarray] | None = None) -> dict:
    """Symmetry-defined d^n multiplets: SA-CASSCF (+ SC-NEVPT2) on a converged high-spin ROHF.

    ``mf``/``mol`` carry D2h symmetry (metal = atom 0 at the origin); ``mf_ref`` is the same
    Hamiltonian without symmetry, used only to evaluate NEVPT2.  States are the D2h-irrep-pure
    eigenstates of the symmetry-adapted CASCI; the state average gives every component of the
    high-spin manifold equal weight, so the orbitals keep the full point-group symmetry.
    SC-NEVPT2 is state specific and not invariant under rotations inside a degenerate manifold
    (NiO 3T2: pure components 1.107 eV, (B1g+B2g)/sqrt2 1.296 eV, def2-SVP); irrep-pure
    components are the group-defined choice.  A group with two components in one D2h irrep has
    no unique pure basis: all its members are corrected and the spread is reported.
    """
    from pyscf import fci, mcscf, symm

    if active_space not in ACTIVE_SPACES:
        raise ProviderContractError(f"active_space must be one of {list(ACTIVE_SPACES)}, got {active_space!r}")
    if correlation not in CORRELATION:
        raise ProviderContractError(f"correlation must be one of {CORRELATION}, got {correlation!r}")
    if nevpt2_roots not in ("representative", "all"):
        raise ProviderContractError("nevpt2_roots must be 'representative' or 'all'")
    if mol.groupname != "D2h":
        raise ProviderContractError(f"multiplets needs a D2h-symmetric Mole, got {mol.groupname!r}")
    act, nel, sel = _select_active(mf, mol, metal, n_d, active_space, cubic=cubic)
    orbsym = np.asarray(symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, mf.mo_coeff))
    w3d = _minao_projector_weights(mol, mf.mo_coeff, metal, lambda lab: " 3d" in lab)
    d_idx = np.sort(np.argsort(-w3d)[:5])
    counts = _manifold_irrep_counts(orbsym[d_idx], n_d)
    names = {ir: symm.irrep_id2name("D2h", ir) for ir in counts}
    ncas = len(act)
    ms = min(n_d, 5) - (n_d - min(n_d, 5))
    nelecas = ((nel + ms) // 2, (nel - ms) // 2)
    ntot = sum(counts.values())
    solvers = []
    for ir, n in sorted(counts.items()):
        fs = fci.direct_spin1_symm.FCI(mol)
        fs.wfnsym = names[ir]
        fs.nroots = n
        fs.spin = ms
        solvers.append(fs)
    mc = mcscf.CASSCF(mf, ncas, nelecas)
    mcscf.state_average_mix_(mc, solvers, [1.0 / ntot] * ntot)
    mc.conv_tol = conv_tol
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
    labels, e_cas, civecs = [], [], []
    shape = (comb(ncas, nelecas[0]), comb(ncas, nelecas[1]))
    for ir, n in sorted(counts.items()):
        ci = mcscf.CASCI(mf, ncas, nelecas)
        ci.fcisolver.wfnsym = names[ir]
        ci.fcisolver.nroots = n
        ci.verbose = 0
        ci.kernel(mo)
        vecs = [ci.ci] if n == 1 else list(ci.ci)
        for k, (e, v) in enumerate(zip(np.atleast_1d(ci.e_tot), vecs, strict=True)):
            v = np.asarray(v).reshape(shape)
            labels.append(f"{names[ir]}#{k}")
            e_cas.append(float(e))
            civecs.append(v)
    e_cas = np.asarray(e_cas)
    if cubic:
        # Oh contains C3 (x -> y -> z), which permutes B1g -> B2g -> B3g: the k-th root of the
        # three irreps must be degenerate.  A D2h-constrained SA-CASSCF can slide to an Oh-broken
        # stationary point; that is a method artefact and is rejected, not reported.
        by = {lab: e for lab, e in zip(labels, e_cas, strict=True)}
        n_b = counts.get(next(k for k, v in names.items() if v == "B1g"), 0)
        for k in range(n_b):
            trio = [by.get(f"{b}#{k}") for b in ("B1g", "B2g", "B3g")]
            if None in trio or np.ptp(trio) * HARTREE_EV > group_tol_eV:
                raise ProviderContractError(
                    f"SA-CASSCF({nel},{ncas}) broke cubic symmetry: B1g/B2g/B3g root {k} spread "
                    f"{np.ptp([t for t in trio if t is not None]) * HARTREE_EV:.4f} eV (Oh-constrained orbital "
                    "optimisation is not available in this engine)")
    grp = _groups((e_cas - e_cas.min()) * HARTREE_EV, group_tol_eV)
    e_pt = np.zeros(len(e_cas))
    ambiguous = []
    if correlation == "nevpt2":
        for g in grp:
            irs = [labels[i].split("#")[0] for i in g]
            unique = len(set(irs)) == len(irs)
            if not unique:
                ambiguous.append([labels[i] for i in g])
            todo = g if (nevpt2_roots == "all" or not unique) else g[:1]
            corr = {i: _nevpt2(mf_ref, mo, ncas, nelecas, civecs[i]) for i in todo}
            for i in g:
                e_pt[i] = corr.get(i, corr[todo[0]])
    e_tot = e_cas + e_pt
    pops = _active_populations(mol, mo[:, mc.ncore:mc.ncore + ncas])
    sel = dict(sel, irrep_counts={names[k]: v for k, v in counts.items()}, nevpt2_ambiguous_groups=ambiguous,
               oh_constraint=oh_info)
    return {"e_casscf_Ha": e_cas, "e_total_Ha": e_tot, "groups": grp, "labels": labels, "ncas": ncas,
            "nelecas": nelecas, "selection": sel, "active_populations": pops, "casscf_e_avg_Ha": float(mc.e_tot)}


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
                             approximations=approximations, provenance=provenance)


def _provenance(t0: float, threads: int) -> dict:
    import pyscf

    return {"backend": "pyscf", "pyscf_version": pyscf.__version__, "threads": threads,
            "wall_s": round(time.time() - t0, 1)}


def _threads(threads: int | None) -> int:
    from pyscf import lib

    n = int(threads or os.environ.get("OMP_NUM_THREADS", 0) or lib.num_threads())
    lib.num_threads(n)
    return n


def build_cluster_mol(spec: OctahedralEmbedding, basis_metal: str, basis_ligand: str, *, max_memory_mb: int = 60000,
                      verbose: int = 0):
    """PySCF Mole of the [ML6] cluster with TIPs, plus the point charges (Angstrom)."""
    _require_pyscf()
    from pyscf import gto

    s = spec.sites()
    tip = spec.tip_element + _TIP_LABEL
    atoms = [[spec.metal, (0.0, 0.0, 0.0)]] + [[spec.ligand, tuple(x)] for x in s["ligands"]] + \
        [[tip, tuple(x)] for x in s["tips"]]
    z_m, z_l = gto.charge(spec.metal), gto.charge(spec.ligand)
    n_elec = (z_m - spec.q_metal) + 6 * (z_l - spec.q_ligand)
    charge = int(round(z_m + 6 * z_l + 18 * spec.q_metal - n_elec))
    na, nb = spec.spin_electrons
    mol = gto.M(atom=atoms, basis={spec.metal: basis_metal, spec.ligand: basis_ligand, tip: _TIGHT_S},
                ecp={tip: spec.tip_ecp}, charge=charge, spin=na - nb, verbose=verbose, max_memory=max_memory_mb)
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


def embedded_cluster_multiplets(spec: OctahedralEmbedding, *, correlation: str = "nevpt2",
                                active_space: str = "d+d'+L", basis_metal: str = "def2-qzvpp",
                                basis_ligand: str = "def2-tzvp", nevpt2_roots: str = "representative",
                                threads: int | None = None, max_memory_mb: int = 60000,
                                verbose: int = 0) -> LigandFieldResult:
    """d^n multiplets of the embedded [ML6] cluster (see the module docstring for the model)."""
    _require_pyscf()
    from pyscf import qmmm, scf

    t0 = time.time()
    nthr = _threads(threads)
    mad = spec.madelung_check()
    if mad["max_error_meV"] > MADELUNG_TOLERANCE_MEV:
        raise ProviderContractError(f"Madelung check failed ({mad['max_error_meV']:.2f} meV); enlarge evjen_half_edge")
    mol0, xyz, q = build_cluster_mol(spec, basis_metal, basis_ligand, max_memory_mb=max_memory_mb, verbose=verbose)
    _check_pc_oh(xyz, q)
    mol = _d2h_copy(mol0)
    ao_ops = oh_ao_representation(mol)
    mf = qmmm.mm_charge(scf.ROHF(mol), xyz, q)
    mf.conv_tol = 1e-10
    mf.max_cycle = 200
    mf.kernel()
    if not mf.converged:
        mf = mf.newton().run()
    if not mf.converged:
        raise ProviderContractError("embedded ROHF did not converge")
    mf_ref = _ref_scf(mf, mol0, lambda m: qmmm.mm_charge(m, xyz, q))
    raw = multiplets(mf, mol, mf_ref, metal=spec.metal, n_d=spec.n_d, active_space=active_space,
                     correlation=correlation, nevpt2_roots=nevpt2_roots, ao_ops=ao_ops)
    approximations = ("embedded-cluster-ML6", "D2h-symmetry-defined-states", "Oh-constrained-SA-CASSCF", f"TIP-{spec.tip_element}-{spec.tip_ecp}",
                      f"evjen-point-charges-N{spec.evjen_half_edge}", f"SA-CASSCF-{active_space}",
                      "non-relativistic, no spin-orbit")
    if correlation == "nevpt2":
        approximations += ("SC-NEVPT2" + ("-representative-root-per-group" if nevpt2_roots == "representative" else ""),)
    system = {k: v for k, v in asdict(spec).items()}
    return _package(raw, system, correlation, active_space, {spec.metal: basis_metal, spec.ligand: basis_ligand},
                    mad, approximations, dict(_provenance(t0, nthr), nao=mol.nao, rohf_energy_Ha=float(mf.e_tot)))


def free_ion_multiplets(metal: str, q: int, n_d: int, *, correlation: str = "nevpt2", active_space: str = "d",
                        basis: str = "def2-qzvpp", nevpt2_roots: str = "representative", threads: int | None = None,
                        max_memory_mb: int = 60000, verbose: int = 0) -> LigandFieldResult:
    """Free-ion d^n multiplets with the same machinery (the anchor of the cluster method)."""
    _require_pyscf()
    from pyscf import gto, scf

    if active_space == "d+d'+L":
        raise ProviderContractError("a free ion has no ligand orbitals; use 'd' or \"d+d'\"")
    t0 = time.time()
    nthr = _threads(threads)
    na = min(n_d, 5)
    mol0 = gto.M(atom=[[metal, (0.0, 0.0, 0.0)]], basis=basis, charge=q, spin=2 * na - n_d, verbose=verbose,
                 max_memory=max_memory_mb)
    if mol0.nelectron != gto.charge(metal) - q:
        raise ProviderContractError("inconsistent free-ion charge")
    mol = _d2h_copy(mol0)
    mf = scf.ROHF(mol).run()
    if not mf.converged:
        raise ProviderContractError("free-ion ROHF did not converge")
    raw = multiplets(mf, mol, _ref_scf(mf, mol0), metal=metal, n_d=n_d, active_space=active_space,
                     correlation=correlation, nevpt2_roots=nevpt2_roots, cubic=False)
    return _package(raw, {"metal": metal, "q_metal": q, "n_d": n_d, "label": f"free {metal}{q}+"}, correlation,
                    active_space, {metal: basis}, {}, ("free-ion", f"SA-CASSCF-{active_space}", "non-relativistic"),
                    dict(_provenance(t0, nthr), nao=mol.nao))
