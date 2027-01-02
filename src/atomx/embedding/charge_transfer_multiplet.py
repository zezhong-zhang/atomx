"""First-principles L2,3 absorption of 3d ions: DF atomic integrals + ligand-field cluster.

Two ingredients, both computed rather than fitted:

* **Atomic part** (:func:`dirac_fock_ion`): Dirac-Fock (atomx bspline engine) of the
  free ion in the *initial* configuration ``2p6 3d^n`` and the *core-excited*
  configuration ``2p5 3d^(n+1)`` at the same charge.  From the orbitals:
  F2/F4(3d,3d), zeta_3d (initial and final), zeta_2p, F2(2p,3d), G1/G3(2p,3d),
  and <3d|r|2p>.  jj partners are degeneracy-averaged (spread is reported).
* **Solid part** (supplied by the caller, e.g. from a DFT Wannier model): the
  one-body 3d Hamiltonian (crystal field, any site symmetry) and, optionally,
  ligand orbitals with their energies and d-ligand hopping.

The many-body problem is solved in a restricted active space (RAS) of
spin-orbitals laid out exactly as :mod:`atomx.embedding.core_spectra`
(d bits 0..9 = 2a+s in cubic order, ligand bits 10..19, 2p bits 20..25 =
NS+(m+1)+3s) and the validated d-d interaction table is reused.  The 2p-3d
Coulomb tensor, the dipole operator and both spin-orbit matrices are built here
from Wigner 3j symbols in one stated phase convention (see the angular-algebra
section), with exact symmetry anchors in tests/test_charge_transfer_multiplet.py.

The Hamiltonian conserves the number of 2p electrons, so the initial block
(2p6) and the core-excited block (2p5) are assembled separately, each with its
own configuration's atomic integrals.  The ligand-hole number is truncated at
``max_ligand_holes`` (d^n, d^(n+1)L, d^(n+2)L^2, ... as in multiplet
ligand-field theory).  Spectra are obtained by Lanczos continued fractions on
the core-excited block, averaged over the dipole components (isotropic sample)
and over the thermally populated initial states.
"""
from __future__ import annotations

import contextlib
import dataclasses
import functools
import itertools
import math
import operator
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from atomx.angular.wigner import wigner_3j
from atomx.embedding.abacus_cf import cubic_to_spherical_5
from atomx.embedding.core_spectra import NC, _energy_axis, _readonly, core_index
from atomx.embedding.ed_dmft import (
    ND,
    NS,
    _apply_c,
    _apply_cdag,
    coulomb_cubic,
    interaction_table,
)
from atomx.embedding.impurity import _soc_matrix

HARTREE_EV = 27.211386245988
KB_EV = 8.617333262e-5
NT = NS + NC  # 26 spin-orbitals: d (10) + ligand (10) + 2p (6)


# --------------------------------------------------------------- atomic part
@dataclass(frozen=True)
class ConfigIntegrals:
    """Radial integrals of one free-ion configuration (eV unless noted)."""

    config: str
    F2dd: float
    F4dd: float
    zeta_d: float
    zeta_p: float | None = None
    F2pd: float | None = None
    G1pd: float | None = None
    G3pd: float | None = None
    r_dp_a0: float | None = None
    zeta_p_koopmans: float | None = None
    spreads: dict = field(default_factory=dict)
    # QED (screened local SE + Uehling VP), present when the ion is
    # built with qed=True.  ``qed_shifts`` maps orbital label -> SE+VP
    # shift in eV per electron (VP contributes only where the backend
    # resolves it per orbital); ``qed_total`` is the configuration
    # total SE+VP in eV (occupation-weighted, includes VP even when
    # its per-orbital breakdown is unavailable).
    qed_shifts: dict = field(default_factory=dict)
    qed_total: float | None = None


@dataclass(frozen=True)
class IonIntegrals:
    Z: int
    n_d: int
    charge: int
    initial: ConfigIntegrals
    final: ConfigIntegrals
    provenance: dict


@contextlib.contextmanager
def _pinned_2p_half(occ_2p_half: int):
    """Restrict atomx's statistical jj average to configurations with a fixed 2p1/2 count.

    atomx.Atom takes non-relativistic configuration strings only; this context manager
    narrows ``generate_jj_average`` so a DF solve of ``2p5 3d^m`` describes the 2p1/2 hole
    (occupation 1) or the 2p3/2 hole (occupation 2) alone.
    """
    import atomx.config.jj_coupling as jj

    orig = jj.generate_jj_average

    def patched(cfg, averaging="statistical"):
        subs, confs = orig(cfg, averaging)
        keep = [c for c in confs
                if [x.occupation for x in c.subshells if (x.n, x.kappa) == (2, 1)][0] == occ_2p_half]
        wt = sum(c.weight for c in keep)
        keep = [jj.JJConfig(subshells=c.subshells, weight=c.weight / wt) for c in keep]
        avg = [dataclasses.replace(x, occupation=sum(c.weight * c.subshells[i].occupation for c in keep))
               for i, x in enumerate(subs)]
        return avg, keep

    jj.generate_jj_average = patched
    try:
        yield
    finally:
        jj.generate_jj_average = orig


def delta_scf_2p_splitting(Z: int, n_d: int, *, breit: bool = True, qed: bool = False,
                           ns: int = 120, r_max: float = 60.0,
                           max_iter: int = 150) -> float:
    """E(2p1/2 hole) - E(2p3/2 hole) in eV for 2p5 3d^(n+1) at charge Z-18-n (separate SCF each).

    Relaxed (Delta-SCF) and, by default, with the Breit interaction.  1.5 zeta_2p in LS terms.
    ``qed=True`` adds the screened local self-energy (Mohr tables scaled by the
    exact point-Coulomb expectation ratio for Z <= 36) and the Uehling vacuum
    polarization to each solve — the Lamb part shifts 2p1/2 and 2p3/2
    differently and therefore moves the L3-L2 splitting by O(10 meV) at 3d ions.
    """
    from atomx import Atom, Basis
    from atomx.methods.dirac_fock import DiracFock
    from atomx.types import NuclearModel

    cfg = f"1s2 2s2 2p5 3s2 3p6 3d{n_d + 1}"
    e = {}
    for occ in (1, 2):
        with _pinned_2p_half(occ):
            atom = Atom(Z, config=cfg, charge=Z - 18 - n_d, engine="bspline", basis=Basis(ns=ns, ks=11, r_max=r_max))
            res = atom.solve(DiracFock(nuclear=NuclearModel.POINT, breit=breit, qed=qed), max_iter=max_iter).result
        if not res.converged:
            raise RuntimeError(f"Delta-SCF 2p hole (2p1/2 occ {occ}) did not converge for Z={Z}")
        e[occ] = res.total_energy
    return (e[1] - e[2]) * HARTREE_EV


def _qed_breakdown(res) -> tuple[dict, float]:
    """Per-orbital (eV) and total (eV) SE+VP shifts from a finalized result.

    VP backends that only report a total contribute to the total but not
    to the per-orbital map; the provenance string of the source
    correction records which backend resolved what.
    """
    from atomx.corrections.stack import per_orbital_shifts

    per: dict[str, float] = {}
    total_ev = 0.0
    for name, shifts in per_orbital_shifts(res).items():
        if not (name.startswith("self_energy") or name.endswith("_vp")):
            continue
        for label, shift_ha in shifts.items():
            per[label] = per.get(label, 0.0) + shift_ha * HARTREE_EV
    comps = res.energy_components
    for key in ("E_SE", "E_VP", "E_WK"):
        if key in comps:
            total_ev += comps[key] * HARTREE_EV
    return per, total_ev


def dirac_fock_ion(Z: int, n_d: int, *, ns: int = 120, r_max: float = 60.0, max_iter: int = 120,
                   zeta_p_method: str = "dscf_breit", qed: bool = False) -> IonIntegrals:
    """DF integrals of ``[Ar-core] 3d^n`` and ``2p5 3d^(n+1)`` for a 3d ion (same charge).

    ``zeta_p_method``: "dscf_breit" (default) takes zeta_2p = (2/3) x the relaxed Delta-SCF
    2p1/2-2p3/2 splitting with the Breit interaction; "dscf_breit_qed" additionally includes
    screened local QED in the Delta-SCF (see ``delta_scf_2p_splitting(qed=True)``);
    "koopmans" uses the orbital-energy splitting of the configuration average
    (larger by 4-7 % for Ti-Cu, see docs).

    ``qed=True`` solves both configurations with the screened local self-energy
    (Mohr expectation-ratio screening for Z <= 36) plus Uehling vacuum polarization
    and records per-orbital and total SE+VP shifts in eV on the corresponding
    ``ConfigIntegrals`` (``qed_shifts`` / ``qed_total``).  Measured for the Ni
    L-edge ion (Z = 28, n_d = 8, point nucleus, ns = 120): 2p1/2 SE -15.4 meV,
    2p3/2 SE +34.5 meV (screened), VP total -1062 meV; the QED correction to the
    2p6 3d8 -> 2p5 3d9 edge is ~+8 meV and to zeta_2p ~+30 meV.  Default off:
    enabling QED changes published spectra at the 10-30 meV level, so the flip is
    made together with a scoreboard refresh, not silently here.
    """
    from atomx import Atom, Basis
    from atomx.methods.dirac_fock import DiracFock
    from atomx.numerics.bspline.slater_yk import compute_slater_fk, compute_slater_gk
    from atomx.properties.transitions.multipole import radial_eL
    from atomx.types import NuclearModel

    charge = Z - 18 - n_d
    p_sh = [((2, 1), 2), ((2, -2), 4)]           # 2p1/2 (kappa=+1), 2p3/2 (kappa=-2)
    d_sh = [((3, 2), 4), ((3, -3), 6)]           # 3d3/2, 3d5/2

    def solve(cfg: str):
        atom = Atom(Z, config=cfg, charge=charge, engine="bspline", basis=Basis(ns=ns, ks=11, r_max=r_max))
        res = atom.solve(DiracFock(nuclear=NuclearModel.POINT, qed=qed), max_iter=max_iter).result
        if not res.converged:
            raise RuntimeError(f"Dirac-Fock did not converge for Z={Z} {cfg}")
        return res

    def wavg(pairs, fn, k):
        vals = [(fn(*a, *b, k), wa * wb) for (a, wa), (b, wb) in pairs]
        avg = sum(v * w for v, w in vals) / sum(w for _, w in vals)
        return avg * HARTREE_EV, (max(v for v, _ in vals) - min(v for v, _ in vals)) * HARTREE_EV

    def integrals(cfg: str, with_core: bool) -> ConfigIntegrals:
        res = solve(cfg)
        by = res.orbitals_by_subshell()
        bsp = res._bsp_data
        e = res.orbital_energies

        def w(key):
            P, Q, _ = by[key]
            return P, Q

        dd = [((w(k), g)) for k, g in d_sh]
        f2, s2 = wavg([(a, b) for a in dd for b in dd], lambda P1, Q1, P2, Q2, k: compute_slater_fk(P1, Q1, P2, Q2, bsp, k), 2)
        f4, s4 = wavg([(a, b) for a in dd for b in dd], lambda P1, Q1, P2, Q2, k: compute_slater_fk(P1, Q1, P2, Q2, bsp, k), 4)
        zd = 0.4 * abs(e["3d5/2"] - e["3d3/2"]) * HARTREE_EV
        out = dict(config=cfg, F2dd=f2, F4dd=f4, zeta_d=zd, spreads={"F2dd": s2, "F4dd": s4})
        if with_core:
            pp = [((w(k), g)) for k, g in p_sh]
            pairs = [(a, b) for a in pp for b in dd]
            out["zeta_p"] = (2.0 / 3.0) * abs(e["2p1/2"] - e["2p3/2"]) * HARTREE_EV
            out["F2pd"], out["spreads"]["F2pd"] = wavg(pairs, lambda P1, Q1, P2, Q2, k: compute_slater_fk(P1, Q1, P2, Q2, bsp, k), 2)
            out["G1pd"], out["spreads"]["G1pd"] = wavg(pairs, lambda P1, Q1, P2, Q2, k: compute_slater_gk(P1, Q1, P2, Q2, bsp, k), 1)
            out["G3pd"], out["spreads"]["G3pd"] = wavg(pairs, lambda P1, Q1, P2, Q2, k: compute_slater_gk(P1, Q1, P2, Q2, bsp, k), 3)
            r = [(radial_eL(*a, *b, bsp, L=1), wa * wb) for (a, wa), (b, wb) in pairs]
            out["r_dp_a0"] = abs(sum(v * g for v, g in r) / sum(g for _, g in r))
        if qed:
            per, total = _qed_breakdown(res)
            out["qed_shifts"] = per
            out["qed_total"] = total
        return ConfigIntegrals(**out)

    base = "1s2 2s2 2p6 3s2 3p6"
    if n_d:
        ini = integrals(f"{base} 3d{n_d}", with_core=False)
    else:                                      # d0: no 3d electrons, d-d terms do not act
        ini = ConfigIntegrals(config=base, F2dd=0.0, F4dd=0.0, zeta_d=0.0)
    fin = integrals(f"1s2 2s2 2p5 3s2 3p6 3d{n_d + 1}", with_core=True)
    fin = dataclasses.replace(fin, zeta_p_koopmans=fin.zeta_p)
    if zeta_p_method == "dscf_breit":
        fin = dataclasses.replace(fin, zeta_p=delta_scf_2p_splitting(Z, n_d, ns=ns, r_max=r_max) / 1.5)
    elif zeta_p_method == "dscf_breit_qed":
        fin = dataclasses.replace(fin, zeta_p=delta_scf_2p_splitting(Z, n_d, qed=True, ns=ns, r_max=r_max) / 1.5)
    elif zeta_p_method != "koopmans":
        raise ValueError(f"unknown zeta_p_method {zeta_p_method!r}")
    return IonIntegrals(Z=Z, n_d=n_d, charge=charge, initial=ini, final=fin,
                        provenance={"method": "Dirac-Fock (atomx bspline), point nucleus",
                                    "basis": {"ns": ns, "ks": 11, "r_max": r_max},
                                    "averaging": "jj-degeneracy-weighted LS integrals",
                                    "zeta_p": zeta_p_method,
                                    "qed": qed})


# --------------------------------------------------------------- angular algebra
# One convention throughout: spherical harmonics with Condon-Shortley phases; the 3d
# orbitals are stored in the cubic basis |a> = sum_m T[a, m] |m> (T = cubic_to_spherical_5),
# i.e. c+_a = sum_m T[a, m] c+_m.  Hence a one-body operator transforms as
# O_cub = conj(T) O_sph T^T and a two-body amplitude V[i,j,k,l] (of c+_i c+_j c_l c_k) as
# V_cub[a,b,c,d] = sum conj(T[a,i]) conj(T[b,j]) T[c,k] T[d,l] V[i,j,k,l].
# (core_spectra.pd_coulomb / dipole_tensor use other phase/index conventions: its p-d
# tensor is not Hermitian and its dipole labels cubic d bits by spherical m; not used here.)

def gaunt(l1: int, m1: int, k: int, l2: int, m2: int) -> float:
    """<l1 m1| C^k_q |l2 m2>, q = m1 - m2 (Racah-normalised spherical harmonic)."""
    q = m1 - m2
    if abs(q) > k:
        return 0.0
    w0 = wigner_3j(2 * l1, 2 * k, 2 * l2, 0, 0, 0)
    if w0 == 0.0:
        return 0.0
    return ((-1) ** m1 * math.sqrt((2 * l1 + 1) * (2 * l2 + 1)) * w0
            * wigner_3j(2 * l1, 2 * k, 2 * l2, -2 * m1, 2 * q, 2 * m2))


def _T() -> np.ndarray:
    return cubic_to_spherical_5()


def d_to_cubic_one_body(O_sph: np.ndarray) -> np.ndarray:
    """5x5 spherical (m = -2..2) -> cubic orbital matrix."""
    T = _T()
    return T.conj() @ O_sph @ T.T


def core_soc_matrix(zeta_p: float) -> np.ndarray:
    """2p spin-orbit matrix in the core_spectra bit order NS + (m+1) + 3s."""
    soc = _soc_matrix(zeta_p, l=1)              # rows/cols ordered 2(m+1)+s
    P = np.zeros((NC, NC))
    for m in (-1, 0, 1):
        for s in (0, 1):
            P[core_index(m, s) - NS, 2 * (m + 1) + s] = 1.0
    return P @ soc @ P.T


def d_soc_matrix(zeta_d: float) -> np.ndarray:
    """3d spin-orbit matrix in the cubic bit order 2a+s."""
    U2 = np.kron(_T(), np.eye(2))              # rows (a, s), cols (m, s)
    return U2.conj() @ _soc_matrix(zeta_d, l=2) @ U2.T


def lz_d_cubic() -> np.ndarray:
    """L_z of the 3d shell in the cubic orbital basis (5x5)."""
    return d_to_cubic_one_body(np.diag(np.arange(-2, 3)).astype(complex))


def _l_matrices_sph(l: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Spinless (L_x, L_y, L_z) in the spherical basis m = -l..l."""
    n = 2 * l + 1
    lz = np.diag(np.arange(-l, l + 1)).astype(complex)
    lp = np.zeros((n, n), complex)   # L_+ |m> = c_m |m+1>; matrix [m+1, m]
    for m in range(-l, l):
        lp[m + 1 + l, m + l] = math.sqrt(l * (l + 1) - m * (m + 1))
    lm = lp.conj().T
    return (lp + lm) / 2.0, (lp - lm) / 2.0j, lz


def tz_d_cubic() -> np.ndarray:
    """Magnetic dipole T_z projected to the 3d manifold, cubic spin-orbital order.

    T_z = -(1/4)[σ_z - 3 r̂_z (σ·r̂)]  (μ_B units).  Within l = 2 the identity

        P r̂_α r̂_β P = (11 δ_αβ - {L_α, L_β}) / 21

    holds exactly (verified against <cos²θ> = 1/7, 3/7, 11/21 for |2,m>,
    m = 2, 1, 0), giving the closed d-shell form

        T_z = (4 σ_z - {σ·L, L_z}) / 28 = (2 - m²)/14 on |l=2, m, ↑>

    Traceless by construction.  This is the T_z entering the Carra-Chen spin
    sum rule; the l-mixing part of the full magnetic dipole operator lies
    outside this model and is declared absent here rather than dropped
    silently.
    """
    lx, ly, lz = _l_matrices_sph(2)
    sig_z = np.diag([1.0, -1.0])
    sig_x = np.array([[0.0, 1.0], [1.0, 0.0]])
    sig_y = np.array([[0.0, -1.0j], [1.0j, 0.0]])
    ident = np.eye(5)
    anticom = sum(np.kron(la @ lz + lz @ la, sa)
                  for la, sa in ((lx, sig_x), (ly, sig_y), (lz, sig_z)))
    tz_sph = (4.0 * np.kron(ident, sig_z) - anticom) / 28.0
    u2 = np.kron(_T(), np.eye(2))          # rows (a, s), cols (m, s); as in d_soc_matrix
    return u2.conj() @ tz_sph @ u2.T


def dipole_cubic() -> dict:
    """t[(d_bit, p_bit, q)] = <d_a s|C^1_q|p m s> for the operator sum t c+_d c_p (cubic d)."""
    T = _T()
    t = {}
    for a in range(5):
        for mp in (-1, 0, 1):
            for q in (-1, 0, 1):
                md = mp + q
                if abs(md) > 2:
                    continue
                v = np.conj(T[a, md + 2]) * gaunt(2, md, 1, 1, mp)
                if abs(v) < 1e-14:
                    continue
                for s in (0, 1):
                    key = (2 * a + s, core_index(mp, s), q)
                    t[key] = t.get(key, 0.0) + v
    return t


def pd_coulomb_terms(F0pd: float, F2pd: float, G1pd: float, G3pd: float) -> list:
    """2p-3d Coulomb as (i, j, k, l, v) terms of sum v c+_i c+_j c_l c_k, i in 2p, j in 3d.

    Direct  <p d|V|p' d'> = sum_k F^k conj(<p'|C^k_q|p>) <d|C^k_q|d'>    (k = 0, 2)
    Exchange <p d|V|d' p'> = sum_k G^k conj(<d'|C^k_q|p>) <d|C^k_q|p'>   (k = 1, 3)
    (no 1/2: the (p,d) and (d,p) orderings of the pair are combined).
    """
    T = _T()
    F = {0: F0pd, 2: F2pd}
    G = {1: G1pd, 3: G3pd}
    mp_list, md_list = (-1, 0, 1), (-2, -1, 0, 1, 2)
    # spherical amplitudes, orbital indices (p m1, d m2, x m3, y m4)
    Vdir = np.zeros((3, 5, 3, 5), complex)        # <p d|V|p d>
    Vexc = np.zeros((3, 5, 5, 3), complex)        # <p d|V|d p>
    for i, m1 in enumerate(mp_list):
        for j, m2 in enumerate(md_list):
            for k3, m3 in enumerate(mp_list):
                for l4, m4 in enumerate(md_list):
                    if m1 + m2 != m3 + m4:          # both Gaunt factors must carry the same q
                        continue
                    Vdir[i, j, k3, l4] = sum(Fk * np.conj(gaunt(1, m3, k, 1, m1)) * gaunt(2, m2, k, 2, m4)
                                             for k, Fk in F.items() if Fk)
            for k3, m3 in enumerate(md_list):
                for l4, m4 in enumerate(mp_list):
                    if m1 + m2 != m3 + m4:
                        continue
                    Vexc[i, j, k3, l4] = sum(Gk * np.conj(gaunt(2, m3, k, 1, m1)) * gaunt(2, m2, k, 1, m4)
                                             for k, Gk in G.items() if Gk)
    # d indices -> cubic: creation (slot j) gets conj(T), annihilation (slot k or l) gets T
    Vdir_c = np.einsum("ijkl,bj,dl->ibkd", Vdir, T.conj(), T, optimize=True)
    Vexc_c = np.einsum("ijkl,bj,ck->ibcl", Vexc, T.conj(), T, optimize=True)
    terms = []
    for i, m1 in enumerate(mp_list):
        for b in range(5):
            for s1 in (0, 1):
                for s2 in (0, 1):
                    pi, dj = core_index(m1, s1), 2 * b + s2
                    for k3, m3 in enumerate(mp_list):
                        for d in range(5):
                            v = Vdir_c[i, b, k3, d]
                            if abs(v) > 1e-12:     # electron 1: p(m3,s1) -> p(m1,s1); electron 2: d(d,s2) -> d(b,s2)
                                terms.append((pi, dj, core_index(m3, s1), 2 * d + s2, v))
                    for c in range(5):
                        for l4, m4 in enumerate(mp_list):
                            v = Vexc_c[i, b, c, l4]
                            if abs(v) > 1e-12:     # electron 1: d(c,s1) -> p(m1,s1); electron 2: p(m4,s2) -> d(b,s2)
                                terms.append((pi, dj, 2 * c + s1, core_index(m4, s2), v))
    return terms


def spin_diagonal(h5: np.ndarray) -> np.ndarray:
    """5x5 orbital matrix (cubic order) -> 10x10 spin-orbital matrix (2a+s)."""
    return np.kron(np.asarray(h5, complex), np.eye(2))


@dataclass
class BlockParameters:
    """Everything that defines one 2p-occupancy block of the cluster Hamiltonian (eV)."""

    h_d: np.ndarray                      # 5x5 crystal-field matrix of the 3d orbitals (cubic order)
    F0dd: float
    F2dd: float
    F4dd: float
    zeta_d: float
    h_L: np.ndarray | None = None        # 5x5 ligand-orbital matrix (ligand a couples to d_a by symmetry)
    V_dL: np.ndarray | None = None       # 5x5 d-ligand hopping
    eps_p: float = 0.0
    zeta_p: float = 0.0
    pd: dict | None = None               # {"F0pd","F2pd","G1pd","G3pd"}
    spin_field: float = 0.0              # Weiss exchange field on the d spin, h * sum_d s_z (eV);
                                         # mean-field superexchange h = z J S for a collinear AFM
    h_L2: np.ndarray | None = None       # 5x5 second bath shell (block-Lanczos L2), bits NT..NT+9
    V_LL2: np.ndarray | None = None      # 5x5 <L1_a|H|L2_b> coupling between the two bath shells
    h_L3: np.ndarray | None = None       # third bath shell (chain continuation), bits NT2..NT2+9
    V_L2L3: np.ndarray | None = None     # <L2_a|H|L3_b>
    bath_chain: list | None = None       # further chain shells [(h_k, V_{k-1,k}), ...] after L2/L3
    particle_chain: list | None = None   # EMPTY bath chain (unoccupied hybridization) [(h_k, V_{k-1,k})]:
                                         # shell 0 couples to d, bits after all hole shells


def _shells(par: BlockParameters) -> list:
    """Bath shells beyond L1 as [(h, V_to_previous_shell)], in bit order NT, NT+10, ..."""
    out = []
    if par.h_L2 is not None:
        out.append((par.h_L2, par.V_LL2))
    if par.h_L3 is not None:
        out.append((par.h_L3, par.V_L2L3))
    return out + list(par.bath_chain or [])


L2_OFFSET = NT                           # second bath shell sits after the 2p core bits
NT2 = NT + ND
L3_OFFSET = NT2                          # third bath shell (Lanczos chain of a hybridization function)
NT3 = NT2 + ND


def _spin_block(h: np.ndarray) -> np.ndarray:
    """5x5 orbital matrix -> spin-diagonal 10x10; a 10x10 matrix (spin-orbital order 2a+s) is
    taken as given (spin-dependent bath, e.g. projected from an AFM DMFT hybridization)."""
    h = np.asarray(h)
    return h if h.shape == (ND, ND) else spin_diagonal(h)


def _one_body(par: BlockParameters) -> np.ndarray:
    shells = _shells(par)
    n = NT + ND * len(shells)
    h = np.zeros((n, n), complex)
    h[:ND, :ND] = spin_diagonal(par.h_d) + (d_soc_matrix(par.zeta_d) if par.zeta_d else 0.0)
    if par.spin_field:
        h[:ND, :ND] += par.spin_field * np.kron(np.eye(5), np.diag([0.5, -0.5]))
    if par.h_L is not None:
        h[ND:NS, ND:NS] = _spin_block(par.h_L)
    if par.V_dL is not None:
        v = _spin_block(par.V_dL)
        h[:ND, ND:NS] = v
        h[ND:NS, :ND] = v.conj().T
    h[NS:NT, NS:NT] = par.eps_p * np.eye(NC) + (core_soc_matrix(par.zeta_p) if par.zeta_p else 0.0)
    prev = slice(ND, NS)
    for j, (hk, vk) in enumerate(shells):
        cur = slice(NT + j * ND, NT + (j + 1) * ND)
        h[cur, cur] = _spin_block(hk)
        v = _spin_block(vk)
        h[prev, cur] = v
        h[cur, prev] = v.conj().T
        prev = cur
    if par.particle_chain:
        prev = slice(0, ND)
        base = NT + ND * len(shells)
        h2 = np.zeros((base + ND * len(par.particle_chain),) * 2, complex)
        h2[:n, :n] = h
        for j, (hk, vk) in enumerate(par.particle_chain):
            cur = slice(base + j * ND, base + (j + 1) * ND)
            h2[cur, cur] = _spin_block(hk)
            v = _spin_block(vk)
            h2[prev, cur] = v
            h2[cur, prev] = v.conj().T
            prev = cur
        h = h2
    return h


# --------------------------------------------------------------- RAS sector
def ras_states(n_d0: int, n_core: int, max_ligand_holes: int, with_ligands: bool | int) -> list[int]:
    """Determinants with ``n_core`` 2p electrons, full ligand shell(s) minus <= k holes in total,
    and the d count fixed by electron conservation (n_d0 + 6 - n_core + holes).
    ``with_ligands=2`` adds the second bath shell (bits L2_OFFSET..L2_OFFSET+9), ``3`` also the third."""
    out = []
    nsh = with_ligands if (with_ligands is not True and with_ligands) else 1
    pool = list(range(ND, NS)) + list(range(NT, NT + ND * (nsh - 1)))
    lig_full = sum(1 << i for i in pool)
    core_sets = list(itertools.combinations(range(NC), n_core))
    kmax = max_ligand_holes if with_ligands else 0
    for k in range(kmax + 1):
        nd = n_d0 + (6 - n_core) + k
        if nd > ND:
            break
        for holes in itertools.combinations(pool, k):
            lig = lig_full
            for h in holes:
                lig &= ~(1 << h)
            for dset in itertools.combinations(range(ND), nd):
                d = sum(1 << i for i in dset)
                for cset in core_sets:
                    c = sum(1 << i for i in cset)
                    out.append(d | lig | (c << NS))
    return sorted(out)


def ras_states_ph(n_d0: int, n_core: int, max_excitations: int, n_hole_shells: int, n_particle_shells: int,
                  max_particles: int | None = None) -> list[int]:
    """RAS with an occupied (hole) chain of n_hole_shells shells (L1 + chain, full minus k holes) and an
    empty (particle) chain of n_particle_shells shells (p electrons); k + p <= max_excitations,
    p <= max_particles; n_d = n_d0 + 6 - n_core + k - p in [0, 10]."""
    hole_pool = list(range(ND, NS)) + list(range(NT, NT + ND * (n_hole_shells - 1)))
    base = NT + ND * (n_hole_shells - 1)
    part_pool = list(range(base, base + ND * n_particle_shells))
    lig_full = sum(1 << i for i in hole_pool)
    pmax = max_excitations if max_particles is None else max_particles
    core_sets = [sum(1 << i for i in c) << NS for c in itertools.combinations(range(NC), n_core)]
    out = []
    for k in range(max_excitations + 1):
        for p in range(min(pmax, max_excitations - k) + 1):
            nd = n_d0 + (6 - n_core) + k - p
            if nd < 0 or nd > ND:
                continue
            ligs = []
            for holes in itertools.combinations(hole_pool, k):
                lig = lig_full
                for h_ in holes:
                    lig &= ~(1 << h_)
                ligs.append(lig)
            parts = [sum(1 << i for i in c) for c in itertools.combinations(part_pool, p)]
            ds = [sum(1 << i for i in c) for c in itertools.combinations(range(ND), nd)]
            for lig in ligs:
                for pt in parts:
                    for d in ds:
                        for c in core_sets:
                            out.append(d | lig | pt | c)
    return sorted(out)


@functools.lru_cache(maxsize=64)
def _dd_table(F0: float, F2: float, F4: float, columns: tuple[int, ...] | None = None) -> dict:
    """Cache by Slater integrals and exact ordered d input masks, independent of bath bits."""
    return interaction_table(coulomb_cubic({"F0": F0, "F2": F2, "F4": F4}), columns=columns)


def build_block(states: list[int], par: BlockParameters, *, fast: bool = True,
                one_body: np.ndarray | None = None) -> sp.csr_matrix:
    """Sparse cluster Hamiltonian on a RAS block (closed under H by construction).
    fast=True: vectorised multi-word bitset builder (``build_block_fast``); identical matrix.
    ``one_body``: optional precomputed one-body matrix (e.g. a K-edge 1s-core layout);
    default is ``_one_body(par)`` (2p-core layout)."""
    if fast:
        return build_block_fast(states, par, one_body=one_body)
    return _build_block_reference(states, par, one_body=one_body)


def build_block_fast(states, par: BlockParameters, *, one_body: np.ndarray | None = None) -> sp.csr_matrix:
    """Vectorised builder: every term acts on all determinants at once (atomx.embedding.bitset)."""
    from atomx.embedding import bitset as bs

    st_int = [int(x) for x in states]
    h = _one_body(par) if one_body is None else one_body
    n_orb = h.shape[0]
    W = bs.n_words(max(max(x.bit_length() for x in st_int), n_orb))
    S = bs.to_words(st_int, W)
    K = bs.keys(S)
    n = len(st_int)
    rows, cols, vals = [], [], []
    diag_h = np.real(np.diag(h))
    e = np.zeros(n)
    for i in range(n_orb):
        if diag_h[i] != 0.0:
            e += diag_h[i] * bs.test(S, i)
    rows.append(np.arange(n))
    cols.append(np.arange(n))
    vals.append(e.astype(complex))
    src = np.arange(n)

    def add(S2, amp, sel):
        pos, found = bs.lookup(K, S2)
        rows.append(pos[found])
        cols.append(sel[found])
        vals.append(np.asarray(amp)[found].astype(complex))

    for i in range(n_orb):
        for j in range(n_orb):
            v = h[i, j]
            if i == j or abs(v) <= 1e-12:
                continue
            S2, sg, ok = bs.apply_ops(S, [(j, False), (i, True)])
            add(S2[ok], v * sg[ok], src[ok])
    dmask = np.uint64((1 << ND) - 1)
    dval = (S[:, 0] & dmask).astype(np.int64)
    columns = tuple(map(int, np.unique(dval)))
    table = _dd_table(par.F0dd, par.F2dd, par.F4dd, columns)
    for u in columns:
        sel = src[dval == u]
        base = S[sel].copy()
        base[:, 0] &= ~dmask
        for d2, amp in table[int(u)]:
            S2 = base.copy()
            S2[:, 0] |= np.uint64(d2)
            add(S2, np.full(len(sel), amp), sel)
    for i, j, k, l, v in (pd_coulomb_terms(**par.pd) if par.pd else []):
        S2, sg, ok = bs.apply_ops(S, [(k, False), (l, False), (j, True), (i, True)])
        add(S2[ok], v * sg[ok], src[ok])
    H = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    return (H + H.getH()) * 0.5


def _build_block_reference(states: list[int], par: BlockParameters, *,
                           one_body: np.ndarray | None = None) -> sp.csr_matrix:
    """Reference (per-determinant Python loop) builder, kept for validation."""
    idx = {s: n for n, s in enumerate(states)}
    h = _one_body(par) if one_body is None else one_body
    diag_h = np.real(np.diag(h))
    n_orb = h.shape[0]
    hops = [(i, j, h[i, j]) for i in range(n_orb) for j in range(n_orb) if i != j and abs(h[i, j]) > 1e-12]
    table = _dd_table(par.F0dd, par.F2dd, par.F4dd)
    wpd = pd_coulomb_terms(**par.pd) if par.pd else []
    rows, cols, vals = [], [], []
    maskd = (1 << ND) - 1
    for n, s in enumerate(states):
        e = sum(diag_h[i] for i in range(n_orb) if (s >> i) & 1)
        rows.append(n)
        cols.append(n)
        vals.append(e)
        for i, j, v in hops:
            if not (s >> j) & 1 or (s >> i) & 1:
                continue
            s1, g1 = _apply_c(s, j)
            s2, g2 = _apply_cdag(s1, i)
            m = idx.get(s2)
            if m is None:
                continue                               # leaves the RAS (ligand-hole cap)
            rows.append(m)
            cols.append(n)
            vals.append(v * g1 * g2)
        d, rest = s & maskd, s >> ND
        for d2, amp in table[d]:
            m = idx.get(d2 | (rest << ND))
            if m is not None:
                rows.append(m)
                cols.append(n)
                vals.append(amp)
        for i, j, k, l, v in wpd:
            s4, g = _apply4(s, i, j, l, k)
            if s4 is not None:
                m = idx.get(s4)
                if m is not None:
                    rows.append(m)
                    cols.append(n)
                    vals.append(v * g)
    H = sp.csr_matrix((np.asarray(vals, complex), (rows, cols)), shape=(len(states),) * 2)
    return (H + H.getH()) * 0.5


def _apply4(s, i, j, l, k):
    """c+_i c+_j c_l c_k |s> with fermion sign (same order as core_spectra._apply4)."""
    s1, g1 = _apply_c(s, k)
    if s1 is None:
        return None, 0
    s2, g2 = _apply_c(s1, l)
    if s2 is None:
        return None, 0
    s3, g3 = _apply_cdag(s2, j)
    if s3 is None:
        return None, 0
    s4, g4 = _apply_cdag(s3, i)
    if s4 is None:
        return None, 0
    return s4, g1 * g2 * g3 * g4


def apply_dipole(vec: np.ndarray, states_i: list[int], states_f: list[int], q: int) -> np.ndarray:
    """T_q = sum <d|C^1_q|p> c+_d c_p acting on an initial-block vector."""
    idx_f = {s: n for n, s in enumerate(states_f)}
    out = np.zeros(len(states_f), complex)
    terms = [(d, p, v) for (d, p, qq), v in dipole_cubic().items() if qq == q]
    for n, s in enumerate(states_i):
        a = vec[n]
        if a == 0:
            continue
        for d, p, v in terms:
            if not (s >> p) & 1 or (s >> d) & 1:
                continue
            s1, g1 = _apply_c(s, p)
            s2, g2 = _apply_cdag(s1, d)
            m = idx_f.get(s2)
            if m is not None:
                out[m] += v * g1 * g2 * a
    return out


# --------------------------------------------------------------- spectra
def lanczos_coefficients(H: sp.spmatrix, v0: np.ndarray, n_steps: int = 400):
    norm0 = float(np.vdot(v0, v0).real)
    if norm0 == 0:
        return np.zeros(0), np.zeros(0), 0.0
    v = v0 / math.sqrt(norm0)
    v_prev = np.zeros_like(v)
    a, b = [], []
    beta = 0.0
    for _ in range(min(n_steps, H.shape[0])):
        w = H @ v - beta * v_prev
        alpha = float(np.vdot(v, w).real)
        w = w - alpha * v
        a.append(alpha)
        beta = float(np.linalg.norm(w))
        if beta < 1e-10:
            break
        b.append(beta)
        v_prev, v = v, w / beta
    return np.asarray(a), np.asarray(b[: len(a) - 1]), norm0


def continued_fraction(z: np.ndarray, a: np.ndarray, b: np.ndarray, norm0: float) -> np.ndarray:
    """<v0|(z - H)^-1|v0> = norm0 / (z - a0 - b0^2 / (z - a1 - b1^2 / ...))."""
    g = np.zeros_like(z)
    for n in range(len(a) - 1, -1, -1):
        bb = b[n] ** 2 if n < len(b) else 0.0
        g = 1.0 / (z - a[n] - bb * g)
    return norm0 * g


@dataclass
class L23Result:
    omega_eV: np.ndarray            # energy relative to the initial state (E_f - E_g)
    spectrum: np.ndarray            # isotropic, thermally averaged absorption (arb.)
    ground_energies_eV: np.ndarray
    ground_weights: np.ndarray
    dims: tuple[int, int]
    sum_rule: float                 # sum_q <g|T_q^+ T_q|g> (thermal average)


@dataclass(frozen=True, eq=False)
class PreparedL23:
    """One isotropic cluster, including the thermal ensemble and both RAS sectors.

    Use prepare_l23 or prepare_l23_blocks. The electronic state is fixed at
    preparation. A changed Hamiltonian, basis, dipole or temperature requires
    a new preparation. The incident grid, widths and loss grid may change.
    """

    _st_i: tuple[int, ...] = field(repr=False)
    _st_f: tuple[int, ...] = field(repr=False)
    _Hi: sp.csr_matrix = field(repr=False)
    _Hf: sp.csr_matrix = field(repr=False)
    _Ei: np.ndarray = field(repr=False)
    _Vi: np.ndarray = field(repr=False)
    ground_weights: np.ndarray
    temperature_K: float
    n_ground: int
    boltzmann_cut: float
    initial_solver: str
    _last_xas: tuple = field(default=(), init=False, repr=False)

    @property
    def dims(self) -> tuple[int, int]:
        return len(self._st_i), len(self._st_f)

    @property
    def ground_energies_eV(self) -> np.ndarray:
        return self._Ei[:len(self.ground_weights)]

    @functools.cached_property
    def _incoming(self):
        """Signed absorption vectors, one per populated initial state and q."""
        return tuple(tuple(_readonly(apply_dipole(self._Vi[:, g], self._st_i, self._st_f, q))
                           for q in (-1, 0, 1)) for g in range(len(self.ground_weights)))

    @functools.cached_property
    def _core_eigenpairs(self):
        # Only needed for RIXS with scalar broadening and a dense core block.
        e, v = np.linalg.eigh(self._Hf.toarray())
        return _readonly(e), _readonly(v)

    def _xas_coefficients(self, steps, *, max_bytes=8 * 1024**2):
        """Keep one order per preparation, independent of photon axes and widths."""
        cached = self._last_xas
        if cached and cached[0] == steps:
            return cached[1]
        # Budget for two FP64 arrays per direction and a separate channel cap.
        # An oversized request still runs in full, streaming one initial state.
        channels = 3 * len(self.ground_weights)
        if channels > 4096 or 16 * channels * min(steps, self.dims[1]) > max_bytes:
            return (tuple(lanczos_coefficients(self._Hf, t, steps) for t in incoming)
                    for incoming in self._incoming)

        def reduce_channel(t):
            a, b, norm = lanczos_coefficients(self._Hf, t, steps)
            return _readonly(a), _readonly(b), norm

        table = tuple(tuple(reduce_channel(t) for t in incoming) for incoming in self._incoming)
        # Publish as one immutable pair. Concurrent callers may do duplicate
        # work but cannot observe a key and coefficients from different orders.
        object.__setattr__(self, "_last_xas", (steps, table))
        return table

    def l23_spectrum(self, *, omega_eV: np.ndarray, gamma_l3_eV: float, gamma_l2_eV: float,
                     l3_l2_split_eV: float, n_lanczos: int = 400) -> L23Result:
        """Isotropic L-edge absorption using the prepared ensemble. Widths are FWHM."""
        return _absorption(self, omega_eV, gamma_l3_eV, gamma_l2_eV, l3_l2_split_eV, n_lanczos)

    def rixs_map(self, *, omega_in_eV: np.ndarray, loss_eV: np.ndarray, gamma_core_eV: float,
                 loss_fwhm_eV: float = 0.1, n_final: int = 200) -> RIXSResult:
        """Direct RIXS on the first n_final valence eigenstates. Requires dense preparation."""
        return _rixs_map(self, omega_in_eV, loss_eV, gamma_core_eV, loss_fwhm_eV, n_final)

    def rixs_lanczos(self, *, omega_in_eV: np.ndarray, loss_eV: np.ndarray, gamma_core_eV,
                     loss_fwhm_eV: float = 0.1, m_lanczos: int = 300, workers: int | None = None) -> RIXSResult:
        """Final-state spectral measures with scalar or matrix core FWHM."""
        return _rixs_lanczos(self, omega_in_eV, loss_eV, gamma_core_eV, loss_fwhm_eV, m_lanczos, workers)


def prepare_l23(n_d: int, initial: BlockParameters, final: BlockParameters, *,
                with_ligands: bool | int = False, max_ligand_holes: int = 2,
                temperature_K: float = 300.0, n_ground: int = 24, boltzmann_cut: float = 1e-3,
                initial_solver: str = "auto") -> PreparedL23:
    """Prepare a reusable L-edge XAS and RIXS calculation on a ligand-hole RAS."""
    st_i = ras_states(n_d, 6, max_ligand_holes, with_ligands)
    st_f = ras_states(n_d, 5, max_ligand_holes, with_ligands)
    return prepare_l23_blocks(st_i, st_f, initial, final, temperature_K=temperature_K,
                              n_ground=n_ground, boltzmann_cut=boltzmann_cut, initial_solver=initial_solver)


def prepare_l23_blocks(st_i, st_f, initial: BlockParameters, final: BlockParameters, *,
                       temperature_K: float = 300.0, n_ground: int = 24, boltzmann_cut: float = 1e-3,
                       initial_solver: str = "auto") -> PreparedL23:
    """Prepare fixed-N sectors supplied in increasing bit-mask order.

    Auto diagonalizes the full initial block up to dimension 400. Above that
    it uses the lowest n_ground roots of the sparse matrix with a guard root.
    Boltzmann populations are normalized on the solved spectrum (excluding
    the guard), capped by n_ground and cut, then renormalized. The sparse
    ensemble is truncated and needs a separate n_ground convergence check.
    """
    if initial_solver not in ("auto", "dense", "sparse"):
        raise ValueError("initial_solver must be auto, dense or sparse")
    if not np.isfinite(temperature_K) or temperature_K < 0:
        raise ValueError("temperature_K must be finite and nonnegative")
    if not 0 <= boltzmann_cut < 1:
        raise ValueError("boltzmann_cut must be in [0, 1)")
    if not isinstance(n_ground, (int, np.integer)) or isinstance(n_ground, bool) or n_ground < 1:
        raise ValueError("n_ground must be a positive integer")
    st_i, st_f = tuple(map(operator.index, st_i)), tuple(map(operator.index, st_f))
    if not st_i or not st_f:
        raise ValueError("both p6 and p5 sectors must be nonempty")
    n_elec = st_i[0].bit_count()
    for states, nc in ((st_i, 6), (st_f, 5)):
        previous = -1
        for mask in states:
            if (mask <= previous or mask.bit_count() != n_elec
                    or ((mask >> NS) & ((1 << NC) - 1)).bit_count() != nc):
                raise ValueError("expected sorted unique p6 and p5 sectors with fixed electron count")
            previous = mask
    if initial_solver == "auto":
        initial_solver = "dense" if len(st_i) <= 400 else "sparse"
    if initial_solver == "sparse" and n_ground + 1 >= len(st_i) - 1:
        raise ValueError("sparse initial solve requires n_ground + 2 < dimension, or select dense")
    Hi = build_block(st_i, initial)
    Hf = build_block(st_f, final)
    if initial_solver == "dense":
        e, v = np.linalg.eigh(Hi.toarray())
        sampled = len(e)
    else:
        # Complex ARPACK can return nonorthogonal vectors inside a multiplet.
        # Recover an orthonormal frame without discarding any computed direction.
        rng = np.random.default_rng(0)
        start = rng.standard_normal(len(st_i)) + 1j * rng.standard_normal(len(st_i))
        _, v = spla.eigsh(Hi, k=n_ground + 1, which="SA", v0=start, tol=0)
        q, _ = np.linalg.qr(v)
        e, rotation = np.linalg.eigh(q.conj().T @ (Hi @ q))
        v = q @ rotation
        sampled = n_ground
    gaps = e[:sampled] - e[0]
    w = np.exp(-gaps / (KB_EV * temperature_K)) if temperature_K else (gaps < 1e-8).astype(float)
    w /= w.sum()
    count = np.count_nonzero(w[:n_ground] > boltzmann_cut)
    if not count:
        raise ValueError("boltzmann_cut removed the entire ensemble")
    if count < len(e) and e[count] - e[count - 1] < 1e-8:
        raise ValueError("thermal selection splits a degenerate multiplet, increase n_ground or reduce boltzmann_cut")
    weights = w[:count] / w[:count].sum()
    for h in (Hi, Hf):
        h.data = _readonly(h.data)
        h.indices = _readonly(h.indices)
        h.indptr = _readonly(h.indptr)
    return PreparedL23(st_i, st_f, Hi, Hf, _readonly(e[:sampled]), _readonly(v[:, :sampled]),
                       _readonly(weights), float(temperature_K), int(n_ground), float(boltzmann_cut), initial_solver)


def l23_spectrum(n_d: int, initial: BlockParameters, final: BlockParameters, *,
                 with_ligands: bool = False, max_ligand_holes: int = 2,
                 omega_eV: np.ndarray, gamma_l3_eV: float, gamma_l2_eV: float, l3_l2_split_eV: float,
                 temperature_K: float = 300.0, n_ground: int = 24, n_lanczos: int = 400,
                 boltzmann_cut: float = 1e-3) -> L23Result:
    """Isotropic absorption with separate L3 and L2 FWHM below and above the split.

    This standalone entry retains the historical full dense ensemble for small
    blocks. Use prepare_l23 to apply the same n_ground cap to both spectra.
    """
    st_i = ras_states(n_d, 6, max_ligand_holes, with_ligands)
    st_f = ras_states(n_d, 5, max_ligand_holes, with_ligands)
    prepared = prepare_l23_blocks(st_i, st_f, initial, final, temperature_K=temperature_K,
                                  n_ground=len(st_i) if len(st_i) <= 400 else n_ground,
                                  boltzmann_cut=boltzmann_cut)
    return prepared.l23_spectrum(omega_eV=omega_eV, gamma_l3_eV=gamma_l3_eV, gamma_l2_eV=gamma_l2_eV,
                                 l3_l2_split_eV=l3_l2_split_eV, n_lanczos=n_lanczos)


def _absorption(p, omega_eV, gamma_l3_eV, gamma_l2_eV, l3_l2_split_eV, n_lanczos):
    omega_eV = _energy_axis(omega_eV, gamma_l3_eV)
    _energy_axis(omega_eV, gamma_l2_eV)
    if not isinstance(n_lanczos, (int, np.integer)) or n_lanczos <= 0:
        raise ValueError("n_lanczos must be a positive integer")
    Eg, w = p.ground_energies_eV, p.ground_weights
    gam = np.where(omega_eV < l3_l2_split_eV, gamma_l3_eV, gamma_l2_eV)
    spec = np.zeros_like(omega_eV, dtype=float)
    srule = 0.0
    for e0, channels, wt in zip(Eg, p._xas_coefficients(int(n_lanczos)), w, strict=True):
        for a, b, nrm in channels:
            srule += wt * nrm
            if nrm == 0:
                continue
            z = omega_eV + e0 + 0.5j * gam
            spec += wt * (-continued_fraction(z, a, b, nrm).imag / math.pi)
    return L23Result(omega_eV=omega_eV, spectrum=spec, ground_energies_eV=Eg, ground_weights=w,
                     dims=p.dims, sum_rule=srule)


def block_from_integrals(ci: ConfigIntegrals, h_d: np.ndarray, *, kappa: float = 1.0, kappa_pd: float | None = None,
                         F0dd: float = 0.0, eps_p: float = 0.0, F0pd: float = 0.0,
                         h_L=None, V_dL=None) -> BlockParameters:
    """Block parameters from DF integrals; ``kappa`` scales the multipole (k>0) Coulomb integrals.

    kappa = 1 is the bare Dirac-Fock value; any other value is a declared model choice.
    """
    kp = kappa if kappa_pd is None else kappa_pd
    pd = None
    if ci.zeta_p is not None:
        pd = {"F0pd": F0pd, "F2pd": kp * ci.F2pd, "G1pd": kp * ci.G1pd, "G3pd": kp * ci.G3pd}
    return BlockParameters(h_d=np.asarray(h_d, complex), F0dd=F0dd, F2dd=kappa * ci.F2dd, F4dd=kappa * ci.F4dd,
                           zeta_d=ci.zeta_d, h_L=h_L, V_dL=V_dL, eps_p=eps_p,
                           zeta_p=ci.zeta_p or 0.0, pd=pd)


def cubic_crystal_field(ten_dq: float, ds: float = 0.0, dt: float = 0.0) -> np.ndarray:
    """D4h crystal field (cubic order dz2, dxz, dyz, dx2-y2, dxy) with 10Dq, Ds, Dt."""
    return np.diag([0.6 * ten_dq - 2 * ds - 6 * dt, -0.4 * ten_dq - ds + 4 * dt, -0.4 * ten_dq - ds + 4 * dt,
                    0.6 * ten_dq + 2 * ds - dt, -0.4 * ten_dq + 2 * ds - dt]).astype(complex)


# --------------------------------------------------------------- charge-transfer (MLFT) cluster
def slater_F0(U_dd: float, F2dd: float, F4dd: float) -> float:
    """F0(dd) from the multiplet-averaged U_dd: U = F0 - (2/63)(F2 + F4)."""
    return U_dd + 2.0 / 63.0 * (F2dd + F4dd)


def slater_F0pd(U_pd: float, G1pd: float, G3pd: float) -> float:
    """F0(pd) from the multiplet-averaged U_pd: U_pd = F0 - G1/15 - 3 G3/70."""
    return U_pd + G1pd / 15.0 + 3.0 * G3pd / 70.0


def closed_core_shift(pd: dict) -> float:
    """Energy of one 3d electron in the field of a closed 2p6 shell (the pd mean field).

    The DFT d level already contains it, so the cluster subtracts it from the d level in
    both blocks (normal ordering with respect to 2p6); what is left in the 2p5 block is
    the attraction of the core hole and the p-d multiplets.
    """
    st = ras_states(1, 6, 0, False)
    par = BlockParameters(h_d=np.zeros((5, 5)), F0dd=0.0, F2dd=0.0, F4dd=0.0, zeta_d=0.0, pd=pd)
    e = np.linalg.eigvalsh(build_block(st, par).toarray())
    if np.ptp(e) > 1e-9:
        raise AssertionError("closed-shell p-d field is not spherical")
    return float(e[0])


def d_number_diagonal(states: list[int]) -> np.ndarray:
    mask = (1 << ND) - 1
    return np.array([bin(s & mask).count("1") for s in states], float)


@dataclass
class MLFTSetup:
    initial: BlockParameters
    final: BlockParameters
    delta_eps_d: float          # d-level shift fixed by the n_d condition (= -E_dc relative to DFT)
    n_d_target: float
    n_d_cluster: float
    charge_transfer_energy: float  # Delta = E(d^{n+1}L) - E(d^n) of the configuration averages
    weights: dict               # ground-state weights of d^n, d^{n+1}L, d^{n+2}L^2


def mlft_setup(n_d: int, h_d: np.ndarray, h_L: np.ndarray, V_dL: np.ndarray, ini: ConfigIntegrals,
               fin: ConfigIntegrals, *, U_dd: float, U_pd: float, n_d_target: float, kappa: float = 1.0,
               kappa_pd: float | None = None, max_ligand_holes: int = 2, temperature_K: float = 300.0,
               bracket_halfwidth: float = 40.0, double_counting: str = "fixed_nd",
               delta_target: float | None = None, h_L2: np.ndarray | None = None,
               V_LL2: np.ndarray | None = None, h_L3: np.ndarray | None = None,
               V_L2L3: np.ndarray | None = None, bath_chain: list | None = None) -> MLFTSetup:
    """Charge-transfer cluster; the d level is the DFT (Wannier) one minus a double counting.

    double_counting:
      "fixed_nd" - constant chosen so that the thermal ground-state d occupation equals
                   ``n_d_target`` (the PBE Wannier occupation);
      "fll"      - fully localised limit, E_dc = U (n - 1/2) - J (n/2 - 1/2) with n the PBE
                   Wannier occupation and J = (F2 + F4)/14 of the initial configuration;
      "delta"    - reference mode, not first principles: the shift that makes the
                   configuration-averaged Delta = eps_d - eps_L + n U_dd equal ``delta_target``.
    """
    from scipy.optimize import brentq

    kp = kappa if kappa_pd is None else kappa_pd

    def blocks(shift):
        hd = np.asarray(h_d, complex) + shift * np.eye(5)
        bi = block_from_integrals(ini, hd, kappa=kappa, h_L=h_L, V_dL=V_dL,
                                  F0dd=slater_F0(U_dd, kappa * ini.F2dd, kappa * ini.F4dd))
        pd_f = {"F0pd": slater_F0pd(U_pd, kp * fin.G1pd, kp * fin.G3pd)}
        bf = block_from_integrals(fin, hd, kappa=kappa, kappa_pd=kp, h_L=h_L, V_dL=V_dL,
                                  F0dd=slater_F0(U_dd, kappa * fin.F2dd, kappa * fin.F4dd),
                                  F0pd=pd_f["F0pd"])
        # 2p6 block carries no p-d term (its field is a constant per d electron, already in the
        # DFT d level); the 2p5 block is normal-ordered with respect to 2p6 (closed_core_shift).
        bf.h_d = bf.h_d - closed_core_shift(bf.pd) * np.eye(5)
        if h_L2 is not None:
            for b in (bi, bf):
                b.h_L2, b.V_LL2 = np.asarray(h_L2, complex), np.asarray(V_LL2, complex)
        if h_L3 is not None:
            for b in (bi, bf):
                b.h_L3, b.V_L2L3 = np.asarray(h_L3, complex), np.asarray(V_L2L3, complex)
        if bath_chain:
            for b in (bi, bf):
                b.bath_chain = [(np.asarray(x, complex), np.asarray(y, complex)) for x, y in bath_chain]
        return bi, bf

    bi_probe, _ = blocks(0.0)
    n_sh = 1 + len(_shells(bi_probe))
    st = ras_states(n_d, 6, max_ligand_holes, n_sh if n_sh > 1 else True)
    bi0, _ = blocks(0.0)
    H0 = build_block(st, bi0)
    Nd = d_number_diagonal(st)
    beta = 1.0 / (KB_EV * temperature_K)

    def nd_of(shift):
        H = H0 + sp.diags(shift * Nd)
        k = min(12, H.shape[0] - 2)
        E, V = (np.linalg.eigh(H.toarray()) if H.shape[0] <= 400 else spla.eigsh(H, k=k, which="SA"))
        o = np.argsort(E)
        E, V = E[o], V[:, o]
        w = np.exp(-(E - E[0]) * beta)
        w /= w.sum()
        return float(sum(wi * np.real(np.vdot(v, Nd * v)) for wi, v in zip(w, V.T, strict=True))), E, V, w

    eps_d0 = np.trace(np.asarray(h_d)).real / 5
    eps_L = np.trace(np.asarray(h_L)).real / np.asarray(h_L).shape[0]
    if double_counting == "fixed_nd":
        if not n_d <= n_d_target <= n_d + max_ligand_holes:
            raise ValueError(f"n_d target {n_d_target:.3f} outside the RAS range [{n_d}, {n_d + max_ligand_holes}]")
        centre = -n_d * U_dd                   # the d-d repulsion pushes the d level up by ~ n U
        shift = brentq(lambda x: nd_of(x)[0] - n_d_target, centre - bracket_halfwidth,
                       centre + bracket_halfwidth, xtol=1e-4)
    elif double_counting == "fll":
        J = (ini.F2dd + ini.F4dd) / 14.0 * kappa if n_d else 0.0
        shift = -(U_dd * (n_d_target - 0.5) - J * (n_d_target / 2.0 - 0.5))
    elif double_counting == "delta":
        if delta_target is None:
            raise ValueError("double_counting='delta' needs delta_target")
        shift = delta_target - (eps_d0 - eps_L + n_d * U_dd)
    else:
        raise ValueError(f"unknown double_counting {double_counting!r}")
    nd, E, V, w = nd_of(shift)
    wts = {}
    for k in range(max_ligand_holes + 1):
        sel = Nd == n_d + k
        wts[f"d{n_d + k}L{k}"] = float(sum(wi * np.sum(np.abs(v[sel]) ** 2) for wi, v in zip(w, V.T, strict=True)))
    bi, bf = blocks(shift)
    eps_d = np.trace(bi.h_d).real / 5
    delta = eps_d - eps_L + n_d * U_dd
    return MLFTSetup(initial=bi, final=bf, delta_eps_d=float(shift), n_d_target=n_d_target, n_d_cluster=nd,
                     charge_transfer_energy=float(delta), weights=wts)


# --------------------------------------------------------------- RIXS (Kramers-Heisenberg)
def apply_dipole_dagger(vec: np.ndarray, states_f: list[int], states_i: list[int], q: int) -> np.ndarray:
    """T_q^+ = sum conj(<d|C^1_q|p>) c+_p c_d acting on a core-excited-block vector."""
    idx_i = {s: n for n, s in enumerate(states_i)}
    out = np.zeros(len(states_i), complex)
    terms = [(d, p, np.conj(v)) for (d, p, qq), v in dipole_cubic().items() if qq == q]
    for n, s in enumerate(states_f):
        a = vec[n]
        if a == 0:
            continue
        for d, p, v in terms:
            if not (s >> d) & 1 or (s >> p) & 1:
                continue
            s1, g1 = _apply_c(s, d)
            s2, g2 = _apply_cdag(s1, p)
            m = idx_i.get(s2)
            if m is not None:
                out[m] += v * g1 * g2 * a
    return out


@dataclass
class RIXSResult:
    omega_in_eV: np.ndarray       # incident energy relative to E_g (same scale as L23Result.omega_eV)
    loss_eV: np.ndarray
    map: np.ndarray               # (n_in, n_loss)
    final_energies_eV: np.ndarray  # sorted signed losses E_f - E_g (or Ritz poles)
    final_weights: np.ndarray      # (n_in, n_poles) direct, (1, n_poles) Lanczos at first incident energy


def _loss_kernel(loss_eV, poles, sigma):
    dx = (loss_eV[:, None] - poles[None, :]) / sigma
    return np.exp(-0.5 * dx**2) / (sigma * math.sqrt(2 * math.pi))


def rixs_map(n_d: int, initial: BlockParameters, final: BlockParameters, *, omega_in_eV: np.ndarray,
             loss_eV: np.ndarray, gamma_core_eV: float, loss_fwhm_eV: float = 0.1,
             with_ligands: bool = False, max_ligand_holes: int = 2, temperature_K: float = 300.0,
             n_ground: int = 24, n_final: int = 200, boltzmann_cut: float = 1e-3) -> RIXSResult:
    """Direct L-edge RIXS, Kramers-Heisenberg, dipole in and out.

    Intensity = sum_g w_g sum_{q_in,q_out} sum_f |<f|T_qout^+ G(w_in) T_qin|g>|^2 L(loss - (E_f - E_g)),
    G(w) = (w + E_g - H_core + i Gamma/2)^-1, Gamma = core-hole FWHM.  The incoherent sum over
    q_in and q_out is the isotropic (powder, polarisation-averaged) approximation.
    """
    prepared = prepare_l23(n_d, initial, final, with_ligands=with_ligands, max_ligand_holes=max_ligand_holes,
                           temperature_K=temperature_K, n_ground=n_ground, boltzmann_cut=boltzmann_cut,
                           initial_solver="dense")
    return prepared.rixs_map(omega_in_eV=omega_in_eV, loss_eV=loss_eV, gamma_core_eV=gamma_core_eV,
                             loss_fwhm_eV=loss_fwhm_eV, n_final=n_final)


def _rixs_map(p, omega_in_eV, loss_eV, gamma_core_eV, loss_fwhm_eV, n_final):
    if p.initial_solver != "dense":
        raise ValueError("rixs_map requires dense initial eigenpairs, use rixs_lanczos for sparse preparation")
    omega_in_eV = _energy_axis(omega_in_eV, gamma_core_eV)
    loss_eV = _energy_axis(loss_eV, loss_fwhm_eV)
    if not isinstance(n_final, (int, np.integer)) or n_final <= 0:
        raise ValueError("n_final must be a positive integer")
    nf = min(n_final, p.dims[0])
    if nf < len(p._Ei) and p._Ei[nf] - p._Ei[nf - 1] < 1e-8:
        raise ValueError("n_final splits a degenerate multiplet")
    Ef_val, Vf_val = p._Ei[:nf], p._Vi[:, :nf]
    Hf = p._Hf
    dense = Hf.shape[0] <= 6000
    if dense:
        En, Vn = p._core_eigenpairs
    # Exactly equal initial energies share poles. Distinct initial energies must
    # remain separate even when their splitting is smaller than the resolution.
    origins, groups = np.unique(p.ground_energies_eV, return_inverse=True)
    sticks = np.zeros((len(omega_in_eV), len(origins), nf))
    for group, incoming, wg in zip(groups, p._incoming, p.ground_weights, strict=True):
        for t_in in incoming:
            if dense:
                c_in = Vn.conj().T @ t_in
            for a, om in enumerate(omega_in_eV):
                z = om + origins[group] + 0.5j * gamma_core_eV
                if dense:
                    psi = Vn @ (c_in / (z - En))
                else:
                    A = (z * sp.identity(Hf.shape[0], format="csr") - Hf).tocsc()
                    psi = spla.spsolve(A, t_in)
                for qo in (-1, 0, 1):
                    amp = Vf_val.conj().T @ apply_dipole_dagger(psi, p._st_f, p._st_i, qo)
                    sticks[a, group] += wg * np.abs(amp) ** 2
    e_loss = Ef_val[None, :] - origins[:, None]
    sig = loss_fwhm_eV / 2.3548200450309493
    out = np.zeros((len(omega_in_eV), len(loss_eV)))
    for group, poles in enumerate(e_loss):
        out += sticks[:, group] @ _loss_kernel(loss_eV, poles, sig).T
    order = np.argsort(e_loss.ravel(), kind="stable")
    return RIXSResult(omega_in_eV, loss_eV, out, e_loss.ravel()[order],
                      sticks.reshape(len(omega_in_eV), -1)[:, order])


def rixs_lanczos(st_i, st_f, initial: BlockParameters, final: BlockParameters, *, omega_in_eV: np.ndarray,
                 loss_eV: np.ndarray, gamma_core_eV, loss_fwhm_eV: float = 0.1, temperature_K: float = 300.0,
                 n_ground: int = 6, boltzmann_cut: float = 1e-3, m_lanczos: int = 300, workers: int | None = None):
    """Direct L-edge RIXS (Kramers-Heisenberg, isotropic dipole in/out) for large ground-state
    blocks (bath chains): ground states by sparse eigsh, intermediate block dense (it is small:
    one 2p hole), and the loss spectrum of every (g, q_in, q_out, w_in) channel as the Lanczos
    continued fraction of the final-state Hamiltonian H_i started from T_qout^+ G(w_in) T_qin |g>.
    Small blocks reuse the full initial eigensystem. gamma_core_eV: positive scalar FWHM or Hermitian
    positive semidefinite matrix on st_f (Auger widths, added as -i Gamma/2). Channels run in a thread pool
    (sparse mat-vec and small dense LAPACK release the GIL).
    Returns RIXSResult with map (len(omega_in), len(loss)); final_energies/weights from the
    Lanczos poles (Ritz values) of the first incident energy."""
    st_i = tuple(st_i)
    prepared = prepare_l23_blocks(st_i, st_f, initial, final, temperature_K=temperature_K,
                                  n_ground=n_ground, boltzmann_cut=boltzmann_cut,
                                  initial_solver="dense" if len(st_i) <= 2000 else "sparse")
    return prepared.rixs_lanczos(omega_in_eV=omega_in_eV, loss_eV=loss_eV, gamma_core_eV=gamma_core_eV,
                                 loss_fwhm_eV=loss_fwhm_eV, m_lanczos=m_lanczos, workers=workers)


def _rixs_lanczos(p, omega_in_eV, loss_eV, gamma_core_eV, loss_fwhm_eV, m_lanczos, workers):
    import concurrent.futures as cf
    import os

    from threadpoolctl import threadpool_limits

    loss_eV = _energy_axis(loss_eV, loss_fwhm_eV)
    if workers is not None and (not isinstance(workers, (int, np.integer)) or workers < 1):
        raise ValueError("workers must be a positive integer")
    if not isinstance(m_lanczos, (int, np.integer)) or m_lanczos <= 0:
        raise ValueError("m_lanczos must be a positive integer")
    if np.ndim(gamma_core_eV) == 0:
        omega_in_eV = _energy_axis(omega_in_eV, gamma_core_eV)
        energies, Rn = p._core_eigenpairs
        En, Ln = energies - 0.5j * gamma_core_eV, Rn.conj().T
    else:
        omega_in_eV = _energy_axis(omega_in_eV, loss_fwhm_eV)
        gamma = np.asarray(gamma_core_eV, dtype=complex)
        if gamma.shape != p._Hf.shape or not np.isfinite(gamma).all():
            raise ValueError("expected a finite core FWHM matrix matching the p5 sector")
        # Auger closure is a sum of A† A terms. Test the whole operator, allowing
        # only scale-dependent roundoff at a null mode. Never clip eigenvalues.
        tol = 8 * np.finfo(float).eps * len(gamma) * np.max(np.abs(gamma))
        if np.max(np.abs(gamma - gamma.conj().T)) > tol:
            raise ValueError("core FWHM matrix must be Hermitian")
        if np.linalg.eigvalsh(gamma)[0] < -tol:
            raise ValueError("core FWHM matrix must be positive semidefinite")
        Heff = p._Hf.toarray() - 0.5j * gamma
        En, Rn = np.linalg.eig(Heff)                     # non-Hermitian: right eigenvectors
        real_poles = En.real[En.imag == 0]
        if real_poles.size and any(np.isin(omega_in_eV + e, real_poles).any() for e in p.ground_energies_eV):
            raise ValueError("incident energy meets a zero-width core pole")
        Ln = np.linalg.inv(Rn)
    sig = loss_fwhm_eV / 2.3548200450309493
    jobs = ((gi, wg, qi, qo, a) for gi, wg in enumerate(p.ground_weights) for qi in range(3)
            for qo in (-1, 0, 1) for a in range(len(omega_in_eV)))
    t_in = [[Ln @ t for t in incoming] for incoming in p._incoming]
    out = np.zeros((len(omega_in_eV), len(loss_eV)))
    first = []

    def one(job):
        gi, wg, qi, qo, a = job
        eg = p.ground_energies_eV[gi]
        z = omega_in_eV[a] + eg
        psi = Rn @ (t_in[gi][qi] / (z - En))
        phi = apply_dipole_dagger(psi, p._st_f, p._st_i, qo)
        if p.initial_solver == "dense":
            e, r = p._Ei, np.abs(p._Vi.conj().T @ phi) ** 2
        else:
            e, r = _lanczos_complex_start(p._Hi, phi, m_lanczos)
        lo = e - eg
        spec = wg * (_loss_kernel(loss_eV, lo, sig) @ r)
        return a, spec, (lo, wg * r) if a == 0 else None

    workers = workers or min(16, os.cpu_count() or 1)
    with threadpool_limits(limits=1), cf.ThreadPoolExecutor(workers) as ex:
        for a, spec, st in ex.map(one, jobs):
            out[a] += spec
            if st is not None:
                first.append(st)
    fe = np.concatenate([x[0] for x in first]) if first else np.zeros(0)
    fw = np.concatenate([x[1] for x in first]) if first else np.zeros(0)
    o = np.argsort(fe)
    return RIXSResult(omega_in_eV=np.asarray(omega_in_eV), loss_eV=np.asarray(loss_eV), map=out,
                      final_energies_eV=fe[o], final_weights=fw[o][None, :])


def _lanczos_complex_start(H, phi, m):
    """Ritz values and weights |<phi|n>|^2 of a Hermitian real-symmetric-or-complex H from a complex
    start vector (fully reorthogonalised Lanczos)."""
    n = H.shape[0]
    nrm2 = float(np.vdot(phi, phi).real)
    if nrm2 == 0:
        return np.zeros(0), np.zeros(0)
    m = min(m, n)
    Q = np.zeros((n, m), complex)
    a, b = np.zeros(m), np.zeros(m)
    Q[:, 0] = phi / math.sqrt(nrm2)
    mm = m
    for j in range(m):
        wv = H @ Q[:, j]
        a[j] = float(np.vdot(Q[:, j], wv).real)
        for _ in range(2):
            wv -= Q[:, : j + 1] @ (Q[:, : j + 1].conj().T @ wv)
        if j + 1 == m:
            break
        b[j + 1] = float(np.linalg.norm(wv))
        if b[j + 1] < 1e-10:
            mm = j + 1
            break
        Q[:, j + 1] = wv / b[j + 1]
    T = np.diag(a[:mm]) + np.diag(b[1:mm], 1) + np.diag(b[1:mm], -1)
    e, u = np.linalg.eigh(T)
    return e, nrm2 * u[0] ** 2


# --------------------------------------------------------------- aspherical double counting
def multipole_mean_field(rho5: np.ndarray, F2dd: float, F4dd: float, *, exchange: bool = True) -> np.ndarray:
    """Traceless Hartree-Fock mean field of the multipole (F2, F4) d-d interaction.

    ``rho5`` is the per-spin d density matrix (cubic order, e.g. from the DFT Wannier
    model).  DFT d levels already contain the orbital dependence of this field (through the
    aspherical Hartree and exchange-correlation potentials); the cluster adds it again
    through F2/F4, so the first-principles double counting subtracts it from h_d:
    h_d -> h_d - multipole_mean_field(rho_DFT).  (The spherical F0 part is in the scalar DC.)
    """
    V = coulomb_cubic({"F0": 0.0, "F2": F2dd, "F4": F4dd})
    r = np.kron(np.asarray(rho5, complex), np.eye(2))
    h = np.einsum("ijkl,lj->ik", V, r)
    if exchange:      # Hartree-Fock; exchange=False keeps the Hartree (direct) multipole field,
        h = h - np.einsum("ijlk,lj->ik", V, r)   # the part a semilocal functional contains exactly
    h5 = 0.5 * (h[0::2, 0::2] + h[1::2, 1::2])
    h5 = 0.5 * (h5 + h5.conj().T)
    return h5 - np.trace(h5).real / 5 * np.eye(5)
