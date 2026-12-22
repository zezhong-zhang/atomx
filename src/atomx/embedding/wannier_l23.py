"""One-shot projected Wannier functions from an ABACUS LCAO run -> L2,3 cluster one-body input.

Procedure (no adjustable parameters besides the declared choices below):

1. Loewdin-orthogonalised H(k) from ``data-HR/SR-sparse_SPIN0.csr`` (abacus_hr).
2. Trial orbitals: for each transition-metal (TM) 3d and, optionally, each O 2p
   cubic/real harmonic, the zeta combination with the largest PBE occupation
   (natural orbital of the zeta block, as abacus_hr.natural_d_projector).
3. Band block: the contiguous set of ``n_wannier`` band indices with the largest
   k-averaged projection weight on the trial set (d-only model: the TM-3d manifold;
   p-d model: O-2p + TM-3d manifold).  The minimum singular value of the projection
   is reported as the quality measure (entanglement indicator).
4. Loewdin orthonormalisation of the projections -> H_W(k) -> H_W(R).
5. Cluster for one TM site: its d block, its O neighbours within ``r_cut`` and the
   symmetry-adapted ligand orbitals of Haverkort et al., PRB 85, 165113 (2012):
   V (5 x 3n_O) = U S W^+, |L_a> = sum_b U_ab |w_b>, so V_dL = U S U^+ (Hermitian,
   ligand a paired with d a) and h_L = L^+ H_pp L.

Frames: the d block is in the global Cartesian frame of the STRU file (cubic order
dz2, dxz, dyz, dx2-y2, dxy); isotropic spectra do not depend on the frame.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from atomx.embedding.abacus_hr import (  # noqa: F401
    RY_EV,
    fourier,
    hr_sr_paths,
    lowdin_hk,
    parse_layout,
    read_csr,
)

ANGSTROM_BOHR = 1.8897261246


def read_lattice(stru) -> np.ndarray:
    """Lattice vectors (rows) in Angstrom from an ABACUS STRU file."""
    txt = Path(stru).read_text().split("\n")
    a0 = None
    vec = []
    for i, ln in enumerate(txt):
        s = ln.strip()
        if s == "LATTICE_CONSTANT":
            a0 = float(txt[i + 1].split()[0])
        if s == "LATTICE_VECTORS":
            vec = [np.array(txt[i + 1 + k].split()[:3], float) for k in range(3)]
    if a0 is None or not vec:
        raise ValueError(f"no lattice in {stru}")
    return np.array(vec) * a0 / ANGSTROM_BOHR


def mp_grid(n: tuple[int, int, int]) -> np.ndarray:
    g = [np.arange(m) / m for m in n]
    return np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)


def natural_trials(Hl: np.ndarray, layout, atoms: list[int], L: int, n_occ_bands: int) -> np.ndarray:
    """Trial vectors (nbasis x n): for each atom and each m, the zeta combination
    with the largest occupation of the lowest ``n_occ_bands`` bands."""
    E, V = np.linalg.eigh(Hl)
    rho = np.einsum("kin,kjn->ij", V[:, :, :n_occ_bands], V[:, :, :n_occ_bands].conj(), optimize=True) / len(Hl)
    cols = []
    for a in atoms:
        for m in range(2 * L + 1):
            idx = [i for i, (aa, _, ll, _, mm) in enumerate(layout.labels) if aa == a and ll == L and mm == m]
            blk = rho[np.ix_(idx, idx)]
            ev, ec = np.linalg.eigh(blk)
            v = np.zeros(Hl.shape[1], complex)
            # an empty shell (d0) has no occupation; fall back to the first zeta
            v[idx] = ec[:, -1] if ev[-1] > 1e-6 else np.eye(len(idx))[0]
            cols.append(v)
    return np.array(cols).T


@dataclass
class WannierModel:
    HR: dict                 # {R: H_W(R)} eV, <w_i,0|H|w_j,R>
    labels: list             # (atom, species, 'd'|'p', m)
    positions: np.ndarray    # Cartesian Angstrom, per Wannier function centre (atom position)
    lattice: np.ndarray
    band_block: tuple[int, int]
    min_singular: float
    mean_weight: float


def projected_wannier(run_dir, *, tm: str, with_oxygen: bool, kgrid=(6, 6, 6), n_occ_bands: int | None = None,
                      r_max_cells: int = 2) -> WannierModel:
    run_dir = Path(run_dir)
    out = next(run_dir.glob("OUT.*"))
    orb_dir = re.search(r"^\s*orbital_dir\s+(\S+)", (run_dir / "INPUT").read_text(), re.M)
    layout = parse_layout(run_dir / "STRU", orb_dir.group(1) if orb_dir else run_dir)
    lat = read_lattice(run_dir / "STRU")
    hr_path, sr_path = hr_sr_paths(out)
    HR, SR = read_csr(hr_path), read_csr(sr_path)
    ks = mp_grid(kgrid)
    Hl, _ = lowdin_hk(HR, SR, ks)
    E, U = np.linalg.eigh(Hl)
    tm_atoms = [i for i, (sp, _) in enumerate(layout.atoms) if sp == tm]
    o_atoms = [i for i, (sp, _) in enumerate(layout.atoms) if sp == "O"]
    if n_occ_bands is None:
        n_occ_bands = _n_occupied(out, layout)
    G = natural_trials(Hl, layout, tm_atoms, 2, n_occ_bands)
    labels = [(a, tm, "d", m) for a in tm_atoms for m in range(5)]
    if with_oxygen:
        G = np.hstack([natural_trials(Hl, layout, o_atoms, 1, n_occ_bands), G])
        labels = [(a, "O", "p", m) for a in o_atoms for m in range(3)] + labels
    nw = G.shape[1]
    A = np.einsum("kin,ij->knj", U.conj(), G, optimize=True)       # <psi_nk|g_j>
    wband = (np.abs(A) ** 2).sum(2).mean(0)                         # per band index
    starts = range(0, E.shape[1] - nw + 1)
    s0 = max(starts, key=lambda s: wband[s:s + nw].sum())
    Ab = A[:, s0:s0 + nw, :]
    sv = np.linalg.svd(Ab, compute_uv=False)
    u, _, vh = np.linalg.svd(Ab)
    Aorth = u @ vh                                                  # Loewdin: A (A^+A)^-1/2
    # |w_j> = sum_n |psi_n> Aorth[n, j]  ->  <w_i|H|w_j> = sum_n conj(A[n,i]) E_n A[n,j]
    HWk = np.einsum("kni,kn,knj->kij", Aorth.conj(), E[:, s0:s0 + nw], Aorth, optimize=True)
    HWk = 0.5 * (HWk + HWk.conj().transpose(0, 2, 1))
    rng = range(-r_max_cells, r_max_cells + 1)
    HWR = {}
    for R in ((a, b, c) for a in rng for b in rng for c in rng):
        ph = np.exp(-2j * np.pi * ks @ np.array(R, float))
        HWR[R] = np.einsum("k,kij->ij", ph, HWk) / len(ks)
    pos = np.array([layout.atoms[a][1] @ lat for a, *_ in labels])
    return WannierModel(HR=HWR, labels=labels, positions=pos, lattice=lat, band_block=(s0, s0 + nw),
                        min_singular=float(sv.min()), mean_weight=float(wband[s0:s0 + nw].mean()))


def _n_occupied(out: Path, layout) -> int:
    """Doubly occupied band count from the pseudopotential valences in running_scf.log."""
    log = (out / "running_scf.log").read_text()
    zval = [int(v) for v in re.findall(r"valence electrons\s*=\s*(\d+)", log, re.I)]   # v3.11: "Valence"
    species = list(dict.fromkeys(sp for sp, _ in layout.atoms))
    if len(zval) < len(species):
        raise ValueError("valence electron counts not found in running_scf.log")
    nel = sum(zval[species.index(sp)] for sp, _ in layout.atoms)
    return nel // 2


@dataclass
class ClusterOneBody:
    h_d: np.ndarray          # 5x5 (eV), cubic order, onsite of the TM d Wannier functions
    h_L: np.ndarray | None   # 5x5 ligand block
    V_dL: np.ndarray | None  # 5x5 Hermitian d-ligand hopping
    eps_p_mean: float | None
    n_ligand_atoms: int
    bond_lengths: list
    ligand_weight: np.ndarray | None   # singular values S (eV) of V


def cluster_one_body(wm: WannierModel, tm_atom: int, *, r_cut: float = 2.4) -> ClusterOneBody:
    d_idx = [i for i, (a, _, t, _) in enumerate(wm.labels) if a == tm_atom and t == "d"]
    h_d = wm.HR[(0, 0, 0)][np.ix_(d_idx, d_idx)]
    p_idx = [i for i, (_, _, t, _) in enumerate(wm.labels) if t == "p"]
    if not p_idx:
        return ClusterOneBody(h_d=h_d, h_L=None, V_dL=None, eps_p_mean=None, n_ligand_atoms=0,
                              bond_lengths=[], ligand_weight=None)
    r0 = wm.positions[d_idx[0]]
    lig = []                                   # (orbital index, cell R)
    bonds = []
    o_atoms = sorted({wm.labels[i][0] for i in p_idx})
    for oa in o_atoms:
        oi = [i for i in p_idx if wm.labels[i][0] == oa]
        for R in wm.HR:
            dist = np.linalg.norm(wm.positions[oi[0]] + np.array(R) @ wm.lattice - r0)
            if dist < r_cut:
                lig += [(i, R) for i in oi]
                bonds.append(round(float(dist), 4))
    V = np.array([[wm.HR[R][i, j] for (j, R) in lig] for i in d_idx])
    Hpp = np.array([[wm.HR.get(tuple(np.subtract(R2, R1)), np.zeros_like(wm.HR[(0, 0, 0)]))[i, j]
                     for (j, R2) in lig] for (i, R1) in lig])
    u, s, wh = np.linalg.svd(V, full_matrices=False)               # V = u diag(s) wh
    Lmat = wh.conj().T @ u.conj().T                                # V L = u S u^+ (Hermitian, >= 0)
    V_dL = V @ Lmat
    h_L = Lmat.conj().T @ Hpp @ Lmat
    return ClusterOneBody(h_d=h_d, h_L=h_L, V_dL=0.5 * (V_dL + V_dL.conj().T), eps_p_mean=float(np.real(np.trace(Hpp))) / len(lig),
                          n_ligand_atoms=len(bonds), bond_lengths=sorted(bonds), ligand_weight=s)


@dataclass
class TwoShellBath:
    h_L1: np.ndarray
    V_dL1: np.ndarray
    h_L2: np.ndarray
    V_L1L2: np.ndarray
    n_bath_orbitals: int
    r_bath: float


def _polar_shell(R: np.ndarray):
    """Orthonormal shell Q (columns labelled like the 5 source columns) with Q^+ R Hermitian >= 0
    (Haverkort-style symmetric choice, keeps the cubic labels)."""
    u, s, wh = np.linalg.svd(R, full_matrices=False)
    Q = u @ wh
    C = Q.conj().T @ R
    return Q, 0.5 * (C + C.conj().T), s


def two_shell_bath(wm: WannierModel, tm_atom: int, *, r_bath: float = 6.5) -> TwoShellBath:
    """Two-shell O-2p bath by block Lanczos on the real-space O-2p Hamiltonian within ``r_bath``
    (Angstrom) of the central TM.  Shell 1 = normalised d -> O hybridisation (the r_cut ligand
    orbitals of cluster_one_body extended to all O in range); shell 2 = the next Krylov block
    (finite O-2p bandwidth and longer-range screening channels).  Other TM d orbitals are not in
    the bath (they are correlated and cannot be a non-interacting bath)."""
    d_idx = [i for i, (a, _, t, _) in enumerate(wm.labels) if a == tm_atom and t == "d"]
    p_idx = [i for i, (_, _, t, _) in enumerate(wm.labels) if t == "p"]
    r0 = wm.positions[d_idx[0]]
    lig = []
    o_atoms = sorted({wm.labels[i][0] for i in p_idx})
    n = 3
    cells = [(a, b, c) for a in range(-n, n + 1) for b in range(-n, n + 1) for c in range(-n, n + 1)]
    for oa in o_atoms:
        oi = [i for i in p_idx if wm.labels[i][0] == oa]
        for R in cells:
            if np.linalg.norm(wm.positions[oi[0]] + np.array(R) @ wm.lattice - r0) < r_bath:
                lig += [(i, R) for i in oi]
    zero = np.zeros_like(wm.HR[(0, 0, 0)])
    V = np.array([[wm.HR.get(R, zero)[i, j] for (j, R) in lig] for i in d_idx])        # 5 x Nb
    H = np.array([[wm.HR.get(tuple(np.subtract(R2, R1)), zero)[i, j] for (j, R2) in lig] for (i, R1) in lig])
    H = 0.5 * (H + H.conj().T)
    L1, V_dL1, _ = _polar_shell(V.conj().T)                                        # Nb x 5
    h_L1 = L1.conj().T @ H @ L1
    R = H @ L1 - L1 @ h_L1
    L2, V_L1L2, _ = _polar_shell(R)
    h_L2 = L2.conj().T @ H @ L2
    return TwoShellBath(h_L1=0.5 * (h_L1 + h_L1.conj().T), V_dL1=V_dL1.conj().T, h_L2=0.5 * (h_L2 + h_L2.conj().T),
                        V_L1L2=V_L1L2.conj().T, n_bath_orbitals=len(lig), r_bath=r_bath)


def cf_summary(h_d: np.ndarray) -> dict:
    """Eigenvalues of the d block relative to their mean, and the O_h-equivalent 10Dq
    (mean of the two highest minus mean of the three lowest)."""
    e = np.sort(np.linalg.eigvalsh(h_d))
    return {"levels_eV": (e - e.mean()).tolist(), "tenDq_eV": float(e[3:].mean() - e[:3].mean()),
            "mean_eV": float(e.mean())}


__all__ = ["projected_wannier", "cluster_one_body", "cf_summary", "WannierModel", "ClusterOneBody", "mp_grid",
           "read_lattice", "natural_trials", "math"]


def d_density_matrix(wm: WannierModel, tm_atom: int, n_d_formal: float, kgrid=(8, 8, 8)) -> np.ndarray:
    """Per-spin density matrix of one TM site's d Wannier functions at the PBE filling of the
    Wannier block (all O-2p states + n_d_formal d electrons per TM site; nonmagnetic)."""
    ks = mp_grid(kgrid)
    Rs = list(wm.HR)
    Hk = np.einsum("kr,rij->kij", np.exp(2j * np.pi * ks @ np.array(Rs, float).T), np.stack([wm.HR[R] for R in Rs]))
    Hk = 0.5 * (Hk + Hk.conj().transpose(0, 2, 1))
    E, V = np.linalg.eigh(Hk)
    n_p = sum(1 for _, _, t, _ in wm.labels if t == "p")
    n_tm = sum(1 for _, _, t, _ in wm.labels if t == "d") // 5
    nst = (n_p + n_tm * n_d_formal / 2.0) * len(ks)
    e = np.sort(E.ravel())
    lo = int(np.floor(nst))
    mu = e[lo] if lo == nst else 0.5 * (e[lo - 1] + e[lo])
    occ = (mu > E).astype(float)
    d_idx = [i for i, (a, _, t, _) in enumerate(wm.labels) if a == tm_atom and t == "d"]
    rho = np.einsum("kin,kn,kjn->ij", V, occ, V.conj(), optimize=True) / len(ks)
    return rho[np.ix_(d_idx, d_idx)]


def two_site_one_body(wm: WannierModel, tm_atom: int, *, r_cut: float = 2.4, direction=(1.0, 0.0, 0.0)) -> dict:
    """20x20 one-body matrix over [d_A, L_A, d_B, L_B] for a 180-degree TM-O-TM pair.

    B is the TM image nearest to A along ``direction`` (Cartesian) at the shortest such distance
    (NiO: the next-nearest Ni, sharing one O).  L_A, L_B = polar ligand orbitals of each
    octahedron (as cluster_one_body), then jointly Loewdin-orthogonalised (they share the bridging
    O).  Returns the matrix plus the d labels of B in the common cubic axes."""
    d_idx = {}
    for i, (a, _, t, _) in enumerate(wm.labels):
        if t == "d":
            d_idx.setdefault(a, []).append(i)
    p_idx = [i for i, (_, _, t, _) in enumerate(wm.labels) if t == "p"]
    zero = np.zeros_like(wm.HR[(0, 0, 0)])
    rA = wm.positions[d_idx[tm_atom][0]]
    u = np.asarray(direction, float) / np.linalg.norm(direction)
    cand = []
    for a, idx in d_idx.items():
        for R in wm.HR:
            r = wm.positions[idx[0]] + np.array(R) @ wm.lattice - rA
            dist = np.linalg.norm(r)
            if dist > 0.1 and abs(r @ u - dist) < 1e-3:
                cand.append((round(dist, 4), a, R))
    dist_B, atom_B, RB = min(cand)
    rB = rA + dist_B * u
    sites = [(d_idx[tm_atom], (0, 0, 0), rA), (d_idx[atom_B], RB, rB)]
    o_atoms = sorted({wm.labels[i][0] for i in p_idx})
    lig = []
    for oa in o_atoms:
        oi = [i for i in p_idx if wm.labels[i][0] == oa]
        for R in wm.HR:
            pos = wm.positions[oi[0]] + np.array(R) @ wm.lattice
            if min(np.linalg.norm(pos - rA), np.linalg.norm(pos - rB)) < r_cut:
                lig += [(i, R) for i in oi]

    def hop(i, Ri, j, Rj):
        return wm.HR.get(tuple(np.subtract(Rj, Ri)), zero)[i, j]

    Hpp = np.array([[hop(i, Ri, j, Rj) for (j, Rj) in lig] for (i, Ri) in lig])
    shells, dd = [], []
    for didx, Rd, _ in sites:
        V = np.array([[hop(i, Rd, j, Rj) for (j, Rj) in lig] for i in didx])
        uu, s, wh = np.linalg.svd(V.conj().T, full_matrices=False)
        shells.append(uu @ wh)                                     # Nb x 5, polar
        dd.append((didx, Rd))
    L0 = np.hstack(shells)
    S = L0.conj().T @ L0
    e, U = np.linalg.eigh(S)
    L = L0 @ (U @ np.diag(e ** -0.5) @ U.conj().T)                 # joint Loewdin
    LA, LB = L[:, :5], L[:, 5:]
    blocks = {}
    (dA, RA), (dB, RBB) = dd
    Vd = {k: np.array([[hop(i, Rk, j, Rj) for (j, Rj) in lig] for i in di]) for k, (di, Rk) in zip("AB", dd, strict=True)}
    h = np.zeros((20, 20), complex)
    h[0:5, 0:5] = np.array([[hop(i, RA, j, RA) for j in dA] for i in dA])
    h[10:15, 10:15] = np.array([[hop(i, RBB, j, RBB) for j in dB] for i in dB])
    h[0:5, 10:15] = np.array([[hop(i, RA, j, RBB) for j in dB] for i in dA])
    h[10:15, 0:5] = h[0:5, 10:15].conj().T
    for (r0, Lx) in ((5, LA), (15, LB)):
        h[0:5, r0:r0 + 5] = Vd["A"] @ Lx
        h[10:15, r0:r0 + 5] = Vd["B"] @ Lx
        h[r0:r0 + 5, 0:5] = h[0:5, r0:r0 + 5].conj().T
        h[r0:r0 + 5, 10:15] = h[10:15, r0:r0 + 5].conj().T
        for (c0, Ly) in ((5, LA), (15, LB)):
            h[r0:r0 + 5, c0:c0 + 5] = Lx.conj().T @ Hpp @ Ly
    h = 0.5 * (h + h.conj().T)
    blocks.update(h1=h, dist_AB=dist_B, n_ligand_orbitals=len(lig), overlap_min_eig=float(e.min()))
    return blocks
