"""Spin-orbit coupling of CAS states: Breit-Pauli SOMF operator and quasi-degenerate coupling.

Physics (atomic units, alpha = fine-structure constant)::

    H_SO = sum_pq sum_k W^k_pq  sum_{sigma tau} a+_{p sigma} (s_k)_{sigma tau} a_{q tau},   s = sigma / 2
    W^k  = i alpha^2/2 * C^T [ h1_k + J_k[D] - 3/2 (K_k[D] + K'_k[D]) ] C

``h1_k`` is the one-electron term <mu| (grad V_nuc) x p |nu> (PySCF ``int1e_pnucxp``) and
``J``/``K``/``K'`` contract the two-electron spin-same-orbit integrals (``int2e_p1vxp1``) with
the spin-averaged mean-field density D: the spin-orbit mean-field (SOMF) operator of Hess,
Marian, Wahlgren and Gropen, which includes spin-same-orbit and spin-other-orbit (Breit) terms.
Sign and normalisation were anchored on a one-electron hydrogenic ion: the fitted zeta_3d equals
alpha^2 Z^4 / 810 to 1e-5 relative.

Quasi-degenerate coupling: the Hamiltonian over all M_S components of the spin-free states is
``diag(E_I) + <I M|H_SO|J M'>``.  E_I may be CASCI or a perturbatively corrected (NEVPT2)
energy; the off-diagonal coupling is always evaluated with the CASCI vectors.  M_S components
are generated with S- from the M_S = S vector, so relative phases are those of the spin algebra.
When every state of the CAS is included this is exactly SO-CI in the CAS (checked against a
determinant SO-CI in tests/test_spin_orbit.py).

Approximations, declared at the consumer: Breit-Pauli operator (with scalar-relativistic X2C
orbitals there is a picture-change error, small for valence 3d); optional one-centre restriction
of the two-electron SOMF term to one atom; external point charges do not enter h1_k.

The one-electron picture-change correction under X2C (:func:`so_h1_x2c`): the full 2-component
X2C-1e Hamiltonian of PySCF's SpinOrbitalX2CHelper already folds the spin-dependent part of
sigma.p V sigma.p through the exact-decoupling matrix, so its alpha-beta and alpha-alpha blocks
ARE the Dirac-Pauli one-electron SO operator with picture change; the scalar part agrees with
the spin-free X2C hcore by construction.  The two-electron SOMF term keeps the Breit-Pauli form
(no two-electron picture change; no AMFI in PySCF - the residual is second order for valence 3d).
ECP centres (scalar LANL2DZ TIPs) contribute no SO term; the decoupling runs on the ECP-stripped
copy of the Mole (same AO basis, basis-free ECP centres carry no functions).
"""
from __future__ import annotations

import numpy as np

ALPHA = 1.0 / 137.035999084


def so_h1_x2c(mol) -> np.ndarray:
    """One-electron SO matrices with the X2C picture-change fold, (3, nao, nao).

    Real antisymmetric, in the same units as ``int1e_pnucxp``: the physical
    operator is ``1j * ALPHA**2/2 * m`` (identical convention to the
    ``h1`` branch of :func:`somf_ao`, so the fold's 1/c^2 is *not* reapplied).

    The 2-component hcore expands as ``H = hs I + hx sx + hy sy + hz sz`` with the
    full Pauli matrices (eigenvalues +/-1), while the ``int1e_pnucxp`` convention
    pairs the spatial matrices with spin-1/2 operators ``s = sigma/2``; the
    hydrogenic 3d zeta anchor (X2C/Dirac - 1 = 0.000 at Z = 2..28) requires the
    returned matrices to be doubled so that ``1j * ALPHA**2/2 * m`` reproduces the
    same matrix elements as the Breit-Pauli operator.

    PySCF's SpinOrbitalX2CHelper refuses ECP molecules; ECP centres are stripped
    for the decoupling (they carry no basis functions after the tight-s removal,
    so the AO space is unchanged; their scalar ECP contribution stays in the
    scalar hcore, which is built separately by the same ghost trick).
    """
    from pyscf.x2c import x2c as x2c_mod

    if mol.has_ecp():
        ghost = mol.copy()
        ghost.ecp = {}
        ghost.build(False, False)
        # build() only repopulates _ecp when self.ecp is non-empty; the copied
        # _ecpbas array survives, and has_ecp() checks _ecpbas, so clear it explicitly.
        ghost._ecpbas = ghost._ecpbas[:0]
        if ghost.has_ecp() or ghost.nao != mol.nao or not np.allclose(ghost.intor("int1e_ovlp"), mol.intor("int1e_ovlp"), atol=1e-12):
            raise ValueError("ECP-stripped copy does not reproduce the AO basis")
    else:
        ghost = mol
    h1 = np.asarray(x2c_mod.SpinOrbitalX2CHelper(ghost).get_hcore(ghost))
    n = ghost.nao
    if h1.shape != (2 * n, 2 * n):
        raise ValueError(f"unexpected 2-component hcore shape {h1.shape}")
    a, b = h1[:n, :n], h1[:n, n:]
    c, d = h1[n:, :n], h1[n:, n:]
    # h1 = hs I + hx sx + hy sy + hz sz  ->  hz = (a-d)/2, hx = (b+c)/2, hy = i(b-c)/2
    m = np.array([-0.5j * (b + c), 0.5 * (b - c), -0.5j * (a - d)]).real
    asym = abs(m + m.transpose(0, 2, 1)).max()
    if asym > 1e-6 * max(1e-300, abs(m).max()):
        raise ValueError(f"extracted X2C spin-orbit matrices are not antisymmetric ({asym:.2e})")
    # factor 2: full-Pauli expansion vs the spin-1/2 convention shared with
    # int1e_pnucxp (anchored on the hydrogenic 3d zeta, see docstring).
    return 2.0 * m / (ALPHA ** 2 / 2.0)


def somf_ao(mol, dm, *, one_center_atom: int | None = None, h1: np.ndarray | None = None) -> np.ndarray:
    """Real antisymmetric SOMF matrices M[k] (3, nao, nao) in the AO basis.

    ``dm`` is the spin-summed mean-field density.  With ``one_center_atom`` the two-electron
    part is evaluated on that atom's basis functions only (atomic mean-field type; the AO block
    of the other atoms gets the one-electron term only).  ``h1`` overrides the one-electron
    term (e.g. :func:`so_h1_x2c` for the X2C picture-change fold); by default the bare
    Breit-Pauli ``int1e_pnucxp`` is used.  Both are in the same units: the physical operator
    is ``1j * ALPHA**2/2 * M[k]``."""
    from pyscf import gto
    from pyscf.scf import jk

    if h1 is None:
        h1 = mol.intor("int1e_pnucxp", comp=3)
    if one_center_atom is None:
        sub, idx = mol, np.arange(mol.nao)
    else:
        lo, hi = mol.aoslice_by_atom()[one_center_atom][2:]
        idx = np.arange(lo, hi)
        sub = gto.Mole()
        sub.atom = [mol._atom[one_center_atom]]
        sub.basis = {mol._atom[one_center_atom][0]: mol._basis[mol._atom[one_center_atom][0]]}
        sub.unit = "Bohr"
        sub.charge = 0
        sub.spin = None
        sub.cart = mol.cart
        sub.verbose = 0
        sub.build(spin=sub.nelectron % 2)
        if sub.nao != len(idx):
            raise ValueError("one-centre sub-molecule does not reproduce the atom's AO block")
    d = np.asarray(dm)[np.ix_(idx, idx)]
    vj, vk, vk2 = jk.get_jk(sub, [d, d, d], ["ijkl,kl->ij", "ijkl,jk->il", "ijkl,li->kj"],
                            intor="int2e_p1vxp1", comp=3, aosym="s1")
    m = h1.copy()
    m[np.ix_(np.arange(3), idx, idx)] += vj - 1.5 * (vk + vk2)
    return m


def active_so_integrals(m_ao: np.ndarray, c_act: np.ndarray) -> np.ndarray:
    """Hermitian orbital SO vector W[k] (3, n, n) in the active orbitals."""
    return np.array([1j * (ALPHA ** 2 / 2.0) * (c_act.T @ m @ c_act) for m in m_ao])


def zeta_from_w(w: np.ndarray, c_act: np.ndarray, mol) -> tuple[float, float]:
    """Effective one-shell zeta (Hartree) and relative residual of W = zeta * L (orbitals of one l)."""
    lvec = mol.intor("int1e_cg_irxp", comp=3)
    lact = np.array([-1j * (c_act.T @ x @ c_act) for x in lvec])     # orbital angular momentum
    z = float(np.real(np.vdot(lact, w)) / np.real(np.vdot(lact, lact)))
    return z, float(np.abs(w - z * lact).max() / max(np.abs(w).max(), 1e-300))


# --- determinant-space operators -------------------------------------------------------------

def _lower(ci, norb, nelec):
    """S- |ci> = sum_p b+_p a_p |ci>; returns (vector, new nelec)."""
    from pyscf.fci import addons

    na, nb = nelec
    out = None
    for p in range(norb):
        t = addons.cre_b(addons.des_a(ci, norb, (na, nb), p), norb, (na - 1, nb), p)
        out = t if out is None else out + t
    return out, (na - 1, nb + 1)


def spin_components(ci, norb: int, nelec, two_s: int) -> list[tuple[int, tuple[int, int], np.ndarray]]:
    """All M_S components (two_m, nelec, vector) of a spin eigenfunction given at M_S = S."""
    if nelec[0] - nelec[1] != two_s:
        raise ValueError("vector must be the M_S = S component")
    comps = [(two_s, tuple(nelec), np.asarray(ci))]
    v, ne = np.asarray(ci), tuple(nelec)
    s = two_s / 2.0
    for two_m in range(two_s, -two_s, -2):
        m = two_m / 2.0
        v, ne = _lower(v, norb, ne)
        v = v / np.sqrt(s * (s + 1) - m * (m - 1))
        comps.append((two_m - 2, ne, v))
    return comps


def so_matrix(components: list[tuple[int, tuple[int, int], np.ndarray]], w: np.ndarray, norb: int) -> np.ndarray:
    """<A|H_SO|B> over the given determinant-space vectors (real CI coefficients).

    For each ket and annihilated spin-orbital q the (N-1)-electron vector is formed once; all
    creation operators then act on it and the overlaps with every bra of the target sector are
    one matrix product.  Only exactly zero coefficients are skipped."""
    from pyscf.fci import addons

    coef = {(0, 0): w[2] / 2, (1, 1): -w[2] / 2, (0, 1): (w[0] - 1j * w[1]) / 2, (1, 0): (w[0] + 1j * w[1]) / 2}
    des = (addons.des_a, addons.des_b)
    cre = (addons.cre_a, addons.cre_b)
    n = len(components)
    by_sector: dict[tuple[int, int], list[int]] = {}
    for a, (_, ne, _) in enumerate(components):
        by_sector.setdefault(ne, []).append(a)
    bras = {ne: np.array([components[a][2].ravel() for a in ids]) for ne, ids in by_sector.items()}
    h = np.zeros((n, n), complex)
    for b, (_, (na, nb), vb) in enumerate(components):
        for sq in (0, 1):
            ne1 = (na - 1, nb) if sq == 0 else (na, nb - 1)
            for q in range(norb):
                t = des[sq](vb, norb, (na, nb), q)
                for sp in (0, 1):
                    ne2 = (ne1[0] + 1, ne1[1]) if sp == 0 else (ne1[0], ne1[1] + 1)
                    col = coef[(sp, sq)][:, q]
                    ps = np.flatnonzero(col)
                    if ne2 not in bras or ps.size == 0:
                        continue
                    u = np.array([cre[sp](t, norb, ne1, p).ravel() for p in ps])
                    h[by_sector[ne2], b] += (bras[ne2] @ u.T) @ col[ps]
    return h


def quasi_degenerate(states: list[dict], w: np.ndarray, norb: int, *, energy_keys: tuple[str, ...] = ("energy_Ha",),
                     group_tol_eV: float = 1e-4) -> dict:
    """Diagonalise diag(E) + H_SO over all M_S components of ``states``, once per energy key.

    Each state: ``{"label", "two_s", "nelec" (at M_S = S), "ci", <energy keys> (Hartree)}``.
    The coupling block is computed once and shared by every diagonal.  With one key the result
    is that key's spectrum; with several it is a dict keyed by energy key."""
    hartree_ev = 27.211386245988
    comps, owner = [], []
    for i, st in enumerate(states):
        for c in spin_components(st["ci"], norb, st["nelec"], st["two_s"]):
            comps.append(c)
            owner.append(i)
    hso = so_matrix(comps, w, norb)
    herm = float(np.abs(hso - hso.conj().T).max())
    hso = 0.5 * (hso + hso.conj().T)
    owner = np.asarray(owner)
    out = {}
    for key in energy_keys:
        e, v = np.linalg.eigh(hso + np.diag([states[i][key] for i in owner]))
        rel = (e - e[0]) * hartree_ev
        weights = np.array([[float(np.sum(np.abs(v[owner == i, k]) ** 2)) for i in range(len(states))]
                            for k in range(len(e))])
        levels = []
        order = np.argsort(rel)
        groups: list[list[int]] = []
        for k in order:
            if groups and rel[k] - rel[groups[-1][-1]] < group_tol_eV:
                groups[-1].append(int(k))
            else:
                groups.append([int(k)])
        for g in groups:
            wsum = weights[g].sum(axis=0) / len(g)
            top = np.argsort(-wsum)[:4]
            levels.append({"energy_eV": float(rel[g].mean()), "degeneracy": len(g), "spread_eV": float(np.ptp(rel[g])),
                           "composition": {states[i]["label"]: round(float(wsum[i]), 4) for i in top if wsum[i] > 1e-3}})
        out[key] = {"levels": levels, "energies_eV": rel.tolist(), "n_components": len(comps),
                    "hso_hermiticity_error_Ha": herm, "e_ground_Ha": float(e[0])}
    return out[energy_keys[0]] if len(energy_keys) == 1 else out
