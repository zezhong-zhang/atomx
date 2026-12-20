"""K-edge pre-edge cluster with the full photon operator (MP2).

System: one transition-metal ion, shells 1s (core), 3d and 4p, in a cubic
(O_h) or tetrahedral (T_d) crystal field. T_d has no inversion centre, so the
odd-parity field term ~ xyz mixes 3d(t2) with 4p; O_h forbids it.

State: Fock sectors of 18 spin-orbitals (1s: 0-1, 3d: 2-11, 4p: 12-17,
index base + 2 (m + l) + sigma, complex spherical harmonics).
  ground/final   1s^2 (3d+4p)^N          with n_4p <= 1
  intermediate   1s^1 (3d+4p)^(N+1)      with n_4p <= 1
(the n_4p <= 1 truncation is declared; d^{N-1} p^2 is not retained).

Hamiltonian: one-body (orbital energies per sector, crystal field 10Dq,
T_d p-d mixing v, 3d spin-orbit zeta_d) + 3d-3d Coulomb (Slater F2, F4 with
Gaunt coefficients). Monopole and core-hole terms are constant within each
configuration and enter as the per-sector 4p-3d offset (delta_p) and the
1s-hole energy; p-d and s-d multipole exchange are excluded (4p diffuse,
1s spherical: s-d direct multipoles vanish, G^2_sd neglected).

Photon operator: the one-body amplitudes <b m|e^{ik.r} eps.p|1s> from
``retarded_photon`` (all orders, or any Taylor truncation). For a 1s core the
triangle rule makes 1s->3d pure E2 and 1s->4p pure E1 to ALL orders, so the
3d/4p split of the operator is exactly the E2/E1 channel split.

Kramers-Heisenberg RIXS  A_f = sum_n <f|T_out^+|n><n|T_in|g>/(w - (E_n-E_g) + i Gamma/2).

Oracle: tests/test_core_multipole_cluster.py — free-ion d^2 terms
(Condon-Shortley), d^1 crystal-field ordering O_h vs T_d, T_d mixing only
t2-p, time-reversal zero of the XAS E1-E2 cross term, O_h parity zero of
mixed E1/E2 RIXS amplitudes.
Units: eV for the Hamiltonian; photon amplitudes in atomic units (relative).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import combinations

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import sph_harm_y
from sympy.physics.wigner import gaunt

from atomx.embedding import retarded_photon as rp
from atomx.embedding.floquet_cluster import hop

__all__ = [
    "SHELL",
    "so_index",
    "KEdgeCluster",
    "photon_one_body",
    "kh_amplitudes",
    "d_coulomb_terms",
]

SHELL = {"s": (0, 0), "d": (2, 2), "p": (12, 1)}  # name -> (base index, l)
N_SO = 18


def so_index(shell: str, m: int, sigma: int) -> int:
    base, l = SHELL[shell]
    return base + 2 * (m + l) + sigma


# ----------------------------------------------------------- angular tools
_XG, _WG = leggauss(40)
_TH = np.arccos(_XG)
_PH = 2 * np.pi * np.arange(80) / 80
_T, _P = np.meshgrid(_TH, _PH, indexing="ij")
_W = _WG[:, None] * (2 * np.pi / 80)
_RHAT = np.stack([np.sin(_T) * np.cos(_P), np.sin(_T) * np.sin(_P), np.cos(_T)])


def _angular_matrix(l1, l2, f):
    """<l1 m1| f(r^) |l2 m2> by exact product quadrature."""
    M = np.zeros((2 * l1 + 1, 2 * l2 + 1), complex)
    for a, m1 in enumerate(range(-l1, l1 + 1)):
        y1 = np.conj(sph_harm_y(l1, m1, _T, _P))
        for b, m2 in enumerate(range(-l2, l2 + 1)):
            M[a, b] = np.sum(_W * y1 * f * sph_harm_y(l2, m2, _T, _P))
    return M


def _real_d():
    """Columns: complex-basis vectors of real d orbitals (z2, xz, yz, x2-y2, xy)."""
    s2 = 1 / math.sqrt(2)
    U = np.zeros((5, 5), complex)  # rows m=-2..2
    U[2, 0] = 1
    U[1, 1], U[3, 1] = s2, -s2          # xz = (Y_{2,-1} - Y_{21})/sqrt2
    U[1, 2], U[3, 2] = 1j * s2, 1j * s2  # yz = i(Y_{2,-1} + Y_{21})/sqrt2
    U[0, 3], U[4, 3] = s2, s2            # x2-y2
    U[0, 4], U[4, 4] = 1j * s2, -1j * s2  # xy = i(Y_{2,-2} - Y_{22})/sqrt2
    return U


@lru_cache(maxsize=None)
def _ck(l, k, m1, m2) -> float:
    """c^k(l m1, l m2) = sqrt(4pi/(2k+1)) int Y*_{l m1} Y_{k,m1-m2} Y_{l m2}."""
    q = m1 - m2
    if abs(q) > k:
        return 0.0
    return float(math.sqrt(4 * math.pi / (2 * k + 1)) * (-1) ** m1 * gaunt(l, k, l, -m1, q, m2))


def d_coulomb_terms(F2: float, F4: float):
    """{(i,j,k,l): <ij|v|kl>} for 3d spin-orbitals, H = 1/2 sum U c+i c+j c_l c_k."""
    terms = {}
    ms = range(-2, 3)
    for m1 in ms:
        for m2 in ms:
            for m3 in ms:
                m4 = m1 + m2 - m3
                if abs(m4) > 2:
                    continue
                u = sum(Fk * _ck(2, k, m1, m3) * _ck(2, k, m4, m2) for k, Fk in ((2, F2), (4, F4)))
                if abs(u) < 1e-14:
                    continue
                for s1 in (0, 1):
                    for s2 in (0, 1):
                        i, j = so_index("d", m1, s1), so_index("d", m2, s2)
                        k_, l_ = so_index("d", m3, s1), so_index("d", m4, s2)
                        if i == j or k_ == l_:
                            continue
                        terms[(i, j, k_, l_)] = u
    return terms


def _sgn(s, i):
    return -1 if bin(s & ((1 << i) - 1)).count("1") % 2 else 1


def two_body_matrix(states, terms):
    idx = {s: n for n, s in enumerate(states)}
    M = np.zeros((len(states), len(states)), complex)
    for col, s in enumerate(states):
        for (i, j, k, l), u in terms.items():
            if not ((s >> k) & 1 and (s >> l) & 1):
                continue
            g = _sgn(s, k)
            t = s ^ (1 << k)
            g *= _sgn(t, l)
            t ^= 1 << l
            if (t >> j) & 1:
                continue
            g *= _sgn(t, j)
            t |= 1 << j
            if (t >> i) & 1:
                continue
            g *= _sgn(t, i)
            t |= 1 << i
            row = idx.get(t)
            if row is not None:
                M[row, col] += 0.5 * u * g
    return M


def one_body_matrix(rows, cols, h):
    M = np.zeros((len(rows), len(cols)), complex)
    nz = np.argwhere(np.abs(h) > 1e-15)
    for i, j in nz:
        M += h[i, j] * hop(rows, cols, int(i), int(j))
    return M


# ------------------------------------------------------------ the cluster
@dataclass
class KEdgeCluster:
    """1s/3d/4p cluster. ``n_d`` is the 3d count of the ground configuration.

    tendq: E(t2) - E(e) in eV (O_h: negative, T_d: positive).
    v_pd:  T_d odd-parity mixing <d_xy|V|p_z> (eV); must be 0 for O_h.
    delta_p_ground / delta_p_core: E(4p) - E(3d) one-electron offset in the
    ground and core-hole sectors (monopole/core-hole terms absorbed).
    """

    n_d: int = 8
    F2: float = 9.8
    F4: float = 6.1
    zeta_d: float = 0.083
    tendq: float = 0.4
    v_pd: float = 0.0
    delta_p_ground: float = 8.0
    delta_p_core: float = 4.0
    symmetry: str = "Td"
    _cache: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        if self.symmetry == "Oh" and self.v_pd != 0.0:
            raise ValueError("O_h has inversion symmetry: v_pd must be 0")

    # one-body pieces in the 18x18 spin-orbital basis
    def _h_one(self, core_hole: bool):
        h = np.zeros((N_SO, N_SO), complex)
        dp = self.delta_p_core if core_hole else self.delta_p_ground
        for m in range(-1, 2):
            for s in (0, 1):
                h[so_index("p", m, s), so_index("p", m, s)] += dp
        # crystal field from the cubic harmonic x^4+y^4+z^4 (e/t2 splitting)
        V4 = _angular_matrix(2, 2, (_RHAT**4).sum(0))
        U = _real_d()
        e_r = np.real(np.diag(U.conj().T @ V4 @ U))  # z2, xz, yz, x2-y2, xy
        e_val, t_val = e_r[0], e_r[1]
        scale = self.tendq / (t_val - e_val)
        cf = scale * (V4 - np.mean([e_val] * 2 + [t_val] * 3) * np.eye(5))
        # T_d p-d mixing from xyz
        V3 = _angular_matrix(2, 1, _RHAT[0] * _RHAT[1] * _RHAT[2])
        pz = np.array([0, 1, 0], complex)  # complex basis m=-1,0,1: p_z = Y_10
        ref = abs((U[:, 4].conj() @ V3 @ pz))
        vpd = V3 * (self.v_pd / ref) if self.v_pd else np.zeros_like(V3)
        for a, m1 in enumerate(range(-2, 3)):
            for s in (0, 1):
                i = so_index("d", m1, s)
                for b, m2 in enumerate(range(-2, 3)):
                    h[i, so_index("d", m2, s)] += cf[a, b]
                for b, m2 in enumerate(range(-1, 2)):
                    j = so_index("p", m2, s)
                    h[i, j] += vpd[a, b]
                    h[j, i] += np.conj(vpd[a, b])
        # 3d spin-orbit zeta l.s
        for m in range(-2, 3):
            for s in (0, 1):
                h[so_index("d", m, s), so_index("d", m, s)] += self.zeta_d * m * (0.5 - s)
            if m < 2:
                amp = 0.5 * self.zeta_d * math.sqrt(6 - m * (m + 1))
                i, j = so_index("d", m + 1, 1), so_index("d", m, 0)  # l+ s-
                h[i, j] += amp
                h[j, i] += amp
        return h

    def sector(self, core_hole: bool):
        n_val = self.n_d + (1 if core_hole else 0)
        val = list(range(2, 18))
        pmask = sum(1 << i for i in range(12, 18))
        core = 0b01 if core_hole else 0b11
        out = []
        for c in combinations(val, n_val):
            s = sum(1 << i for i in c)
            if bin(s & pmask).count("1") <= 1:
                out.append(s | core)
        if core_hole:  # both 1s spin choices
            out += [(s & ~0b11) | 0b10 for s in out]
        return sorted(out)

    def hamiltonian(self, core_hole: bool):
        key = ("H", core_hole)
        if key not in self._cache:
            st = self.sector(core_hole)
            H = one_body_matrix(st, st, self._h_one(core_hole))
            H += two_body_matrix(st, d_coulomb_terms(self.F2, self.F4))
            H = 0.5 * (H + H.conj().T)
            self._cache[key] = (st, *np.linalg.eigh(H))
        return self._cache[key]

    def _transition_basis(self):
        """Eigenbasis matrices of c+_target c_1s for every (target, 1s) pair."""
        if "basis" not in self._cache:
            g, _, Vg = self.hamiltonian(False)
            i, _, Vi = self.hamiltonian(True)
            B = {}
            for tgt in range(2, N_SO):
                for c in (0, 1):
                    M = hop(i, g, tgt, c)
                    if np.any(M):
                        B[(tgt, c)] = Vi.conj().T @ M @ Vg
            self._cache["basis"] = B
        return self._cache["basis"]

    def transition(self, t_one: np.ndarray):
        """Many-body <I|T|G> (eigenbasis) for a one-body photon matrix t_one (18x18).

        The photon operator only promotes 1s electrons; its many-body matrix
        is the linear combination of cached c+_target c_1s eigenbasis blocks.
        """
        nz = np.argwhere(np.abs(t_one) > 0)
        if np.any(nz[:, 1] > 1) or np.any(nz[:, 0] < 2):
            raise ValueError("photon operator must map 1s (0,1) to 3d/4p (2..17)")
        B = self._transition_basis()
        out = None
        for a, b in nz:
            term = t_one[a, b] * B[(int(a), int(b))]
            out = term if out is None else out + term
        if out is None:
            _, Ei, _ = self.hamiltonian(True)
            _, Eg, _ = self.hamiltonian(False)
            out = np.zeros((len(Ei), len(Eg)), complex)
        return out

    def ground_manifold(self, window: float = 1e-7):
        _, Eg, _ = self.hamiltonian(False)
        return np.where(Eg - Eg[0] < window)[0]


def photon_one_body(orb_d, orb_p, orb_s, k_vec, eps, n_max: int = 3,
                    shells=("d", "p")):
    """One-body photon operators t[target, 1s] for each Taylor order and exact.

    Returns (t_exact, [t_n for n=0..n_max]); only ``shells`` targets are kept
    (``("d",)`` = pure E2 channel, ``("p",)`` = pure E1 channel for a 1s core).
    """
    t_ex = np.zeros((N_SO, N_SO), complex)
    t_n = [np.zeros((N_SO, N_SO), complex) for _ in range(n_max + 1)]
    table = {}
    for sh, orb in (("d", orb_d), ("p", orb_p)):
        if sh not in shells:
            continue
        k = float(np.linalg.norm(k_vec))
        table[sh] = rp.radial_table(orb, orb_s, k, n_max)
        for m in range(-orb.l, orb.l + 1):
            Me, Mn = rp.amplitude_orders(orb, m, orb_s, 0, k_vec, eps, n_max, table[sh])
            for s in (0, 1):
                i, j = so_index(sh, m, s), so_index("s", 0, s)
                t_ex[i, j] = Me
                for n in range(n_max + 1):
                    t_n[n][i, j] = Mn[n]
    return t_ex, t_n


def kh_amplitudes(cluster: KEdgeCluster, Tin: np.ndarray, Tout: np.ndarray,
                  omega_in: float, Gamma: float, g: int) -> np.ndarray:
    """A_f = sum_n conj(Tout[n,f]) Tin[n,g] / (w - (E_n - E_g) + i Gamma/2).

    Tin/Tout: eigenbasis transition matrices from :meth:`KEdgeCluster.transition`
    (rows intermediate, columns ground/final). omega_in is measured from the
    same zero as the eigenvalues (1s binding absorbed).
    """
    _, Eg, _ = cluster.hamiltonian(False)
    _, Ei, _ = cluster.hamiltonian(True)
    denom = omega_in - (Ei - Eg[g]) + 0.5j * Gamma
    return Tout.conj().T @ (Tin[:, g] / denom)
