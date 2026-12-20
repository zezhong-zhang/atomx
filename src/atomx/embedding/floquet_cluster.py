"""Many-body Floquet clusters and Floquet Kramers-Heisenberg RIXS (SFC1).

System: a small correlated cluster (Fock space of spin-orbitals) driven by a
strong periodic pump  H(t) = sum_m H_m e^{-i m W t},  probed by a weak
x-ray photon in second order (Kramers-Heisenberg).

State: Floquet extended space |alpha, n> (cluster state alpha, Fourier
index n), quasi-energy matrix

    (H_F)_{n n'} = H_{n-n'} + n W delta_{n n'},

which generalizes ``driven.floquet_hamiltonian`` (single-photon harmonics
only) to arbitrary harmonics, as needed by the Peierls substitution
t -> t e^{i phi(t)}, phi = a sin(W t):

    e^{i a sin Wt} = sum_k J_k(a) e^{i k W t}         (Jacobi-Anger)

so the bond operator carries every harmonic m with weight J_m(a): the
non-perturbative (all orders in A) light-matter coupling of a lattice
electron. Truncating e^{i phi} at order N in a gives the Taylor-in-A
hierarchy compared in scripts/rixs_sfc1_floquet_exchange.py.

Floquet KH amplitude (CW pump, lab-static probe dipoles conserve n):

    A_nu = <<nu| D_out^+ G_I(w_in + eps_g) D_in |g>>,
    G_I(z) = (z - H_F^I + i Gamma/2)^{-1},
    energy loss  = eps_nu - eps_g  (replicas eps_nu + m W are separate
    eigenvectors of the truncated H_F and carry the pump sidebands).

Assumptions: CW pump (Floquet steady state); |g>> is the Floquet state
adiabatically connected to the undriven ground state; probe weak (second
order); core-hole decay as a constant width.
Excludes: finite pump pulses (embedding/td_driven.py), heating/
dissipation beyond the core-hole width, ionization (volkov*).
Oracle: tests/test_floquet_cluster.py — reduction to driven.floquet_
hamiltonian, Jacobi-Anger harmonics, quasi-energies from the one-period
propagator (no Fourier truncation), undriven KH limit, two-site exchange
4t^2/U and the closed-form driven singlet.
Units: eV with hbar = 1.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm
from scipy.special import jv

__all__ = [
    "fock_sector",
    "hop",
    "number",
    "floquet_matrix",
    "peierls_factor_harmonics",
    "floquet_states",
    "floquet_one_period_quasienergies",
    "floquet_kh_sticks",
    "HubbardDimerL3",
]


# ------------------------------------------------------------ Fock tools
def fock_sector(n_orb: int, n_part: int) -> list[int]:
    """All bitstrings with n_part set bits among n_orb (ordered)."""
    from itertools import combinations
    return [sum(1 << i for i in c) for c in combinations(range(n_orb), n_part)]


def _sign_below(s: int, i: int) -> int:
    return -1 if bin(s & ((1 << i) - 1)).count("1") % 2 else 1


def hop(rows: list[int], cols: list[int], i: int, j: int) -> np.ndarray:
    """Matrix of c_i^+ c_j from sector ``cols`` to sector ``rows``."""
    idx = {s: k for k, s in enumerate(rows)}
    M = np.zeros((len(rows), len(cols)))
    for k, s in enumerate(cols):
        if not (s >> j) & 1:
            continue
        g = _sign_below(s, j)
        s1 = s ^ (1 << j)
        if (s1 >> i) & 1:
            continue
        g *= _sign_below(s1, i)
        s2 = s1 | (1 << i)
        if s2 in idx:
            M[idx[s2], k] += g
    return M


def number(states: list[int], i: int) -> np.ndarray:
    return np.diag([float((s >> i) & 1) for s in states])


# ------------------------------------------------------------- Floquet
def floquet_matrix(harmonics: dict[int, np.ndarray], omega: float, n_range: tuple[int, int]):
    """Truncated quasi-energy matrix for H(t) = sum_m H_m e^{-i m W t}.

    Block (n, n') = H_{n-n'} + n W; Fourier index outer, cluster index inner
    (the layout of driven.floquet_hamiltonian). n_range is inclusive.
    Requires H_{-m} = H_m^+ (Hermitian H(t)).
    """
    n_min, n_max = n_range
    ns = np.arange(n_min, n_max + 1)
    d = next(iter(harmonics.values())).shape[0]
    for m, Hm in harmonics.items():
        Hmm = harmonics.get(-m)
        if Hmm is None or not np.allclose(Hmm, np.conj(Hm.T), atol=1e-12):
            raise ValueError(f"harmonics must satisfy H_-m = H_m^+ (m={m})")
    H = np.zeros((len(ns) * d, len(ns) * d), complex)
    for a, n in enumerate(ns):
        for b, n2 in enumerate(ns):
            Hm = harmonics.get(int(n - n2))
            if Hm is not None:
                H[a * d:(a + 1) * d, b * d:(b + 1) * d] += Hm
        H[a * d:(a + 1) * d, a * d:(a + 1) * d] += n * omega * np.eye(d)
    return ns, H


def peierls_factor_harmonics(a: float, order: int | None = None, m_max: int = 40):
    """Fourier coefficients c_m of f(t) = e^{i a sin Wt} = sum_m c_m e^{-i m W t}.

    order=None: exact (Jacobi-Anger, c_m = J_{-m}(a)).
    order=N:    f truncated to sum_{p<=N} (i a sin Wt)^p / p! (Taylor in A),
                Fourier-decomposed exactly by an FFT of a degree-N
                trigonometric polynomial (N < 2*m_max).
    Returns dict m -> c_m for |m| <= m_max.
    """
    if order is None:
        return {m: complex(jv(-m, a)) for m in range(-m_max, m_max + 1)}
    nt = 4 * m_max + 4
    tau = 2 * np.pi * np.arange(nt) / nt  # W t
    x = 1j * a * np.sin(tau)
    f = sum(x**p / math.factorial(p) for p in range(order + 1))
    # c_m = (1/T) int f e^{+i m W t} dt
    return {m: complex(np.mean(f * np.exp(1j * m * tau))) for m in range(-m_max, m_max + 1)}


def floquet_states(harmonics, omega, n_range):
    """Diagonalize H_F. Returns (ns, eps, U) with columns of U the states."""
    ns, H = floquet_matrix(harmonics, omega, n_range)
    eps, U = np.linalg.eigh(H)
    return ns, eps, U


def floquet_one_period_quasienergies(harmonics, omega, n_steps: int = 4000):
    """Quasi-energies in (-W/2, W/2] from the one-period propagator.

    Independent of Fourier truncation: U(T) = T exp(-i int_0^T H(t) dt) by
    exponential-midpoint steps (O(dt^2)), eps = -angle(eig U(T)) / T folded.
    """
    T = 2 * np.pi / omega
    dt = T / n_steps
    d = next(iter(harmonics.values())).shape[0]
    Uprop = np.eye(d, dtype=complex)
    for k in range(n_steps):
        t = (k + 0.5) * dt
        Ht = sum(Hm * np.exp(-1j * m * omega * t) for m, Hm in harmonics.items())
        Uprop = expm(-1j * Ht * dt) @ Uprop
    lam = np.linalg.eigvals(Uprop)
    eps = -np.angle(lam) / T
    return np.sort(eps)


def _connected_state(U, d, ns, ref_vec):
    """Index of the Floquet eigenvector with largest overlap on ref (n = 0)."""
    i0 = int(np.where(ns == 0)[0][0])
    ov = np.abs(ref_vec.conj() @ U[i0 * d:(i0 + 1) * d, :]) ** 2
    return int(np.argmax(ov))


def floquet_kh_sticks(Hg, HI, D_in, D_out, omega_in, Gamma, omega, n_range, ref_ground):
    """Floquet Kramers-Heisenberg sticks.

    Hg: harmonics of the ground/final manifold (same Fock sector).
    HI: harmonics of the core-hole intermediate manifold.
    D_in:  (dim_I, dim_g) absorption operator; D_out: (dim_I, dim_g) the
    emission dipole in the same orientation (emission uses D_out^+).
    ref_ground: undriven ground vector selecting the connected |g>>.

    Returns (loss, weight, eps_g): loss = eps_nu - eps_g for every final
    Floquet eigenvector, weight = |A_nu|^2.
    """
    ns, eps_f, Uf = floquet_states(Hg, omega, n_range)
    nb = len(ns)
    dg = Hg[0].shape[0]
    g = _connected_state(Uf, dg, ns, ref_ground)
    eps_g = eps_f[g]
    _, HF_I = floquet_matrix(HI, omega, n_range)
    Din = np.kron(np.eye(nb), D_in)
    Dout = np.kron(np.eye(nb), D_out)
    v = Din @ Uf[:, g]
    z = omega_in + eps_g
    x = np.linalg.solve((z + 0.5j * Gamma) * np.eye(HF_I.shape[0]) - HF_I, v)
    A = Uf.conj().T @ (Dout.conj().T @ x)
    return eps_f - eps_g, np.abs(A) ** 2, eps_g


# ------------------------------------------------- the two-site L3 model
@dataclass
class HubbardDimerL3:
    """Two-site, one-hole-per-site Hubbard model with Cu-like L3 core shells.

    Hole language: per site one d_{x2-y2} level (2 spin-orbitals) and a 2p
    core (6 spin-orbitals: m = -1,0,1 x spin); two holes in total.
    Ground/final manifold: both holes in d (Hubbard dimer, hopping t, U).
    Intermediate: one d hole promoted into the core of its own site (the
    x-ray absorption 2p -> 3d of an electron), core hole with spin-orbit
    -zeta l.s (hole sign: j = 3/2 lowest = L3), and core-hole / d-hole
    repulsion Uc on the same site. The pump enters as a Peierls phase on
    the d-d bond; core holes do not move.
    Probe: x-ray site phases e^{i k.R_j}; momentum transfer q enters as
    the phase difference ``q_d = q . (R_2 - R_1)``.
    """

    t: float = 0.4
    U: float = 4.0
    Uc: float = 3.0
    zeta: float = 13.0 / 1.5  # Cu 2p: L3-L2 = 1.5 zeta ~ 20 eV
    E_core: float = 0.0

    # orbital layout: site s (0,1): d -> 8 s + sigma ; core -> 8 s + 2 + (m+1)*2 + sigma
    @staticmethod
    def d(s, sigma):
        return 8 * s + sigma

    @staticmethod
    def c(s, m, sigma):
        return 8 * s + 2 + 2 * (m + 1) + sigma

    def sectors(self):
        all2 = fock_sector(16, 2)
        dmask = sum(1 << self.d(s, x) for s in (0, 1) for x in (0, 1))
        ground = [s for s in all2 if bin(s & dmask).count("1") == 2]
        inter = [s for s in all2 if bin(s & dmask).count("1") == 1]
        return ground, inter

    def _bond(self, states):
        """K = sum_sigma h^+_{d1 sigma} h_{d0 sigma} (hole hops 0 -> 1)."""
        return sum(hop(states, states, self.d(1, x), self.d(0, x)) for x in (0, 1))

    def _static(self, states, intermediate: bool):
        H = np.zeros((len(states), len(states)), complex)
        for s in (0, 1):
            H += self.U * number(states, self.d(s, 0)) @ number(states, self.d(s, 1))
        if intermediate:
            # core spin-orbit for holes: -zeta l.s ; l.s = lz sz + (l+ s- + l- s+)/2
            for s in (0, 1):
                for m in (-1, 0, 1):
                    for x in (0, 1):
                        sz = 0.5 if x == 0 else -0.5
                        H += -self.zeta * m * sz * number(states, self.c(s, m, x))
                    # l+ s-: (m, up) -> (m+1, down) amplitude sqrt(2 - m(m+1)) * 1
                    if m < 1:
                        amp = math.sqrt(2 - m * (m + 1))
                        T = hop(states, states, self.c(s, m + 1, 1), self.c(s, m, 0))
                        H += -self.zeta * 0.5 * amp * (T + T.T)
                nd = number(states, self.d(s, 0)) + number(states, self.d(s, 1))
                nc = sum(number(states, self.c(s, m, x)) for m in (-1, 0, 1) for x in (0, 1))
                H += self.Uc * nd @ nc + self.E_core * nc
        return H

    def time_parts(self):
        """(H0_ground, K_ground, H0_inter, K_inter) for real-time driving:
        H(t) = H0 - t (e^{i phi(t)} K + e^{-i phi(t)} K^+)."""
        ground, inter = self.sectors()
        return (self._static(ground, False), self._bond(ground),
                self._static(inter, True), self._bond(inter))

    def harmonics(self, a: float, omega: float, order: int | None = None, m_max: int = 40):
        """Ground and intermediate harmonics for phi(t) = a sin(W t).

        H(t) = -t (e^{i phi} K + e^{-i phi} K^+) + static:
        c_m from peierls_factor_harmonics; the K^+ coefficient of
        e^{-i m W t} is conj(c_{-m}).
        """
        ground, inter = self.sectors()
        c = peierls_factor_harmonics(a, order, m_max)
        out = []
        for states, is_I in ((ground, False), (inter, True)):
            K = self._bond(states)
            H0 = self._static(states, is_I)
            Hm = {}
            for m in range(-m_max, m_max + 1):
                M = -self.t * (c[m] * K + np.conj(c[-m]) * K.T)
                if m == 0:
                    M = M + H0
                if np.abs(M).max() > 1e-15 or m == 0:
                    Hm[m] = M
            # keep the set closed under m -> -m
            for m in list(Hm):
                if -m not in Hm:
                    Hm[-m] = np.conj(Hm[m].T)
            out.append(Hm)
        return out[0], out[1]

    def dipole(self, eps, site_phase=(1.0, 1.0)):
        """Absorption operator 2p(m) -> d_{x2-y2}: h^+_{core m} h_{d}, per site.

        Angular factor <d_{x2-y2}| eps.r^ |Y_1m> by quadrature (radial = 1).
        """
        ground, inter = self.sectors()
        ang = _x2y2_dipole_angular(np.asarray(eps, complex))
        D = np.zeros((len(inter), len(ground)), complex)
        for s in (0, 1):
            for m in (-1, 0, 1):
                if abs(ang[m]) < 1e-14:
                    continue
                for x in (0, 1):
                    # electron 2p -> d == hole d -> core
                    D += site_phase[s] * ang[m] * hop(inter, ground, self.c(s, m, x), self.d(s, x))
        return D

    def ground_vector(self):
        ground, _ = self.sectors()
        H, _ = self.harmonics(0.0, 1.0, None, 0)
        e, v = np.linalg.eigh(H[0])
        return e, v


def _x2y2_dipole_angular(eps):
    """{m: conj(<x2-y2| eps.r^ |1 m>)}-type angular factor (hole picture).

    Electron amplitude <d_x2y2| eps.r^ |Y_1m>; in hole language the same
    number multiplies h^+_core h_d (complex conjugation is immaterial for
    the real d orbital and is applied consistently to absorption).
    """
    from numpy.polynomial.legendre import leggauss
    from scipy.special import sph_harm_y
    xg, wg = leggauss(40)
    th = np.arccos(xg)
    ph = 2 * np.pi * np.arange(80) / 80
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    W = wg[:, None] * (2 * np.pi / 80)
    rhat = np.stack([np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH), np.cos(TH)])
    er = np.tensordot(eps, rhat, axes=1)
    dx2 = (sph_harm_y(2, 2, TH, PH) + sph_harm_y(2, -2, TH, PH)) / math.sqrt(2)
    return {m: complex(np.sum(W * np.conj(dx2) * er * sph_harm_y(1, m, TH, PH))) for m in (-1, 0, 1)}
