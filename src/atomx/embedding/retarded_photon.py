"""Full one-photon operator e^{ik.r} (eps.p) and its Taylor truncations (MP1).

System: one electron in a common local central potential V(r); orbitals
``R_nl(r) Y_lm`` are exact eigenstates of the same H0 = p^2/2 + V.
Operator: the absorption part of the minimal-coupling term (atomic units,
electron charge -1, Coulomb gauge),

    T(k, eps) = e^{i k.r} (eps . p),     p = -i grad,   eps . k = 0,

so ``e^{ik.r}`` and ``eps.p`` commute and no ordering choice is made.

Exact evaluation (all orders in k r) uses two textbook identities only:

* gradient formula, with vector spherical harmonics
  ``Y^m_{l,L} = sum_q <L m-q 1 q|l m> Y_{L,m-q} e_q``::

      grad(R Y_lm) = -sqrt((l+1)/(2l+1)) (R' - l R/r)     Y^m_{l,l+1}
                     +sqrt(l/(2l+1))     (R' + (l+1) R/r) Y^m_{l,l-1}

* plane-wave expansion
  ``e^{ik.r} = 4 pi sum_LM i^L j_L(kr) Y*_LM(k^) Y_LM(r^)``,

so ``<b|T|a> = sum (Gaunt) x int R_b j_L(kr) f_{l'}(r) r^2 dr``.

Taylor order n of the amplitude collects the terms ``(kr)^{L+2s}`` of the
series ``j_L(x) = sum_s (-1)^s x^{L+2s} / (2^s s! (2L+2s+1)!!)`` with
``L + 2s = n``; this is exactly the order-n term of ``sum_n (ik.r)^n/n!``.
Order 0 is E1 (velocity form), order 1 is E2 + M1, order 2 is
E3 + M2 + the E1 retardation correction.

Two truncation conventions are reported because the literature shows they
differ physically (Lestrange, Egidi, Li, JCP 143, 234103 (2015); List et
al., JCP 152, 184110 (2020)):

* amplitude truncation  |sum_{n<=N} M_n|^2  (always >= 0);
* intensity truncation  sum_{n+n' <= 2 n0 + N} M_n M_n'^*  (the
  order-consistent, origin-independent expansion; may become negative).

Assumptions: non-relativistic, one-electron, common local potential, no
spin (spin is a spectator of T). Excludes: Dirac/Breit corrections (the
relativistic finite-frequency kernels live in
``properties/transitions/multipole.py``), many-body mixing (callers build
many-body operators from these one-body amplitudes).
Oracle: tests/test_retarded_photon.py — hydrogenic energies, E1 length =
velocity (exact eigenstates), and a brute-force 3D quadrature of
<b|e^{ik.r} eps.grad|a> that uses neither the gradient formula, Gaunt
coefficients nor Bessel functions.
Units: atomic units (k in 1/a0, energies Hartree); photon energies eV at
the public helpers.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh
from scipy.special import sph_harm_y, spherical_jn
from sympy import S
from sympy.physics.quantum.cg import CG
from sympy.physics.wigner import gaunt

from atomx.constants import HARTREE_EV, SPEED_OF_LIGHT

__all__ = [
    "RadialGrid",
    "CentralOrbital",
    "log_grid",
    "solve_central",
    "photon_wavenumber_au",
    "amplitude_orders",
    "radial_table",
    "multipole_amplitudes",
    "multipole_line_strengths",
    "line_strength_orders",
    "truncated_strengths",
]


# ------------------------------------------------------------------ grid
@dataclass(frozen=True)
class RadialGrid:
    """Uniform grid in x = ln r; quadrature weight of f(r) dr is f r h."""

    x: np.ndarray
    r: np.ndarray
    h: float

    def integrate(self, f: np.ndarray) -> complex:
        # trapezoid in x; integrands vanish at both ends (bound states)
        return np.sum(f * self.r) * self.h


def log_grid(r_min: float = 1e-6, r_max: float = 80.0, n: int = 8000) -> RadialGrid:
    x = np.linspace(math.log(r_min), math.log(r_max), n)
    return RadialGrid(x=x, r=np.exp(x), h=float(x[1] - x[0]))


@dataclass(frozen=True)
class CentralOrbital:
    """Bound orbital R_nl of a central potential on a RadialGrid."""

    n: int
    l: int
    energy: float          # Hartree
    R: np.ndarray          # radial function R(r), int R^2 r^2 dr = 1
    dR: np.ndarray         # dR/dr
    grid: RadialGrid


def solve_central(V: np.ndarray, grid: RadialGrid, l: int, n_states: int):
    """Lowest ``n_states`` bound orbitals of angular momentum ``l``.

    With u = r R = r^{1/2} v(x), the radial equation becomes the symmetric
    generalized problem  -1/2 (v'' - v/4) + r^2 W v = E r^2 v,
    W = V + l(l+1)/(2 r^2); scaling w = r v gives a symmetric tridiagonal
    matrix (second-order central differences, Dirichlet ends).
    """
    r, h = grid.r, grid.h
    W = V + l * (l + 1) / (2.0 * r**2)
    # A v = E B v with A = -1/2 D2 + 1/8 + r^2 W (well scaled), B = diag(r^2).
    # Shift-invert below the hydrogenic bound of the deepest state: the
    # B^{-1/2} A B^{-1/2} form spans ~1e19 in scale and bisection loses
    # absolute accuracy there.
    n = len(r)
    A = sparse.diags([np.full(n - 1, -0.5 / h**2), 1.0 / h**2 + 0.125 + r**2 * W,
                      np.full(n - 1, -0.5 / h**2)], [-1, 0, 1], format="csc")
    B = sparse.diags(r**2, 0, format="csc")
    z_eff = float(np.max(-V * r))
    sigma = -1.05 * z_eff**2 / (2.0 * (l + 1) ** 2) - 1e-3
    E, vecs = eigsh(A, k=n_states, M=B, sigma=sigma, which="LM")
    order = np.argsort(E)
    E, vecs = E[order], vecs[:, order]
    out = []
    for k in range(n_states):
        v = vecs[:, k]
        u = np.sqrt(r) * v
        norm = math.sqrt(np.sum(u**2 * r) * h)
        u = u / norm
        R = u / r
        # sign: positive slope of u at the origin side
        i0 = int(np.argmax(np.abs(u) > 1e-8 * np.abs(u).max()))
        if u[i0 + 5] < 0:
            R = -R
        dR = np.gradient(R, grid.x) / r
        out.append(CentralOrbital(n=l + 1 + k, l=l, energy=float(E[k]), R=R, dR=dR, grid=grid))
    return out


def photon_wavenumber_au(photon_energy_eV: float) -> float:
    """k = omega / c in 1/a0 for a photon of the given energy."""
    return (photon_energy_eV / HARTREE_EV) / SPEED_OF_LIGHT


# --------------------------------------------------------------- angular
@lru_cache(maxsize=None)
def _cg(j1, m1, j2, m2, j, m) -> float:
    return float(CG(S(j1), S(m1), S(j2), S(m2), S(j), S(m)).doit())


@lru_cache(maxsize=None)
def _gaunt_conj(lb, mb, L, M, lp, mp) -> float:
    """int Y*_{lb mb} Y_{LM} Y_{lp mp} dOmega."""
    if mb != M + mp:
        return 0.0
    return float((-1) ** mb * gaunt(lb, L, lp, -mb, M, mp))


_E_SPH = {  # spherical basis vectors e_q (covariant), Cartesian components
    +1: -np.array([1.0, 1.0j, 0.0]) / math.sqrt(2.0),
    0: np.array([0.0, 0.0, 1.0], complex),
    -1: np.array([1.0, -1.0j, 0.0]) / math.sqrt(2.0),
}


def _gradient_terms(orb: CentralOrbital, m: int):
    """grad(R Y_lm) = sum_q e_q sum_(l') c(l',q) f_l'(r) Y_{l', m-q}."""
    l, R, dR, r = orb.l, orb.R, orb.dR, orb.grid.r
    terms = []
    f_up = dR - l * R / r
    f_dn = dR + (l + 1) * R / r
    for q in (-1, 0, 1):
        mq = m - q
        if abs(mq) <= l + 1:
            c = -math.sqrt((l + 1) / (2 * l + 1)) * _cg(l + 1, mq, 1, q, l, m)
            if c != 0.0:
                terms.append((q, l + 1, mq, c, f_up))
        if l >= 1 and abs(mq) <= l - 1:
            c = math.sqrt(l / (2 * l + 1)) * _cg(l - 1, mq, 1, q, l, m)
            if c != 0.0:
                terms.append((q, l - 1, mq, c, f_dn))
    return terms


def _jl_order_term(L: int, s: int, x: np.ndarray) -> np.ndarray:
    """(-1)^s x^{L+2s} / (2^s s! (2L+2s+1)!!): the s-th term of j_L(x)."""
    dfac = 1.0
    for v in range(2 * L + 2 * s + 1, 0, -2):
        dfac *= v
    return (-1) ** s * x ** (L + 2 * s) / (2**s * math.factorial(s) * dfac)


# ------------------------------------------------------------- amplitude
def radial_table(b: CentralOrbital, a: CentralOrbital, k: float, n_max: int):
    """m-independent radial integrals int R_b f_l'(r) {j_L(kr), series terms} r^2 dr.

    Returns dict (l', L) -> (I_exact, [I_s for L+2s <= n_max]).
    """
    grid = b.grid
    x = k * grid.r
    la = a.l
    f = {la + 1: a.dR - la * a.R / grid.r}
    if la >= 1:
        f[la - 1] = a.dR + (la + 1) * a.R / grid.r
    table = {}
    for lp, fl in f.items():
        g = b.R * fl * grid.r**2
        # Drop the round-off tail of the overlap (|g| < 1e-15 max|g|). The
        # exact j_L is bounded and indifferent to it, but the Taylor terms
        # (kr)^{L+2s} grow without bound on the far grid and would amplify
        # eigen-solver noise into spurious high-order "physics". Exact and
        # truncated integrals share the same windowed integrand.
        g = np.where(np.abs(g) > 1e-15 * np.abs(g).max(), g, 0.0)
        for L in range(abs(b.l - lp), b.l + lp + 1):
            if (b.l + L + lp) % 2:
                continue
            Is = [grid.integrate(g * _jl_order_term(L, s, x))
                  for s in range(0, max(0, (n_max - L) // 2 + 1)) if L + 2 * s <= n_max]
            table[(lp, L)] = (grid.integrate(g * spherical_jn(L, x)), Is)
    return table


def amplitude_orders(b: CentralOrbital, mb: int, a: CentralOrbital, ma: int,
                     k_vec, eps, n_max: int = 4, table=None):
    """Exact <b mb| e^{ik.r} eps.p |a ma> and its Taylor pieces M_0..M_nmax.

    Returns ``(M_exact, M_n)`` with ``M_n[n]`` the k^n piece. ``eps`` must be
    transverse (eps . k = 0); the sum of all M_n converges to M_exact.
    ``table`` (from :func:`radial_table` with the same b, a, |k|, n_max) may
    be passed to reuse the m-independent radial integrals.
    """
    k_vec = np.asarray(k_vec, float)
    eps = np.asarray(eps, complex)
    k = float(np.linalg.norm(k_vec))
    if k > 0 and abs(np.dot(eps, k_vec)) > 1e-12 * k:
        raise ValueError("polarization must be transverse: eps . k = 0")
    if k > 0:
        kh = k_vec / k
        th, ph = math.acos(max(-1.0, min(1.0, kh[2]))), math.atan2(kh[1], kh[0])
    else:
        th = ph = 0.0
    if table is None:
        table = radial_table(b, a, k, n_max)
    M_exact = 0.0j
    M_n = np.zeros(n_max + 1, complex)
    for q, lp, mp, c, _ in _gradient_terms(a, ma):
        eq = complex(np.dot(eps, _E_SPH[q]))
        if eq == 0:
            continue
        base = -1j * eq * c  # p = -i grad
        for L in range(abs(b.l - lp), b.l + lp + 1):
            if (b.l + L + lp) % 2:
                continue
            M = mb - mp
            if abs(M) > L:
                continue
            ang = _gaunt_conj(b.l, mb, L, M, lp, mp)
            if ang == 0.0:
                continue
            pref = base * 4 * math.pi * (1j**L) * np.conj(sph_harm_y(L, M, th, ph)) * ang
            I_ex, Is = table[(lp, L)]
            M_exact += pref * I_ex
            for s, I in enumerate(Is):
                M_n[L + 2 * s] += pref * I
    return complex(M_exact), M_n


def _scalar_piece(b, mb, a, ma, L, M2, qq, table):
    """<b| j_L(kr) Y_{L M2}(r^) (e_qq . p) |a>: exact and series terms (by s).

    e_qq . grad psi = (-1)^q [grad psi]^q with q = -qq (e_q . e_q' = (-1)^q d_{q,-q'}).
    """
    ex, ser = 0.0j, None
    for q, lp, mp, c, _ in _gradient_terms(a, ma):
        if q != -qq or (lp, L) not in table:
            continue
        ang = _gaunt_conj(b.l, mb, L, M2, lp, mp)
        if ang == 0.0:
            continue
        w = -1j * (-1) ** q * c * ang
        I_ex, Is = table[(lp, L)]
        ex += w * I_ex
        arr = w * np.asarray(Is, complex)
        ser = arr if ser is None else ser + arr
    return ex, ser


def multipole_amplitudes(b: CentralOrbital, mb: int, a: CentralOrbital, ma: int,
                         k_vec, eps, n_max: int = 6, table=None):
    """Split <b mb| e^{ik.r} eps.p |a ma> into electric/magnetic multipoles.

    Recoupling  eps Y_LM = sum_j <L M 1 q'|j M+q'> eps^{q'} Y^{M+q'}_{j,L}
    (vector spherical harmonics, eps^{q'} = e_{q'}^* . eps) sorts the
    plane-wave field by total photon angular momentum j = lambda:

        M_lambda  <-  (j = lambda, L = lambda)        parity (-1)^{lambda+1}
        E_lambda  <-  (j = lambda, L = lambda -+ 1)   parity (-1)^lambda
        (j = 0, L = 1) is the longitudinal monopole; it vanishes for eps.k = 0.

    The L = lambda+1 part of E_lambda is its retardation correction (e.g.
    the k^2 term of E1). Each multipole is returned exactly and as its
    k-power pieces: ``{("E", lam): (exact, pieces[n])}``, n = 0..n_max;
    E_lambda starts at k^{lambda-1} (L = lambda-1), M_lambda at k^lambda
    (L = lambda), so Taylor order n holds E_{n+1} and M_n.
    """
    k_vec = np.asarray(k_vec, float)
    eps = np.asarray(eps, complex)
    k = float(np.linalg.norm(k_vec))
    if k > 0 and abs(np.dot(eps, k_vec)) > 1e-12 * k:
        raise ValueError("polarization must be transverse: eps . k = 0")
    kh = k_vec / k if k > 0 else np.array([0, 0, 1.0])
    th, ph = math.acos(max(-1.0, min(1.0, kh[2]))), math.atan2(kh[1], kh[0])
    if table is None:
        table = radial_table(b, a, k, n_max)
    out = {}
    Ls = sorted({L for (_, L) in table})
    for L in Ls:
        for M in range(-L, L + 1):
            yk = np.conj(sph_harm_y(L, M, th, ph))
            if abs(yk) < 1e-15:
                continue
            pref = 4 * math.pi * (1j**L) * yk
            for qp in (-1, 0, 1):
                ep = complex(np.dot(np.conj(_E_SPH[qp]), eps))
                if ep == 0:
                    continue
                mu = M + qp
                for j in range(abs(L - 1), L + 2):
                    if abs(mu) > j:
                        continue
                    c1 = _cg(L, M, 1, qp, j, mu)
                    if c1 == 0.0:
                        continue
                    kind = ("M", j) if j == L else ("E", j)
                    for qq in (-1, 0, 1):
                        M2 = mu - qq
                        if abs(M2) > L:
                            continue
                        c2 = _cg(L, M2, 1, qq, j, mu)
                        if c2 == 0.0:
                            continue
                        ex, ser = _scalar_piece(b, mb, a, ma, L, M2, qq, table)
                        if ser is None:
                            continue
                        w = pref * ep * c1 * c2
                        tot, pieces = out.get(kind, (0.0j, np.zeros(n_max + 1, complex)))
                        for s_, v in enumerate(ser):
                            pieces[L + 2 * s_] += w * v
                        out[kind] = (tot + w * ex, pieces)
    return out


def multipole_line_strengths(b: CentralOrbital, a: CentralOrbital, k: float, n_max: int = 6):
    """Rotation-invariant strength of every E_lambda / M_lambda channel.

    Summed over m_a, m_b and two transverse polarizations (k along z).
    Different (j, type) channels do not interfere in this sum (3j
    orthogonality), so sum_channels S == S_exact. Returns
    ``{kind: (S_exact_channel, S_leading_channel)}`` where the leading value
    keeps only the lowest k-power piece of that channel's amplitude
    (k^{lambda-1} for E_lambda, k^lambda for M_lambda).
    """
    k_vec = np.array([0.0, 0.0, k])
    table = radial_table(b, a, k, n_max)
    res = {}
    for eps in (np.array([1.0, 0, 0]), np.array([0, 1.0, 0])):
        for ma in range(-a.l, a.l + 1):
            for mb in range(-b.l, b.l + 1):
                for kind, (ex, pieces) in multipole_amplitudes(b, mb, a, ma, k_vec, eps, n_max, table).items():
                    n_lead = kind[1] - 1 if kind[0] == "E" else kind[1]
                    lead = pieces[n_lead] if 0 <= n_lead < len(pieces) else 0.0
                    e0, l0 = res.get(kind, (0.0, 0.0))
                    res[kind] = (e0 + abs(ex) ** 2, l0 + abs(lead) ** 2)
    return res


def line_strength_orders(b: CentralOrbital, a: CentralOrbital, k: float, n_max: int = 4):
    """Rotation-invariant strengths summed over m_a, m_b and two polarizations.

    Returns ``(S_exact, P)`` with ``P[n, n'] = sum M_n M_n'^*`` (real
    symmetric part), so any truncation of the intensity series can be read
    off. k is placed along z, eps in {x, y}.
    """
    k_vec = np.array([0.0, 0.0, k])
    table = radial_table(b, a, k, n_max)
    S_exact = 0.0
    P = np.zeros((n_max + 1, n_max + 1))
    for eps in (np.array([1.0, 0, 0]), np.array([0, 1.0, 0])):
        for ma in range(-a.l, a.l + 1):
            for mb in range(-b.l, b.l + 1):
                Me, Mn = amplitude_orders(b, mb, a, ma, k_vec, eps, n_max, table)
                S_exact += abs(Me) ** 2
                P += np.real(np.outer(Mn, np.conj(Mn)))
    return S_exact, P


def truncated_strengths(P: np.ndarray):
    """Leading order n0, amplitude- and intensity-truncated strengths.

    ``amp[N]``  = sum_{n,n' <= n0+N} P  (= |truncated amplitude|^2 summed)
    ``inten[N]``= sum_{n+n' <= 2 n0 + N} P  (order-consistent intensity)
    for N = 0 .. n_max - n0.
    """
    nmax = P.shape[0] - 1
    diag = np.diag(P)
    nz = np.nonzero(diag > 1e-30 * max(diag.max(), 1e-300))[0]
    n0 = int(nz[0]) if len(nz) else 0
    amp, inten = [], []
    idx = np.arange(nmax + 1)
    for N in range(0, nmax - n0 + 1):
        sel = idx <= n0 + N
        amp.append(P[np.ix_(sel, sel)].sum())
        mask = (idx[:, None] + idx[None, :]) <= 2 * n0 + N
        inten.append(P[mask].sum())
    return n0, np.array(amp), np.array(inten)
