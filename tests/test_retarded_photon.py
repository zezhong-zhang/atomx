"""Anchors for embedding.retarded_photon (MP1: full e^{ik.r} eps.p operator).

R1  FD central solver reproduces hydrogenic energies -Z^2/(2 n^2).
R2  exact partial-wave amplitude == brute-force 3D quadrature of
    <b| e^{ik.r} (-i eps.grad) |a> (sympy gradient in spherical coordinates,
    no Clebsch-Gordan, Gaunt or Bessel), oblique k and circular eps.
R3  Taylor pieces: sum_{n<=N} M_n == brute quadrature with the polynomial
    sum_{n<=N} (ik.r)^n/n! (the truncation itself, not only its limit),
    and sum_n M_n -> exact.
R4  E1 velocity == length: M_0 = i w_ba <b|eps.r|a> (exact eigenstates).
R5  E2 (1s->3d, M1 zero): M_1 = -(w_ba/2) <b|(k.r)(eps.r)|a>.
R6  M1 (diagonal 2p shell, w=0): M_1 = (i/2) (k x eps).<b|L|a>.
R7  line strength is rotation invariant (random k^, transverse eps pair).
R8  intensity/amplitude truncation bookkeeping on a synthetic P.
"""
import math

import numpy as np
import pytest
import sympy as sp
from numpy.polynomial.legendre import leggauss

from atomx.embedding import retarded_photon as rp

Z = 6.0


# ---------------------------------------------------------- hydrogenic
def _hyd(n, l, grid):
    r = sp.symbols("r", positive=True)
    from sympy.physics.hydrogen import R_nl
    expr = R_nl(n, l, r, Z)
    f = sp.lambdify(r, expr, "numpy")
    df = sp.lambdify(r, sp.diff(expr, r), "numpy")
    R = np.asarray(f(grid.r), float) * np.ones_like(grid.r)
    dR = np.asarray(df(grid.r), float) * np.ones_like(grid.r)
    return rp.CentralOrbital(n=n, l=l, energy=-Z**2 / (2 * n * n), R=R, dR=dR, grid=grid)


GRID = rp.log_grid(1e-7, 60.0, 12000)
O1S, O2P, O3D, O2S = _hyd(1, 0, GRID), _hyd(2, 1, GRID), _hyd(3, 2, GRID), _hyd(2, 0, GRID)


# ------------------------------------------------- brute 3D quadrature
_rs, _ths, _phs = sp.symbols("r theta phi", positive=True)


def _psi_and_grad(n, l, m):
    from sympy.physics.hydrogen import R_nl
    psi = R_nl(n, l, _rs, Z) * sp.Ynm(l, m, _ths, _phs).expand(func=True)
    dr = sp.diff(psi, _rs)
    dth = sp.diff(psi, _ths) / _rs
    dph = sp.diff(psi, _phs) / (_rs * sp.sin(_ths))
    mk = lambda e: sp.lambdify((_rs, _ths, _phs), e, "numpy")  # noqa: E731
    return mk(psi), mk(dr), mk(dth), mk(dph)


def _brute(nb, lb, mb, na, la, ma, k_vec, eps, op="exp", N=None):
    """int conj(psi_b) X psi_a d^3r on a product grid (oracle)."""
    xr, wr = leggauss(260)
    rmax = 45.0 / Z
    r = 0.5 * rmax * (xr + 1)
    wr = 0.5 * rmax * wr
    xt, wt = leggauss(48)
    th = np.arccos(xt)
    ph = 2 * np.pi * np.arange(64) / 64
    wp = 2 * np.pi / 64
    R, TH, PH = np.meshgrid(r, th, ph, indexing="ij")
    W = (wr[:, None, None] * R**2) * wt[None, :, None] * wp
    pb = _psi_and_grad(nb, lb, mb)[0](R, TH, PH) * np.ones_like(R)
    fa, dra, dta, dpa = _psi_and_grad(na, la, ma)
    st, ct, sph, cph = np.sin(TH), np.cos(TH), np.sin(PH), np.cos(PH)
    rhat = np.stack([st * cph, st * sph, ct])
    that = np.stack([ct * cph, ct * sph, -st])
    phat = np.stack([-sph, cph, 0 * ct])
    X = R * rhat
    kr = np.tensordot(np.asarray(k_vec, float), X, axes=1)
    epsc = np.asarray(eps, complex)
    if op == "exp":
        grad = (dra(R, TH, PH) * rhat + dta(R, TH, PH) * that + dpa(R, TH, PH) * phat)
        epsgrad = np.tensordot(epsc, grad, axes=1)
        if N is None:
            phase = np.exp(1j * kr)
        else:
            phase = sum((1j * kr) ** n / math.factorial(n) for n in range(N + 1))
        val = phase * (-1j) * epsgrad
    elif op == "er":
        val = np.tensordot(epsc, X, axes=1) * fa(R, TH, PH)
    elif op == "kr_er":
        val = kr * np.tensordot(epsc, X, axes=1) * fa(R, TH, PH)
    return complex(np.sum(W * np.conj(pb) * val))


ORB = {(1, 0): O1S, (2, 1): O2P, (3, 2): O3D, (2, 0): O2S}


# ---------------------------------------------------------------- tests
def test_R1_hydrogenic_energies():
    V = -Z / GRID.r
    for l, nmax in ((0, 3), (1, 2), (2, 1)):
        for o in rp.solve_central(V, GRID, l, nmax):
            assert o.energy == pytest.approx(-Z**2 / (2 * o.n**2), rel=2e-5)


KV = np.array([0.9, -0.5, 1.3])  # |k| ~ 1.66 a.u., k r_1s ~ 0.3
_e1 = np.cross(KV, [0, 0, 1.0])
_e1 /= np.linalg.norm(_e1)
_e2 = np.cross(KV / np.linalg.norm(KV), _e1)
EPS_C = (_e1 + 1j * _e2) / math.sqrt(2)


@pytest.mark.parametrize("b,mb,a,ma", [((2, 1), 1, (1, 0), 0), ((3, 2), -1, (1, 0), 0),
                                       ((3, 2), 2, (2, 1), 1), ((3, 2), 0, (2, 1), -1)])
def test_R2_exact_matches_brute(b, mb, a, ma):
    Me, _ = rp.amplitude_orders(ORB[b], mb, ORB[a], ma, KV, EPS_C, n_max=2)
    Mb = _brute(*b, mb, *a, ma, KV, EPS_C)
    assert abs(Me - Mb) < 2e-7 * max(abs(Mb), 1e-3)


def test_R3_taylor_truncation_and_convergence():
    b, a = ORB[(3, 2)], ORB[(1, 0)]
    Me, Mn = rp.amplitude_orders(b, 1, a, 0, KV, EPS_C, n_max=30)
    for N in (1, 2, 3):
        Mb = _brute(3, 2, 1, 1, 0, 0, KV, EPS_C, N=N)
        assert abs(Mn[: N + 1].sum() - Mb) < 2e-7 * abs(Mb)
    assert abs(Mn.sum() - Me) < 1e-11 * abs(Me)
    assert abs(Mn[0]) < 1e-12 * abs(Me)  # 1s->3d: E1 parity-forbidden


def test_R4_E1_length_equals_velocity():
    for (b, mb, a, ma) in (((2, 1), 0, (1, 0), 0), ((3, 2), 1, (2, 1), 0)):
        ob, oa = ORB[b], ORB[a]
        _, Mn = rp.amplitude_orders(ob, mb, oa, ma, KV, EPS_C, n_max=0)
        w = ob.energy - oa.energy
        L = _brute(*b, mb, *a, ma, KV, EPS_C, op="er")
        assert abs(Mn[0] - 1j * w * L) < 1e-7 * abs(Mn[0])


def test_R5_E2_length_form_1s_3d():
    ob, oa = O3D, O1S
    w = ob.energy - oa.energy
    for mb in (-2, 0, 1):
        _, Mn = rp.amplitude_orders(ob, mb, oa, 0, KV, EPS_C, n_max=1)
        Q = _brute(3, 2, mb, 1, 0, 0, KV, EPS_C, op="kr_er")
        assert abs(Mn[1] - (-(w / 2) * Q)) < 1e-7 * max(abs(Q * w), 1e-12)


def test_R6_M1_diagonal_shell():
    """<2p m'| i(k.r)(eps.p) |2p m> = (i/2) (k x eps) . <m'|L|m>."""
    o = O2P
    kxe = np.cross(KV, EPS_C)
    Lp = np.zeros((3, 3), complex)  # L+ in basis m=-1,0,1
    for m in (-1, 0):
        Lp[m + 2, m + 1] = math.sqrt(2)
    Lm = Lp.T
    Lx, Ly = (Lp + Lm) / 2, (Lp - Lm) / 2j
    Lz = np.diag([-1.0, 0, 1.0])
    for mb in (-1, 0, 1):
        for ma in (-1, 0, 1):
            _, Mn = rp.amplitude_orders(o, mb, o, ma, KV, EPS_C, n_max=1)
            ref = 0.5j * (kxe[0] * Lx + kxe[1] * Ly + kxe[2] * Lz)[mb + 1, ma + 1]
            assert abs(Mn[1] - ref) < 1e-6 * np.linalg.norm(kxe)


def test_R7_line_strength_rotation_invariant():
    b, a = O3D, O1S
    k = np.linalg.norm(KV)
    S_z, _ = rp.line_strength_orders(b, a, k, n_max=1)
    S_r = 0.0
    for eps in (_e1, _e2):
        for ma in (0,):
            for mb in range(-2, 3):
                Me, _ = rp.amplitude_orders(b, mb, a, ma, KV, eps, n_max=1)
                S_r += abs(Me) ** 2
    assert S_r == pytest.approx(S_z, rel=1e-10)


def test_R8_truncation_bookkeeping():
    M = np.array([0.0, 1.0, 0.3 - 0.2j, 0.05j])
    P = np.real(np.outer(M, np.conj(M)))
    n0, amp, inten = rp.truncated_strengths(P)
    assert n0 == 1
    assert amp[0] == pytest.approx(1.0)
    assert amp[1] == pytest.approx(abs(1 + 0.3 - 0.2j) ** 2)
    # order-consistent: n+n' <= 3 -> P11 + 2 Re P12
    assert inten[1] == pytest.approx(1.0 + 2 * 0.3)
    assert amp[-1] == pytest.approx(abs(M.sum()) ** 2)


# ------------------------------------------- E_lambda / M_lambda split
def _mp(b, mb, a, ma, n=12):
    return rp.multipole_amplitudes(b, mb, a, ma, KV, EPS_C, n_max=n)


def test_R9_multipoles_sum_to_exact_and_obey_selection_rules():
    allowed = {((3, 2), (2, 1)): {("E", 1), ("M", 2), ("E", 3)},
               ((3, 2), (1, 0)): {("E", 2)},
               ((2, 1), (1, 0)): {("E", 1)}}
    for (bk, ak), kinds in allowed.items():
        b, a = ORB[bk], ORB[ak]
        for mb in range(-b.l, b.l + 1):
            Me, _ = rp.amplitude_orders(b, mb, a, 0, KV, EPS_C, n_max=2)
            mp = _mp(b, mb, a, 0)
            assert abs(sum(v[0] for v in mp.values()) - Me) < 1e-13 * max(abs(Me), 1e-12)
            for kind, (ex, pieces) in mp.items():
                if kind not in kinds:
                    assert abs(ex) < 1e-14
                # E_lambda starts at k^{lambda-1}, M_lambda at k^lambda
                lead = kind[1] - 1 if kind[0] == "E" else kind[1]
                assert np.all(np.abs(pieces[:max(lead, 0)]) < 1e-14)
                if kind in kinds and abs(ex) > 1e-12:
                    assert abs(pieces[lead]) > 1e-8 * abs(ex)


def test_R10_M1_channel_is_orbital_magnetic_moment():
    """diagonal 2p shell: leading M1 = (i/2)(k x eps).<L>, E2 leading ~ w = 0."""
    o = O2P
    kxe = np.cross(KV, EPS_C)
    Lp = np.zeros((3, 3), complex)
    for m in (-1, 0):
        Lp[m + 2, m + 1] = math.sqrt(2)
    Lx, Ly = (Lp + Lp.T) / 2, (Lp - Lp.T) / 2j
    Lz = np.diag([-1.0, 0, 1.0])
    for mb in (-1, 0, 1):
        for ma in (-1, 0, 1):
            mp = rp.multipole_amplitudes(o, mb, o, ma, KV, EPS_C, n_max=3)
            m1 = mp.get(("M", 1), (0, np.zeros(4)))[1][1]
            ref = 0.5j * (kxe[0] * Lx + kxe[1] * Ly + kxe[2] * Lz)[mb + 1, ma + 1]
            assert abs(m1 - ref) < 1e-6 * np.linalg.norm(kxe)
            assert abs(mp.get(("E", 0), (0j,))[0]) < 1e-14  # no longitudinal monopole


def test_R11_channel_strengths_do_not_interfere():
    k = float(np.linalg.norm(KV))
    S, _ = rp.line_strength_orders(O3D, O2P, k, n_max=2)
    ch = rp.multipole_line_strengths(O3D, O2P, k, n_max=8)
    assert sum(v[0] for v in ch.values()) == pytest.approx(S, rel=1e-12)
