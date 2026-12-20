"""Anchors for embedding.floquet_cluster (SFC1: many-body Floquet + KH RIXS).

F1  floquet_matrix with one-photon harmonics == driven.floquet_hamiltonian.
F2  Peierls harmonics: FFT of the high-order Taylor series == Jacobi-Anger
    Bessel; first-order Taylor gives c_{-1} = a/2, c_{1} = -a/2 exactly.
F3  undriven dimer: E_T - E_S = (sqrt(U^2 + 16 t^2) - U)/2.
F4  driven quasi-energies: truncated H_F (folded) == one-period propagator.
F5  a = 0: Floquet KH == static KH (independent resolvent sum), replicas dark.
F6  driven exchange -> sum_m J_m(a)^2 4t^2/(U + m W) with error ~ (t/U)^2.
F7  momentum selection at a = 0: q.d = 0 gives no singlet->triplet weight
    (site-swap parity), q.d = pi does.
"""
import math

import numpy as np
import pytest
from scipy.special import jv

from atomx.embedding import floquet_cluster as fc


def test_F1_reduces_to_driven_floquet_hamiltonian():
    driven = pytest.importorskip("atomx.embedding.driven")
    energies = [("a", 0.0), ("b", 1.1), ("c", 2.3)]
    couplings = [("a", "b", 0.2), ("b", "c", -0.15)]
    omega, nr = 1.05, (-3, 3)
    basis, H_ref = driven.floquet_hamiltonian(energies, omega, couplings, nr)
    lab = [l for l, _ in energies]
    H0 = np.diag([e for _, e in energies]).astype(complex)
    H1 = np.zeros((3, 3), complex)
    for i, j, V in couplings:
        H1[lab.index(i), lab.index(j)] += V
    _, H = fc.floquet_matrix({0: H0, 1: H1, -1: H1.conj().T}, omega, nr)
    assert np.abs(H - H_ref).max() == 0.0


def test_F2_peierls_harmonics():
    a = 1.7
    ex = fc.peierls_factor_harmonics(a, None, 20)
    tay = fc.peierls_factor_harmonics(a, 40, 20)
    for m in range(-20, 21):
        assert abs(ex[m] - jv(-m, a)) < 1e-15
        assert abs(tay[m] - ex[m]) < 1e-13
    lin = fc.peierls_factor_harmonics(a, 1, 6)
    assert abs(lin[0] - 1) < 1e-15 and abs(lin[-1] - a / 2) < 1e-15 and abs(lin[1] + a / 2) < 1e-15
    assert all(abs(lin[m]) < 1e-15 for m in (-3, -2, 2, 3))


MODEL = fc.HubbardDimerL3(t=0.4, U=4.0, Uc=3.0)


def test_F3_undriven_singlet_triplet_gap():
    e, _ = MODEL.ground_vector()
    t, U = MODEL.t, MODEL.U
    assert e[1] - e[0] == pytest.approx((math.sqrt(U**2 + 16 * t**2) - U) / 2, abs=1e-13)
    assert np.sum(np.abs(e) < 1e-12) == 3  # triplet at zero


def test_F4_quasienergies_vs_one_period_propagator():
    omega, a = 1.3, 1.2
    Hg, _ = MODEL.harmonics(a, omega, None, 12)
    ns, eps, _ = fc.floquet_states(Hg, omega, (-25, 25))
    d = Hg[0].shape[0]
    folded = np.sort(((eps + omega / 2) % omega) - omega / 2)
    # each quasi-energy appears once per zone: take the central-zone copies
    centre = np.sort(eps[np.abs(eps) < omega / 2])
    ref = fc.floquet_one_period_quasienergies(Hg, omega, n_steps=6000)
    ref = np.sort(((ref + omega / 2) % omega) - omega / 2)
    assert len(centre) == d
    assert np.abs(centre - ref).max() < 2e-6
    assert folded.size == d * len(ns)


def _static_kh(a_D, b_D, Hg0, HI0, omega_in, Gamma):
    Eg, Vg = np.linalg.eigh(Hg0)
    EI, VI = np.linalg.eigh(HI0)
    g = Vg[:, 0]
    amp_in = VI.conj().T @ (a_D @ g)
    out = []
    for f in range(len(Eg)):
        Mf = (b_D @ Vg[:, f]).conj() @ VI  # <f|D^+|n>
        A = np.sum(Mf * amp_in / (omega_in + Eg[0] - EI + 0.5j * Gamma))
        out.append((Eg[f] - Eg[0], abs(A) ** 2))
    return out


def _l3_peak(HI0, Hg0, D):
    EI, VI = np.linalg.eigh(HI0)
    Eg, Vg = np.linalg.eigh(Hg0)
    w = np.abs(VI.conj().T @ (D @ Vg[:, 0])) ** 2
    lo = np.median(EI) > EI  # L3 manifold (j = 3/2) is the lower one
    return EI[lo][np.argmax(w[lo])] - Eg[0]


def test_F5_undriven_floquet_kh_equals_static():
    omega = 1.3
    Hg, HI = MODEL.harmonics(0.0, omega, None, 3)
    eps_in = np.array([1.0, 0, 0])
    Din = MODEL.dipole(eps_in, (1.0, np.exp(1j * 0.7 * np.pi)))
    Dout = MODEL.dipole(np.array([0, 0.6, 0.8]))
    w_in = _l3_peak(HI[0], Hg[0], Din)
    _, vg = MODEL.ground_vector()
    loss, wt, _ = fc.floquet_kh_sticks(Hg, HI, Din, Dout, w_in, 0.6, omega, (-3, 3), vg[:, 0])
    ref = _static_kh(Din, Dout, Hg[0], HI[0], w_in, 0.6)
    for L, _ in ref:  # compare degenerate groups (triplet basis is arbitrary)
        sel = np.abs(loss - L) < 1e-9
        W = sum(w for l2, w in ref if abs(l2 - L) < 1e-9)
        assert wt[sel].sum() == pytest.approx(W, rel=1e-9, abs=1e-14)
    # replica sticks (loss shifted by n W, n != 0) carry nothing
    shifted = np.array([min(abs(l - L) for L, _ in ref) for l in loss]) > 1e-6
    assert wt[shifted].sum() < 1e-20


@pytest.mark.parametrize("a", [0.6, 1.5])
def test_F6_driven_exchange_large_U(a):
    omega = 1.3

    def j_exact(t):
        m = fc.HubbardDimerL3(t=t, U=4.0)
        Hg, _ = m.harmonics(a, omega, None, 15)
        ns, eps, U = fc.floquet_states(Hg, omega, (-30, 30))
        e0, v0 = m.ground_vector()
        g = fc._connected_state(U, Hg[0].shape[0], ns, v0[:, 0])
        return -eps[g]  # triplet quasi-energy is exactly 0

    def j_bessel(t):
        return sum(jv(m, a) ** 2 * 4 * t**2 / (4.0 + m * omega) for m in range(-40, 41))

    err = [abs(j_exact(t) / j_bessel(t) - 1) for t in (0.1, 0.05, 0.025)]
    assert err[2] < 2e-3
    for e1, e2 in zip(err, err[1:], strict=False):  # leading correction O((t/U)^2)
        assert 3.0 < e1 / e2 < 4.5


def test_F7_momentum_selection_at_zero_drive():
    omega = 1.3
    Hg, HI = MODEL.harmonics(0.0, omega, None, 2)
    e0, v0 = MODEL.ground_vector()
    w = {}
    for qd in (0.0, np.pi):
        Din = MODEL.dipole(np.array([1.0, 0, 0]), (1.0, np.exp(1j * qd)))
        tot = 0.0
        for eo in (np.array([0, 1.0, 0]), np.array([0, 0, 1.0])):
            Dout = MODEL.dipole(eo)
            w_in = _l3_peak(HI[0], Hg[0], Din)
            ref = _static_kh(Din, Dout, Hg[0], HI[0], w_in, 0.6)
            tot += sum(W for L, W in ref if abs(L - (0 - e0[0])) < 1e-9)
        w[qd] = tot
    assert w[0.0] < 1e-24
    assert w[np.pi] > 1e-4
