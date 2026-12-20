"""Anchors for embedding.td_cluster_rixs (SFC2: finite-pulse trRIXS).

T1  pump off: the time-domain amplitude equals the static identity
    A_f = e^{-i E_f T} i KH_f(w') e~(w' - w_in), w' = w_out + E_f - E_g,
    complex, every final state, after Richardson extrapolation in dt.
T2  midpoint propagator is second order: error ratio ~4 on halving dt.
T3  a constant Peierls phase is a gauge transformation (c_2 -> e^{i phi} c_2;
    the on-site probe dipoles are invariant): sum_f |A_f|^2 is unchanged.
"""

import numpy as np
import pytest

from atomx.embedding import floquet_cluster as fc
from atomx.embedding import td_cluster_rixs as td

M = fc.HubbardDimerL3(t=0.4, U=4.0, Uc=3.0)
H0g, Kg, H0I, KI = M.time_parts()
GAMMA = 0.6
TAU, SIG, T_END = 60.0, 8.0, 220.0


def _setup(phi):
    Hg = lambda t: td.peierls_hamiltonian(H0g, Kg, M.t, phi(t))  # noqa: E731
    HI = lambda t: td.peierls_hamiltonian(H0I, KI, M.t, phi(t))  # noqa: E731
    Din = M.dipole(np.array([1.0, 0, 0]), (1.0, -1.0))
    Dout = M.dipole(np.array([0, 0.6, 0.8]))
    Eg, Vg = np.linalg.eigh(td.peierls_hamiltonian(H0g, Kg, M.t, phi(0.0)))
    return Hg, HI, Din, Dout, Eg, Vg


def _run(dt, phi, w_in, w_out):
    Hg, HI, Din, Dout, Eg, Vg = _setup(phi)
    tg = np.arange(0.0, T_END + 0.5 * dt, dt)
    return td.trrixs_amplitudes(Hg, HI, Din, Dout, Vg[:, 0], Vg, tg,
                                td.gaussian_probe(TAU, SIG), w_in, GAMMA, w_out)


def _analytic(w_in, w_out):
    Hg, HI, Din, Dout, Eg, Vg = _setup(lambda t: 0.0)
    EI, VI = np.linalg.eigh(HI(0.0))
    ft = td.gaussian_probe_ft(TAU, SIG)
    A = np.zeros((len(Eg), len(w_out)), complex)
    for f in range(len(Eg)):
        for j, wo in enumerate(w_out):
            wp = wo + Eg[f] - Eg[0]
            G = VI @ np.diag(1.0 / (wp + Eg[0] - EI + 0.5j * GAMMA)) @ VI.conj().T
            kh = (Dout @ Vg[:, f]).conj() @ G @ (Din @ Vg[:, 0])
            A[f, j] = np.exp(-1j * Eg[f] * T_END) * 1j * kh * ft(wp - w_in)
    return A


def _l3(Din):
    _, HI, _, _, Eg, Vg = _setup(lambda t: 0.0)
    EI, VI = np.linalg.eigh(HI(0.0))
    w = np.abs(VI.conj().T @ (Din @ Vg[:, 0])) ** 2
    lo = np.median(EI) > EI
    return EI[lo][np.argmax(w[lo])] - Eg[0]


@pytest.fixture(scope="module")
def static_runs():
    Din = _setup(lambda t: 0.0)[2]
    w_in = _l3(Din)
    w_out = w_in - np.array([-0.05, 0.0, 0.154, 0.2, 0.5])
    runs = {dt: _run(dt, lambda t: 0.0, w_in, w_out) for dt in (0.04, 0.02)}
    return runs, _analytic(w_in, w_out)


def test_T1_static_identity(static_runs):
    runs, ref = static_runs
    rich = (4 * runs[0.02] - runs[0.04]) / 3
    assert np.abs(rich - ref).max() < 2e-5 * np.abs(ref).max()


def test_T2_second_order(static_runs):
    runs, ref = static_runs
    e1 = np.abs(runs[0.04] - ref).max()
    e2 = np.abs(runs[0.02] - ref).max()
    assert 3.3 < e1 / e2 < 4.7


def test_T3_constant_phase_is_spectrally_invisible():
    Din = _setup(lambda t: 0.0)[2]
    w_in = _l3(Din)
    w_out = w_in - np.array([0.0, 0.154])
    a = _run(0.04, lambda t: 0.0, w_in, w_out)
    b = _run(0.04, lambda t: 0.9, w_in, w_out)
    assert np.allclose((np.abs(a) ** 2).sum(0), (np.abs(b) ** 2).sum(0), rtol=1e-8)
