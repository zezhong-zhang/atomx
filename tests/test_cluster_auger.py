"""atomx.embedding.cluster_auger: operator algebra (fast, synthetic radial integrals) and the
screened-final-state ordering of the relaxed Auger widths (slow, Dirac-Fock)."""
from __future__ import annotations

import numpy as np
import pytest

from atomx.embedding import charge_transfer_multiplet as ai
from atomx.embedding import cluster_auger as CA
from atomx.embedding.core_spectra import NC, core_index

R_DD = {(1, 1): -0.0098, (1, 3): -0.0081, (3, 1): 0.0356, (3, 3): 0.0224, (5, 3): 0.0136}


def _st_core_hole(n_d=8):
    """2p5 3d9 determinants of the d-only cluster with the closed 3p bits set."""
    full3p = sum(1 << (CA.P3_OFFSET + i) for i in range(6))
    return [int(s) | full3p for s in ai.ras_states(n_d, 5, 0, False)]


def _core_bits(det):
    return {i for i in range(NC) if (det >> core_index(*_mi(i))) & 1}


def _mi(i):
    return [(m, s) for m in (-1, 0, 1) for s in (0, 1)][i]


def test_gamma_is_closure_of_amplitudes():
    st = _st_core_hole()
    pairs = [("3d", "3d")]
    R = {("3d", "3d"): R_DD}
    G = CA.gamma_channel(R, pairs, st)
    mats, _ = CA.amplitude_channel(R, pairs, st)
    G2 = sum((A.getH() @ A).toarray() for A in mats) * 2 * np.pi * CA.HA
    assert np.allclose(G, G2, atol=1e-12)
    assert np.allclose(G, G.conj().T, atol=1e-12)
    assert np.linalg.eigvalsh(G).min() > -1e-12
    assert np.real(np.trace(G)) > 0


def test_ck_monopole_does_not_move_the_core_hole():
    """Direct k=0 term of the (2p, 3d) pair is the excited electron autoionising: the 2p hole
    stays where it was (it is not Coster-Kronig)."""
    st = _st_core_hole()
    R = {("2p", "3d"): {(2, 0): 1.0}}
    mats, dets = CA.amplitude_channel(R, [("2p", "3d")], st)
    assert mats
    for A in mats:
        A = A.tocoo()
        for r, c, v in zip(A.row, A.col, A.data, strict=True):
            if abs(v) > 1e-12:
                assert _core_bits(dets[r]) == _core_bits(st[c])


def test_closed_core_only_spectator_terms():
    """With a closed 2p shell no Coster-Kronig hole transfer is possible: the surviving terms are
    n_p c_d (a 2p electron removed and put back), i.e. the core configuration is unchanged."""
    full3p = sum(1 << (CA.P3_OFFSET + i) for i in range(6))
    st = [int(s) | full3p for s in ai.ras_states(8, 6, 0, False)]
    R = {("2p", "3d"): {(2, 2): 1.0, (0, 2): 0.5}, ("3d", "2p"): {(2, 1): 0.7, (2, 3): 0.3}}
    mats, dets = CA.amplitude_channel(R, [("2p", "3d"), ("3d", "2p")], st)
    for A in mats:
        A = A.tocoo()
        for r, c, v in zip(A.row, A.col, A.data, strict=True):
            if abs(v) > 1e-12:
                assert _core_bits(dets[r]) == _core_bits(st[c]) == set(range(NC))


@pytest.mark.slow
def test_screened_final_state_lowers_the_ni2_width():
    """Charge-transfer screened final ion (3d^(n-1)) gives smaller L-MM widths than the free ion."""
    st = [int(s) for s in ai.ras_states(8, 5, 0, False)]
    g0, _ = CA.relaxed_gammas_ion("Ni2+", st, n_scr=0)
    g1, _ = CA.relaxed_gammas_ion("Ni2+", st, n_scr=1)
    t0 = sum(np.real(np.trace(G)) for G in g0.values()) / len(st)
    t1 = sum(np.real(np.trace(G)) for G in g1.values()) / len(st)
    assert 0.3 < t1 < t0 < 1.0              # eV per state; relaxed Ni L3 ~ 0.6, screened ~ 0.55
