"""xas_sticks_blocked must reproduce the joint-sector eigh + _one_body_matrix path exactly."""
import numpy as np
import pytest

from atomx.embedding import core_spectra as cs
from atomx.embedding.ed_dmft import coulomb_cubic, interaction_table


def _sector(nd, h_d):
    tb = interaction_table(coulomb_cubic({"F0": 0, "F2": 9.0, "F4": 5.6}))
    W = cs.pd_coulomb({"F0pd": 0, "F2pd": 5.8, "G1pd": 4.3, "G3pd": 2.4})
    return cs.build_core_sector_mb(nd + 6, np.zeros(5), np.zeros((0, 2)), np.zeros((0, 2)), [],
                                   tb, W, zeta_p=8.0, zeta_d=0.08, h_d=h_d)


def _reference(st, H, T):
    E, V = np.linalg.eigh(H)
    ns = cs.ND
    td = cs.dipole_tensor_mb(ns)
    nc = np.array([bin(s >> ns).count("1") for s in st])
    p6 = np.where((np.abs(V[nc == 6, :]) ** 2).sum(0) > .5)[0]
    w = np.exp(-(E[p6] - E[p6].min()) / (cs.KB * T))
    w /= w.sum()
    ws, am = [], []
    for q in (-1, 0, 1):
        O = cs._one_body_matrix(E, V, st, [(d, p, v) for (d, p, qq), v in td.items() if qq == q])
        for g, wg in zip(p6, w, strict=True):
            if wg > 1e-4:
                ws.append(E - E[g])
                am.append(wg * np.abs(O[:, g]) ** 2)
    return np.concatenate(ws), np.concatenate(am)


@pytest.mark.parametrize("nd", [8, 9, 6])
def test_blocked_matches_joint_sector(nd):
    rng = np.random.default_rng(nd)
    A = rng.normal(size=(5, 5)) * 0.3
    h = (A + A.T) / 2
    st, H = _sector(nd, h)
    w0, a0 = _reference(st, H, 300.0)
    w1, a1, _ = cs.xas_sticks_blocked(H, st, cs.dipole_tensor_mb(cs.ND), ns=cs.ND, temperature=300.0)
    bins = np.linspace(min(w0.min(), w1.min()) - 1, max(w0.max(), w1.max()) + 1, 2000)
    h0 = np.histogram(w0, bins, weights=a0)[0]
    h1 = np.histogram(w1, bins, weights=a1)[0]
    assert abs(a0.sum() - a1.sum()) < 1e-10
    assert np.abs(h0 - h1).max() < 1e-8 * h0.max()
