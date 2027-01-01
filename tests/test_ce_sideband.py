"""Check signed overlaps and coherent strengths, including hot combination bands."""

import numpy as np
import pytest

from atomx.constants import HARTREE_CM1
from atomx.embedding import vibronic
from docs.branch_physics import ce_sideband as sb


def test_duschinsky_and_linear_vertex_vs_quadrature():
    # Use distinct frequency scales, rotation, reflection and nonzero centers.
    s = dict(
        omega=np.array([[470.0, 633.0]] * 7 + [[433.0, 570.0]] * 2),
        minima=np.array([[0.053, -0.011]] * 7 + [[-0.023, 0.037]] * 2),
        axes=np.array([np.eye(2)] * 7 + [[[0.8, 0.6], [0.6, -0.8]]] * 2),
        zpl=np.arange(9, dtype=float) * 1.2,
    )
    mass = 173000.0
    t = np.sqrt(s["omega"] * mass / HARTREE_CM1)
    transform = t[7, :, None] * s["axes"][7].T
    jac = transform @ s["axes"][0] / t[0]
    delta = transform @ (s["minima"][0] - s["minima"][7])
    vf, vi, reference = vibronic.fc_duschinsky(jac, delta, [6, 6], [5, 5])

    def loc(a):
        n = a.sum(1)
        return n * (n + 1) // 2 + a[:, 0]

    grid = np.ix_(loc(vi), loc(vf))
    actual = sb.overlaps(s, mass, 0, 7, 10, 12)
    np.testing.assert_allclose(actual[grid], reference.T, atol=1e-13, rtol=0)
    mu = np.array([0.2 + 0.1j, -0.21j, 0.14])
    slope = np.array([[0.3j, 0.1 + 0.3j, -0.02], [-0.8, 0.32 - 0.56j, 0.33j]])
    gap = 20000.0
    energy, strength, const, cross = sb.sticks(s, mass, 0, 7, gap, mu, slope, 10, 12)
    # Independent final-state ladder action (the recursion acts on the initial state).
    ix = np.flatnonzero(vf.sum(1) < 6)
    use = loc(vf[ix])
    a = np.diag(np.sqrt(np.arange(1, 7)), 1)
    q = a + a.T
    xy = np.stack([np.kron(q, np.eye(7)), np.kron(np.eye(7), q)]) / np.sqrt(2)
    qf = np.linalg.inv(transform) @ xy.reshape(2, -1)
    coord = qf.reshape(2, 49, 49) + s["minima"][7, :, None, None] * np.eye(49)
    condon = reference[ix, :, None] * mu
    ht = np.einsum("kab,bc,kt->act", coord[:, ix], reference, slope)
    for value, check in [
        (strength, abs(condon + ht) ** 2),
        (const, abs(condon) ** 2),
        (cross, 2 * (condon.conj() * ht).real),
    ]:
        np.testing.assert_allclose(
            value[np.ix_(loc(vi), use)], check.sum(2).T, atol=1e-13, rtol=0
        )
    assert cross.min() < -1e-4 < 0 < cross.max()
    assert energy[0, 0] == pytest.approx(gap + 8.4)


def test_even_unimodal_upper_bound_and_extremizer():
    x = np.array([-9.0, 1.0, 2.0, 3.0, 5.0, 10.0])
    top = sb.window_bound(x, 1.0, 3.0)
    np.testing.assert_allclose(top, [1 / 12, 1, 1, 1, 1 / 4, 1 / 9])

    def uniform(h):
        return np.maximum(0, np.minimum(x + h, 3) - np.maximum(x - h, 1)) / (2 * h)

    for half in (0.01, 1.0, 2.0, 4.0, 9.0, 12.0, 50.0):
        assert np.all(uniform(half) <= top)
    away = (x < 1) | (x > 3)
    exact = uniform(np.maximum(abs(1 - x), abs(3 - x)))
    np.testing.assert_allclose(exact[away], top[away])
    with pytest.raises(ValueError):
        sb.window_bound(x, 3, 1)


def test_frozen_displacements_and_fourteen_branch_closures():
    d = sb.chain.read("sideband")
    old = sb.chain.read("force_chain")
    assert d["database_sha256"] == old["database_sha256"]
    assert d["observed"] == old["observed"]
    assert d["sha256"] == sb.source()
    assert d["temperature_K"] == list(sb.ce_thermal.T) and d["half_window_nm"] == 0.5
    assert 0 < d["peak_KiB"] * 1024 < d["requested_limit_bytes"]
    assert d["wall_s"] > 0 and d["cpu_s"] > 0 and len(d["affinity"]) == 1
    for key, cutoffs in zip(("coarse", "fine"), sb.CUTOFFS, strict=True):
        arm = d[key]
        assert arm["cutoffs"] == list(cutoffs)
        assert np.all(np.array(arm["max_errors"]) < [1e-11, 1e-10, 1e-6, 1e-6, 1e-12])
    replay = sb.resolve(*sb.CUTOFFS[0])
    for nm, band in d["fine"]["bands"].items():
        for ref in (replay, d["coarse"]):
            for name, col in ref["bands"][nm].items():
                if name == "strongest_cold":
                    for k, v in col.items():
                        assert band[name][k] == pytest.approx(v, abs=1e-22)
                else:
                    np.testing.assert_allclose(band[name], col, atol=1e-11, rtol=1e-10)
        p = np.array(band["fraction"])
        assert np.all((p > 0) & (p < band["upper"]))
        np.testing.assert_allclose(
            np.sum(band["initial_fraction"], axis=1), p, atol=1e-15
        )
        np.testing.assert_allclose(
            np.sum([band[k] for k in ("condon", "interference", "quadratic")], axis=0),
            p,
            atol=1e-15,
        )
    b = d["fine"]["bands"]["340"]
    assert b["strongest_cold"]["n"] == [0, 1] and b["strongest_cold"]["m"] == [1, 0]
    assert 1e-6 < b["fraction"][0] < 2e-6 and b["gaussian"][0] > 0.04
    assert b["phonon_ground"][0] < 1e-20 and b["interference"][0] > 0
