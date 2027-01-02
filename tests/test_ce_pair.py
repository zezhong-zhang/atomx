"""Paired Ce:YAG displaced bath, finite-window bounds and vibronic trace."""

import numpy as np
import pytest
from scipy.linalg import block_diag
from scipy.special import factorial

from docs.branch_physics import ce_pair as c


def test_signed_rounding_brackets_direct_events_and_grid_ties():
    # Include an exactly elastic event and an exact upper endpoint.
    n = np.arange(25)
    a, b = np.ix_(n, n)
    factors = np.array([0.7, 1.3])
    intervals = np.tile([[-2.1, 1.65], [0.0, 0.0], [-1.0, 2.0]], (2, 1, 1))
    for mode in (1.0, 1.03):
        pair, tail = c.cdf_pair(
            np.array([mode]),
            np.array([0.75]),
            np.array([0.25]),
            0.0625,
            64,
            factors,
            intervals,
        )
        assert tail < 1e-12
        for f, (low, high), bounds in (
            (f, interval, val)
            for f, probes, bands in zip(factors, intervals, pair, strict=True)
            for interval, val in zip(probes, bands, strict=True)
        ):
            mass = (
                np.exp(-f)
                * (0.75 * f) ** a
                * (0.25 * f) ** b
                / (factorial(a) * factorial(b))
            )
            energy = (a - b) * mode
            exact = mass[(energy >= low) & (energy <= high)].sum()
            assert bounds[0] <= exact <= bounds[1]
            if mode == 1.0:
                assert np.ptp(bounds) < 5e-10
    with pytest.raises(ArithmeticError, match="span"):
        c.cdf_pair(np.ones(1), np.ones(1), np.ones(1), 0.5, 4, factors, intervals)


def test_reorganization_cycle_and_equilibrium_shift():
    film = c.d.read("joint_light_film")
    force = c.d.read("mforce")
    raw = force["raw"]
    mass = force["mode"]["mass_me"]
    matrix = c.gram(raw, mass, "transfer")
    state = c.endpoints(film, matrix)
    v = np.array(state["zpl_cm1"])
    # Every path ending on the same 5d surface must close.
    np.testing.assert_allclose(
        v + np.array(state["initial_cm1"])[:, None],
        np.broadcast_to(v[0], v.shape),
        atol=1e-7,
        rtol=0,
    )
    e = np.array(film["prediction"]["thermal"]["lines_cm1"])
    s = c.ce_mforce.surface(raw, mass, 0)
    g = s["g"]
    k = s["k"][0]
    y = -np.linalg.solve(k, g.T).T
    factor = matrix[7, 7] / (-0.5 * g[7] @ y[7])
    # Independent evaluation of upper and lower potentials at the lower minimum.
    delta = np.array(
        [[(b - a) @ x for b in g[7:]] for x, a in zip(y[:7], g[:7], strict=True)]
    )
    np.testing.assert_allclose(state["centers_cm1"], e + factor * delta, rtol=1e-12)
    assert abs(factor * delta[1, 1]) > 90
    matrix[1, 8] *= -1
    with pytest.raises(ValueError, match="metric"):
        c.endpoints(film, matrix)


def test_trace_is_invariant_under_complex_pair_changes():
    e, w, v, b, _ = c.coupling()
    t = (123, 473)
    reference = c.vibronic(e, w, v, b, 3, t)
    assert (
        np.max(abs(np.array(reference["full"]) / reference["populations"] - 1)) > 0.001
    )
    rng = np.random.default_rng(375)
    z = rng.normal(size=(7, 2, 2)) + 1j * rng.normal(size=(7, 2, 2))
    unitary = block_diag(*np.linalg.qr(z)[0])
    vr = unitary.conj().T @ v @ unitary
    br = unitary.conj().T @ b @ unitary
    for paired in (False, True):
        probe = c.vibronic(e, w, vr, br, 3, t, paired=paired)
        for key in ("full", "populations", "second_4f"):
            np.testing.assert_allclose(probe[key], reference[key], rtol=1e-9, atol=0)
    # Hermitian links alone are insufficient for scalar reduction.
    vr[0, 0, 4] += 1j
    vr[0, 4, 0] -= 1j
    with pytest.raises(ValueError, match="non-scalar"):
        c.factor(vr, br)


def test_displaced_oscillator_limit_and_second_band_sign():
    e, w, v, b, _ = c.coupling()
    diagonal = v * np.eye(14)
    point = c.vibronic(e, w, diagonal, b, 5, (123,))
    row = c.d.read("pair")
    ref = row["resonance"]
    np.testing.assert_allclose(point["full"][0], ref["diagonal"][0], rtol=1e-10, atol=0)
    assert ref["max_change"] < 1e-6
    full = ref["traces"][-1]
    assert full["full"][0][1] < ref["diagonal"][0][1] < full["populations"][0][1]
    runs = ref["measurements"]
    assert [r["paired"] for r in runs] == [False, True, True, False]
    for r in runs:
        np.testing.assert_allclose(r["result"]["full"], full["full"], rtol=1e-8, atol=0)


def test_absorption_replay_and_window_enclosures():
    row = c.d.read("pair")
    assert row["sha256"] == c.source()
    new = c.predict()
    for k, p in new.items():
        old = row["prediction"][k]
        np.testing.assert_allclose(
            p["absorption_cm_1"]["count"]["total"],
            old["absorption_cm_1"]["count"]["total"],
            rtol=1e-10,
            atol=0,
        )
        for sample in c.d.CASES:
            np.testing.assert_allclose(
                p["positions_cm1"][sample]["count"],
                old["positions_cm1"][sample]["count"],
                rtol=0,
                atol=0.001,
            )
        for a, b in zip(p["narrow_windows"], old["narrow_windows"], strict=True):
            np.testing.assert_allclose(
                a["dipole_bounds"], b["dipole_bounds"], rtol=1e-8, atol=0
            )
        for coarse, fine in zip(
            p["narrow_windows"][::2], p["narrow_windows"][1::2], strict=True
        ):
            assert np.all(
                (np.asarray(fine["dipole_bounds"]) - coarse["dipole_bounds"]) * [1, -1]
                >= 0
            )
    cold = new["transfer"]["narrow_windows"][1]
    ref = new["shared"]["narrow_windows"][1]
    assert ref["dipole_bounds"][0][1] < cold["dipole_bounds"][0][0]
    assert cold["dipole_bounds"][0][1] < cold["gaussian"][0]


@pytest.mark.parametrize("gate", ["film", "paterek", "thermal"])
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="First bands and thermal response remain outside experiment gates",
)
def test_experimental_gates(gate):
    assert c.d.read("pair")["validation"]["transfer"]["gates"][gate]
