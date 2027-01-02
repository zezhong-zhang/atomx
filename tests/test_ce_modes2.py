"""Independent controls for two resolved modes in a thermal Ce:YAG bath."""

import numpy as np
import pytest

from docs.branch_physics import ce_modes2 as c


def test_coincident_wells_and_reverse_trace():
    w = np.array([451.0, 619.0])
    t = 298
    mass = 220000
    mu = np.array([0.21j, -0.33, 0.17 + 0.23j])
    b = np.array([[1, 3j, -0.21], [1.12, 0.19j, 0.23 - 0.7j]])
    x = np.array([0.005, -0.02])
    y = np.array([0.02, 0.05])
    n = 8
    forward = c.local(w, mass, x, y, mu, b, t, n)
    reverse = c.local(w, mass, y, x, mu.conj(), b.conj(), t, n)
    k = np.arange(-n, n + 1)
    shift = w[0] * k[:, None] + w[1] * k[None, :]
    np.testing.assert_allclose(
        reverse[::-1, ::-1],
        forward * np.exp(-shift / (c.ce_transmit.KT * t)),
        rtol=1e-11,
        atol=1e-19,
    )
    identical = c.local(w, mass, x, x, mu, b, t, n)
    indices = np.argwhere(identical > 0) - n
    assert set(map(tuple, indices)) == {(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)}
    np.testing.assert_allclose(
        identical[n, n], np.linalg.norm(mu + x @ b) ** 2, atol=1e-15
    )
    thermal = 1 / np.expm1(w / (c.ce_transmit.KT * t))
    variance = c.HARTREE_CM1 / (2 * mass * w)
    np.testing.assert_allclose(
        identical[[n + 1, n], [n, n + 1]],
        variance * (1 + thermal) * np.sum(abs(b) ** 2, axis=1),
    )
    np.testing.assert_allclose(
        c.local(w, mass, x, x + 1e-12, mu, b, t, n), identical, atol=1e-13
    )
    with pytest.raises(ValueError, match="mode"):
        c.local(w, mass, x, y, mu, b, t, -1)


def test_complex_transition_against_explicit_overlap_and_ladders():
    # Same harmonic curvatures and rotation. Keep both derivative phases.
    w = np.array([460.0, 570.0])
    t = 123.0
    mass = 210000.0
    u = np.array([[0.8, -0.6], [0.6, 0.8]])
    mu = np.array([-0.25 + 0.3j, 0.07])
    b = np.array([[0.36 - 0.45j, -0.71j], [0.4 + 0.25j, 0.27]])
    a = np.array([0.003, -0.002])
    f = np.array([-0.02, 0.015])
    state = dict(
        minima=np.array([a] * 7 + [f] * 2),
        axes=np.tile(u, (9, 1, 1)),
        omega=np.tile(w, (9, 1)),
        zpl=np.arange(9),
    )
    limit = 8
    z = c.local(w, mass, a @ u, f @ u, mu, u.T @ b, t, limit)
    ref = c.direct(state, mass, 0, 7, 24112.0, mu, b, t, limit)
    np.testing.assert_allclose(z, ref, rtol=1e-11, atol=2e-15)
    bad = c.local(w, mass, a @ u, f @ u, mu, -u.T @ b, t, limit)
    assert np.abs(bad - ref).sum() > 1e-3


def test_condon_net_count_moments_equal_joint_poisson_model():
    p, samples, deriv, overlap = c.frames()
    assert overlap > 0.99
    temp = 295.0
    lines, _ = c.solve(p, samples[0], deriv["condon"], temp, c.CUTS[-1])
    w0, p0, q0 = c.d.jumps(temp)
    w = p["w"]
    n = 1 / np.expm1(w / (c.ce_transmit.KT * temp))
    omega = np.r_[w, w0]
    order = np.argsort(omega)
    # A single displaced product with 433 modes, independent of the separation code.
    for idx in (0, 1, 5):
        i, j = divmod(idx, 2)
        k = p["residual_factor"][i, j]
        s = (
            p["mass"]
            * (p["minima"][j + 7] - p["minima"][i]) ** 2
            * w
            / (2 * c.HARTREE_CM1)
        )
        plus = np.r_[s * (1 + n), k * p0]
        minus = np.r_[s * n, k * q0]
        z, a, m, r = c.d.conditional(
            omega[order], plus[order], minus[order], c.CUTS[-1][0]
        )
        centers, weight, width, pole, elastic = (
            row.reshape(14, -1)[idx] for row in lines
        )
        norm = weight.sum() + elastic[0]
        np.testing.assert_allclose(elastic[0] / norm, z, atol=1e-15, rtol=1e-10)
        np.testing.assert_allclose(weight / norm, a, rtol=1e-10, atol=1e-20)
        np.testing.assert_allclose(centers - pole, m, rtol=1e-9, atol=1e-7)
        np.testing.assert_allclose(width, r, rtol=1e-8, atol=1e-6)
    duplicated = dict(p, residual_factor=np.asarray(samples[0][1]["factors"]))
    with pytest.raises(AssertionError):
        c.solve(duplicated, samples[0], deriv["dynamic"], temp, c.CUTS[0])


def test_cold_replay_and_matched_window_bounds():
    row = c.d.read("modes2")
    assert c.source() == row["sha256"]
    p, samples, b, _ = c.frames()
    records = row["prediction"]
    prior = records["condon"]["narrow_windows"][1]
    check = records["dynamic"]
    new = check["narrow_windows"][1]
    assert prior["K"] == new["K"] == 123
    assert prior["dipole_bounds"][0][1] > new["dipole_bounds"][0][0]
    low, high = new["dynamic_minus_condon"][0]
    assert 3.54e-12 < low < high < 3.59e-12
    assert new["gaussian"][0] > new["dipole_bounds"][0][1]
    np.testing.assert_allclose(
        c.thermal_response(p, samples[0], b["dynamic"], c.CUTS[0])["absorption_cm_1"][
            "count"
        ]["total"],
        check["absorption_cm_1"]["count"]["total"],
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        c.transfer_field(p, samples, b["dynamic"])["peaks_cm1"],
        row["field"]["peaks_cm1"],
        atol=1e-5,
        rtol=0,
    )
    assert row["timing"]["relative_L1"] < 1e-10
    assert row["timing"]["relative_response"] < 1e-10
    assert [r["explicit"] for r in row["timing"]["runs"]] == [True, False, False, True]
    assert check["oscillator"][0][1] > records["condon"]["oscillator"][0][1]
    assert row["validation"]["dynamic"]["comparison"]["count"]["ratio_340_460"][
        0
    ] == pytest.approx(0.09682843)


@pytest.mark.parametrize("key", ["thermal", "film", "paterek"])
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="First band and thermal strength remain unresolved",
)
def test_accuracy_criteria(key):
    assert c.d.read("modes2")["validation"]["dynamic"]["gates"][key]
