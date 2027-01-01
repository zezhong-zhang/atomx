"""Independent thermal trace in a product Fock basis, including interference."""

import numpy as np
import pytest

from atomx.constants import HARTREE_CM1
from docs.branch_physics import ce_mforce, ce_moment, ce_transmit


def model():
    k = np.array([[33000.0, 3200.0], [3200.0, 56000.0]])
    diff = np.zeros((2, 2, 9))
    diff[:, :, 7] = [[900.0, 2100.0], [2100.0, -2600.0]]
    g = np.zeros((2, 9))
    g[:, 0] = [75.0, -52.0]
    g[:, 7] = [-1400.0, 620.0]
    return dict(slopes_cm1_bohr=g, hessian_cm1_bohr2=k, gap_hessian_cm1_bohr2=diff)


@pytest.mark.parametrize("temp", [0, 295, 473])
def test_signed_quantum_trace(temp):
    mass = 32000.0
    s = ce_mforce.surface(model(), mass, temp)
    gap = 23500.0
    mu = np.array([0.21 + 0.02j, 0.1j])
    b = np.array([[0.15j, -0.37], [0.42, -0.5j]])
    got = ce_moment.moments([gap], mu[None], b[None], s, mass, [0], [7])
    # Independently diagonalize the upper surface in the eigenbasis of
    # the lower one. Neither Gaussian integrals nor sum rules are used.
    n = 22
    w = s["omega"][0]
    a = np.diag(np.sqrt(np.arange(1, n)), 1)
    x = a + a.T
    q = np.array([np.kron(x, np.eye(n)), np.kron(np.eye(n), x)])
    q *= np.sqrt(HARTREE_CM1 / (2 * mass * w))[:, None, None]
    q = np.einsum("ij,jab->iab", s["axes"][0], q)
    q += s["minima"][0, :, None, None] * np.eye(n * n)
    ei = np.add.outer(w[0] * np.arange(n), w[1] * np.arange(n)).ravel()
    hf = np.diag(ei) + np.einsum("i,iab->ab", s["g"][7] - s["g"][0], q)
    for i, j in np.ndindex(2, 2):
        hf += 0.5 * (s["k"][7] - s["k"][0])[i, j] * (q[i] @ q[j])
    ef, v = np.linalg.eigh(hf)
    weights = np.zeros_like(v)
    for t, u in zip(mu, b.T, strict=True):
        weights += abs(v.T @ (np.eye(n * n) * t + np.einsum("i,iab->ab", u, q))) ** 2
    p = np.exp(-ei / (ce_transmit.KT * temp)) if temp else (ei == 0).astype(float)
    weights *= p / p.sum()
    delta = gap + ef[:, None] - ei
    norm = weights.sum()
    center = (weights * delta).sum() / norm
    sigma = np.sqrt((weights * (delta - center) ** 2).sum() / norm)
    np.testing.assert_allclose(
        np.ravel(got), [norm, center, sigma], atol=1e-9, rtol=1e-10
    )


def test_invalid_inputs():
    s = ce_mforce.surface(model(), 32000.0, 295.0)
    for i, j in ((-1, 8), (1, 9), (7, 0)):
        with pytest.raises(ValueError):
            ce_moment.moments(
                [1.0], np.ones((1, 1)), np.zeros((1, 2, 1)), s, 32000.0, [i], [j]
            )
    with pytest.raises(ArithmeticError):
        ce_moment.moments(
            [1.0], np.ones((1, 1)), np.zeros((1, 2, 1)), s, 32000.0, [0], [7]
        )


def test_second_band_loss_and_dispersion_bounds():
    from docs.branch_physics import ce_ceiling, ce_thermal

    rng = np.random.default_rng(831)
    lines = [
        dict(
            i=i,
            j=j,
            center=([21645, 29649][j] - 350 * i),
            sigma=140.0,
            area=1e-7,
            population=1 / 7,
        )
        for i, j in np.ndindex(7, 2)
    ]
    c = ce_ceiling.bound(lines, 12.0)
    x = 1e7 / 340.0
    for step in range(32):
        for line in lines[1::2]:
            line["sigma"] = (
                abs(line["center"] - x) if step == 0 else 10 ** rng.uniform(-2, 5)
            )
        actual = ce_thermal.alpha(lines, 12.0)["total"]
        assert (actual >= c["min_alpha_cm_1"]).all() and (
            actual <= c["max_alpha_cm_1"]
        ).all()
        assert np.divide(*actual) <= c["max_ratio"]
    lines[1]["center"] = x
    with pytest.raises(ValueError, match="on-resonance"):
        ce_ceiling.bound(lines, 12.0)
