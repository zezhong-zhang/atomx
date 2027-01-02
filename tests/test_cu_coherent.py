"""Independent angular, continuous momentum, and signed shell checks."""

import json

import numpy as np
import pytest
from scipy.integrate import quad

from docs.spectra_atlas import cu_coherent as cu


def test_neutral_norm():
    x = np.array([0, 1e-7, 0.006, 0.8, 4.0, 17.0])
    turn, line = cu.weights(x)

    def avg(t):
        return quad(lambda u: abs(np.expm1(1j * u * t)) ** 2 / 2, 0, 1)[0]

    np.testing.assert_allclose(turn, [avg(t) for t in x], atol=0, rtol=1e-13)
    np.testing.assert_allclose(
        line, [quad(avg, 0, t)[0] / t if t else 0 for t in x], atol=0, rtol=1e-13
    )
    with pytest.raises(ValueError):
        cu.weights([-1])


def test_momentum_bins():
    kf, e, g = cu.path.loss.poles(32)
    k = cu.sat.kernel()
    # Independently integrate q from the dispersion root, without binning.
    stop = (len(k.intensity) - 0.5) * k.step_eV / cu.path.HARTREE_EV
    a = kf * kf / 3
    d = json.loads(cu.FILE.with_suffix(".json").read_bytes())
    for j in (0, 8):
        r = d["radii_A"][j] / cu.path.loss.BOHR
        for which in range(2):
            total = 0.0
            for energy, strength in zip(e, g, strict=True):
                if energy >= stop:
                    continue
                limit = np.sqrt(2 * (np.sqrt(a * a + stop * stop - energy**2) - a))

                def exact(q, w=energy, r=r, which=which):
                    v = q * r
                    f = (
                        np.sinc(v / np.pi)
                        if not which
                        else quad(lambda x: np.sinc(v * x / np.pi), 0, 1)[0]
                    )
                    return (1 - f) * (w * w + a * q * q + q**4 / 4) ** -1.5

                total += (
                    strength
                    * energy**2
                    / np.pi
                    * quad(exact, 0, limit, epsabs=1e-12, epsrel=2e-11)[0]
                )
            assert total == pytest.approx(d["rates"][which][j], abs=2e-12, rel=0)


def test_interference():
    d = json.loads(cu.FILE.with_suffix(".json").read_bytes())
    assert cu.summary(d) == d["report"]
    g = d["rows"]["293"]["mid5"]["turn"]["gram"]
    assert abs(np.sum(g) - np.trace(g)) > 1e-4
    g[1][0] *= -1
    with pytest.raises((ValueError, AssertionError)):
        cu.summary(d)
