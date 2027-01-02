"""Checks independent of the marked-Poisson formula and path factorization."""

import json

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
from scipy.stats import poisson

from docs.spectra_atlas import cu_path as cu


def test_continuous_momentum_cuts():
    kernel = cu.sat.kernel()
    kf, energies, g = spec = cu.loss.poles(32)
    rows = cu.split_rates(kernel, spec)
    end = (rows.shape[1] - 0.5) * kernel.step_eV / cu.HARTREE_EV
    alpha = kf**2 / 3
    for row, lo, hi in zip(rows, [0, kf, 2 * kf], [kf, 2 * kf, np.inf], strict=True):
        rate = 0
        for w, s in zip(energies, g, strict=True):
            bound = np.sqrt(2 * (np.sqrt(alpha**2 + max(0, end**2 - w**2)) - alpha))
            if bound > lo:
                rate += (
                    s
                    * w**2
                    / np.pi
                    * quad(
                        lambda q, w=w: (w * w + alpha * q * q + q**4 / 4) ** -1.5,
                        lo,
                        min(hi, bound),
                        epsrel=1e-12,
                    )[0]
                )
        assert abs(rate - row.sum()) < 1e-13


def test_signed_response_at_threshold():
    k = np.linspace(0, 3, 16)
    out = np.array([0, 0.48, 0.8, 1.2, 2.7])
    f = np.cos(k * 4)
    mean = 0.56
    bins = np.arange(40)
    p = poisson.pmf(bins, mean)
    m, j = cu.jacobian(p, [mean * (bins == 1)], 1, k, out)
    for i, e in enumerate(cu.sat.sat.EV_A2 * out**2):
        b = bins[bins <= e]
        y = CubicSpline(k, f)(np.sqrt((e - b) / cu.sat.sat.EV_A2))
        weights = p[b] / p[b].sum()
        assert m[i] @ f == pytest.approx(weights @ y, abs=1e-14)
        assert j[0, i] @ f == pytest.approx(
            weights @ (b * y) - (weights @ b) * (weights @ y), abs=1e-14
        )
    with pytest.raises(ValueError):
        cu.jacobian(p, [p], 1, k, out)


def test_path_replay_and_signs():
    d = json.loads(cu.ARCHIVE.read_bytes())
    r = cu.summary(d)
    assert r == d["report"]
    assert r["293"]["mid5"]["by_q"][0] > 0.13
    assert r["aps92_derivative"]["high"]["by_q"][0] < -0.11
    d["rows"]["293"]["mid5"]["gradient"][1][4] += 0.01
    with pytest.raises(AssertionError):
        cu.summary(d)
    with pytest.raises(ValueError):
        cu.components(np.zeros((2, 91)), np.zeros((2, 8, 61)))
