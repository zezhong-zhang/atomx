"""Independent phonon-count, causal response and cold-mixture checks."""

import numpy as np
import pytest
from scipy.special import factorial

from docs.branch_physics import ce_dephase as d


def test_signed_counts_by_direct_poisson_enumeration():
    # Keep opposite-energy events at net count zero separate from the pole.
    w = np.array([3.0, np.sqrt(29.0)])
    p = np.array([0.6, 0.25])
    q = np.array([0.10, 0.03])
    limit = 18
    z, weight, mu, sigma = d.conditional(w, p, q, limit)
    n = np.arange(limit + 1)

    def pmf(a):
        return np.exp(-a) * a**n / factorial(n)

    prob = np.einsum("i,j,k,l->ijkl", pmf(p[0]), pmf(p[1]), pmf(q[0]), pmf(q[1]))
    a, b, c, h = np.ogrid[0 : limit + 1, 0 : limit + 1, 0 : limit + 1, 0 : limit + 1]
    energy = w[0] * (a - c) + w[1] * (b - h)
    counts = a + b - c - h
    elastic = (a == c) & (b == h)
    assert z == pytest.approx(prob[elastic].sum(), abs=1e-14, rel=0.0)
    assert weight[limit] > 0 and sigma[limit] > 0
    t = np.array([0.01, 0.1, 1.0])
    reference = [np.sum(prob * np.exp(1j * energy * time)) for time in t]
    np.testing.assert_allclose(d.correlate(t, w, p, q), reference, atol=1e-14, rtol=0)
    prob[elastic] = 0
    for power, raw in enumerate((weight, weight * mu, weight * (sigma**2 + mu**2))):
        full = np.bincount((counts + 2 * limit).ravel(), (prob * energy**power).ravel())
        np.testing.assert_allclose(full[limit:-limit], raw, atol=1e-13, rtol=0.0)
    with pytest.raises(ArithmeticError, match="incomplete"):
        d.conditional(w, p, q, 2)
    with pytest.raises(ValueError):
        d.conditional(w, p, -q, limit)


def test_resolved_pole_and_gaussian_causal_partners():
    e = np.array([1.2, 3.8])
    w = np.array([0.2, 0.1])
    sigma = np.array([0.32, 0.6])
    z = np.array([1.0])
    elastic = np.array([0.4])
    lines = e, w, sigma, z, elastic
    probe = np.array([0.2, 1.01, 2.3, 4.0])
    observed = d.response(lines, probe)
    ref = [
        dict(area=a, center=b, sigma=c, population=1.0)
        for a, b, c in zip(w, e, sigma, strict=True)
    ]
    unit = np.pi * 1e4 / (d.constants.ALPHA**2 * d.constants.BOHR_RADIUS_M)
    gauss = d.ce_transmit.susceptibility(ref, probe, unit)
    np.testing.assert_allclose(
        observed, gauss + elastic[0] / (1.0 - probe**2), rtol=1e-12, atol=0
    )
    assert (observed.imag > 0).all()
    with pytest.raises(ValueError, match="elastic pole"):
        d.response(lines, z)


def test_live_bath_and_short_time_characteristic():
    row = d.read("dephase")
    assert row["sha256"] == d.source()
    assert row["validation"]["database_sha256"] == d.read("cold")["database_sha256"]
    assert row["affinity"] and len(row["affinity"]) == 1
    assert 0 < row["peak_KiB"] < 4 * 2**20
    assert row["cutoffs"] == list(d.CUTOFFS)
    prediction = row["prediction"]
    assert prediction["max_relative_change"] < 1e-9
    blocks = prediction["blocks"]
    assert [b["temperature_K"] for b in blocks] == list(d.ce_thermal.T)
    for block in blocks:
        temp = block["temperature_K"]
        w, p, q = d.jumps(temp)
        np.testing.assert_allclose(
            q / p, np.exp(-w / (d.ce_transmit.KT * temp)), rtol=1e-12
        )
        audit = d.bath(temp, d.CUTOFFS[0])
        for k in (
            "characteristic_error_1",
            "characteristic_error_10",
            "elastic",
            "first_decay_fs",
            "balance_defect",
        ):
            assert audit[k] == pytest.approx(block[k], abs=1e-12, rel=0)
        time = audit["first_decay_fs"] * 1e-15 * 2 * np.pi * d.ce_cold.C_CM_S
        assert abs(d.correlate([time], w, p, q)[0]) == pytest.approx(
            np.exp(-1.0), abs=1e-10, rel=0.0
        )
        assert block["characteristic_error_10"] < 0.01
    share = np.array(prediction["ce_fractions"])
    np.testing.assert_allclose(share.sum((1, 2)), 1.0, atol=1e-12, rtol=0.0)
    assert share[0, 0, :, 0].sum() > 0.90 and share[-1, 1, :, 0].sum() > 0.75
    assert row["validation"]["gates"]["cold_ratio"]


def test_replay_and_mixture_obstruction():
    pytest.importorskip("pyscf")
    data = d.read("dephase")
    old = data["prediction"]
    current = d.predict()
    for model, values in current["absorption_cm_1"].items():
        np.testing.assert_allclose(
            values["total"], old["absorption_cm_1"][model]["total"], rtol=1e-11, atol=0
        )
    for case in d.CASES:
        np.testing.assert_allclose(
            current["positions_cm1"][case]["count"],
            old["positions_cm1"][case]["count"],
            rtol=0.0,
            atol=1e-3,
        )
    for a, b in zip(current["film"]["stack"], old["film"]["stack"], strict=True):
        np.testing.assert_allclose(a["signal"], b["signal"], atol=1e-12, rtol=0)
    g = current["geometry"]
    assert (
        min(
            data["validation"]["positions"]["paterek"][
                "static_mixture_min_relative_error"
            ]
        )
        > 0.01
    )
    sites = [g["sites"][k] for k in ("efg", "antisite_a", "antisite_b")]
    e = np.array([s["energy_cm1"] for s in sites])
    f = np.array([s["f"] for s in sites])
    # Popoviciu's bound is sharp for each band separately. Equal optical
    # weights of the two extreme sites generally require unequal site counts.
    for j in (0, 1):
        idx = np.array([e[:, j].argmin(), e[:, j].argmax()])
        mix = np.zeros(3)
        mix[idx] = 1 / f[idx, j]
        mean = np.average(e[:, j], weights=mix * f[:, j])
        var = np.average((e[:, j] - mean) ** 2, weights=mix * f[:, j])
        assert np.sqrt(var) == pytest.approx(g["efg_sigma_upper_cm1"][j], abs=1e-8)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Shared independent bath misses the thermal and sample gates",
)
@pytest.mark.parametrize("key", ["thermal", "paterek", "film"])
def test_shared_bath_targets(key):
    assert d.read("dephase")["validation"]["gates"][key]
