"""Independent checks on the two-mode lifetime and off-resonance controls."""

import numpy as np
import pytest
from scipy.constants import c, physical_constants
from scipy.integrate import quad

from atomx.constants import HARTREE_CM1
from docs.branch_physics import ce_cold as cc


def test_einstein_oscillator_relation_si():
    e = np.array([[19000.0, 25000.0], [17000.0, 20000.0], [-500.0, 0.0]])
    s = np.array([[1.0, 0.1], [0.2, 2.0], [3.0, 400.0]])
    re = physical_constants["classical electron radius"][0]
    f = np.maximum(e, 0.0) * s / (3 * HARTREE_CM1)
    expected = 2 * re * c * np.sum((2 * np.pi * 100 * e) ** 2 * f, axis=0)
    np.testing.assert_allclose(cc.rate(e, s), expected, rtol=2e-8)
    for bad in (-s, s.T, s * np.nan):
        with pytest.raises(ValueError):
            cc.rate(e, bad)


def test_reverse_closure_in_complex_rotated_frame():
    force = cc.sb.chain.read("mforce")
    mass = force["mode"]["mass_me"]
    s = cc.sb.ce_mforce.surface(force["raw"], mass, 0.0)
    slope = np.array([[1j, -0.1], [0.3, 0.2j]])
    mu = np.array([0.2 - 0.3j, 0.1])
    b = cc.sb._shells(3)[0]
    exact = cc.reverse_closure(s, mass, 8, b, mu, slope)
    e, w, _, _ = cc.sb.sticks(s, mass, 1, 8, 29000.0, mu, slope, 32, 3)
    np.testing.assert_allclose(w.sum(0), exact, atol=0.0, rtol=1e-12)
    count = len(cc.sb._shells(2)[0])
    upper = e[0] - 3 * s["omega"][1].min()
    tail = cc.rate(upper[None, :], (exact - w[:count].sum(0))[None, :])
    assert (cc.rate(e[count:], w[count:]) <= tail).all()


def test_causality_sum_rule_and_bound_for_unequal_widths():
    e = np.array([0.1, 2.0, 10.0])
    x = 1.2
    a, b = cc.off_resonance(e, x)
    g = np.array([0.5, 0.001, 30.0])
    v = cc.kernel(e, x, g)
    np.testing.assert_allclose(cc.kernel(e, -x, g), v.conj(), rtol=1e-15)
    assert (abs(v) <= a).all() and (v.imag <= g * b).all() and (v.imag > 0).all()
    for E, G in zip(e, g, strict=True):

        def integrand(u, E=E, G=G):
            return u * cc.kernel(E, u, G).imag

        m = sum(
            quad(integrand, lo, hi, epsabs=1e-11)[0]
            for lo, hi in [(0.0, E), (E, np.inf)]
        )
        assert m == pytest.approx(np.pi * E / 2, rel=1e-10)
    with pytest.raises(ValueError):
        cc.kernel(e, x, 0.0)
    with pytest.raises(ValueError):
        cc.off_resonance(e, 2.0)


def test_live_optical_bounds_and_replay():
    ref = cc.sb.chain.read("cold")
    old = cc.sb.chain.read("force_chain")
    assert ref["sha256"] == cc.source()
    assert ref["database_sha256"] == old["database_sha256"]
    assert ref["observed"] == old["observed"]
    assert 0 < ref["peak_KiB"] * 1024 < ref["requested_limit_bytes"]
    assert max(ref["max_relative_change"].values()) < 1e-7
    assert (
        ref["fine"]["absorption_cm_1"]["gaussian"] == old["thermal"]["distinct_dynamic"]
    )
    replay = cc.resolve(*cc.CUTOFFS[0])
    for run in (replay, ref["fine"]):
        for k, a in run["absorption_cm_1"]["radiative"].items():
            np.testing.assert_allclose(
                a, ref["coarse"]["absorption_cm_1"]["radiative"][k], rtol=1e-7, atol=0.0
            )
        v = np.asarray(run["absorption_cm_1"]["radiative"]["total"])
        bounds = run["alpha_bounds"]
        lo, hi, slope = (np.asarray(bounds[k]) for k in ("lo", "hi", "slope"))
        assert (lo <= v).all() and (v <= hi + slope * run["max_hwhm_cm1"]).all()
        assert run["max_hwhm_cm1"] <= run["upper_max_hwhm_cm1"] < 3.1e-5
        y = cc.ce_thermal.observation(v)
        assert max(cc.necessary_width(bounds, y).values()) <= run["max_hwhm_cm1"]
        assert min(cc.necessary_width(bounds, ref["observed"]).values()) > 0.003
        assert all(0.9 < row["fraction_ce"] < 1.0 for row in run["cold_largest"])


@pytest.mark.xfail(
    strict=True,
    reason="Vacuum E1 wings fail the ceramic temperature and cold-ratio tests",
)
@pytest.mark.parametrize("gate", ["thermal", "cold_ratio"])
def test_ceramic_targets(gate):
    assert cc.sb.chain.read("cold")["gates"][gate]
