"""Independent checks on analytic-Y response and rotated vibrational surfaces."""

import json
from copy import deepcopy

import numpy as np
import pytest

from docs.branch_physics import ce_modes2 as modes
from docs.branch_physics import ce_ygrid as g


def surface(rotated):
    gap = np.zeros((2, 2, 9))
    if rotated:
        gap[:, :, 7] = [[28000.0, 14000.0], [14000.0, -20000.0]]
    slopes = np.zeros((2, 9))
    slopes[:, 7] = [3200.0, -1700.0]
    raw = dict(
        gap_hessian_cm1_bohr2=gap,
        hessian_cm1_bohr2=[[240000.0, 11000.0], [11000.0, 310000.0]],
        slopes_cm1_bohr=slopes,
    )
    mass = 240000.0
    sf = modes.ce_mforce.surface(raw, mass, 0.0)
    return (
        sf,
        mass,
        np.array([0.18 + 0.1j, -0.04j]),
        np.array([[0.35, 0.07j], [-0.11j, 0.45]]),
    )


def test_hot_diagonal_and_signed_count_against_individual_sticks():
    sf, mass, mu, b = surface(True)
    args = (sf, mass, 0, 7, 21500.0, mu, b)
    temperatures = [123, 473]
    grid, shift, poles = g.local_counts(*args, temperatures, 4, 6)
    assert np.ptp(shift) > 10.0
    energy, strength, *_ = modes.ce_sideband.sticks(*args, 4, 6)
    n, m = (modes.ce_sideband._shells(k)[0] for k in (4, 6))
    for t, temp in enumerate(temperatures):
        q = np.exp(-sf["omega"][0] / (modes.ce_transmit.KT * temp))
        expect = np.zeros((3, 13))
        for i, a in enumerate(n):
            prob = np.prod((1 - q) * q**a)
            for j, c in enumerate(m):
                value = prob * strength[i, j]
                delta = energy[i, j] - energy[0, 0]
                if np.array_equal(a, c):
                    assert shift[i] == pytest.approx(delta, abs=1e-10)
                    assert poles[t, i] == pytest.approx(value, abs=1e-15)
                else:
                    expect[:, 6 + sum(c - a)] += value * np.array(
                        [1, delta, delta * delta]
                    )
        np.testing.assert_allclose(grid[t], expect, rtol=1e-12, atol=1e-15)
    with pytest.raises(ValueError, match="diagonal"):
        g.local_counts(*args, temperatures, 6, 4)


@pytest.mark.parametrize("temperature", [123, 473])
def test_equal_curvature_limit_against_generating_function(temperature):
    """The full two-surface trace must reduce to the independent Poisson solution."""
    sf, mass, mu, b = surface(False)
    args = (sf, mass, 0, 7, 21500.0, mu, b)
    grid, shift, poles = g.local_counts(*args, [temperature], 24, 36)
    bath = modes.d.jumps(temperature)
    w = sf["omega"][0]
    rot = sf["axes"][0]
    center = sf["minima"] @ rot
    value = modes.local(w, mass, center[0], center[7], mu, rot.T @ b, temperature, 14)
    ref = modes.merge(value, w, 0.9, bath, 60, 14)
    y, m, s, z = g.convolve(grid[0], shift, poles[0], bath, 0.9, 60)
    np.testing.assert_allclose(shift, 0, atol=1e-10)
    np.testing.assert_allclose(z.sum(), ref[-1], rtol=1e-11)
    for a, c in zip(
        (y, y * m, y * (s * s + m * m)),
        (ref[0], ref[0] * ref[1], ref[0] * (ref[2] ** 2 + ref[1] ** 2)),
        strict=True,
    ):
        np.testing.assert_allclose(a, c, rtol=0, atol=1e-10 * np.max(abs(c)))
    with pytest.raises(ValueError, match="moments"):
        g.convolve(grid[0], shift, poles[0], bath, 0.9, 12)


@pytest.fixture(scope="module")
def archive():
    return json.loads(g.ARCHIVE.read_bytes())


@pytest.fixture(scope="module")
def replay(archive):
    return g.summary(archive)


def test_integrity_and_sample_isolation(archive):
    with pytest.raises(ValueError, match="changed displacement"):
        g.summary(dict(archive, frame_set_sha256=""))
    with pytest.raises(ValueError, match="sample database"):
        g.summary(dict(archive, database_sha256=""))
    with pytest.raises(ValueError, match="analytic driver"):
        g.summary(dict(archive, driver=archive["driver"] + "\n"))
    frames = deepcopy(archive["frames"]["paterek"])
    with pytest.raises(ValueError, match="squares"):
        g.rows_for("paterek", frames[:-1] + frames[:1])
    frames[3]["point"]["analytic"]["provider_sha256"] = ""
    with pytest.raises(ValueError, match="identity"):
        g.rows_for("paterek", frames)
    film = deepcopy(archive["frames"]["film"])
    film[1], film[2] = film[2], film[1]
    with pytest.raises(ValueError, match="displacement"):
        g.rows_for("film", film)


def test_reproduces_stencils_and_spectral_moments(archive, replay):
    for k, r in replay["samples"].items():
        c = r["coarse"]
        assert (
            r["previous_fourth_cm1"] > 11.5
            and abs(c["host_long_fourth_difference_cm1"]) < 0.01
        )
        assert (
            r["previous_hessian_change"] > 0.09 and c["hessian_relative_change"] < 1e-4
        )
        assert c["raw"]["mixed_cm1_bohr2"] > 0 and r["raw"]["mixed_cm1_bohr2"] > 0
        assert r["cos2_min"] > 0.95
        assert max(abs(np.array(r["coarse_delta_cm1"]))) < 1
        v = r["variable"]
        for tag in ("moment_max", "coarse_moment_max"):
            assert all(np.array(v[tag]) < [1e-10, 1e-6, 1e-6])
        assert len(v["ratio"]) == len(r["thermal"]["ratio"]) == 8
        ref = archive["report"]["samples"][k]
        for name in ("thermal", "variable"):
            np.testing.assert_allclose(r[name]["ratio"], ref[name]["ratio"], rtol=1e-9)
            assert not archive["thermal_scores"][k][name]["both"]
        np.testing.assert_allclose(
            v["score"]["peaks_cm1"],
            ref["variable"]["score"]["peaks_cm1"],
            rtol=0,
            atol=1e-5,
        )
    assert replay["observed_shift_cm1"] > 400 and replay["first_shift_cm1"] < 10


@pytest.mark.parametrize("case", g.CASES)
@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="First peak still outside one percent"
)
def test_both_bands_in_one_percent(replay, case):
    assert replay["samples"][case]["independent"]["scores"]["screened"]["both"]


@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="UV thermal trend worse than a constant"
)
def test_thermal_channels(archive):
    assert archive["thermal_scores"]["film"]["thermal"]["both"]


def test_parent_rotation_preserves_both_legs_and_bare_operator():
    rng = np.random.default_rng(810)
    tensor = rng.normal(size=(15, 5, 3, 12, 12))
    q, _ = np.linalg.qr(rng.normal(size=(12, 12)))
    moved, minimum = g.transport_induced(
        tensor, q @ np.diag(np.linspace(0.91, 0.99, 12))
    )
    np.testing.assert_array_equal(moved[:, 0], tensor[:, 0])
    np.testing.assert_allclose(
        moved[:, 1:], q.T @ tensor[:, 1:] @ q, atol=1e-13, rtol=0
    )
    assert minimum == pytest.approx(0.91**2)
    with pytest.raises(ValueError, match="active space"):
        g.transport_induced(tensor, 0.5 * q)
