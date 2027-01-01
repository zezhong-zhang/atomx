"""Two-shell mode coordinates, signed forces and coupled oscillator closures."""

import json

import numpy as np
import pytest

from atomx.constants import HARTREE_CM1
from docs.branch_physics import ce_mforce as mf


def read(name="mforce"):
    return json.loads((mf.HERE / f"ce_{name}.json").read_bytes())


def test_displacement_coordinates_are_complete_radial_pair():
    shape, _ = mf.ce_outer.structure("film")
    xyz = shape[4]
    h = mf.sample.H
    a, b = [(mf.sample.shift(shape, *x)[4] - xyz) / h for x in [(h, 0), (0, h)]]
    np.testing.assert_allclose(np.sum(a * b), 0, atol=1e-12)
    np.testing.assert_allclose([np.sum(a * a), np.sum(b * b)], [8, 8], atol=1e-12)
    np.testing.assert_allclose(a[:4], b[:4])
    np.testing.assert_allclose(a[4:8], -b[4:8])
    np.testing.assert_equal(a[8:], 0)
    np.testing.assert_equal(b[8:], 0)
    np.testing.assert_allclose(
        mf.sample.shift(shape, h, 0)[4], mf.sample.radial.ce_ct_vib._shift(shape, h)[4]
    )
    with pytest.raises(ValueError, match="ordered"):
        mf.sample.shift(shape, 0, 1)


def test_recover_absolute_and_relative_forces_and_mixed_term():
    # Common force must cancel in a transition but remain in the state force.
    rows = []
    h = 0.01
    v = np.arange(9)
    for q in (-h, 0.0, h):
        for s in (-h, 0.0, h):
            base = 0.2 * q - 0.03 * s + 2 * q * q + s * s - 0.7 * q * s
            ev = (v + 1) * (0.2 + 0.5 * q + 0.7 * s + 0.8 * q * s + q * q)
            rows.append(
                dict(
                    q_bohr=q,
                    s_bohr=s,
                    ground={"free": dict(energy_Ha=base)},
                    attachment_Ha=ev,
                )
            )
    r = mf.stencil(rows, h)
    np.testing.assert_allclose(
        r["force_Ha_bohr"], [-0.2 - 0.5 * (v + 1), 0.03 - 0.7 * (v + 1)], rtol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(r["slopes_cm1_bohr"]) / HARTREE_CM1, [0.5 * v, 0.7 * v], rtol=1e-12
    )
    np.testing.assert_allclose(
        np.array(r["hessian_cm1_bohr2"]) / HARTREE_CM1, [[6, 0.1], [0.1, 2]], rtol=1e-11
    )
    np.testing.assert_allclose(
        np.array(r["gap_hessian_cm1_bohr2"])[0, 1] / HARTREE_CM1, 0.8 * v, rtol=1e-11
    )
    with pytest.raises(ValueError):
        mf.stencil(rows + rows[:1], h)


def test_quadratic_quantum_moments_against_rotated_final_basis():
    # Initial coordinates are oscillator eigenmodes. The two final modes
    # rotate, change frequency and shift. Sum |<f|i>|² for the actual Hf.
    n = 12
    m = 199000.0
    t = 220.0
    w = np.array([527.0, 682.0])
    q = np.diag(np.sqrt(np.arange(1, n)), 1)
    q = q + q.T
    x, y = np.sqrt(HARTREE_CM1 / (2 * m * w))[:, None, None] * np.stack(
        [np.kron(q, np.eye(n)), np.kron(np.eye(n), q)]
    )
    energies = np.arange(n) + 0.5
    ei = np.add.outer(w[0] * energies, w[1] * energies).ravel()
    p = np.exp(-ei / (t * mf.ce_transmit.KT))
    p /= p.sum()
    d = np.array([0.006, -0.002])
    dg = np.array([280.0, -718.0])
    dk = np.array([[-8100.0, 13200.0], [13200.0, 10200.0]])
    a, b = x + d[0] * np.eye(n * n), y + d[1] * np.eye(n * n)
    dv = (
        dg[0] * a
        + dg[1] * b
        + 0.5 * (dk[0, 0] * a @ a + dk[1, 1] * b @ b)
        + dk[0, 1] * a @ b
    )
    ef, u = np.linalg.eigh(np.diag(ei) + dv)
    strengths = u.T**2 * p
    shifts = np.subtract.outer(ef, ei)
    expected = np.sum(strengths * shifts)
    var = np.sum(strengths * (shifts - expected) ** 2)
    cov = np.diag(HARTREE_CM1 / (2 * m * w * np.tanh(w / (2 * mf.ce_transmit.KT * t))))
    np.testing.assert_allclose(
        mf.moments(d, cov, dg, dk), [expected, var], atol=1e-9, rtol=1e-10
    )


def test_gauge_and_two_step_replay():
    a = read()
    mode = a["mode"]
    r = a["rows"]
    assert len(r) == 17
    assert min(min(p["cos2"]) for p in r) > 0.5
    assert len({p["radial_sha"] for p in r}) == 1
    assert all(p["ground"]["free"]["retained_gradient_Ha"] < 1e-10 for p in r)
    for name in ("raw", "coarse"):
        assert mf.stencil(r, a[name]["step_bohr"]) == a[name]
    single = read("live")["mode"]
    np.testing.assert_allclose(
        a["raw"]["slopes_cm1_bohr"][0], single["slopes_cm1_bohr"], atol=1e-8
    )
    d = mode["derivatives"]["breathing"]
    square = (
        np.sum(abs(np.asarray(d["real"]) + 1j * np.asarray(d["imag"])) ** 2, axis=-1)
        * np.asarray(mode["lines_cm1"])
        / (3 * HARTREE_CM1)
    )
    np.testing.assert_allclose(square, single["square"], atol=1e-11)
    k = np.asarray(mode["force_cm1_bohr2"])
    v = np.array(mode["rotation"])
    np.testing.assert_allclose(v.T @ v, np.eye(2), atol=1e-13)
    np.testing.assert_allclose(
        v @ np.diag(k) @ v.T, a["raw"]["hessian_cm1_bohr2"], atol=1e-8
    )
    np.testing.assert_allclose(
        v @ mode["slopes_cm1_bohr"], a["raw"]["slopes_cm1_bohr"], atol=1e-9
    )


def test_common_curvature_limit_matches_displaced_quantum_sticks():
    a = read()
    t = read("joint_light_film")["prediction"]["thermal"]
    raw = dict(a["raw"], gap_hessian_cm1_bohr2=np.zeros((2, 2, 9)))
    for temp in (0.0, 473.0):
        stick = mf.modes(t, a["mode"], temp)
        analytic = mf.quadratic(t, a["mode"], raw, temp)
        for x, y in zip(stick, analytic, strict=True):
            for key in ("center", "zpl", "sigma", "area", "population"):
                assert x[key] == pytest.approx(y[key], rel=1e-11, abs=1e-9)
    with pytest.raises(ArithmeticError, match="unstable"):
        mf.surface(
            dict(raw, hessian_cm1_bohr2=[[1, 2], [2, 1]]), a["mode"]["mass_me"], 0
        )
    with pytest.raises(ValueError, match="unmatched"):
        mf.modes(dict(t, lines_cm1=np.array(t["lines_cm1"]) + 1.0), a["mode"], 295.0)


@pytest.mark.parametrize("name", ["evaluation", "quadratic"])
def test_recompute_at_ceramic_wavelengths(name):
    a = read()
    t = read("joint_light_film")["prediction"]["thermal"]
    expected = a[name]["prediction"]["absorption_cm_1"]["native"]
    for i, temp in enumerate(mf.ce_thermal.T):
        lines = (
            mf.modes(t, a["mode"], temp)
            if name == "evaluation"
            else mf.quadratic(t, a["mode"], a["raw"], temp)
        )
        got = mf.ce_thermal.alpha(lines, a["mode"]["cell_A"])
        for k, values in got.items():
            np.testing.assert_allclose(values, expected[k][i], rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("name", ["evaluation", "quadratic"])
def test_frozen_distributions_and_signed_attribution(name):
    result = read()[name]
    p = result["prediction"]
    cases = p["absorption_cm_1"]
    np.testing.assert_allclose(
        np.asarray(p["branch_alpha_cm_1"]).sum(axis=(1, 2)),
        cases["native"]["ce"],
        rtol=1e-10,
        atol=1e-12,
    )
    for key in ("cold_electrons", "cold_envelope"):
        np.testing.assert_allclose(cases[key]["total"][0], cases["native"]["total"][0])
        assert cases[key]["total"][-1][0] < cases["native"]["total"][-1][0]
    assert all(
        x["substrate_blank"]["inside_one_percent"] for x in result["film"]["cases"]
    )


@pytest.mark.parametrize("name", ["evaluation", "quadratic"])
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Two-coordinate Condon response overstates the ceramic 340 nm increase",
)
def test_two_coordinate_ceramic_total_validation(name):
    assert read()[name]["comparison"]["native"]["scores"]["total"]["both"]


def test_local_thermal_extent_and_electronic_stationarity_are_distinct():
    a = read()
    mass = a["mode"]["mass_me"]
    raw = a["raw"]
    for data in raw, a["coarse"]:
        s = mf.surface(data, mass, 473.0)
        np.testing.assert_allclose(
            np.einsum("ijk,ik->ij", s["k"], s["minima"]) + s["g"],
            0.0,
            rtol=0,
            atol=1e-9,
        )
        expected = HARTREE_CM1 / (
            2
            * mass
            * s["omega"]
            * np.tanh(s["omega"] / (2 * mf.ce_transmit.KT * 473.0))
        )
        c = s["axes"].swapaxes(1, 2) @ s["cov"] @ s["axes"]
        np.testing.assert_allclose(
            c, np.eye(2) * expected[:, None, :], rtol=1e-12, atol=1e-15
        )
        scale = a["coarse"]["step_bohr"]
        # This diagnostic marks extrapolation beyond either finite-difference width.
        assert np.all(np.sqrt(np.diag(s["cov"][0])) > scale)
        unconstrained = np.linalg.solve(
            s["k"][0], -HARTREE_CM1 * np.asarray(data["gradient_Ha_bohr"])
        )
        assert np.all(abs(unconstrained) > scale)


def test_boundary_ecp_local_product_and_independent_radial_audit():
    from docs.branch_physics import ce_mforce_check as check

    d = read("mforce_check")
    a, c, powers = d["exponents"], d["coefficients"], d["powers"]
    for row in d["rows"]:
        distance = row["distance_bohr"]
        pair = check.local_pair(distance, a, c, powers, 72)
        gaussian = check.gaussian(
            distance, np.asarray(a), np.asarray(c)[:, None], powers
        )[0, 0]
        ref = row["energy_Ha"]
        assert pair.sum() == pytest.approx(ref["independent"], abs=1e-13)
        assert gaussian == pytest.approx(ref["gaussian2"], abs=1e-13)
        assert ref["clipped"] == pytest.approx(ref["local"], abs=1e-13)
        assert ref["ecp"] + gaussian - ref["local2"] == pytest.approx(
            ref["corrected_ecp"], abs=1e-13
        )
        assert ref["corrected_ecp"] == pytest.approx(ref["replaced"], abs=1e-13)
    assert d["rows"][0]["pD2"] > 460 > d["rows"][1]["pD2"]
    assert d["fourth_cm1"]["ecp"] > 1
    assert abs(d["fourth_cm1"]["corrected_ecp"]) < 1e-6
    for key, value in d["fourth_cm1"].items():
        raw = [row["energy_Ha"][key] for row in d["rows"]]
        assert (np.diff(raw, n=4)[0] * HARTREE_CM1) == pytest.approx(value, abs=1e-6)
