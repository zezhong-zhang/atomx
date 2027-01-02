"""Cation displacement response in the corrected CeO16 film basis."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.linalg import expm

from docs.branch_physics import ce_nucresp as n


def test_orthogonal_response_in_nonorthogonal_metric():
    # Two degenerate occupied levels. In canonical coordinates a linear
    # density-induced Fock term adds 2*lambda to each OV denominator.
    z = np.array([[1.0, 0.1, -0.3], [0, 1.2, -0.15], [0, 0, 0.82]])
    t = np.linalg.inv(z)
    s = t.T @ t
    f = t.T @ np.diag([1.0, 1.0, 3.0]) @ t
    h = t.T @ np.array([[0.2, 0.5, -0.35], [0.5, -0.1, 0.41], [-0.35, 0.41, 0.22]]) @ t
    o, v = z[:, :2], z[:, 2:]

    def action(occ, d):
        return 0.35 * s @ n.density(occ, d) @ s

    do, df, audit = n.solve_response(s, f, o, v, h, action)
    np.testing.assert_allclose(do, -v @ (v.T @ h @ o) / (2 + 0.70), atol=1e-12)
    np.testing.assert_allclose(df, h + action(o, do), atol=1e-12)
    np.testing.assert_allclose(o.T @ s @ do, 0, atol=1e-12)
    assert audit["residual"] < 1e-12
    with pytest.raises(ArithmeticError):
        n.solve_response(s, s, o, v, h, action)


def test_nested_projection_and_ritz_response():
    rng = np.random.default_rng(398)
    z = np.eye(20) + rng.normal(size=(20, 20)) * 0.02
    t = np.linalg.inv(z)
    s = t.T @ t
    f = t.T @ np.diag([-2, -1] + [0.1] * 12 + [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]) @ t
    a = rng.normal(size=(20, 20))
    df = (a + a.T) / 7
    b = z[:, 2:18] + rng.normal(size=(20, 16)) * 0.03
    shells = [b[:, :12], b[:, 12:]]
    g = rng.normal(size=(20, 20))
    g = (g - g.T) / 4
    o = z[:, :2]
    h, d, _ = n.endpoint(shells, s, o, (z @ g)[:, :2], f, df)

    def direct(x):
        return n.direct_ritz(shells, s, (z @ expm(x * g))[:, :2], f + x * df)

    eps = 1e-5
    np.testing.assert_allclose(h, direct(0), atol=1e-13)
    np.testing.assert_allclose(
        d, (direct(eps) - direct(-eps)) / (2 * eps), atol=1e-9, rtol=0
    )
    # A pure occupied rotation cannot contribute to a projected gap.
    _, null, _ = n.endpoint(shells, s, o, o @ g[:2, :2], f, 0 * df)
    np.testing.assert_allclose(null, 0, atol=1e-12)
    with pytest.raises(ValueError):
        n.endpoint(shells, s, o, o, f, df)


def test_sector_kernel_on_indefinite_density():
    lib = pytest.importorskip("pyscf.lib")
    rng = np.random.default_rng(128)
    op = SimpleNamespace(sc=np.eye(4), parts=[slice(0, 2), slice(2, 4)], blocks={})
    ir = np.array([0, 0, 1, 1])
    op.off = ir[:, None] != ir
    a = rng.normal(size=(6, 4, 4))
    B = (a + a.swapaxes(1, 2)) * ((np.arange(6) // 3)[:, None, None] == op.off)
    for i, ia in enumerate(op.parts):
        for j, ib in enumerate(op.parts):
            k = 3 * (i ^ j)
            op.blocks[i, j] = B[k : k + 3, ia, ib].transpose(1, 0, 2)
    env = SimpleNamespace(bath=rng.normal(size=(3, 10)))
    u = np.array([[0.8, 0.6], [-0.6, 0.8]])
    occ = np.eye(4)[:, [0, 2]] @ u
    do = np.eye(4)[:, [1, 3]] @ np.diag([0.15, -0.2]) @ u
    dd = n.density(occ, do)
    j = np.einsum("pij,pkl,kl->ij", B, B, dd)
    k = np.einsum("pik,kl,pjl->ij", B, dd, B)
    bath = lib.unpack_tril(env.bath.T @ (env.bath @ n.ce.ce_bath._pair(dd)))
    action = n.response_kernel(op, env, occ)
    np.testing.assert_allclose(action(occ, do), j - k * 0.5 - bath, atol=1e-12)
    with pytest.raises(ArithmeticError):
        action(occ, do[:, ::-1])


@pytest.mark.parametrize("element", ["Al", "Y"])
def test_arbitrary_boundary_source_translation(element):
    gto = pytest.importorskip("pyscf.gto")
    m = gto.M(atom="H 0 0 0; H 0 0 1", basis="6-31g", verbose=0)
    x = np.array([1.0, 0.5, 2.9])
    direction = np.array([0.4, -0.5, 0.3])
    points = np.array([[0.0, 1.0, 0.4], [1.4, -0.8, 0.12]])

    def evaluate(t):
        p = x + t * direction
        return n.cation(m, element, p), n.ce.ce_bath._sources(
            points, p[None], np.array([3.0])
        )

    h = 1e-4
    small, large = evaluate(-h), evaluate(h)
    np.testing.assert_allclose(
        (large[0] - small[0]) / (2 * h),
        n.cation(m, element, x, direction),
        atol=1e-8,
        rtol=0,
    )
    np.testing.assert_allclose(
        (large[1] - small[1]) / (2 * h),
        n.charge_field(points, x, direction),
        atol=1e-9,
        rtol=0,
    )


@pytest.fixture(scope="module")
def record():
    return json.loads((n.HERE / "ce_nucresp.json").read_bytes())


def test_live_archived_stages_and_direct_displacements(record):
    pytest.importorskip("pyscf")
    assert record["code"] == n.source()
    truth = json.loads((n.HERE / "ce_df_gradient.json").read_bytes())
    ref = json.loads((n.HERE / "ce_ygauss.json").read_bytes())["rows"][0]
    assert record["state_sha256"] == truth["state_sha256"]
    for k in ("frame_sha256", "radial_sha"):
        assert record[k] == ref[k]
    assert record["central_df_error"] < 1e-8
    assert record["response"]["oracle_fock"] < 1e-8
    assert record["spinor_residual"] < 1e-10
    for k in ("residual", "oracle_ov", "dipole_residual"):
        assert 0 <= record["response"][k] < 1e-10
    points = record["displacements"]
    assert [p["step_bohr"] for p in points] == [-0.0025, 0.0025, -0.005, 0.005]
    for p in points:
        assert p["retained_gradient_Ha"] < 1e-10
        assert p["dipole_residual"] < 1e-10
        assert p["clamped"] == 0 and p["cos2"] > 0.5
        assert abs(p["electrons"] - 186) < 1e-9
    end = record["stages"]["finish"]
    assert 0 < end[2] < 12 * 2**20 and end[0] > 0
    assert len(record["affinity"]) == 1


def test_signed_terms_and_excitation_slopes(record):
    slopes = np.asarray(record["levels_Ha_bohr"])
    assert slopes.shape == (12,)
    components = np.asarray(record["components_cm1_bohr"])
    assert components.shape == (4, 12)
    gaps = (slopes - slopes[0]) * n.HARTREE_CM1
    np.testing.assert_allclose(gaps, record["gap_cm1_bohr"], atol=1e-9, rtol=0)
    np.testing.assert_allclose(components.sum(axis=0), gaps, atol=1e-8, rtol=0)
    small, large, extrapolated = record["differences"]
    for k in ("levels", "matrix_Ha_bohr"):
        ref = (4 * np.asarray(small[k]) - np.asarray(large[k])) / 3
        np.testing.assert_allclose(extrapolated[k], ref, atol=1e-12, rtol=0)
    diff = np.subtract(slopes, extrapolated["levels"])
    assert np.max(abs(diff)) == pytest.approx(
        extrapolated["errors"]["levels"], abs=1e-14
    )
    assert np.max(abs(diff)) < n.ex.ATTACHMENT_TOL
    assert np.max(abs(diff - diff[0])) < n.ex.ATTACHMENT_TOL
    assert extrapolated["errors"]["attachment"] < 1e-6
    assert extrapolated["errors"]["free"] < 1e-6


def test_reconstruct_ground_stencils_and_signed_matrices(record):
    """Energies are differences, not fits to the analytic slopes."""
    pytest.importorskip("pyscf")
    data = np.asarray([p["energy_Ha"] for p in record["displacements"]])
    small = (data[1] - data[0]) / 0.005
    large = (data[3] - data[2]) / 0.01
    for d, val in zip(
        record["differences"], [small, large, (4 * small - large) / 3], strict=True
    ):
        assert abs(val - record["ground_Ha_bohr"]) == pytest.approx(
            d["errors"]["free"], abs=1e-9
        )
    derivative = np.asarray(record["attachment_Ha_bohr"])
    np.testing.assert_allclose(derivative, derivative.T, atol=1e-12, rtol=0)
    for trial in record["differences"]:
        d = np.subtract(derivative, trial["matrix_Ha_bohr"])
        assert np.max(abs(d)) == pytest.approx(trial["errors"]["attachment"], abs=1e-14)


def test_axial_sign_and_preregistered_physical_extent(record):
    motion = np.zeros((14, 3))
    motion[:2, 0] = [1, -1]
    np.testing.assert_allclose(record["direction"], motion, atol=1e-14)
    terms = np.asarray(record["components_cm1_bohr"])
    signs = np.sign(terms[:, 7:9])
    np.testing.assert_array_equal(signs, [[-1, 1], [-1, 1], [1, 1], [-1, -1]])
    assert terms[:2, 7].sum() < 0 < terms[:, 7].sum() < terms[:, 8].sum()
    assert abs(terms.sum(axis=0)[0]) < 1e-12
    np.testing.assert_allclose(
        terms.sum(axis=0)[7:9], [361.49053, 1806.69885], atol=1e-5, rtol=0
    )
