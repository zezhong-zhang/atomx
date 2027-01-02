"""Kramers Hessian gates for the archived two-axis Ce problem."""

import hashlib
import json

import numpy as np
import pytest

from docs.branch_physics import ce_khess as kh


def toy():
    e = np.repeat(np.arange(12, dtype=float), 2)
    t = np.zeros((12, 12))
    t[0, 1] = t[1, 0] = 1
    dh = np.array([2.0, -3.0])[:, None, None] * np.kron(t, np.eye(2))
    ddh = np.zeros((2, 2, 24, 24))
    ddh[0, 1, :2, :2] = ddh[1, 0, :2, :2] = 4 * np.eye(2)
    return e, np.eye(24), dh, ddh


def test_mixed_curvature_sign_factor_and_complex_doublet_gauge():
    e, u, dh, ddh = toy()
    v = u.astype(complex)
    v[:2, :2] = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
    value, mix, audit = kh.projected(e, v, dh, ddh)
    np.testing.assert_allclose(mix[..., 0], [[-8, 12], [12, -18]])
    np.testing.assert_allclose(mix[..., 1], -mix[..., 0])
    np.testing.assert_allclose(kh.gap(value)[..., 1], [[16, -28], [-28, 36]])
    np.testing.assert_allclose(kh.projected(e, u, dh, ddh)[0], value, atol=1e-13)
    assert max(audit.values()) < 1e-12

    def levels(point):
        h = np.diag(e) + np.einsum("a,aij->ij", point, dh)
        h += 0.5 * np.einsum("a,b,abij->ij", point, point, ddh)
        return np.linalg.eigvalsh(h)[::2]

    derivatives = []
    step = 0.0005
    for direction in kh.DIRS:
        displaced = [levels(np.array(direction) * step * t) for t in (0, -1, 1, -2, 2)]
        derivatives.append(kh.second(displaced, step))
    np.testing.assert_allclose(kh.tensor(*derivatives), value, atol=1e-7, rtol=0)


def test_reject_broken_hessian_and_non_kramers():
    e, u, dh, ddh = toy()
    ddh[0, 1, 1, 2] += 1
    with pytest.raises(ValueError):
        kh.projected(e, u, dh, ddh)
    e, u, dh, ddh = toy()
    ddh[0, 0, 1, 0] = ddh[0, 0, 0, 1] = 1
    with pytest.raises(ArithmeticError):
        kh.projected(e, u, dh, ddh)
    e, u, dh, ddh = toy()
    e[1] += 1e-4
    with pytest.raises(ValueError):
        kh.projected(e, u, dh, ddh)


def test_held_out_direction_uses_only_the_other_three(monkeypatch):
    e, u, dh, ddh = toy()
    monkeypatch.setattr(kh.ce_survey, "_lift", np.asarray)
    rows = {}
    for direction in kh.DIRS:
        for t in (0, -1, 1, -2, 2):
            p = kh.H * t * np.array(direction)
            m = np.einsum("a,aij->ij", p, dh)
            m += 0.5 * np.einsum("a,b,abij->ij", p, p, ddh)
            levels = np.linalg.eigvalsh(np.diag(e) + m)[::2]
            rows[tuple(p)] = (m, levels, e, u)
    before = kh.analyze(rows, kh.H)
    rows[kh.H, -kh.H][0][0, 0] += kh.H**2
    rows[kh.H, -kh.H][0][1, 1] += kh.H**2
    after = kh.analyze(rows, kh.H)
    change = np.subtract(after["held_out_Ha_bohr2"], before["held_out_Ha_bohr2"])
    np.testing.assert_allclose(change[1], 0, atol=1e-12)
    np.testing.assert_allclose(change[0, 1:], 4 / 3, atol=1e-12)


@pytest.fixture(scope="module")
def data():
    return json.loads((kh.HERE / "ce_khess.json").read_bytes())


def test_archive_identity_and_decomposition(data):
    assert data["sha256"] == kh.sources()
    assert data["cos2_min"] > 0.5
    assert len(set(data["coords_sha256"])) == 33
    assert data["tolerance_Ha_bohr2"] == kh.GATE == 1e-6
    assert [r["step_s_bohr"] for r in data["grid"]] == [0.005, 0.0025, 0.00125]
    assert [r["step_s_bohr"] for r in data["extrapolated"]] == [0.0025, 0.00125]
    eq = data["matched"]
    for r in data["grid"] + data["extrapolated"] + eq["grid"] + eq["extrapolated"]:
        assert r["pair_split"] < 1e-9
        assert max(r["residual"], r["reciprocity"]) < 1e-10
        # Exchange of curvature between complete doublets conserves the
        # trace of the 24-state Hamiltonian, even off the diagonal.
        mixing = np.asarray(r["mixing_Ha_bohr2"])
        np.testing.assert_allclose(mixing.sum(axis=-1), 0, atol=1e-10)
        K = np.asarray(r["attachment_Ha_bohr2"])
        np.testing.assert_allclose(kh.gap(K) * kh.HARTREE_CM1, r["gap_cm1_bohr2"])
        err = kh.gap(K - r["direct_Ha_bohr2"])
        np.testing.assert_allclose(err, r["gap_error_Ha_bohr2"], atol=1e-14)
        held = np.asarray(r["held_out_Ha_bohr2"])
        closure = np.asarray(r["directional_closure_Ha_bohr2"])
        np.testing.assert_allclose(held - r["included_Ha_bohr2"], closure)
        np.testing.assert_allclose(closure[0], closure[1], atol=1e-13)
        for n, key in [(9, "retained_9"), (12, "full_12")]:
            observed = r[key]
            assert observed["tensor_max"] == np.max(abs(err[..., :n]))
            assert observed["diagonal_max"] == np.max(abs(held[..., :n]))
            assert observed["passed"] == (
                max(observed["tensor_max"], observed["diagonal_max"]) < kh.GATE
            )


def test_low_bands_and_mixing(data):
    for r in data["grid"][1:] + data["extrapolated"][1:]:
        assert r["retained_9"]["passed"]
        K = np.asarray(r["gap_cm1_bohr2"])
        mix = np.asarray(r["gap_mixing_cm1_bohr2"])
        assert K[0, 1, 7] < 0 < K[0, 1, 8]
        assert mix[1, 1, 7] < 0 < mix[1, 1, 8]
        assert K[1, 1, 8] < 0
        assert K[0, 1, 8] - K[0, 1, 7] == pytest.approx(9277.07, abs=0.2)
    fine = data["extrapolated"][-1]
    assert fine["full_12"]["tensor_max"] < kh.GATE
    assert np.max(np.abs(fine["included_Ha_bohr2"])) < kh.GATE


@pytest.mark.xfail(strict=True, reason="coarse 17-frame diagonal holdout exceeds gate")
def test_coarse_diagonal(data):
    assert data["grid"][0]["retained_9"]["diagonal_max"] < kh.GATE


@pytest.mark.xfail(strict=True, reason="high 5d curvatures still depend on finite step")
def test_fixed_q_all_pairs_single_grid(data):
    assert data["grid"][-1]["full_12"]["tensor_max"] < kh.GATE


@pytest.mark.xfail(
    strict=True, reason="even extrapolation leaves directional closure error"
)
def test_fixed_q_all_pairs_held_out(data):
    assert data["extrapolated"][-1]["full_12"]["diagonal_max"] < kh.GATE


def test_equal_step_protocol_and_registered_solutions(data):
    assert len(data["q_points"]) == len(data["q_sha256"]) == 4
    for q, row, digest in zip(
        kh.refine.sample.STEPS, data["q_points"], data["q_sha256"], strict=True
    ):
        assert (row["q_bohr"], row["s_bohr"]) == (q, 0.0)
        assert row["ground"]["free"]["retained_gradient_Ha"] < 1e-10
        assert row["ground"]["free"]["dipole_residual"] < 1e-10
        assert row["peak_KiB"] < 11 * 2**20
        raw = json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n"
        assert hashlib.sha256(raw.encode()).hexdigest() == digest
        for path, sha in row["source"]["sha256"].items():
            assert kh.ce_structure.sha(kh.ex.ce_outer.ROOT / path) == sha
    for key in ("grid", "extrapolated"):
        for h, old, new in zip(
            [kh.H / 2, kh.H / 4], data[key][-2:], data["matched"][key], strict=True
        ):
            assert old["step_q_bohr"] == kh.H
            assert old["step_s_bohr"] == new["step_s_bohr"] == new["step_q_bohr"] == h
            assert old["richardson"] == new["richardson"] == (key == "extrapolated")
            assert old["tangent_Ha_bohr"][1] == new["tangent_Ha_bohr"][1]
            # Only q changed. Energy-level polarization uses the original two diagonals.
            assert old["direct_Ha_bohr2"][0][1] == new["direct_Ha_bohr2"][0][1]
            np.testing.assert_allclose(
                old["slope_error_Ha_bohr"][1], new["slope_error_Ha_bohr"][1], atol=1e-12
            )


def test_sixth_order_polynomial_cancels_in_hessian_extrapolation(monkeypatch):
    # A diagonal polynomial gives a known h^4 leading error in its fourth-order stencil.
    e = np.repeat(np.arange(12, dtype=float), 2)
    rows = {}
    monkeypatch.setattr(kh.ce_survey, "_lift", np.asarray)
    for direction in kh.DIRS:
        for t in (0, -1, 1, -2, 2, -4, 4, -8, 8):
            q, s = kh.H / 4 * t * np.array(direction)
            m = np.zeros((24, 24))
            m[:2, :2] = ((q - s) ** 2 + 1e8 * (q**6 + q**4 * s**2)) * np.eye(2)
            rows[q, s] = m, (e + m.diagonal())[::2], e, np.eye(24)
    coarse = kh.analyze(rows, kh.H / 4, equal=True)
    fixed_q = kh.analyze(rows, kh.H / 4, richardson=True)
    matched = kh.analyze(rows, kh.H / 4, richardson=True, equal=True)
    assert not coarse["full_12"]["passed"]
    assert not fixed_q["full_12"]["passed"]
    assert matched["full_12"]["passed"]
    np.testing.assert_allclose(
        np.asarray(matched["attachment_Ha_bohr2"])[..., 0],
        [[2, -2], [-2, 2]],
        atol=1e-12,
    )


@pytest.mark.parametrize("key", ["grid", "extrapolated"])
def test_equal_step_fine_gradient_all_pairs(data, key):
    a = data["matched"][key][-1]
    assert np.max(np.abs(a["slope_error_Ha_bohr"])) < kh.ex.ATTACHMENT_TOL


@pytest.mark.parametrize(
    "key",
    [
        pytest.param(
            "grid",
            marks=pytest.mark.xfail(
                strict=True, reason="s curvature of pair 12 exceeds gate"
            ),
        ),
        "extrapolated",
    ],
)
def test_equal_step_fine_tensor_all_pairs(data, key):
    assert data["matched"][key][-1]["full_12"]["tensor_max"] < kh.GATE


@pytest.mark.parametrize("key", ["grid", "extrapolated"])
@pytest.mark.xfail(
    strict=True, reason="matched step still fails the independent directional holdout"
)
def test_equal_step_fine_holdout_all_pairs(data, key):
    assert data["matched"][key][-1]["full_12"]["diagonal_max"] < kh.GATE


def test_replay_without_local_ao_files(data):
    pytest.importorskip("pyscf")
    check = kh.replay(data)
    assert check["cos2_min"] == pytest.approx(data["cos2_min"], abs=1e-10)
    for src, ref in [(check, data), (check["matched"], data["matched"])]:
        for key in ("grid", "extrapolated"):
            for r, saved in zip(src[key], ref[key], strict=True):
                for field in (
                    "attachment_Ha_bohr2",
                    "mixing_Ha_bohr2",
                    "slope_error_Ha_bohr",
                ):
                    np.testing.assert_allclose(
                        r[field], saved[field], rtol=0, atol=1e-9
                    )
                for field in (
                    "direct_Ha_bohr2",
                    "gap_error_Ha_bohr2",
                    "held_out_Ha_bohr2",
                ):
                    np.testing.assert_allclose(
                        r[field], saved[field], rtol=0, atol=1e-8
                    )
                assert r["full_12"]["passed"] == saved["full_12"]["passed"]
                assert r["retained_9"]["passed"] == saved["retained_9"]["passed"]
    for field in ("attachment_Ha_bohr2", "gap_Ha_bohr2", "closure_Ha_bohr2"):
        np.testing.assert_allclose(
            check["matched"]["closure_blocks"][field],
            data["matched"]["closure_blocks"][field],
            atol=1e-13,
            rtol=0,
        )
    with pytest.raises(ValueError, match="scalar archive"):
        kh.replay(dict(data, original_matrices_Ha={}))


def test_equal_step_low_bands_and_directional_closure(data):
    for key in ("grid", "extrapolated"):
        row = data["matched"][key][-1]
        assert row["retained_9"]["passed"]
        K = np.asarray(row["gap_cm1_bohr2"])
        assert K[0, 1, 7] < 0 < K[0, 1, 8]
        assert K[0, 1, 8] - K[0, 1, 7] == pytest.approx(9277.07, abs=0.2)
    r = data["matched"]["extrapolated"][-1]
    assert np.max(np.abs(r["included_Ha_bohr2"])) < kh.GATE
    closure = np.asarray(r["directional_closure_Ha_bohr2"])
    assert np.argmax(abs(closure[1])) == 10
    assert abs(closure[1, 10]) > kh.GATE


def test_signed_closure_attribution(data):
    saved = data["matched"]["closure_blocks"]
    assert saved["blocks"] == ["ff", "dd", "fd+df"]
    assert saved["step_bohr"] == kh.H / 4
    parts = np.asarray(saved["attachment_Ha_bohr2"])
    terms = np.asarray(saved["gap_Ha_bohr2"])
    assert terms.shape == parts.shape == (3, 12)
    np.testing.assert_allclose(terms, kh.gap(parts), atol=1e-15, rtol=0)
    ref = data["matched"]["extrapolated"][-1]["directional_closure_Ha_bohr2"]
    for direction in ref:
        np.testing.assert_allclose(terms.sum(axis=0), direction, atol=1e-13, rtol=0)
    np.testing.assert_allclose(
        terms[:, [7, 8, 10]].T * 1e6,
        [
            [1.547363, -1.883141, 0.020030],
            [1.528427, -2.363482, 0.099538],
            [1.545388, 0.552600, -0.068881],
        ],
        atol=1e-6,
        rtol=0,
    )
    assert saved["max_sum_error_Ha_bohr2"] < 1e-15
    assert saved["max_direction_error_Ha_bohr2"] < 1e-13


def test_cross_block_requires_both_signed_legs(monkeypatch):
    # Test the cross-term factor independently of PySCF spin transforms.
    monkeypatch.setattr(kh.ce_survey, "_lift", lambda x: np.kron(x, np.eye(2)))
    c = np.eye(12)
    c[np.ix_([0, 7], [0, 7])] = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    m = np.zeros((12, 12))
    m[0, 7] = m[7, 0] = -4
    parts, total = kh.split(m, np.kron(c, np.eye(2)))
    np.testing.assert_allclose(parts[:2], 0, atol=1e-15)
    np.testing.assert_allclose(parts[2, [0, 7]], [-4, 4])
    np.testing.assert_allclose(kh.gap(total)[7], 8)
