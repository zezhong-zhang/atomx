"""Independent moving-frame and locked CeO16 Kramers derivative tests."""

import json

import numpy as np
import pytest
from scipy.linalg import block_diag, expm

from docs.branch_physics import ce_exgrad as ex


def _problem():
    rng = np.random.default_rng(540)

    def hermitian():
        a = rng.normal(size=(12, 12))
        return np.kron((a + a.T) / 12, np.eye(2))

    def gauge():
        z = rng.normal(size=(12, 2, 2)) + 1j * rng.normal(size=(12, 2, 2))
        return block_diag(*np.linalg.qr(z)[0])

    # Pure intrapair basis motion tests the connection sign independently
    # of the off-diagonal response induced by the perturbation.
    a = gauge()
    return (
        np.repeat(np.arange(12.0), 2),
        gauge(),
        hermitian(),
        hermitian(),
        a - a.conj().T,
    )


def test_moving_basis_and_reduced_resolvent_against_rediagonalization():
    e, u, dh, ddh, a = _problem()
    de, du, residual = ex.response(e, u, dh, a)
    second, mixed = ex.curvature(u, du, dh, ddh)
    h = 0.0003

    def at(t):
        w, v = np.linalg.eigh(np.diag(e) + t * dh + 0.5 * t**2 * ddh)
        aligned, _ = ex.tm.align(u, v, expm(t * a))
        return w.reshape(-1, 2).mean(axis=1), aligned

    lo, left = at(-h)
    hi, right = at(h)
    assert residual < 1e-10
    assert np.linalg.norm(mixed) > 0.1
    np.testing.assert_allclose(du, (right - left) / (2 * h), atol=2e-7, rtol=0)
    np.testing.assert_allclose(de, (hi - lo) / (2 * h), atol=1e-7, rtol=0)
    np.testing.assert_allclose(second, (hi + lo - 2 * e[::2]) / h**2, atol=1e-6, rtol=0)

    # Change the two spinor columns of every doublet independently.
    dx, dy, _ = ex.response(e, np.eye(24), dh, a)
    np.testing.assert_allclose(dx, de, atol=1e-12)
    np.testing.assert_allclose(dy @ u, du, atol=1e-12)
    np.testing.assert_allclose(
        ex.curvature(np.eye(24), dy, dh, ddh), (second, mixed), atol=1e-12
    )


def test_both_optical_legs_and_pair_strength():
    pytest.importorskip("pyscf")
    e, u, dh, _, a = _problem()
    _, du, _ = ex.response(e, u, dh, a)
    rng = np.random.default_rng(541)
    m = rng.normal(size=(2, 3, 12, 12))
    mu, dmu = m + m.swapaxes(-1, -2)
    y = ex.transition(u, du, mu, dmu)

    def at(t):
        _, v = np.linalg.eigh(np.diag(e) + t * dh)
        w, _ = ex.tm.align(u, v, expm(t * a))
        return ex.tm.amplitude(w, mu + t * dmu)

    h = 1e-5
    lo, hi = at(-h), at(h)
    np.testing.assert_allclose(y, (hi - lo) / (2 * h), rtol=0, atol=1e-8)
    strength = ((abs(hi) ** 2 - abs(lo) ** 2) / (2 * h)).sum(axis=-1)
    np.testing.assert_allclose(
        2 * (at(0).conj() * y).real.sum(axis=-1), strength, rtol=0, atol=1e-7
    )


def test_reject_split_pair_and_unresolved_crossing():
    e, u, dh, _, a = _problem()
    dh[0, 1] = dh[1, 0] = 1e-3
    with pytest.raises(ArithmeticError, match="splits"):
        ex.response(e, u, dh, a)
    e[2:4] = e[:2]
    with pytest.raises(ValueError, match="separated"):
        ex.response(e, u, dh, a)


def _record():
    return json.loads((ex.mf.HERE / "ce_exgrad.json").read_bytes())


def test_nine_spectroscopic_pairs_and_held_out_diagonals():
    r = _record()
    assert len(r["frame_sha256"]) == len(r["metadata_sha256"]) == 17
    for src, digest in r["sha256"].items():
        assert ex.ce_structure.sha(ex.ce_outer.ROOT / src) == digest
    gate = r["gate"]
    assert gate["tolerance_Ha_bohr"] == ex.ATTACHMENT_TOL == 1e-6
    assert gate["residual_tolerance"] == ex.RESIDUAL_TOL == 1e-10
    assert gate["retained_9"]
    assert [x["sign"] for x in r["diagonal"]] == [1, -1]
    assert [x["axis"] for x in r["directions"]] == ["q", "s"]
    for row in r["directions"] + r["diagonal"]:
        errors = np.abs(row["error_Ha_bohr"])
        assert errors.shape == (12,)
        assert errors[:9].max() == row["retained_max_error_Ha_bohr"] < 1e-6
        assert errors.max() == row["max_error_Ha_bohr"]
    for row in r["directions"]:
        assert row["residual"] < 1e-10
        assert row["dipole_error"] < 1e-5 < row["fixed_vectors_error"]
        np.testing.assert_allclose(
            row["force_Ha_bohr"],
            -row["host_Ha_bohr"] - np.array(row["attachment_Ha_bohr"]),
            atol=1e-14,
            rtol=0,
        )


@pytest.mark.xfail(
    strict=True, reason="Upper three 5d pairs miss the full derivative gate"
)
def test_all_twelve_kramers_pairs():
    r = _record()
    assert max(x["max_error_Ha_bohr"] for x in r["directions"] + r["diagonal"]) < 1e-6


def test_step_reduction_on_one_fixed_matrix_does_not_change_physical_gate():
    record = _record()
    for axis in record["directions"]:
        grid = axis["interpolant"]
        np.testing.assert_array_equal(
            [pt["step_bohr"] for pt in grid],
            record["step_bohr"] / np.array([1, 2, 4, 8]),
        )
        np.testing.assert_allclose(
            grid[0]["error_Ha_bohr"], axis["error_Ha_bohr"], rtol=0, atol=2e-12
        )
    s = record["directions"][1]["interpolant"]
    err = np.asarray([x["max_error_Ha_bohr"] for x in s])
    assert np.all((err[:-1] / err[1:] > 15) & (err[:-1] / err[1:] < 17))
    assert err[-1] < ex.ATTACHMENT_TOL < err[0]
    assert not record["gate"]["full_12"]


def test_independent_fine_stretches_in_matched_space():
    from docs.branch_physics import ce_exgrad_refine as fine

    data = json.loads((ex.mf.HERE / "ce_exgrad_refine.json").read_bytes())
    assert data["sha256"] == ex.ce_structure.sha(fine.__file__)
    assert data["reference_sha256"] == ex.ce_structure.sha(
        ex.mf.HERE / "ce_exgrad.json"
    )
    pts = data["points"]
    assert [(x["q_bohr"], x["s_bohr"]) for x in pts[5:]] == list(fine.sample.COORDS)
    for item in pts[5:]:
        for src, digest in item["source"]["sha256"].items():
            assert ex.ce_structure.sha(ex.ce_outer.ROOT / src) == digest
        assert item["peak_KiB"] < 9.5 * 2**20
    q = _record()["directions"][0]["attachment_Ha_bohr"]
    calculated, diagonal = fine.evaluate(pts, q)
    assert [row["sign"] for row in diagonal] == [1, -1]
    assert max(row["max_error_Ha_bohr"] for row in diagonal) < ex.ATTACHMENT_TOL
    for r, raw in zip(diagonal, data["diagonal"], strict=True):
        np.testing.assert_allclose(
            r["error_Ha_bohr"], raw["error_Ha_bohr"], atol=2e-10, rtol=0
        )
    assert calculated[-1]["max_error_Ha_bohr"] < ex.ATTACHMENT_TOL
    assert max(data["change_Ha_bohr"]) < ex.ATTACHMENT_TOL
    for r, raw in zip(calculated, data["grid"], strict=True):
        assert r["residual"] < 1e-10
        for k in ("gradient_Ha_bohr", "direct_Ha_bohr", "error_Ha_bohr"):
            np.testing.assert_allclose(r[k], raw[k], atol=2e-10, rtol=0)
    assert calculated[0]["max_error_Ha_bohr"] > ex.ATTACHMENT_TOL
    with pytest.raises(ValueError, match="embedded state"):
        fine.evaluate(pts[:-1] + [dict(pts[-1], radial_sha="mismatch")], q)
