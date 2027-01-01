"""Device-independent DF integration and archived 45-drive gates."""

import copy
import json

import numpy as np
import pytest

from atomx.numerics.df import DFTensor
from docs.branch_physics import (
    ce_df_clock,
    ce_df_live,
    ce_df_solve,
    ce_light,
    ce_live,
    ce_outer,
    ce_structure,
)


def test_refuse_separate_center_before_launch(tmp_path):
    with pytest.raises(ValueError, match="shared"):
        ce_live.run(None, tmp_path, resident=True)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_rotated_factors_and_complete_xy_pencil(device):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    # Unequal occupied and virtual irrep counts expose crossed slab permutations.
    rng = np.random.default_rng(2304)
    n, m = 6, 9
    labels = np.r_[0, 1, 2, 3, 0, 3, np.arange(m) % 4]
    irreps = labels[:, None] ^ labels

    def symmetric(k, scale):
        b = rng.normal(size=(len(k), n + m, n + m)) * scale
        return (b + b.swapaxes(1, 2)) * (irreps == k[:, None, None])

    axes = ce_light.ce_modes._AXES
    local = symmetric(np.arange(1, 4), 0.01)
    field = (axes.T @ local.reshape(3, -1)).reshape(local.shape)
    dip = symmetric(np.arange(1, 4), 0.1)
    b = symmetric(np.arange(15) % 4, 0.013)
    mo = np.linalg.qr(rng.normal(size=(n + m, n + m)))[0]
    i, j = np.tril_indices(n + m)
    packed = np.ascontiguousarray((mo @ b @ mo.T)[:, i, j])
    packed.flags.writeable = False
    factors = DFTensor(packed, nao=n + m, basis_id="synthetic orthogonal AO")
    dense = ce_df_live.rotate(factors, mo[:, :n], mo[:, n:], device=device, block=4)
    for k, target in zip(
        ("oo", "ov", "vv"), (b[:, :n, :n], b[:, :n, n:], b[:, n:, n:]), strict=True
    ):
        np.testing.assert_allclose(dense[k].cpu(), target, rtol=0, atol=1e-14)
    data = dict(
        **dense,
        gaps=rng.uniform(0.9, 1.3, (n, m)),
        labels=labels,
        active=np.eye(m),
        bare=dip[:, n:, n:],
        dipole=dip[:, :n, n:],
        fo=field[:, :n, n:],
        ft=field[:, n:, n:],
        cell=np.array(22.7),
        hessian=np.eye(3) * 1.2,
    )
    w = np.r_[0.0, -0.17, 0.17, np.linspace(0.05, 0.16, 12)]
    roots = []
    terms, report = ce_df_solve.driven(
        data, w, device=device, observer=lambda x, y: roots.extend(x)
    )
    assert max(ce_df_clock.residual(report["axes"])) < 1e-10
    np.testing.assert_allclose(terms[1], terms[2].swapaxes(-1, -2), atol=1e-12)
    # Explicit (ia|jb), (ij|ab), (ib|ja) in full X/Y space, no D2 projection.
    eri = np.einsum("pij,pkl->ijkl", b, b)
    direct = eri[:n, n:, :n, n:]
    exchange = eri[:n, :n, n:, n:].transpose(0, 2, 1, 3)
    a = np.diag(data["gaps"].ravel()) + (2 * direct - exchange).reshape(n * m, -1)
    crossed = (2 * direct - direct.transpose(0, 3, 2, 1)).reshape(n * m, -1)
    f = data["fo"].reshape(3, -1)
    for axis, (full, p, q) in enumerate(roots):
        for idx, freq in enumerate(w):
            v = np.eye(n * m) * freq
            h = data["hessian"] - np.eye(3) * freq**2 / ce_light.inverse_mass(
                float(data["cell"])
            )
            lhs = np.block(
                [[a - v, crossed, -f.T], [crossed, a + v, -f.T], [-2 * f, -2 * f, h]]
            )
            d = data["dipole"][axis].ravel()
            ref = np.linalg.solve(lhs, -np.r_[d, d, axes[axis]])
            z, odd = full[:, idx].reshape(2, -1)
            np.testing.assert_allclose(
                np.r_[z + odd, z - odd, p[idx]], ref, rtol=0, atol=1e-11
            )
            np.testing.assert_allclose(h @ q[idx], -axes[axis], rtol=0, atol=1e-11)
    with pytest.raises(ArithmeticError, match="unstable"):
        ce_df_solve.cholesky(-torch.eye(2, device=device, dtype=torch.float64))


def test_clock_refuses_mixed_timing_or_hidden_child_load():
    rows = [
        dict(resident=x, raw_absolute_ok=True, wall_s=1 if x else 11, load=[1.0] * 19)
        for x in ce_df_clock.ORDER
    ]
    assert ce_df_clock.summary(rows)["tenfold"]
    rows[1]["raw_absolute_ok"] = False
    assert not ce_df_clock.summary(rows)["tenfold"]
    rows[1]["raw_absolute_ok"] = True
    rows[2]["load"][-1] = 16
    assert not ce_df_clock.summary(rows)["load_ok"]
    assert not ce_df_clock.summary(rows)["tenfold"]
    with pytest.raises(ValueError):
        ce_df_clock.summary(rows[::-1][1:])
    rows[0]["resident"] = True
    with pytest.raises(ValueError):
        ce_df_clock.summary(rows)


def test_necessary_splitting_without_a_zero_point_fit():
    bound = ce_df_clock.splitting_bound
    for low, high in ([100.0, 200.0], [147.0, 247.0]):
        assert bound([low, high], [101.0, 205.0])[
            "minimum_increase_cm1"
        ] == pytest.approx(0.94)
    assert bound([100.0, 203.0], [100.0, 200.0])["minimum_decrease_cm1"] == 0
    with pytest.raises(ValueError):
        bound([10, 5], [4, 6])


def read():
    return json.loads((ce_outer.HERE / "ce_df_clock.json").read_bytes())


def test_refuse_missing_frequencies_and_exchanged_axes():
    ref = read()["arms"][0]["checks"]
    for key in ("irreps", "omega_Ha", "krylov"):
        trial = copy.deepcopy(ref)
        if key == "irreps":
            trial[key].reverse()
        elif key == "omega_Ha":
            trial[key][-1] = trial[key][-2]
        else:
            trial[key][-1]["relative"][-1] = 1e-13
        with pytest.raises(ValueError, match="frequency grid"):
            ce_df_clock.check_grid(trial, ref)


def test_independent_ao_and_experimental_comparison():
    d = read()
    for path, digest in {**d["source"]["sha256"], **d["resident_source"]}.items():
        assert ce_structure.sha(ce_outer.ROOT / path) == digest
    assert d["clock_sha256"] == ce_structure.sha(ce_df_clock.__file__)
    for k, v in ce_df_clock.summary(d["arms"]).items():
        assert d[k] == v
    for r in d["arms"]:
        assert r["residual"] == ce_df_clock.residual(r["checks"]["axes"])
        assert max(r["max_difference"].values()) < 1e-6
        assert r["reference_error"]["tensors"] < 1e-9
        assert len(r["frame_sha256"]) == len(r["ground_by_point_s"]) == 5
        assert len(r["scf_residual_Ha"]) == 5 and max(r["scf_residual_Ha"]) < 1e-10
        assert max(r["frame_error"].values()) < 1e-10
        assert r["probe_lag_s"] == max(r["probes_s"]) - r["optics_s"]
        for case, row in r["absorption"].items():
            a = np.asarray(d["arms"][0]["absorption"][case]["total"])
            assert a.shape == (8, 2)
            assert (
                np.max(abs(a - row["total"]))
                == r["absorption_error_cm_1"][case]
                < 1e-10
            )
        for ratio in r["ion_ratios"]:
            assert ratio["absolute"] == abs(ratio["trial"] - ratio["cpu"])
            assert ratio["relative"] == ratio["absolute"] / max(1.0, abs(ratio["cpu"]))
            assert ratio["relative"] < 1e-10
            if ratio["key"] == "hot_over_cold":
                ce = r["absorption"][ratio["case"]]["ce"]
                assert ce[-1][0] / ce[0][0] == pytest.approx(ratio["trial"], rel=1e-13)
        assert r["raw_absolute_ok"] == all(
            t["absolute"] < 1e-10 for t in r["ion_ratios"]
        )
    assert set(d["controls"]) == {"paterek", "film", "film_aug"}
    for k, t in d["controls"].items():
        assert t["source"]["ao_sha256"] == ce_structure.sha(
            ce_df_clock.ce_df_control.__file__
        )
        assert t["database_sha256"] == d["database_sha256"]
        path = ce_outer.HERE / f"ce_joint_light_{k}.json"
        assert t["reference_sha256"] == ce_structure.sha(path)
        ref = json.loads(path.read_bytes())
        assert t["residual"] == ce_df_clock.check_grid(t["checks"], ref["checks"])
        assert max(t["signed_error"]) < 1e-9
        np.testing.assert_allclose(
            t["dynamic_f"], ref["prediction"]["f"]["dynamic"], atol=1e-11, rtol=0
        )
        obs = np.array(ref["experiment"]["observed_cm1"])
        assert ce_df_clock.splitting_bound(t["bands_cm1"], obs) == t["splitting"]
        if k == "paterek":
            assert t["splitting"]["minimum_decrease_cm1"] == pytest.approx(291.29738)

        np.testing.assert_allclose(
            t["experiment"]["relative"], t["bands_cm1"] / obs - 1, rtol=0, atol=1e-12
        )
    t = d["controls"]["film"]
    assert ce_df_clock.residual(t["ao"], ao=True) == t["ao_residual"]
    trial = copy.deepcopy(t["ao"])
    trial[2][14]["residual"][1] = 1e-8
    with pytest.raises(ArithmeticError):
        ce_df_clock.residual(trial, ao=True)
    with pytest.raises(ValueError):
        ce_df_clock.residual(trial[:2], ao=True)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="First EFG band and diffuse control remain outside the per-band target",
)
def test_all_sample_and_basis_band_errors():
    assert all(
        abs(x) <= 0.01
        for case in read()["controls"].values()
        for x in case["experiment"]["relative"]
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Require two load-qualified cold pairs including GW, SCF, displacements and scoring",
)
def test_tenfold_with_ground():
    assert read()["tenfold"]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="The original absolute tolerance fails on Ce-only thermal ratios",
)
def test_original_absolute_ratio_gate():
    assert all(row["raw_absolute_ok"] for row in read()["arms"])
