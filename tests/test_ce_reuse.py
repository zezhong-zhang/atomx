"""Use unsymmetrized derivatives so losing either bra or ket is detectable."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from docs.branch_physics import ce_reuse as reuse
from docs.branch_physics import ce_reuse_clock as clock


def test_packed_field_unequal_shells_and_partial_batch(tmp_path):
    n = 33
    rng = np.random.default_rng(825)
    points = np.arange(51, dtype=float).reshape(17, 3)
    loc = np.r_[0, np.arange(1, 34, 2)]
    raw = rng.normal(size=(3, 17, n, n))
    xyz = rng.normal(size=(17, 3))
    exponent = np.ones(17)

    def integral(name, grids, shls_slice):
        assert name == "int1e_grids_ip"
        a, b, c, d = loc[list(shls_slice)]
        assert (a, b) == (1, 17) or (c, d) == (1, 17)
        return raw[:, grids[:, 0].astype(int) // 3, a:b, c:d]

    mol = SimpleNamespace(
        natm=17,
        nbas=17,
        nao=n,
        cart=False,
        omega=0,
        nelectron=186,
        atom_symbol=(["Ce"] + ["O1"] * 8 + ["O2"] * 8).__getitem__,
        aoslice_by_atom=lambda: np.column_stack(
            [np.arange(17), np.arange(1, 18), loc[:-1], loc[1:]]
        ),
        bas_atom=int,
        bas_angular=lambda i: 0,
        bas_kappa=lambda i: 0,
        bas_exp=lambda i: exponent[i : i + 1],
        bas_ctr_coeff=lambda i: np.ones((1, 1)),
        ao_loc_nr=lambda: loc,
        atom_coords=lambda: xyz,
        intor=integral,
    )
    i, j = np.tril_indices(n)

    def full():
        return (raw + raw.swapaxes(2, 3)).swapaxes(0, 1).reshape(-1, n, n)[:, i, j]

    path = tmp_path / "field.npz"
    sig = reuse.export(mol, points, full(), path)
    xyz[1:9] += 0.01
    raw[:, :, 1:17, :] *= 2
    raw[:, :, :, 1:17] *= -3
    trial, tag, count = reuse.rebuild(mol, points, path)
    assert tag == sig and count == 17 * 18 // 2
    np.testing.assert_array_equal(trial, full())
    with pytest.raises(ValueError, match="unmatched"):
        reuse.rebuild(mol, points[::-1], path)
    for v in (xyz[9], exponent[1:2]):
        old = v.copy()
        v += 1
        with pytest.raises(ValueError, match="unmatched"):
            reuse.rebuild(mol, points, path)
        v[:] = old
    with np.load(path) as f:
        data = dict(f)
    data["block"][0, 0] += 1
    np.savez(path, **data)
    with pytest.raises(ValueError, match="unmatched"):
        reuse.rebuild(mol, points, path)
    mol.cart = True
    with pytest.raises(ValueError, match="spherical"):
        reuse.layout(mol)


def test_single_stationary_reader():
    mol = SimpleNamespace(
        _atm=0, _bas=1, _env=2, _ecpbas=3, cart=False, charge=4, spin=0
    )
    args = (mol, [np.arange(3)], np.eye(3))
    take = reuse.Stationary(lambda *args: (np.ones(2),), lambda value: value)
    first = take(*args)
    assert not first[0].flags.writeable
    mol._env = 8
    with pytest.raises(ValueError, match="stale"):
        take(*args)
    mol._env = 2
    assert take(*args) is first
    with pytest.raises(ValueError, match="repeated"):
        take(*args)


def archive():
    return json.loads((clock.HERE / "ce_reuse.json").read_bytes())


def test_abba_sources_fields_and_signed_spectra():
    d = archive()
    prior = clock.HERE / "ce_overlap.json"
    assert d["archive_sha256"] == clock.sha(prior)
    a = json.loads(prior.read_bytes())
    fields = d["fields"]
    assert d["sha256"] == fields["sha256"] == clock.sha(clock.__file__)
    assert d["reuse_source"] == fields["source"] == reuse.source()
    assert (
        len({r["coords"] for r in fields["rows"]})
        == len({r["field"] for r in fields["rows"]})
        == 5
    )
    assert d["resident_source"] == reuse.ce_df_live.source()
    for k in (
        "ao_residual",
        "database_sha256",
        "control_sha256",
        "position",
        "ion_lines",
    ):
        assert d[k] == a[k]
    oracle = a["oracle"]
    assert d["ao_residual"] == clock.previous.ce_df_clock.residual(
        oracle["ao"], ao=True
    )
    assert [r["shared"] for r in d["arms"]] == [False, True, True, False]
    for r in d["arms"]:
        assert 0 < r["worker_peaks_KiB"] < 62 * 2**20
        assert len(r["load"]) == 19
        if r["shared"]:
            clock.verify_reuse(r["reuse"], fields)
        else:
            assert r["reuse"] is None
        assert r["residual"] == clock.previous.ce_df_clock.check_grid(
            r["checks"], oracle["checks"]
        )
        assert max(r["scf_residual_Ha"]) < 1e-10
        np.testing.assert_array_equal(r["delta_Ha"], np.zeros((5, 4)))
        assert not any(r["frame_error"].values())
        for k in (
            "frame_sha256",
            "film_condon_295_10um",
            "film_observed",
            "absorption_cm_1",
            "omega_cm1",
        ):
            assert r[k] == a["arms"][0][k]
        assert not r["raw_failures"]
    report = clock.ce_share_clock.ratio(d["arms"])
    for k in ("ratio", "pairs", "load_ok", "load_range"):
        assert d[k] == report[k]
    assert d["raw_absolute_ok"] and d["tenfold"] == report["tenfold"]
    fields["rows"][1]["field"] = fields["rows"][2]["field"]
    with pytest.raises(ValueError, match="different PySCF field"):
        clock.verify_reuse(d["arms"][1]["reuse"], fields)


@pytest.mark.xfail(
    strict=True,
    reason="Full load-controlled wall time including ground states must improve tenfold",
)
def test_speed_target():
    assert archive()["tenfold"]


def test_live_ao_reconstruction_matches_archive_and_all_four_runs():
    d = archive()
    fresh = json.loads((clock.HERE / "ce_reuse_ao.json").read_bytes())
    control = json.loads((clock.HERE / "ce_overlap.json").read_bytes())["oracle"]
    assert fresh["source"]["resident"] == d["resident_source"]
    assert fresh["database_sha256"] == d["database_sha256"]
    assert fresh["reference_sha256"] == d["control_sha256"]
    assert 0 < fresh["ao_s"] < fresh["wall_s"] < np.inf
    assert fresh["ground"]["free"]["retained_gradient_Ha"] < 1e-10
    assert fresh["experiment"] == d["position"]
    for k in (
        "key",
        "canonical",
        "dynamic_f",
        "bands_cm1",
        "pyscf_jk_sha256",
        "signed_error",
    ):
        assert fresh[k] == control[k]
    assert clock.previous.ce_df_clock.residual(fresh["ao"], ao=True) == d["ao_residual"]
    for k in ("residual", "active_error"):
        arrays = [
            np.array([[r[k] for r in axis] for axis in z["ao"]])
            for z in (fresh, control)
        ]
        # Separate parallel J/K applications need not be bitwise identical.
        # Retain every measured maximum and validate all 45 rows above.
        np.testing.assert_array_equal(*(np.max(a, axis=(0, 1)) for a in arrays))
    assert len(fresh["signed_error"]) == 5 and max(fresh["signed_error"]) < 1e-9
    for arm in d["arms"]:
        checks = arm["checks"]
        assert fresh["checks"]["axes"] == checks["axes"]
        assert (
            clock.previous.ce_df_clock.check_grid(checks, fresh["checks"])
            == arm["residual"]
        )
        for k in ("basis_id", "sha256", "packed_bytes"):
            assert fresh["df"][k] == checks["df"][k]
