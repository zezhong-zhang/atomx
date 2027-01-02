"""FP-B charge-transfer preparation and source-bound replay, no external inputs."""

import json

import numpy as np
import pytest

from scripts import fp_xas_atomx as fp

MODEL = "FP-B-JU-ci"
U = dict(U_dd=6.0, U_pd=7.8, Delta_star_eV=4.5)
KDD, KPD = 0.82, 0.95
ND = 8.2
INI = dict(config="3d8", F2dd=10.0, F4dd=6.3, zeta_d=0.083)
FIN = dict(config="2p5 3d9", F2dd=10.6, F4dd=6.6, zeta_d=0.1, zeta_p=11.5,
           F2pd=6.2, G1pd=4.6, G3pd=2.6)


def _write_wannier(path, *, sign=1, nd=ND):
    h = np.diag([0.6, 0.0, 0.0, 0.6, 0.0]).astype(complex)
    h[2, 0], h[0, 2] = -0.06j, 0.06j
    ligand = np.diag([-3.0, -3.4, -3.4, -3.0, -3.4]).astype(complex)
    hybrid = np.diag([2.1, 1.2, 1.2, 2.1, 1.2]).astype(complex)
    hybrid[0, 2] = sign * 0.07j
    np.savez(path / "wannier/NiO.npz", pd_h_d=h, pd_h_L=ligand, pd_V_dL=hybrid,
             pd_n_d=nd, d_rho=np.eye(5), pd_rho=np.eye(5))
    return h, ligand, hybrid


@pytest.fixture
def nio(tmp_path, monkeypatch):
    (tmp_path / "wannier").mkdir()
    _write_wannier(tmp_path)
    for name, obj in {
        "atomic_integrals": {"Ni2+": {"initial": INI, "final": FIN}},
        "kappa_ci_ions": {"Ni III": {"kappa_eff": KDD}},
        "kappa_pd_ci_ni2": {"C3-guerra": {"kappa_G": KPD}},
        "nio_delta_from_J_ULR": U,
    }.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(obj))
    monkeypatch.setattr(fp, "OUT", tmp_path)
    monkeypatch.setattr(fp, "score", lambda name, x, y: dict(oxide=name, _curves=(x, y)))
    return tmp_path


def test_mlft_blocks_reproduce_explicit_hamiltonians_and_scan(nio):
    h, ligand, hybrid = _write_wannier(nio)
    expected = fp.ai.mlft_setup(
        8, h, ligand, hybrid, fp.ConfigIntegrals(**INI), fp.ConfigIntegrals(**FIN),
        U_dd=U["U_dd"], U_pd=U["U_pd"], kappa=KDD, kappa_pd=KPD,
        n_d_target=ND, double_counting="delta", delta_target=U["Delta_star_eV"],
    )
    n_d, m, zeta, nsh, extra = fp.mlft_blocks("NiO", MODEL)
    assert (n_d, zeta, nsh) == (8, 11.5, 1)
    for core, actual, ref in ((6, m.initial, expected.initial), (5, m.final, expected.final)):
        states = fp.ai.ras_states(8, core, 2, True)
        np.testing.assert_array_equal(
            fp.ai.build_block(states, actual).toarray(), fp.ai.build_block(states, ref).toarray()
        )
    result, cut = fp.mlft_spectrum("NiO", MODEL)
    control, expected_cut = fp._spectrum(8, expected.initial, expected.final, 11.5, with_ligands=True)
    assert result.extra == extra
    assert extra["Delta_eV"] == pytest.approx(U["Delta_star_eV"])
    assert extra["delta"] == fp.U_LIT["NiO"]["delta"]
    assert result.dims == (190, 120)
    assert cut == expected_cut
    for attr in ("omega_eV", "spectrum", "ground_weights", "ground_energies_eV"):
        np.testing.assert_array_equal(getattr(result, attr), getattr(control, attr))


def test_legacy_cache_is_never_consumed_or_overwritten(nio, monkeypatch):
    old = nio / f"atomx_{MODEL}_NiO.npz"
    np.savez(old, omega=[0.0], mu=[-1.0])
    archive = {path: path.read_bytes() for path in nio.rglob("*") if path.is_file()}
    result = fp.run_model(MODEL, "NiO")
    assert result["dims"] == [190, 120]
    assert result["kappa_dd"] == KDD and result["kappa_pd"] == KPD
    path = nio / "fp_b_cache" / (result["spectrum_key"] + ".npz")
    assert path.exists() and not (nio / "fp_a_cache").exists()

    def fail(*args, **kwargs):
        pytest.fail("unnecessary three-pass spectrum recomputation")

    monkeypatch.setattr(fp, "_spectrum", fail)
    monkeypatch.setattr(fp, "score", lambda name, x, y: dict(fresh=True, _curves=(x, y)))
    replay = fp.run_model(MODEL, "NiO")
    assert replay["fresh"]
    np.testing.assert_array_equal(replay["_curves"], result["_curves"])
    assert replay["weights"] == result["weights"]
    for path, data in archive.items():
        assert path.read_bytes() == data


def test_cache_invalidates_on_complex_hybridization_screening_and_basis(nio, monkeypatch):
    keys = set()

    def predict():
        result = fp.run_model(MODEL, "NiO")
        key = result["spectrum_key"]
        assert key not in keys
        keys.add(key)
        with np.load(nio / "fp_b_cache" / (key + ".npz"), allow_pickle=False) as data:
            identity = json.loads(str(data["manifest"]))
        assert identity["mlft"]["bath_shells"] == 1
        assert identity["mlft"]["max_ligand_holes"] == 2
        assert identity["mlft"]["double_counting"] == "delta"
        assert identity["mlft"]["kappa_pd"] == result["kappa_pd"]
        return result

    first = predict()
    _write_wannier(nio, sign=-1)
    flipped = predict()
    assert not np.array_equal(flipped["_curves"][1], first["_curves"][1])
    (nio / "kappa_pd_ci_ni2.json").write_text(json.dumps({"C3-guerra": {"kappa_G": 0.8}}))
    screened = predict()
    assert screened["kappa_dd"] == KDD
    assert screened["kappa_pd"] == 0.8
    (nio / "nio_delta_from_J_ULR.json").write_text(json.dumps(dict(U, Delta_star_eV=4.8)))
    changed = predict()
    assert changed["Delta_eV"] == pytest.approx(4.8)
    # Fixed Delta leaves the spectrum unchanged, but the input target is different.
    _write_wannier(nio, sign=-1, nd=8.3)
    new_target = predict()
    assert new_target["n_d_pbe"] == 8.3
    np.testing.assert_array_equal(changed["_curves"], new_target["_curves"])
    source = fp._lfm_sources()
    source["files"]["atomx.embedding.ed_dmft"] = "0" * 64
    monkeypatch.setattr(fp, "_lfm_sources", lambda: source)
    np.testing.assert_array_equal(predict()["_curves"], new_target["_curves"])
    assert len(list((nio / "fp_b_cache").glob("*.npz"))) == len(keys)


def test_damaged_fpb_entries_are_replaced_after_recomputation(nio):
    first = fp.run_model(MODEL, "NiO")
    key = first["spectrum_key"]
    path = nio / "fp_b_cache" / (key + ".npz")
    with np.load(path, allow_pickle=False) as z:
        fields = dict(z)
    fields["mu"][100] += 1.0
    for damage in ("mu", "truncated", "manifest"):
        if damage == "truncated":
            path.write_bytes(b"PK\x03\x04incomplete")
        elif damage == "manifest":
            np.savez(path, **dict(fields, mu=first["_curves"][1], manifest="{}"))
        else:
            np.savez(path, **fields)
        assert fp._lfm_replay(path, key) is None
        result = fp.run_model(MODEL, "NiO")
        np.testing.assert_array_equal(result["_curves"], first["_curves"])
        assert fp._lfm_replay(path, key) is not None


def test_shell_count_and_optional_projected_bath_are_read_only(nio):
    h2 = np.diag(np.linspace(-4.2, -4.8, 5))
    hop = np.eye(5) * 0.3
    filename = nio / "wannier/NiO_2shell.npz"
    _, ligand, hybrid = _write_wannier(nio)
    np.savez(filename, h_L1=ligand, V_dL1=hybrid, h_L2=h2, V_L1L2=hop)
    original = filename.read_bytes()
    n, setup, _, nsh, extra = fp.mlft_blocks("NiO", "FP-B-lit-ci-2s")
    assert (n, nsh) == (8, 2)
    assert extra["Delta_eV"] == pytest.approx(fp.U_LIT["NiO"]["delta"])
    for block in (setup.initial, setup.final):
        np.testing.assert_array_equal(block.h_L2, h2)
        np.testing.assert_array_equal(block.V_LL2, hop)
    assert filename.read_bytes() == original


@pytest.mark.parametrize("name,model", [
    ("NiO", "FP-B-missing"),
    ("rutile-TiO2", MODEL),
    ("CuO", "FP-B-fll"),
])
def test_incompatible_model_fails_before_reading_any_archives(nio, name, model):
    with pytest.raises(ValueError):
        fp.mlft_blocks(name, model)
    with pytest.raises(ValueError):
        fp.run_model(model, name)
    assert not (nio / "fp_b_cache").exists()


def test_missing_inputs_never_fall_back_to_legacy_prediction(nio):
    old = nio / f"atomx_{MODEL}_NiO.npz"
    np.savez(old, omega=[1.0], mu=[0.8])
    (nio / "nio_delta_from_J_ULR.json").rename(nio / "omitted.json")
    with pytest.raises(FileNotFoundError):
        fp.run_model(MODEL, "NiO")
    assert not (nio / "fp_b_cache").exists()


def test_sparse_setup_diagnostics_are_refreshed_on_replay(nio, monkeypatch):
    first = fp.run_model(MODEL, "NiO")
    resolve = fp._resolve_mlft

    def refreshed(*args):
        blocks, screening = resolve(*args)
        extra = blocks[-1]
        extra["n_d_cluster"] = np.nextafter(extra["n_d_cluster"], np.inf)
        return blocks, screening

    monkeypatch.setattr(fp, "_resolve_mlft", refreshed)
    second = fp.run_model(MODEL, "NiO")
    assert first["spectrum_key"] == second["spectrum_key"]
    assert second["n_d_cluster"] > first["n_d_cluster"]


def test_no_replay_after_source_drift_during_setup(nio, monkeypatch):
    fp.run_model(MODEL, "NiO")
    sequence = iter([fp._lfm_sources(), {}])
    monkeypatch.setattr(fp, "_lfm_sources", lambda: next(sequence))
    with pytest.raises(RuntimeError, match="sources changed during setup"):
        fp.run_model(MODEL, "NiO")
