"""The FP-A spectrum key must identify the Hamiltonian and its numerical realization."""

import json
from pathlib import Path

import numpy as np
import pytest

from scripts import fp_xas_atomx as fp

MODEL = "FP-Aci+Jex"
INPUT = Path(__file__).resolve().parents[1] / "docs/spectra_strategy/nio_inputs.json"


@pytest.fixture
def nio(tmp_path, monkeypatch):
    data = json.loads(INPUT.read_bytes())
    (tmp_path / "wannier").mkdir()
    np.savez(tmp_path / "wannier/NiO.npz",
             d_h_d=np.array(data["d_real_eV"]) + 1j * np.array(data["d_imag_eV"]))
    for name, obj in {
        "atomic_integrals": {"Ni2+": {key: data[key] for key in ("initial", "final")}},
        "nio_j2": {"J2_eV": data["J2_eV"]},
        "kappa_ci_ions": {"Ni III": {"kappa_eff": data["kappa"]}},
    }.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(obj))
    monkeypatch.setattr(fp, "OUT", tmp_path)
    monkeypatch.setattr(fp, "score", lambda name, x, y: dict(oxide=name, _curves=(x, y)))
    return tmp_path


def test_historical_npz_preserved_and_each_replay_rescored(nio, monkeypatch):
    old = nio / f"atomx_{MODEL}_NiO.npz"
    np.savez(old, omega=[0.0], mu=[-2.0])
    original = old.read_bytes()
    first = fp.run_model(MODEL, "NiO")
    assert old.read_bytes() == original
    assert first["dims"] == [45, 60]
    assert len(first["_curves"][0]) == 2504
    assert first["sum_rule"] == pytest.approx(0.8)
    cache = nio / "fp_a_cache" / (first["spectrum_key"] + ".npz")
    assert cache.is_file()

    def no_rebuild(*args, **kwargs):
        pytest.fail("valid spectrum was recomputed")

    monkeypatch.setattr(fp, "_spectrum", no_rebuild)
    monkeypatch.setattr(fp, "score", lambda name, x, y: dict(rescored=True, _curves=(x, y)))
    second = fp.run_model(MODEL, "NiO")
    assert second["rescored"]
    np.testing.assert_array_equal(first["_curves"], second["_curves"])


def test_three_scans_share_one_dense_ensemble(nio, monkeypatch):
    calls = []
    prepare = fp.ai.prepare_l23_blocks

    def track(*args, **kwargs):
        calls.append(kwargs["n_ground"])
        return prepare(*args, **kwargs)

    monkeypatch.setattr(fp.ai, "prepare_l23_blocks", track)
    fp.run_model(MODEL, "NiO")
    assert calls == [45]


@pytest.mark.parametrize("model", ["FP-Ady", "FP-AciU"])
def test_variant_cannot_fall_through_to_bare_model(nio, model):
    with pytest.raises(ValueError, match="unsupported"):
        fp.run_model(model, "NiO")


def test_cache_tracks_blocks_broadening_and_dependency(nio, monkeypatch):
    keys = set()

    def calculate():
        result = fp.run_model(MODEL, "NiO")
        key = result["spectrum_key"]
        assert key not in keys
        keys.add(key)
        return result["_curves"][1]

    original = calculate()
    (nio / "nio_j2.json").write_text(json.dumps({"J2_eV": 0.025}))
    field = calculate()
    assert not np.array_equal(original, field)
    monkeypatch.setattr(fp, "GAMMA_L2", 0.48)
    width = calculate()
    assert not np.array_equal(field, width)
    source = fp._lfm_sources()
    source["files"]["atomx.embedding.ed_dmft"] = "0" * 64
    monkeypatch.setattr(fp, "_lfm_sources", lambda: source)
    np.testing.assert_array_equal(calculate(), width)
    assert len(list((nio / "fp_a_cache").glob("*.npz"))) == 4


def test_rejects_truncated_or_mismatched_payload(nio):
    first = fp.run_model(MODEL, "NiO")
    path = nio / "fp_a_cache" / (first["spectrum_key"] + ".npz")
    with np.load(path, allow_pickle=False) as data:
        fields = dict(data)
    fields["mu"][3] = 5.0
    np.savez(path, **fields)
    repaired = fp.run_model(MODEL, "NiO")
    np.testing.assert_array_equal(repaired["_curves"], first["_curves"])
    path.write_bytes(b"PK\x03\x04incomplete")
    another = fp.run_model(MODEL, "NiO")
    np.testing.assert_array_equal(another["_curves"], first["_curves"])


def test_degenerate_dense_ensemble_not_limited_to_24():
    # d8 with degenerate initial levels has 45 populated determinants.
    initial = fp.ai.BlockParameters(np.zeros((5, 5)), 0.0, 0.0, 0.0, 0.0)
    final = fp.ai.BlockParameters(np.zeros((5, 5)), 0.0, 0.0, 0.0, 0.0, zeta_p=10.0)
    result, cut = fp._spectrum(8, initial, final, 10.0, with_ligands=False)
    expected = fp.ai.l23_spectrum(8, initial, final, omega_eV=result.omega_eV,
                                  gamma_l3_eV=0.3, gamma_l2_eV=0.6, l3_l2_split_eV=cut)
    np.testing.assert_allclose(result.ground_weights, np.full(45, 1 / 45), atol=1e-15)
    np.testing.assert_array_equal(expected.spectrum, result.spectrum)


def test_parameter_changes_and_invalid_manifest_are_not_replayed(nio, monkeypatch):
    first = fp.run_model(MODEL, "NiO")
    path = nio / "fp_a_cache" / (first["spectrum_key"] + ".npz")
    with np.load(path, allow_pickle=False) as data:
        record = dict(data)
    manifest = json.loads(str(record["manifest"]))
    assert manifest["initial"]["spin_field"] == manifest["final"]["spin_field"]
    assert manifest["temperature_K"] == 300.0
    assert manifest["n_lanczos"] == 400
    record["manifest"] = "{}"
    np.savez(path, **record)
    assert fp._lfm_replay(path, first["spectrum_key"]) is None
    monkeypatch.setattr(fp, "TEMPERATURE_K", 200.0)
    cold = fp.run_model(MODEL, "NiO")
    assert cold["spectrum_key"] != first["spectrum_key"]
    monkeypatch.setattr(fp, "LANCZOS_STEPS", 5)
    short = fp.run_model(MODEL, "NiO")
    assert short["spectrum_key"] != cold["spectrum_key"]


def test_source_drift_stops_publication(nio, monkeypatch):
    sequence = iter([fp._lfm_sources(), {}])
    monkeypatch.setattr(fp, "_lfm_sources", lambda: next(sequence))
    with pytest.raises(RuntimeError, match="sources changed"):
        fp.run_model(MODEL, "NiO")
    assert not (nio / "fp_a_cache").exists()
