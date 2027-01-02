"""Like-for-like NiO empty bath and signed optical regressions."""

import json

import numpy as np
import pytest

from docs.spectra_strategy import nio_bands as bands


def test_block_preserves_matrix_moments():
    rng = np.random.default_rng(123)
    v = rng.standard_normal((5, 9)) + 1j * rng.standard_normal((5, 9))
    e = np.arange(1.0, 10.0)
    h, t, info = bands.shell(e, v)
    assert info["moment_errors"][2] > 1
    for j in range(2):
        ref = (v * e**j) @ v.conj().T
        assert abs(ref[0, 2].imag) > 1e-4
        np.testing.assert_allclose(
            t @ np.linalg.matrix_power(h, j) @ t.conj().T, ref, atol=1e-11
        )
    with pytest.raises(ValueError, match="separate"):
        bands.shell(e - 4, v)
    with pytest.raises(ValueError, match="rank"):
        bands.shell(-e, 0 * v)


def test_nio_retained_block():
    data = json.loads(bands.OUTPUT.read_bytes())
    p = bands.prepare(data, False)
    x, split = bands.absorption(p)
    i = np.argmax(x.spectrum * (x.omega_eV < split))
    r = p.rixs_map(
        omega_in_eV=x.omega_eV[[i]],
        loss_eV=bands.base.LOSS,
        gamma_core_eV=0.30,
        loss_fwhm_eV=0.10,
        n_final=p.dims[0],
    )
    ref = data["removed"]["features"]
    for k, v in bands.base.features(x, r).items():
        if k != "gates":
            np.testing.assert_allclose(v, ref[k], atol=1e-8, rtol=0)
    assert data["projection"]["particle"]["range_eV"][0] > 0
    assert data["projection"]["hole"]["range_eV"][1] < 0


def test_live_particle_sector(monkeypatch):
    """Exercise the NiO 8820-row core with a second, sparse valence solve."""
    data = json.loads(bands.OUTPUT.read_bytes())
    dense = data["explicit"]["features"]
    full = bands.ct.prepare_l23_blocks

    def low_roots(*args, **kwargs):
        assert kwargs == {"initial_solver": "dense", "n_ground": 5890}
        return full(*args, n_ground=8, initial_solver="sparse")

    monkeypatch.setattr(bands.ct, "prepare_l23_blocks", low_roots)
    p = bands.prepare(data, True)
    assert p.dims == (5890, 8820)
    np.testing.assert_allclose(
        p.ground_weights, dense["weights"], atol=bands.TOL, rtol=0
    )
    np.testing.assert_allclose(
        p.ground_energies_eV - p._Ei[0], dense["gaps_eV"], atol=bands.TOL, rtol=0
    )
    sites = np.repeat(data["projection"]["particle"]["sites_eV"], 2)
    # Absorption uses both populated roots. Only eight outgoing levels enter
    # this cheaper check of both resolvents and their signed final channels.
    x, split = bands.absorption(p)
    r, live = bands.compare(p, x, split, sites)
    assert x.sum_rule == pytest.approx(dense["xas_sum"], abs=bands.TOL, rel=0)
    assert r.omega_in_eV[0] == pytest.approx(
        dense["incident_relative_eV"], abs=bands.TOL, rel=0
    )
    assert live["amplitudes"] == 2 * 9 * 8
    assert live["xas_indices"] == data["check"]["xas_indices"]
    assert live["source_q_fraction"] == pytest.approx(
        data["check"]["source_q_fraction"], abs=bands.TOL, rel=0
    )
    assert live["direct_q"] > 0
    assert 0 < r.final_weights.sum() < dense["rixs_total"]
    assert (r.final_energies_eV < 0).any()
    for key in ("max_complex_error", "xas_error", "residual"):
        assert 0 <= live[key] < bands.TOL


def test_fixed_observation_and_numeric_gates():
    data = json.loads(bands.OUTPUT.read_bytes())
    assert "particle_response.py" in data["sources"]
    obs = data["observation"]
    assert (
        obs["channel"] == "PEY"
        and obs["points"] == 207
        and obs["raw"] == bands.base.RAW
    )
    assert obs["split_eV"] == pytest.approx(sum(obs["steps_between_eV"]))
    checks = data["check"]
    assert checks["amplitudes"] == 106020
    assert len(checks["xas_indices"]) == 20
    for key in ("max_complex_error", "xas_error", "residual", "max_root_l2_eV"):
        assert 0 <= checks[key] < bands.TOL
    assert checks["interference"] > checks["direct_q"] > 0


@pytest.mark.xfail(
    strict=True,
    reason="Recorded 12-orbital NiO projector misses joint PEY and RIXS gate",
)
def test_projector_joint_target():
    gates = json.loads(bands.OUTPUT.read_bytes())["explicit"]["features"]["gates"]
    assert gates["spacing"] and gates["ratio"] and gates["spin"] and all(gates["dd"])
