"""Cross-probe contracts for a shared L-edge ensemble."""

import numpy as np
import pytest

from atomx.embedding import charge_transfer_multiplet as ct
from atomx.workflows.l23 import L23Workflow
from docs.spectra_strategy import check_thermal as nio


def test_five_probes_one_parent_and_distinct_charged_sector(monkeypatch):
    a, b, _ = nio.blocks()
    eigh = np.linalg.eigh
    counts = []

    def logged(h, *args, **kwargs):
        counts.append(len(h))
        return eigh(h, *args, **kwargs)

    monkeypatch.setattr(np.linalg, "eigh", logged)
    parent = ct.prepare_l23(8, a, b)
    # A test energy reference, not a prediction for the Ni edge.
    model = L23Workflow(parent=parent, core_offset_eV=100)
    assert counts == [45]
    density = model.density(q_bohr_inv=[0, 0, 1], radial_l1=1 / 3, radial_l3=0)
    poles, strength = density.eels_sticks()
    chi, screened = density.response([70, 80], eta_eV=0.1, bare_eV=1.0)
    np.testing.assert_allclose(screened, 1 + chi)
    kh = model.optical
    assert model.optical is kh
    q = 0
    x, w = kh.xas_sticks(q)
    shape = (len(parent._core_eigenpairs[0]), len(parent.ground_weights))
    np.testing.assert_allclose(poles, x.reshape(shape).T.ravel(), atol=2e-13)
    np.testing.assert_allclose(strength, w.reshape(shape).T.ravel(), atol=2e-15)
    model.xas([70, 80], gamma_l3_eV=0.3, gamma_l2_eV=0.6, l3_l2_split_eV=81)
    model.rixs([70, 80], [-1, 0, 1], gamma_core_eV=0.3, loss_fwhm_eV=0.1)
    assert counts == [45, 60]
    with pytest.raises(ValueError):
        kh.transitions[0].setflags(write=True)
    with pytest.raises(TypeError):
        kh.transitions[0] = None
    ion = model.ionize(8, hole=b)
    assert counts == [45, 60, 270]
    binding, xps = ion.xps_sticks()
    assert len(binding) == len(parent.ground_weights) * 270
    assert xps.sum() == pytest.approx(6)
    emission, xes = ion.xes_sticks(a)
    assert emission.shape == xes.shape and xes.sum() > 0
    assert counts == [45, 60, 270, 120]
    np.testing.assert_array_equal(ion.parent_eV, parent.ground_energies_eV)
    # Same parent, another neutral energy zero must not move charged lines.
    other = L23Workflow(parent=parent, core_offset_eV=0).ionize(8, hole=b)
    np.testing.assert_array_equal(other.xps_sticks(), (binding, xps))


@pytest.mark.parametrize("temperature", [0.0, 300.0])
def test_finite_temperature_shared_operators_recover_original_paths(temperature):
    a, b, _ = nio.blocks()
    p = ct.prepare_l23(8, a, b, temperature_K=temperature)
    offset = 103.5
    flow = L23Workflow(parent=p, core_offset_eV=offset)
    grid = np.linspace(-35, 0, 137)
    args = dict(gamma_l3_eV=0.30, gamma_l2_eV=0.60)
    x = p.l23_spectrum(omega_eV=grid, l3_l2_split_eV=-19, **args)
    y = flow.xas(grid + offset, l3_l2_split_eV=-19 + offset, **args)
    assert y.sum_rule == pytest.approx(0.8, abs=1e-13)
    np.testing.assert_allclose(y.spectrum, x.spectrum, atol=1e-11, rtol=1e-11)
    incoming = np.linspace(-31, -28, 65)
    loss = np.linspace(-0.3, 5, 269)
    args = dict(gamma_core_eV=0.3, loss_fwhm_eV=0.1)
    # Reference uses apply_dipole_dagger for each polarization, energy and g.
    index = [0, 1, 63, 64]
    r = p.rixs_map(omega_in_eV=incoming[index], loss_eV=loss, n_final=45, **args)
    s = flow.rixs(incoming + offset, loss, **args)
    np.testing.assert_array_equal(r.final_energies_eV, s.final_energies_eV)
    np.testing.assert_allclose(s.map[index], r.map, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(
        s.final_weights[index], r.final_weights, rtol=1e-11, atol=1e-11
    )
    assert (np.min(s.final_energies_eV) < 0) == bool(temperature)
    assert s.map.shape == (65, 269)


def test_reject_invalid_origins_incomplete_states_and_memory_before_solve():
    a, b, _ = nio.blocks()
    p = ct.prepare_l23(8, a, b)
    with pytest.raises(TypeError):
        L23Workflow(parent=None, core_offset_eV=0)
    for value in (np.nan, np.inf, 0j, False, [1]):
        with pytest.raises(ValueError):
            L23Workflow(parent=p, core_offset_eV=value)
    with pytest.raises(ValueError):
        L23Workflow(parent=p, core_offset_eV=0, max_bytes=False)
    tiny = L23Workflow(parent=p, core_offset_eV=0, max_bytes=128)
    with pytest.raises(MemoryError):
        tiny.rixs([0], [0], gamma_core_eV=0.3, loss_fwhm_eV=0.1)
    with pytest.raises(MemoryError):
        tiny.xas([0], gamma_l3_eV=0.3, gamma_l2_eV=0.6, l3_l2_split_eV=0)
    assert "_core_eigenpairs" not in p.__dict__
    sparse = ct.prepare_l23(8, a, b, initial_solver="sparse", n_ground=4)
    with pytest.raises(ValueError, match="dense"):
        _ = L23Workflow(parent=sparse, core_offset_eV=0).optical


def test_nio_radial_small_q_recovers_all_three_polarizations():
    from docs.spectra_strategy import nio_radial

    data = nio_radial.load()
    a, b, _ = nio.blocks()
    p = ct.prepare_l23(8, a, b)
    flow = L23Workflow(parent=p, core_offset_eV=data["core_offset_eV"])
    first = data["points"][0]
    q = first["q_bohr_inv"]
    total = 0.0
    for direction in np.eye(3):
        density = flow.density(
            q_bohr_inv=q * direction,
            radial_l1=first["radial_l1"],
            radial_l3=first["radial_l3"],
        )
        total += density.eels_sticks()[1].sum()
    f = sum(flow.optical.xas_sticks(m)[1].sum() for m in (-1, 0, 1))
    assert total / (q * data["r_dp_a0"]) ** 2 == pytest.approx(f, rel=2e-9)


def test_nio_same_inputs_live_five_outputs_and_both_screening_poles():
    from docs.spectra_strategy import shared

    r = shared.nio_radial.load()
    curves, x, loss = shared.solve(r, True)
    info = shared.report(r, curves, x, loss)
    assert len(info["digest"]) == 7
    assert info["xps"]["weight"] == pytest.approx(6)
    assert info["xes"]["weight"] == pytest.approx(0.3235007619)
    assert info["features"]["dd_eV"] == pytest.approx([1.01, 1.815, 2.99])
    assert info["features"]["spin_eV"] == pytest.approx(0.13253413)
    assert info["features"]["l2_ratio"] == pytest.approx(1.26029038)
    for key in ("1", "3"):
        e, w, chi, screened = curves["loss_" + key]
        v = info["loss"][key]["bare_eV"]
        z = x.omega_eV[:, None] + 0.15j
        exact = (1 / (z - e) - 1 / (z + e)) @ w
        np.testing.assert_allclose(chi, exact, atol=1e-13)
        np.testing.assert_allclose(screened, v + v**2 * exact, atol=1e-13)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="The fixed NiO d8 projection misses the experimental L2 doublet",
)
def test_nio_five_probe_absorption_gate():
    from docs.spectra_strategy import shared

    _, x, r = shared.solve(shared.nio_radial.load(), True)
    features = nio.features(x, r)
    assert features["gates"]["spacing"] and features["gates"]["ratio"]


def test_archived_five_probe_run():
    import json
    from pathlib import Path

    from docs.spectra_strategy import shared

    data = json.loads(Path(shared.__file__).with_suffix(".json").read_bytes())
    assert data["experiment"]["source"]["raw"] == nio.RAW
    assert set(data["digest"]) == {
        "xas",
        "rixs",
        "xps",
        "xes",
        "loss_0.0001",
        "loss_1",
        "loss_3",
    }
    assert data["experiment"]["predicted_L3_eV"] - data["experiment"][
        "measured_L3_eV"
    ] == pytest.approx(1.902324, abs=1e-6)
    assert data["experiment"]["raw_pearson"] == pytest.approx(0.1117109, abs=1e-6)
    assert data["experiment"]["historical_aligned"]["pearson_r"] == pytest.approx(
        0.9491
    )
    assert max(data["max_error_prior"]) < 1e-9
    clock = data["timing"]
    assert [r["mode"] for r in clock["runs"]] == [
        "separate",
        "shared",
        "shared",
        "separate",
    ] * 2 + ["df"]
    for run in clock["runs"]:
        assert (
            len(run["cpu"]) == 1
            and 0 < run["cluster_s"] <= run["work_s"] < run["process_s"]
        )
    assert clock["load_ok"] is all(
        max(r["load"]) <= clock["load_limit"] for r in clock["runs"]
    )
