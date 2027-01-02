"""Independent moment, phase and ionic energy-origin checks for NiO."""

import json
from math import comb
from types import SimpleNamespace

import numpy as np
import pytest

from atomx.numerics.radial_workspace import make_grid_workspace
from docs.spectra_strategy import nio_radial as nr


def test_load_checks_sources_without_calling_the_df_solver(monkeypatch):
    def reject(*args, **kwargs):
        pytest.fail("archived read attempted a solve")

    monkeypatch.setattr(nr, "solve", reject)
    assert nr.load()["basis"]["ks"] == 9
    changed = nr.sources()
    changed["docs/spectra_strategy/nio_inputs.json"] = "0" * 64
    monkeypatch.setattr(nr, "sources", lambda: changed)
    with pytest.raises(ValueError, match="changed"):
        nr.load()


def test_signed_two_node_density_with_small_component():
    # Positive outer P*P, opposing inner Q*Q. Keep the same first moment
    # but reverse the sign of j_1 at q=3. The two samples isolate the terms.
    r = np.array([0.25, 1.1])
    ref = json.loads(nr.base.INPUT.read_bytes())["final"]["r_dp_a0"]
    rho = np.array([-0.5, 1.5]) * ref / r
    ws = make_grid_workspace(r, np.ones(2))
    waves = {(2, k): (np.array([0.0, 1.0]), np.array([1.0, 0.0])) for k in (1, -2)}
    waves.update(
        {(3, k): (np.array([0.0, rho[1]]), np.array([rho[0], 0.0])) for k in (2, -3)}
    )
    state = SimpleNamespace(orbitals=waves, correction_workspace=lambda: ws)
    point = nr.form_factors(state)["points"][-1]
    x = point["q_bohr_inv"] * r
    j0 = np.sin(x) / x
    j1 = (j0 - np.cos(x)) / x
    j2 = 3 * j1 / x - j0
    j3 = 5 * j2 / x - j1
    assert point["radial_l1"] < 0 < point["radial_l3"]
    np.testing.assert_allclose(
        [point["radial_l1"], point["radial_l3"]],
        [rho @ j1, rho @ j3],
        rtol=0,
        atol=1e-13,
    )
    waves[(2, 1)] = tuple(-a for a in waves[(2, 1)])
    with pytest.raises(ValueError, match="phase"):
        nr.form_factors(state)


def test_four_signed_pairs_and_both_long_wavelength_limits():
    data = nr.load()
    pairs = data["pairs"]
    assert {(r["kappa_p"], r["kappa_d"]): r["weight"] for r in pairs} == {
        (1, 2): 8,
        (1, -3): 12,
        (-2, 2): 16,
        (-2, -3): 24,
    }
    for rank, fac in [(1, 3), (3, 105)]:
        index = rank // 2
        moment = sum(t["weight"] * t["moments"][index] for t in pairs) / 60
        assert moment == pytest.approx(
            data["r_dp_a0" if rank == 1 else "r3_dp_a0_cubed"]
        )
        key = f"radial_l{rank}"
        for i, point in enumerate(data["points"]):
            avg = sum(t["weight"] * t["form_factors"][i][index] for t in pairs) / 60
            assert avg == pytest.approx(point[key], rel=1e-13, abs=0)
            assert point["q_bohr_inv"] == nr.Q[i]
        assert fac * data["points"][0][key] / nr.Q[0] ** rank == pytest.approx(
            moment, abs=0, rel=2e-9
        )
    assert data["archived_r_dp_a0"] == pytest.approx(data["r_dp_a0"], rel=0, abs=1e-9)


def test_cluster_centres_from_pair_averages():
    """Traces of traceless one-body terms vanish on a full configuration."""
    data = nr.load()
    assert nr.centres() == pytest.approx(data["cluster_trace_eV"], rel=0, abs=1e-11)
    initial, core, _ = nr.base.blocks()
    for key, (n, p, dim) in nr.SECTORS.items():
        d = n + 6 - p
        assert comb(10, d) * comb(6, p) == dim
        h = initial if p == 6 else core
        udd = h.F0dd - 2 * (h.F2dd + h.F4dd) / 63
        upd = (
            0.0 if p == 6 else h.pd["F0pd"] - h.pd["G1pd"] / 15 - 3 * h.pd["G3pd"] / 70
        )
        assert data["cluster_trace_eV"][key] == pytest.approx(
            comb(d, 2) * udd + p * d * upd, abs=1e-11, rel=0
        )


def test_centres_match_charge_sector_differences_once():
    data = nr.load()
    ions = data["ions"]
    traces = data["cluster_trace_eV"]
    assert len({x["orbital_sha256"] for x in ions.values()}) == 4
    for key, (n, p, _) in nr.SECTORS.items():
        row = ions[key]
        assert row["config"] == f"1s2 2s2 2p{p} 3s2 3p6 3d{n + 6 - p}"
        assert row["charge"] == 10 - n and row["residual"] <= 1e-5
        assert row["overlap_error"] < 1e-9
    for label, upper, lower in [
        ("core", "core", "initial"),
        ("xps", "hole", "initial"),
        ("xes", "hole", "valence"),
    ]:
        gap = (ions[upper]["energy_Ha"] - ions[lower]["energy_Ha"]) * nr.ct.HARTREE_EV
        assigned = traces[upper] - traces[lower] + data[f"{label}_offset_eV"]
        assert assigned == pytest.approx(gap, rel=0, abs=1e-10)
    assert data["sector_shift_eV"]["valence"] + data["xes_offset_eV"] == pytest.approx(
        data["xps_offset_eV"]
    )


@pytest.mark.slow
def test_replay_four_df_configurations():
    old = nr.load()
    new = nr.run()
    for field in ("core_offset_eV", "xps_offset_eV", "xes_offset_eV"):
        assert new[field] == pytest.approx(old[field], rel=0, abs=1e-6)
    for a, b in zip(new["points"], old["points"], strict=True):
        for key in ("radial_l1", "radial_l3"):
            assert a[key] == pytest.approx(b[key], rel=1e-7, abs=0)
