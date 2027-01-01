"""Locked CeO16 controls and an independent live off-diagonal derivative."""

import json

import numpy as np
import pytest

from docs.branch_physics import ce_grad_probe as p


def _record():
    return json.loads((p.d.HERE / "ce_grad_probe.json").read_bytes())


def test_three_signed_pairs_distinguish_orders():
    def f(t):
        return 4 * t - 5 * t**3 + 6 * t**5 + 7 * t**6

    h = (0.2, 0.1, 0.05)
    x = {t: f(t) for v in h for t in (-v, v)}
    calc = p.estimate(x, h)
    assert abs(calc["fourth"][1] - 4) > 1e-5
    assert abs(calc["sixth"] - 4) < 1e-13
    x.pop(h[0])
    with pytest.raises(ValueError, match="three signed"):
        p.estimate(x, h)


def test_replay_same_state_components_and_independent_surfaces():
    record = _record()
    frozen, legs = record["frozen"], record["legs"]
    assert record["source_sha256"] == p.ce_structure.sha(p.__file__)
    assert frozen["source"] == legs["source"]
    assert frozen["source"]["gradient_sha256"] == p.ce_structure.sha(p.long.GRADIENT)
    assert frozen["source"]["long_sha256"] == p.ce_structure.sha(p.LONG)
    result = p.summarize(frozen["rows"], legs["rows"])
    assert result == record["results"]
    old = json.loads(p.LONG.read_bytes())["comparison"]
    assert old["passed"] == [False, True]
    np.testing.assert_allclose(
        result["long_Ha_bohr"], np.subtract(*result["axes_Ha_bohr"]), rtol=0, atol=1e-14
    )
    assert np.max(abs(np.array(result["long_errors_Ha_bohr"]))) < 1e-8
    assert abs(result["short_error_Ha_bohr"]) < 1e-6
    assert np.max(abs(np.array(result["axes_error_Ha_bohr"]))) < 1e-8
    assert abs(result["frozen_long_error_Ha_bohr"]) < 1e-8
    errors = {k: v["error"] for k, v in result["component_controls"].items()}
    assert errors.pop("boundary_ecp") < -9e-7
    assert max(map(abs, errors.values())) < 1e-8
    assert result["channel_controls"]["long"]["Y_d"]["error_original"] < -8e-7
    for row in result["channel_controls"].values():
        assert max(abs(v["error_contracted"]) for v in row.values()) < 1e-9
        assert all(
            abs(row["Y_local_n" + n]["error_original"]) < 1e-10 for n in ("1", "2")
        )
    control = record["primitive"]
    assert control["max_unchanged"] < 1e-12
    assert 0 < control["rejected"] < control["count"]
    _, _, _, primitive, contracted, plain, padded = control["worst"]
    assert primitive > 39 > contracted and plain == 0 and abs(padded) > 1e-6
    assert abs(control["sum_padded"] - control["contracted"]) < 1e-9
    assert abs(control["sum_plain"] - control["original"]) < 1e-12


def test_reject_unmatched_probe():
    r = _record()
    r["frozen"]["rows"][0]["geometry_sha256"] = "wrong"
    with pytest.raises(ValueError, match="geometry"):
        p.components(r["frozen"]["rows"])
    r["legs"]["rows"][1]["channels"].pop("Al_p")
    with pytest.raises(ValueError, match="projector"):
        p._legs(r["legs"]["rows"])


def test_live_y_d_full_contractions_vs_single_bra():
    pytest.importorskip("pyscf")
    shape, outer, m = p._molecule(0)
    tags, xyz = p.ce.boundary(shape, outer)
    ions = p.ce.ce_ground._ions(tags, xyz, False)
    # O1 2s against 2p_y on the second, stationary site. Keep every
    # contracted 2s component in the test and compare all p directions.
    i = int(np.searchsorted(m.ao_loc, 245))
    j = int(np.searchsorted(m.ao_loc, 112))

    def select(t):
        moved = p._molecule(t)[2]
        full = moved + ions
        b = full._ecpbas
        ids = np.flatnonzero(np.array(tags) == "Y") + m.natm
        full._ecpbas = b[np.isin(b[:, 0], ids) & (b[:, 1] == 2) & (b[:, 4] == 0)]
        return full

    def matrix(t):
        return select(t).intor("ECPscalar", shls_slice=(i, i + 1, j, j + 1))

    g = select(0)
    r = m.atom_coord(5)
    ip = p.contracted_bra(g, (i, i + 1), j + 1)[:, :, -3:]
    actual = np.einsum("x,xij->ij", -2 * r / np.linalg.norm(r), ip)
    h = 0.0005
    expected = (matrix(-2 * h) - 8 * matrix(-h) + 8 * matrix(h) - matrix(2 * h)) / (
        12 * h
    )
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)
    np.testing.assert_allclose(
        actual[1, 1], _record()["primitive"]["contracted"], rtol=0, atol=1e-10
    )
    with pytest.raises(ValueError, match="invalid spherical"):
        p.contracted_bra(g, (i, i), j + 1)
