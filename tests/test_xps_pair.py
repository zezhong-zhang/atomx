"""Uncontracted SCAN. Experimental keys must survive the solver permutation."""

import json

import numpy as np
import pytest

from docs.spectra_atlas import xps_pair as p


def load():
    return json.loads((p.HERE / "xps_pair.json").read_text())


def test_same_measurements_and_spin():
    d = load()
    out = p.summary(d)
    a = out["grid"]["4"]
    assert a["ids"] == p.lines.summary()["xps16"]["ids"]
    np.testing.assert_allclose(
        a["signed"][12],
        d["4"]["molecules"]["nitrogen"]["lines"]["N1s"]["binding_eV"] - 409.93,
    )
    assert a["metrics"]["mae_eV"] == pytest.approx(0.122545764)
    assert a["contaminated"] == 9
    assert out["scan14"]["mae"] == pytest.approx(0.14357143)
    assert out["scan14"]["atomx_wins"] == 7
    assert out["drift_eV"] == pytest.approx(0.023482495)
    assert out["timing"]["peak_load"] < 16
    assert (
        out["previous"]["mae_eV"] > a["metrics"]["mae_eV"] > out["reference"]["mae_eV"]
    )


def test_no_incomplete_subset():
    d = load()
    d["3"]["molecules"]["nitrogen"]["lines"]["N1s"]["holes"].reverse()
    with pytest.raises(ValueError, match="ionic"):
        p.summary(d)
    d = load()
    d["4"]["molecules"]["ozone"]["lines"]["O1smiddle"]["holes"][0]["trace_DS"].reverse()
    with pytest.raises(ArithmeticError, match="spin"):
        p.summary(d)
    d = load()
    d["clock"][1]["shared"] = False
    with pytest.raises(ValueError, match="solver"):
        p.summary(d)


def test_resource_and_basis_checks():
    d = load()
    d["clock"][0]["wall_s"] = -1
    with pytest.raises(ValueError, match="timing"):
        p.summary(d)
    d = load()
    d["4"]["molecules"]["nitrogen"]["initial"]["nao"] = 1
    with pytest.raises(ArithmeticError, match="state"):
        p.summary(d)


def test_n2_eri_identity():
    pytest.importorskip("pyscf")
    from pyscf import gto

    def atom(r, ion):
        return p.xps_scf._model(
            f"N 0 0 0; N 0 0 {r}", {"N": gto.basis.load("sto-3g", "N")}, ion, 3
        )

    a = atom(1.1, False)
    b = atom(1.1, True)
    a._eri = a.mol.intor("int2e", aosym="s8")
    p.xps_scf._share(a, b)
    assert a._eri is b._eri and not b._eri.flags.writeable
    with pytest.raises(ValueError, match="basis"):
        p.xps_scf._share(a, atom(1.101, True))


@pytest.mark.parametrize("key", ["spin_ok", "grid_ok", "beats_four"])
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Grid, spin and all-column accuracy gates remain open",
)
def test_gates(key):
    assert p.summary(load())[key]
