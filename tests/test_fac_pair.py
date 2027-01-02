"""Identity and sign checks independent of the FAC energy ordering."""

import json

import pytest

from docs.spectra_atlas import fac_pair as f
from docs.spectra_atlas import lines


def archived():
    return json.loads((lines.DOC / "spectra_atlas/fac_pair.json").read_bytes())


def test_control():
    panel = f.summary(archived())
    assert panel["ids"] == lines.summary()["ka"]["ids"]
    assert panel["grid_ok"] and panel["grid_max_eV"] == pytest.approx(0.0072)
    assert panel["mae"] == pytest.approx(2.09083552)
    assert panel["signed"][-2:] == pytest.approx([-4.70601, -4.72210])
    assert "5s" not in f.config("Pd", "2p")
    assert "4d10" in f.config("Pd", "1s")
    assert f.principal("Yb", "2p") == "1*2.2*7.3*18.4*32.5*8.6*2"
    with pytest.raises(ValueError, match="vacancy"):
        f.config("Ar", "3p")


def test_check_actual_multiplet():
    case = archived()["cases"]["Hg-4800"]
    for field, start, bad in [
        ("levels", "2p-1(1)1", "2p+3(3)3"),
        ("levels", "5*18.6*2", "5*19.6*1"),
        ("levels", "1s1", "2s1"),
        ("levels", "Hg Z", "Yb Z"),
        ("transitions", "MULTIP", "wrong"),
        ("transitions", "7.081478E+04", "7.081498E+04"),
    ]:
        assert start in case[field]
        with pytest.raises(ValueError):
            f.energies("Hg", 4800, case | {field: case[field].replace(start, bad)})
    with pytest.raises(ValueError, match="binary"):
        f.summary(archived() | {"binary_sha256": ""})
    with pytest.raises(ValueError, match="incomplete"):
        f.summary(archived() | {"cases": {}})
