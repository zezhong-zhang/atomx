"""Independent checks for the signed line errors on the atlas cover."""

import json

import numpy as np
import pytest

from docs.spectra_atlas import lines
from scripts.experimental_sources import non_xas, other


def test_line_statistics_and_rankings():
    groups = lines.summary()
    assert json.loads(json.dumps(groups, allow_nan=False)) == groups
    assert set(groups) == {"xps14", "xps16", "ka"}
    assert not set(groups["xps14"]["ids"]) & set(groups["xps16"]["ids"])
    for name, n, wins, mean, ref_mean in (
        ("xps14", 14, 11, 0.10328958950239, -0.22928571428571),
        ("xps16", 16, 5, -0.02365845429336, 0.02750),
        ("ka", 24, 13, -0.37220423789025, -0.02425000000058),
    ):
        data = groups[name]
        assert data["unit"] == "eV"
        assert len(set(data["ids"])) == data["n"] == n
        assert (data["wins"], data["ties"], data["losses"]) == (wins, 0, n - wins)
        for key, expected in (("atomx", mean), ("reference", ref_mean)):
            row = data[key]
            signed = np.array(row["signed"])
            assert signed.shape == (n,)
            assert row["mean"] == pytest.approx(expected, abs=1e-11)
            np.testing.assert_allclose(
                [row["mae"], row["mean"], row["rmse"], row["max_abs"]],
                [
                    abs(signed).mean(),
                    signed.mean(),
                    np.sqrt((signed**2).mean()),
                    abs(signed).max(),
                ],
                rtol=1e-13,
                atol=1e-13,
            )
        mask = np.abs(data["atomx"]["signed"]) < np.abs(data["reference"]["signed"])
        assert np.where(mask, "atomx", "reference").tolist() == data["outcomes"]
    assert groups["ka"]["atomx"]["mae"] > groups["ka"]["reference"]["mae"]
    assert groups["xps16"]["evGW0"]["mae"] == pytest.approx(0.285)
    assert groups["xps16"]["evGW0"]["wins"] == 14


def test_xps_equal_site_means_keep_inequivalent_atoms_separate():
    data = lines.summary()
    for name, iterator in (("xps14", other.iter_xps), ("xps16", non_xas.iter_xps)):
        assert data[name]["ids"] == [m["id"] for m, _, _ in iterator()]
    group = data["xps16"]
    errors = dict(zip(group["ids"], group["atomx"]["signed"], strict=True))
    assert errors["core65-ozone-o-1s-middle"] == pytest.approx(0.638401537)
    assert errors["core65-ozone-o-1s-terminal"] == pytest.approx(-0.18987607)
    assert (
        errors["core65-acetonitrile-c-1s-ch3"]
        < 0
        < errors["core65-acetonitrile-c-1s-cn"]
    )
    # Reordering the source cannot silently re-pair references by position.
    run = lines._read("non_xas/xps.json")
    points = list(non_xas.iter_xps())
    assert lines._xps_errors(run, reversed(points), "lines") == errors
    points[0][1][0] += 0.01
    with pytest.raises(ValueError, match="CORE65 measurement"):
        lines._xps_errors(run, points, "lines")


def test_ka_direct_excludes_ne_and_keeps_magnetic_calcium():
    data = lines.summary()["ka"]
    ids = [m["id"] for m, _, _ in non_xas.iter_xes()]
    assert data["excluded"] == ["nist-ne-kl2-3"]
    assert sorted(data["ids"] + data["excluded"]) == sorted(ids)
    assert data["ids"][-4:] == [
        "nist-yb-kl2",
        "nist-yb-kl3",
        "nist-hg-kl2",
        "nist-hg-kl3",
    ]
    assert data["atomx"]["signed"][data["ids"].index("nist-ca-kl2")] == pytest.approx(
        -0.87023504
    )
    report = lines._read("nist_causal/magnetic.json")["report"]
    for key, method in (("atomx", "C+B"), ("reference", "theory")):
        a, b = np.array(data[key]["signed"]).reshape(12, 2).T
        assert np.mean(abs(b - a)) == pytest.approx(
            report["summary"][method]["split_mae_eV"]
        )
        assert np.mean(abs((a + 2 * b) / 3)) == pytest.approx(
            report["summary"][method]["centroid_mae_eV"]
        )


def test_mixed_nist_cohort_and_changed_theory_fail(monkeypatch):
    obs = list(non_xas.iter_xes())
    monkeypatch.setattr(non_xas, "iter_xes", lambda: iter(obs))
    m = obs[0][0]
    assert m["edge"] == "KL2,3"
    m["edge"] = "KL2"
    with pytest.raises(ValueError, match="Ne blend"):
        lines.summary()
    m["edge"] = "KL2,3"
    read = lines._read

    def swapped(path, *args):
        d = read(path, *args)
        if path == "non_xas/nist.json":
            d["Ar"]["lines"]["KL3"]["theory_eV"] += 0.1
        return d

    monkeypatch.setattr(lines, "_read", swapped)
    with pytest.raises(ValueError, match="replay mismatch"):
        lines.summary()


def test_ties_nonfinite_and_missing_lines():
    a = lines._score("A", [-1, 0, 2], 1, 2)
    b = lines._score("B", [1, -2, 0], 1, 2)
    result = lines._comparison(["a", "b", "c"], a, b)
    assert result["outcomes"] == ["tie", "atomx", "reference"]
    with pytest.raises(ValueError, match="duplicate"):
        lines._comparison(["a", "b", "b"], a, b)
    with pytest.raises(ValueError, match="incomplete"):
        lines._score("x", [1, float("nan")], 1, 1)
    with pytest.raises(ValueError, match="changed archive"):
        lines._read("non_xas/xps.json", "0" * 64)
