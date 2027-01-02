"""Fe XVII single/double spectra and independent frozen attachment identity."""

import json

import numpy as np
import pytest

from docs.spectra_atlas import fe_virtual as v


def archive():
    return json.loads((v.sd.HERE / "fe_virtual.json").read_bytes())


def test_closed_reference_weights_and_legacy_limit():
    solver = v.sd.MCDHFSolver(
        Z=26,
        csfs=v.sd.space("s"),
        radial_optimization="fac_frozen",
        exchange_contraction="orbital",
    )
    shells = solver._fac_frozen_subshells()
    q = np.array([v.CORE.get((s.n, s.kappa), 0) for s in shells])
    coeff, norm = v.weights(q)
    assert len(shells) == 16
    np.testing.assert_array_equal(coeff[:, q == 0], 0.0)
    np.testing.assert_array_equal(norm[q == 0], 1.0)
    np.testing.assert_array_equal(norm[q > 0], q[q > 0])
    np.testing.assert_array_equal(
        (coeff / norm[:, None]).sum(axis=1), np.where(q == 0, 10.0, 9.0)
    )
    old = v.DFSolver(Z=26, subshells=shells, ns=24, ks=7)
    true = v.DFSolver(
        Z=26,
        subshells=[
            v.replace(sh, occupation=qi) for sh, qi in zip(shells, q, strict=True)
        ],
        mean_field_coeffs=coeff,
        mean_field_normalization=norm,
        ns=24,
        ks=7,
    )
    assert old.N_electrons == pytest.approx(10.012)
    assert true.N_electrons == 10.0

    def monopole(f, i, j):
        c = f._get_direct_coef(i, j, 0, shells[i].kappa, shells[j].kappa)
        return (2 if i == j else 1) * c / f._mean_field_divisor(i)

    for i in range(len(q)):
        for j in range(len(q)):
            if q[j]:
                assert monopole(true, i, j) == monopole(old, i, j) == q[j] - int(i == j)
            else:
                assert monopole(true, i, j) == 0.0
                assert monopole(old, i, j) == pytest.approx(0.001 - int(i == j))
            for rank in range(1, 8):
                if i == j and q[i] == 0:
                    assert (
                        true._get_direct_coef(
                            i, j, rank, shells[i].kappa, shells[j].kappa
                        )
                        == 0.0
                    )
        if q[i] == 0:
            assert monopole(old, i, i) == pytest.approx(-0.999)
    with pytest.raises(ValueError, match="occupations"):
        v.weights([1.0, -0.1])


def test_attachment_operator_and_two_field_controls():
    data = archive()
    result = v.summary(data)
    assert result == data["report"]
    runs = data["runs"]
    assert runs["s"]["radial"] != runs["fixed_s"]["radial"]
    for key in ("s", "fixed_s"):
        q = runs[key]["oracle"]
        h = np.array(q["operator_Ha"])
        assert h.shape == (12, 12)
        assert np.max(abs(h - np.diag(np.diag(h)))) < 2e-13
        expected = [runs[key]["records"][-1]["orbital_Ha"][k] for k in q["labels"]]
        np.testing.assert_allclose(np.diag(h), expected, rtol=0, atol=1e-10)
    assert max(abs(np.array(runs["fixed_s"]["oracle"]["singles_Ha"]))) > 1e-3
    assert max(abs(np.array(runs["s"]["oracle"]["singles_Ha"]))) < 1e-8
    for name in ("s", "d4"):
        baseline = result["old_" + name]
        frozen = result["fixed_" + name]
        new = result[name]
        assert len(new["roots"]) == len(set(new["roots"])) == 14
        assert new["roots"] == frozen["roots"] == baseline["roots"]
        assert baseline["mae"] < new["mae"] < frozen["mae"]
        assert abs(frozen["ratio"] - new["ratio"]) < 4e-4
        for r in (new, frozen):
            np.testing.assert_allclose(
                np.subtract(r["upper_shift"], r["ground_shift"]),
                np.subtract(r["signed"], baseline["signed"]),
                atol=1e-12,
                rtol=0,
            )
            assert r["ratio"] == pytest.approx(r["f"][3] / r["f"][2])
            assert r["velocity_ratio"] == pytest.approx(
                r["velocity_f"][3] / r["velocity_f"][2]
            )
            for f in ("f", "velocity_f"):
                assert r[f][2] > baseline[f][2]
                assert r[f][3] < baseline[f][3]
    assert result["d4"]["mae"] == pytest.approx(1.059492623)
    assert result["d4"]["ratio"] == pytest.approx(3.55468338)
    assert result["d4"]["velocity_ratio"] == pytest.approx(3.55359506)
    assert result["d4"]["splittings"][1] == pytest.approx(0.04624539)


def test_unphysical_inputs_rejected():
    data = archive()
    data["runs"]["fixed_d4"]["records"][-1]["reference_radial"] = "other"
    with pytest.raises(ValueError, match="old occupied"):
        v.summary(data)
    data = archive()
    data["runs"]["s"]["oracle"]["operator_Ha"][0][5] = 0.01
    with pytest.raises(AssertionError):
        v.summary(data)
    data = archive()
    data["runs"]["d4"]["records"][-1]["channels"]["-1"]["residuals"][0] = 1e-3
    with pytest.raises(ValueError, match="constrained"):
        v.summary(data)
    data = archive()
    data["runs"]["d4"]["lines"][0]["velocity"][1][0] = float("nan")
    with pytest.raises(ValueError, match="projection"):
        v.summary(data)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="V^N improves the ratio but worsens absolute line positions.",
)
def test_joint_goal():
    data = archive()
    r = v.summary(data)["d4"]
    assert abs(r["ratio"] - data["source"]["strength_ratio"]) < 0.04
    assert r["mae"] < v.sd.ref.deviations(v.sd.ref.MBPT)["mae"]
