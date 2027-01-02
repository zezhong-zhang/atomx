"""Charged 2h1p propagator, signed angular sources and paired NIST observations."""

from copy import deepcopy

import numpy as np
import pytest

from atomx.properties.transitions import causal_pairs
from docs.nist_causal import ka_response as ka


@pytest.mark.parametrize(
    "b,c,same", [(-2, -2, True), (-2, -2, False), (1, -2, False), (-2, -3, False)]
)
def test_j_source_against_coupled_scalar_projection(b, c, same):
    # Charge-only angular reference independently projects the unit scalar direction.
    x = np.random.default_rng(185)
    a = (2, b)
    d = a if same else (3, c)
    ranks = ka.ion.mb._allowed_k_range
    direct = {k: x.normal(size=7) for k in ranks(b, b) if k in ranks(c, c)}
    exchange = direct if same else {k: x.normal(size=7) for k in ranks(b, c)}
    ref = causal_pairs.projected_pair_elements(a, d, a, c, direct, exchange)

    def reduced(t, u, v):
        return {k: ka.tp._coulomb(b, c, u, v, k) * y for k, y in t.items()}

    js, source = ka.sources(
        b, c, b, c, reduced(direct, b, c), reduced(exchange, c, b), same, True
    )
    assert js == list(ref)
    for j, y in zip(js, source, strict=True):
        np.testing.assert_allclose(
            y, ref[j] * np.sqrt((j + 1) / (2 * abs(b))), atol=1e-12
        )
    np.testing.assert_allclose(np.sqrt(np.array(js) + 1) @ source, 0, atol=1e-12)
    if same:
        assert all(j % 4 == 0 for j in js)


def test_offdiagonal_closed_channel():
    f = np.array([[0.9, -0.2], [-0.2, 1.3]])
    z = -0.31
    v = np.array([0.7, -0.3])
    e, u = np.linalg.eigh(f)
    actual = ka.kernel(e, (u.T @ v) ** 2, z)
    expected = v @ np.linalg.solve(f - z * np.eye(2), v)
    np.testing.assert_allclose(actual, [expected, 0], atol=1e-12)
    assert abs(expected - ka.kernel(e, (u.T @ abs(v)) ** 2, z)[0]) > 1.0e-2
    with pytest.raises(ArithmeticError, match="bound pole"):
        ka.kernel(np.array([-1.0, -0.5, 0.3]), np.ones(3), -1.0)
    with pytest.raises(ValueError, match="threshold"):
        ka.kernel(e, np.ones(2), 0.0)


@pytest.fixture(scope="module")
def data():
    d = ka.hp.compare.read(ka.ARCHIVE)
    ka.replay(d)
    return d


def test_neutral_and_double_counting(data):
    baseline = ka.hp.compare.read(ka.hp.ARCHIVE)
    report = data["report"]
    assert report["max_control_Ha"] < 1.0e-9
    assert len(report["errors_eV"]["ion"]) == 12
    for row in data["rows"]:
        n, ns = row["job"]
        if ns != 200:
            continue
        old = baseline["report"]["states_eV"][n]["new"]
        for m in ka.MODES:
            transition = report["lines_eV"][m][n]
            diff = {
                h: sum(p[0] - q[0] for p, q in zip(v[m], v["free"], strict=True))
                for h, v in row["terms"].items()
            }
            for h in ("L2", "L3"):
                assert transition["K" + h] == pytest.approx(
                    old["K" + h] + ka.EV * (diff[h] - diff["K"]), abs=1e-8, rel=0
                )


def test_guard(data):
    row = deepcopy(data["rows"][0])
    n, s = row["job"]
    ref = ka.hp.compare.read(ka.mag_score.OUT)["cases"][n][f"{s}_11"]
    ka.verify(row, n, s, ref)
    with pytest.raises(ValueError, match="neutral"):
        ka.verify(row | {"spin": "*"}, n, s, ref)
    v = row["terms"]["L2"]
    v["ion"][0][1] = 1
    with pytest.raises(ValueError, match="width"):
        ka.verify(row, n, s, ref)
    v["ion"][0][1] = 0
    v["free"][0][0] += 0.1
    with pytest.raises(ArithmeticError, match="V\\^N"):
        ka.verify(row, n, s, ref)


def test_hole_pair_diagonal_vs_complete_coulomb_block():
    from types import SimpleNamespace

    from atomx.numerics.bspline import convol
    from docs.nist_causal import magnetic

    r = magnetic.solve("Mg", 80)
    raw = r.orbitals_by_subshell()
    shells = {
        s.label: SimpleNamespace(
            p=raw[s.n, s.kappa][0], q=raw[s.n, s.kappa][1], k=s.kappa
        )
        for s in r.subshells
    }
    cache = convol.ConvolCache(r._bsp_data)
    for (jj, _), (pairs, matrix, _) in ka.ion.ion(shells, cache).items():
        for (a, b), v in zip(pairs, matrix.diagonal(), strict=True):
            result = ka.pair_energy(shells[a], shells[b], a == b, cache)
            assert result[jj] == pytest.approx(v, abs=1.0e-11, rel=0)
    cache.release_shared_banks()


def test_shift_assignment_and_numerics(data):
    r = data["report"]
    assert r["passes"]["grid"]
    assert max(r["max_grid_eV"].values()) < 0.01
    a = r["errors_eV"]["ion"]
    b = r["errors_eV"]["free"]
    assert abs(a["Ca"]["centroid"]) < abs(b["Ca"]["centroid"])
    assert abs(a["Ca"]["splitting"]) > abs(b["Ca"]["splitting"])
    assert r["summary"]["ion"]["max_eV"] == abs(a["Hg"]["KL2"])
    assert r["wins"] == {"theory": 12, "free": 7}
    assert r["summary"]["ion"]["mae_eV"] == pytest.approx(0.320553622)
    assert r["summary"]["ion"]["mae_eV"] < r["summary"]["theory"]["mae_eV"]


@pytest.mark.parametrize("opponent", ["theory", "free"])
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Static charged pair fields fail joint MAE, maximum and interval tests",
)
def test_joint_gate(data, opponent):
    assert data["report"]["passes"][opponent]


def test_two_hole_rows_do_not_relabel_the_threshold(data):
    # Emitter K cancels in KL3-KL2. The shifts of the two subsets have
    # opposite signs here. Rerun against indexed raw rows, not the plot.
    r = data["report"]
    assert r["passes"]["split_control"]
    assert r["components_eV"]["Hg"]["closed"]["splitting"] < -0.01
    assert r["components_eV"]["Hg"]["open"]["splitting"] > 0.009
    assert r["components_eV"]["Ca"]["closed"]["centroid"] > 0.13
    assert abs(r["components_eV"]["Ca"]["open"]["centroid"]) < 0.002
    assert sum(x["stats"]["changed"] for x in data["rows"] if x["job"][1] == 200) == 19
    assert len(r["matched_L_eV"]) == 8
    for n, v in r["shift_eV"].items():
        for k, x in v.items():
            np.testing.assert_allclose(
                x, sum(t[k] for t in r["components_eV"][n].values()), atol=1e-8, rtol=0
            )
    with pytest.raises(ValueError, match="coverage"):
        ka.report(data | {"rows": data["rows"][:-1]})
