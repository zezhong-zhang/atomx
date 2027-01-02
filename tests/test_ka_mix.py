"""Independent resolvent, phase, charge and NIST ledger tests for the two-hole ladder."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from atomx.properties.transitions import causal_pairs
from docs.nist_causal import ka_mix as mix


@pytest.mark.parametrize("left,right", [(1, -2), (-2, 1), (2, -3), (-2, -2), (-4, -3)])
def test_signed_vacancy_second(left, right):
    # Canonical bra places the vacancy second. The unit exchange monopole
    # direction is J dependent. A common phase would preserve diagonal poles.
    a, b = (4, left), (5, right)
    rng = np.random.default_rng(271)
    rank = mix.ion.mb._allowed_k_range
    direct = {r: rng.normal(size=5) for r in rank(left, right)}
    x = {r: rng.normal(size=5) for r in rank(right, right) if r in rank(left, left)}
    ref = causal_pairs.projected_pair_elements(a, b, b, left, direct, x)

    def reduced(u, v, y):
        return {
            r: mix.tp._coulomb(u, v, right, left, r) * radial for r, radial in y.items()
        }

    tbl = {
        (0, 1, left): reduced(left, right, direct),
        (1, 0, left): reduced(right, left, x),
    }
    vec = mix.source(
        0, 1, 1, left, [SimpleNamespace(k=k) for k in (left, right)], (tbl, {})
    )
    assert list(vec) == list(ref)
    for j, z in vec.items():
        np.testing.assert_allclose(
            z, ref[j] * np.sqrt((j + 1) / (2 * abs(right))), atol=1e-12
        )
    assert all(np.linalg.norm(v) > 1e-6 for v in vec.values())


def test_noncommuting_charge_moment_and_full_neutral_resolvent():
    # Three pair states and three radial coordinates. One source is dark.
    free = np.array([-0.31, -0.15, -0.09])
    V = np.array([[0.17, 0.07, -0.03], [0.07, 0.21, 0.06], [-0.03, 0.06, 0.18]])
    t = np.diag(free) - V
    d, u, _ = mix.ion.rotate(free, V)
    x = np.array([[0.31, -0.23, 0.07], [-0.05, -0.36, 0.19], [0.0, 0.0, 0.0]])
    y = u.T @ x
    e = np.array([0.51, 1.05, 2.7])
    tensor = np.kron(np.eye(3), np.diag(e)) - np.kron(t, np.eye(3))
    direct = x.ravel() @ np.linalg.solve(tensor, x.ravel())
    factored = sum(mix.ka.kernel(e, z * z, w)[0] for z, w in zip(y, d, strict=True))
    assert direct == pytest.approx(factored, abs=1e-13)
    assert abs(direct - abs(x.ravel()) @ np.linalg.solve(tensor, abs(x.ravel()))) > 1e-3
    assert (
        abs(direct - x.ravel()[:6] @ np.linalg.solve(tensor[:6, :6], x.ravel()[:6]))
        > 1e-5
    )
    # Independent dense charged benchmark and its channel projection.
    f = np.array(
        [
            [[-0.13, 0.016, 0.002], [0.016, -0.1, -0.004], [0.002, -0.004, -0.036]],
            [[-0.02, 0.01, -0.01], [0.01, -0.045, 0.019], [-0.01, 0.019, -0.06]],
        ]
    )
    count = np.array([[2.0, 0.0], [1.0, 1.0], [0.0, 2.0]])
    op = sum(np.kron(np.diag(w), v) for w, v in zip(count.T, f, strict=True))
    basis = np.kron(u, np.eye(3))
    proj = basis.T @ op @ basis
    proj = proj * np.kron(np.eye(3), np.ones((3, 3)))
    approx = basis @ proj @ basis.T
    exact = x.ravel() @ np.linalg.solve(tensor + op, x.ravel())
    expected = x.ravel() @ np.linalg.solve(tensor + approx, x.ravel())
    moment = x.ravel() @ approx @ x.ravel()
    assert abs(moment - x.ravel() @ op @ x.ravel()) > 1e-5
    assert abs(exact - expected) > 1e-5
    for phases in (np.ones(3), np.array([1, -1, -1])):
        mu = 0.0
        strength = 0.0
        for weights, row, target in zip(
            (u * phases).T ** 2 @ count, y * phases[:, None], d, strict=True
        ):
            terms, m, err, norm = mix.solve_channels(
                e, f, weights, row[None, :], [target]
            )
            assert max(err, norm) < 1e-12
            strength += terms[0][0]
            mu += m[0]
        assert strength == pytest.approx(expected, abs=1e-13)
        assert mu == pytest.approx(moment, abs=1e-13)


def test_target_rejects_degenerate_channel_projection(monkeypatch):
    # A diagonal channel potential inside a degenerate subspace cannot
    # be inferred from a particular eigensolver frame.
    v = np.eye(2) * 0.1
    monkeypatch.setattr(
        mix.ion, "ion", lambda shells, cache: {(0, 0): ([(0, 0), (1, 1)], v, 0.0)}
    )
    with pytest.raises(ArithmeticError, match="ambiguous"):
        list(mix.targets([SimpleNamespace(e=-0.5)] * 2, None))


@pytest.fixture(scope="module")
def data():
    d = mix.hp.compare.read(mix.ARCHIVE)
    assert mix.summary(d) == d["report"]
    return d


def test_neutral_and_charged_reference_limits(data):
    base = mix.hp.compare.read(mix.ka.ARCHIVE)
    previous = {tuple(r["job"]): r for r in base["rows"]}
    results = data["report"]
    assert results["max_control_Ha"] < 1e-9
    assert len(results["errors_eV"]["channel"]) == 12
    for r in data["rows"]:
        n, ns = r["job"]
        if ns != 200:
            continue
        for m, a in (("ladder", "threshold"), ("channel", "ion")):
            delta = {
                h: sum(
                    new[0] - old[0]
                    for new, old in zip(
                        r["terms"][h][m], previous[n, ns]["terms"][h][a], strict=True
                    )
                )
                for h in mix.ka.LABELS
            }
            origin = base["report"]["lines_eV"][a][n]
            after = results["lines_eV"][m][n]
            for h in ("L2", "L3"):
                assert after["K" + h] - origin["K" + h] == pytest.approx(
                    (delta[h] - delta["K"]) * mix.ka.EV, abs=1e-8, rel=0
                )
            assert after["splitting"] - origin["splitting"] == pytest.approx(
                (delta["L3"] - delta["L2"]) * mix.ka.EV, abs=1e-8, rel=0
            )


def test_reject_changed_basis_and_donor_threshold(data):
    ref = mix.hp.compare.read(mix.ka.ARCHIVE)["rows"][0]
    r = deepcopy(data["rows"][0])
    with pytest.raises(ValueError, match="orbitals"):
        mix.verify(r | {"spin": "changed"}, ref)
    with pytest.raises(ArithmeticError, match="symmetry"):
        mix.verify(r | {"stats": r["stats"] | {"gap": 0}}, ref)
    with pytest.raises(ValueError, match="panel"):
        mix.summary(data | {"rows": data["rows"] + [r]})
    r["terms"]["K"]["channel"][0][1] = 1.0e-12
    with pytest.raises(ValueError, match="width"):
        mix.verify(r, ref)
    r["terms"]["K"]["channel"][0][1] = 0
    r["terms"]["K"]["threshold"][1][0] += 1.0e-7
    with pytest.raises(ArithmeticError, match="diagonal"):
        mix.verify(r, ref)


def test_closure_and_open_closed_cancellation(data):
    r = data["report"]
    assert r["wins"] == {"ion": 20, "free": 7, "theory": 13}
    assert r["passes"]["grid"]
    assert r["max_grid_eV"]["channel_increment"] < 0.00031
    assert r["summary"]["channel"]["mae_eV"] == pytest.approx(0.305456469)
    s = r["components_eV"]["Hg"]["channel"]
    assert s["closed"]["splitting"] < -0.026
    assert s["open"]["splitting"] > 0.014
    assert r["errors_eV"]["channel"]["Hg"]["splitting"] == pytest.approx(0.87864063)
    assert r["errors_eV"]["channel"]["Hg"]["KL2"] < r["errors_eV"]["ion"]["Hg"]["KL2"]
    assert r["relative_field_moment_change"]["Hg"]["K"] > 0.002
    assert len(r["matched_L_eV"]) == 8
    assert sum(a["gap"] > 0 for a in r["matched_L_eV"].values()) == 3
    a, b = r["sensitivity"]["independent_direct_range_eV"]
    assert a < 0 < b
    for size in mix.ka.GRIDS:
        stats = [e["stats"] for e in data["rows"] if e["job"][1] == size]
        assert [sum(s[k] for s in stats) for k in ("channels", "solves", "dark")] == [
            20686,
            15718,
            24,
        ]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Coupled target fails the joint MAE, worst-line and splitting criterion",
)
@pytest.mark.parametrize("opponent", ["free", "ion", "theory"])
def test_joint_gate(data, opponent):
    assert data["report"]["passes"][opponent]
