"""Independent component quadrature and B-spline solver handoff."""

import json

import numpy as np
import pytest

from atomx import Atom, Correlation
from atomx.numerics.bspline.basis import prepare_bspline_data
from atomx.numerics.bspline.knots import make_knots
from atomx.numerics.radial_workspace import eval_orbital_pair, workspace_arrays
from atomx.numerics.yk import compute_yk
from atomx.physics.csf import matrix
from atomx.physics.csf.static_blocks import static_evaluator
from docs.spectra_atlas import fe_fast


@pytest.mark.parametrize("grid", [False, True])
def test_component_pairs(grid):
    rng = np.random.default_rng(753)
    n, order = 22, 5
    labels = (("P", 2, 1), ("Q", 1, -1), ("Q", 2, -2), ("P", 2, -1))
    raw = {(a, b): tuple(rng.normal(size=(2, n))) for _, a, b in labels}
    if grid:
        r = np.linspace(0, 2, n)
        ws = matrix.GridCIWorkspace(r, np.full(n, r[1]), -2 * np.ones(n))
        with pytest.raises(ValueError, match="B-splines"):
            static_evaluator(raw, ws)
        return
    ws = prepare_bspline_data(
        make_knots(n, order, 0.01, 10.0), n, order, kinetic_balance=True
    )
    gr, grw = workspace_arrays(ws)

    def field(label):
        comp, a, b = label
        p, q = raw[a, b]
        empty = np.zeros_like(p)
        p = eval_orbital_pair(p, empty, ws)[0]
        q = eval_orbital_pair(empty, q, ws)[1]
        return p if comp == "P" else q

    f = static_evaluator(raw, ws)
    original = matrix._breit_radial_evaluator(raw, ws, 2, n)
    key = ("g", 2, *labels)
    old = f(key)
    assert old == original(key)
    for i in [0, 2]:
        a, b, c, d = x = labels[i:] + labels[:i]
        l = field(a) * field(b)
        r = field(c) * field(d)
        y = 0.5 * np.sum(
            grw
            * (
                l * compute_yk(r, gr, grw, *gr.shape, 2)
                + r * compute_yk(l, gr, grw, *gr.shape, 2)
            )
        )
        assert abs(y) > 1e-8
        assert f(("g", 2, *x)) == pytest.approx(y, abs=1e-14, rel=1e-14)
        assert f(("g", 2, b, a, d, c)) == pytest.approx(y, abs=1e-14, rel=1e-14)
    with pytest.raises(ValueError, match="components"):
        f(("g", 2, ("Z", 2, 1), *labels[1:]))
    p, q = raw[2, 1]
    raw[2, 1] = -p, q
    assert static_evaluator(raw, ws)(key) == -old


def test_explicit_exchange(monkeypatch):
    from atomx.methods.ci import ci_solve
    from atomx.methods.csf import frozen

    original = frozen.solve_static
    checked = []

    def paired(csfs, orbitals, workspace, Z, ns, **kwargs):
        new = original(csfs, orbitals, workspace, Z, ns, **kwargs)
        include = kwargs.pop("include_breit", True)
        ref = ci_solve(
            csfs, orbitals, None, workspace, Z, ns, include_breit=include, **kwargs
        )
        np.testing.assert_allclose(
            new.state_energies, ref.state_energies, rtol=0, atol=1e-13
        )
        np.testing.assert_allclose(
            new.mixing_coefficients, ref.mixing_coefficients, rtol=0, atol=1e-13
        )
        checked.append(include)
        return new

    monkeypatch.setattr(frozen, "solve_static", paired)
    with pytest.raises(ValueError, match="shared"):
        Correlation(exchange_contraction="orbital")
    with pytest.raises(ValueError, match="exchange_contraction"):
        Correlation(exchange_contraction="approx")

    def model(engine):
        return Correlation(
            j_resolved_csfs=True,
            radial_optimization="fac_frozen",
            exchange_contraction=engine,
        )

    with pytest.raises(ValueError, match="multi-configuration"):
        Atom(2, config="1s2", correlation=model("orbital"))

    def case(engine):
        a = Atom(
            2,
            config=["1s2", "1s1 2s1", "1s1 2p1"],
            correlation=model(engine),
            corrections="breit+qed",
        )
        a.solve(tol=1e-6)
        assert a.converged
        assert (
            a.calculation_spec.numerics.get("exchange_contraction", "standard")
            == engine
        )
        return a

    a, b = case("standard"), case("orbital")
    assert set(checked) == {False, True}
    np.testing.assert_allclose(
        a._result.state_energies, b._result.state_energies, atol=1e-9, rtol=0
    )
    assert b.calculation_spec.numerics["ci_assembly"] == "static-pair-blocks"
    assert b.calculation_spec.numerics["scalar_contraction"] == "shared-rank-zero"
    np.testing.assert_allclose(
        a._result.mixing_coefficients,
        b._result.mixing_coefficients,
        atol=1e-9,
        rtol=0,
    )
    with pytest.raises(ValueError, match="explicit method"):
        b.solve(method=object())


def test_abba():
    d = json.loads((fe_fast.HERE / "fe_fast.json").read_bytes())
    assert fe_fast.summary(d) == d["report"]
    d["runs"][1]["lines"][2][-1] *= -1
    with pytest.raises(AssertionError):
        fe_fast.summary(d)


def test_double_identity_and_timing_gate():
    d = json.loads((fe_fast.HERE / "fe_fast.json").read_bytes())["sd"]
    q = d["runs"][1]
    q["load"].append(16.0)
    assert not fe_fast.series(d)["controlled"]
    q["result"]["lines"][3]["velocity"][0][1] *= -1
    with pytest.raises(ValueError, match="spectrum changed"):
        fe_fast.series(d)
