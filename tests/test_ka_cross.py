"""Independent charged resolvent, principal-value and high-Z line audits."""

from copy import deepcopy

import numpy as np
import pytest
from scipy.linalg import block_diag

from docs.nist_causal import ka_cross as cross


@pytest.mark.parametrize("t", [2.23, 2.5, 2.84, 3.0, 3.0 + 1e-8])
def test_positive_ladder_and_bound_mass(t):
    x = np.arange(7.0)
    e = 0.08 + x + 0.2 * x**2
    w = 1 + 0.2 * x
    energy = 0.08 + t + 0.2 * t * t
    g = cross.resolvent(np.r_[-0.2, e], energy)
    assert g[0] == pytest.approx(1 / (-0.2 - energy))
    assert np.min(g.imag) >= 0
    # Affine spectral weight in ordinal coordinate. The nonlinear PCHIP
    # rule independently has the same interpolant for this special case.
    pv, width = cross.tp.cp.se.box_pv(e, w, energy)
    assert g[1:] @ w == pytest.approx(pv + 0.5j * width, abs=1e-12, rel=0)
    if t == 3:
        # With nonlinear input weights the mean left/right slope multiplies
        # the finite term. A singular nearest summand must never be evaluated.
        y = x**2
        outside = x != 3
        exact = np.sum(y[outside] / (e[outside] - energy)) + 6 / 2.2 - 9 * 0.2 / 2.2**2
        assert g[1:] @ y == pytest.approx(
            exact + 1j * np.pi * 9 / 2.2, abs=1e-12, rel=0
        )
    elif abs(t - 3) > 1e-6:
        # Direct lattice subtraction away from coincidence, independent
        # of the divided-difference implementation.
        y = np.array([0.0, 1.0, 0.17, 0.91, 0.07, 0.08, 0.13])
        rho = np.interp(t, x, y) / (1 + 0.4 * t)
        expected = np.sum(y / (e - energy)) + np.pi * rho * (1 / np.tan(np.pi * t) + 1j)
        assert g[1:] @ y == pytest.approx(expected, abs=1e-11, rel=0)


def test_pole_and_threshold_contract():
    ladder = np.array([-0.4, 0.1, 0.3, 0.6, 0.7, 0.9])
    with pytest.raises(ArithmeticError, match="bound pole"):
        cross.resolvent(ladder, -0.4)
    for t in [0.0, 0.02, 0.75, np.nan]:
        with pytest.raises(ValueError):
            cross.resolvent(ladder, t)
    with pytest.raises(ValueError):
        cross.resolvent(ladder[::-1], -0.1)
    np.testing.assert_allclose(cross.resolvent(ladder, -0.5), 1 / (ladder + 0.5))


@pytest.mark.parametrize("opened", [False, True])
def test_signed_coupled_dyson_vs_dense(opened):
    rng = np.random.default_rng(3198)
    n, m = 4, 7
    targets = (
        np.array([-0.71, -0.45, 0.91, 1.16])
        if opened
        else np.array([-0.71, -0.45, -0.2, -0.08])
    )
    u = np.linalg.qr(rng.normal(size=(n, n)))[0]
    e = np.array([0.19, 0.4, 0.7, 1.0, 1.2, 1.5, 2.0])
    x = rng.normal(size=(n, m))
    x[-1] = 0
    y = u.T @ x
    f = rng.normal(scale=0.012, size=(n, m, m))
    fields = f + f.transpose(0, 2, 1)
    diag = np.einsum("as,aij->sij", u**2, fields)
    ei, rot = np.linalg.eigh(np.diag(e) + diag)
    g = np.stack([cross.resolvent(a, t) for a, t in zip(ei, targets, strict=True)])
    basis = np.kron(u, np.eye(m))
    w = basis.T @ block_diag(*fields) @ basis - block_diag(*diag)
    r = block_diag(*rot)
    green = (r * g.ravel()) @ r.T
    source = y.ravel()
    rhs = green @ source
    z = np.linalg.solve(np.eye(n * m) + green @ w, rhs)
    exact = source @ z
    effective = source - w @ z
    assert exact.imag == pytest.approx(
        np.vdot(effective, green.imag @ effective).real, abs=1e-12
    )
    if not opened:
        # Assemble from the pair representation without any charged
        # eigenchannels, rotations, field subtraction or Dyson iteration.
        op = (
            np.kron(np.eye(n), np.diag(e))
            - np.kron((u * targets) @ u.T, np.eye(m))
            + block_diag(*fields)
        )
        assert exact == pytest.approx(
            x.ravel() @ np.linalg.solve(op, x.ravel()), abs=1e-12
        )
        assert abs(exact - abs(x.ravel()) @ np.linalg.solve(op, abs(x.ravel()))) > 1e-4
    c = np.where(np.repeat(targets < 0, m), rhs, 0)
    o = rhs - c
    expected = -np.array([c @ w @ c, 2 * c @ w @ o, o @ w @ o])
    if opened:
        assert np.min(abs(expected)) > 1e-4
        assert abs(np.vdot(rhs, w @ rhs) + sum(expected)) > 1e-4
    for phases in (np.ones(n), np.array([-1, 1, 1, -1])):
        poles, first, residual, it, mu = cross.coupled(
            y * phases[:, None], rot, g, u * phases, fields, diag, targets > 0
        )
        assert residual < 1e-10 and it > 0
        assert mu == pytest.approx(source @ w @ source, abs=1e-12)
        assert poles[0].sum() == pytest.approx(source @ rhs, abs=1e-12)
        assert poles[1].sum() == pytest.approx(exact, rel=1e-10)
        np.testing.assert_allclose(first, expected, rtol=1e-12, atol=1e-12)
    zero, first, *_ = cross.coupled(x, rot, g, np.eye(n), diag, diag, targets > 0)
    np.testing.assert_allclose(zero[1], zero[0], atol=1e-13)
    np.testing.assert_allclose(first, 0, atol=1e-13)


@pytest.fixture(scope="module")
def data():
    d = cross.hp.compare.read(cross.ARCHIVE)
    assert cross.summary(d) == d["report"]
    return d


def test_signed_high_z_lines_and_widths(data):
    report = data["report"]
    assert set(report["matched_L_eV"]) == {
        f"{n}-M{j}" for n in cross.PANEL for j in range(1, 5)
    }
    for row in data["rows"]:
        n, ns = row["job"]
        if ns != 200:
            continue
        delta = {
            h: sum(x[0] for x in a["cross"]) - sum(x[0] for x in a["linear"])
            for h, a in row["terms"].items()
        }
        for h in ("L2", "L3"):
            key = "K" + h
            diff = (
                report["lines_eV"]["cross"][n][key]
                - report["lines_eV"]["linear"][n][key]
            )
            assert diff == pytest.approx(
                (delta[h] - delta["K"]) * cross.ka.EV, abs=1e-9
            )
            parts = report["components_eV"][n]
            assert diff == pytest.approx(
                sum(parts[k][key] for k in (*cross.PARTS, "higher")), abs=1e-9
            )
        assert report["components_eV"][n]["field"]["splitting"] == pytest.approx(
            (delta["L3"] - delta["L2"]) * cross.ka.EV, abs=1e-9
        )


def test_reject_incompatible_evidence(data):
    row = deepcopy(data["rows"][0])
    old = next(
        x
        for x in cross.hp.compare.read(cross.mix.ARCHIVE)["rows"]
        if x["job"] == row["job"]
    )
    with pytest.raises(ValueError, match="orbitals"):
        cross.verify(row | {"spin": "changed"}, old)
    for k, x in (("gap", 0), ("dyson", 1e-8), ("channels", 0)):
        with pytest.raises(ArithmeticError):
            cross.verify(row | {"stats": row["stats"] | {k: x}}, old)
    with pytest.raises(ArithmeticError, match="moment"):
        cross.verify(row | {"moment_Ha3": row["moment_Ha3"] | {"K": 0}}, old)
    with pytest.raises(ValueError, match="panel"):
        cross.summary(data | {"rows": data["rows"] + [row]})
    row["terms"]["K"]["channel"][1][0] += 0.01
    with pytest.raises(ArithmeticError, match="channel control"):
        cross.verify(row, old)


def test_complete_sample_and_predeclared_metrics(data):
    report = data["report"]
    assert set(report["experiment_eV"]) == set(cross.hp.PANEL)
    assert report["primary"]["passes"]["grid"]
    assert report["primary"]["passes"]["linear"]
    assert report["max_control_Ha"] < 1e-9
    assert report["max_relative_moment"] < 1e-10
    assert report["max_dyson"] < 1e-10
    for section, panel in (
        (report, cross.hp.PANEL),
        (report["primary"], cross.PANEL),
        (report["transfer"], set(cross.hp.PANEL) - set(cross.PANEL)),
    ):
        for mode in cross.MODES:
            raw = np.array(
                [
                    [
                        report["lines_eV"][mode][n][line]
                        - report["experiment_eV"][n][line]
                        for line in ("KL2", "KL3")
                    ]
                    for n in panel
                ]
            )
            score = section["summary"][mode]
            assert score["mae_eV"] == pytest.approx(abs(raw).mean())
            assert score["max_eV"] == pytest.approx(abs(raw).max())
            assert score["split_mae_eV"] == pytest.approx(
                abs(raw[:, 1] - raw[:, 0]).mean()
            )
    full = report["components_eV"]["Hg"]["field"]["splitting"]
    assert abs(full) > abs(report["grid_eV"]["Hg"]["field"]["splitting"])
    assert abs(full) < 0.001 * abs(report["errors_eV"]["cross"]["Hg"]["splitting"])
    with pytest.raises(ValueError, match="identity"):
        cross.summary(
            data | {"transfer_clock": data["transfer_clock"] | {"source": {}}}
        )


@pytest.mark.xfail(
    strict=True,
    reason="Worst line and splitting on the fixed Hg+Yb pair still trail NIST Theory",
)
def test_primary_beats_theory(data):
    assert data["report"]["primary"]["passes"]["theory"]


@pytest.mark.xfail(
    strict=True, reason="The projected-channel reference has a smaller worst line error"
)
def test_primary_beats_old_channel(data):
    assert data["report"]["primary"]["passes"]["channel"]


def test_linear_density_knot_keeps_finite_one_sided_limits():
    # The shell density is continuous but its slope jumps at each knot.
    # Record rather than hide this interpolation error in the PV.
    e = np.arange(1.0, 8.0)
    y = np.array([0.1, 0.7, 0.13, 0.9, 0.2, 0.5, 0.15])
    left, mid, right = (cross.resolvent(e, 4 + eps) @ y for eps in (-1e-9, 0.0, 1e-9))
    assert mid == pytest.approx((left + right) / 2, rel=0, abs=1e-8)
    assert right - left == pytest.approx(y[4] - 2 * y[3] + y[2], rel=0, abs=1e-8)


def test_dark_source_is_retained_in_closed_coupled_block():
    # The second projected source is dark. It still changes the first pole
    # at second order. Its field insertion vanishes at first order.
    a = np.sqrt(0.5)
    u = np.array([[a, -a], [a, a]])
    y = np.array([[1.0], [0.0]])
    rot = np.ones((2, 1, 1))
    g = np.array([[0.8], [0.5]], dtype=complex)
    f = np.array([[[-0.4]], [[-0.2]]])
    diag = np.full_like(f, -0.3)
    poles, first, *_ = cross.coupled(y, rot, g, u, f, diag, np.array([False, False]))
    assert poles[0].sum() == pytest.approx(0.8)
    assert poles[1].sum() == pytest.approx(1 / (1 / 0.8 - 0.1**2 * 0.5), rel=1e-11)
    np.testing.assert_allclose(first, 0, atol=1e-13)


@pytest.mark.xfail(
    strict=True,
    reason="Ca KL3 worsens on the other ten elements with identical quadrature",
)
def test_transfer_beats_common_quadrature(data):
    assert data["report"]["transfer"]["passes"]["linear"]


@pytest.mark.xfail(
    strict=True, reason="The 24-line maximum error still exceeds NIST Theory"
)
def test_complete_panel_beats_theory(data):
    assert data["report"]["passes"]["theory"]
