"""Numerical controls and the independent fixed-wavelength gate."""

import json

import numpy as np
import pytest

from docs.branch_physics import ce_dvertex as dv
from docs.branch_physics import ce_dvertex_point as probe
from docs.branch_physics import ce_moment


def _fixture():
    return json.loads(dv.ARCHIVE.read_bytes())


def test_sector_response_matches_explicit_two_hands():
    """Moving frequencies, nonzero exchange and distinct forward/backward legs."""
    rng = np.random.default_rng(113)
    n, m = 4, 8
    label = np.arange(n + m) % 4
    gate = label[:, None] ^ label

    def symmetric(count, offset, scale):
        a = scale * rng.normal(size=(count, n + m, n + m))
        return (a + a.swapaxes(1, 2)) * (
            gate == (np.arange(offset, offset + count) % 4)[:, None, None]
        )

    b = symmetric(12, 0, 0.02)
    lab = probe.ce_modes._AXES.T
    f = (lab @ symmetric(3, 1, 0.05).reshape(3, -1)).reshape(3, n + m, n + m)
    d = symmetric(3, 1, 0.7)
    active = rng.normal(size=(12, m))
    data = dict(
        labels=label,
        cell=np.array(22.7),
        gaps=rng.uniform(1.1, 1.5, size=(n, m)),
        oo=b[:, :n, :n],
        ov=b[:, :n, n:],
        vv=b[:, n:, n:],
        active=active,
        dipole=d[:, :n, n:],
        bare=active @ d[:, n:, n:] @ active.T,
        fo=f[:, :n, n:],
        ft=active @ f[:, n:, n:] @ active.T,
        hessian=np.eye(3) * 1.3,
    )
    w = np.asarray([0.0, 0.134, -0.134, 0.13])
    terms, report = probe._driven(data, w)
    assert len(report["checks"]) == 12
    np.testing.assert_allclose(terms[1], terms[2].swapaxes(-1, -2), atol=1e-12, rtol=0)
    assert np.linalg.norm(terms[1] - terms[2]) > 1e-6
    # Construct the full equations directly, without sector decomposition or Gram slices.
    ov = data["ov"]
    j = np.einsum("pia,pjb->iajb", ov, ov).reshape(n * m, n * m)
    k = np.einsum("pij,pab->iajb", data["oo"], data["vv"]).reshape(n * m, n * m)
    ell = np.einsum("pib,pja->iajb", ov, ov).reshape(n * m, n * m)
    a = np.diag(data["gaps"].ravel()) + 2 * j - k
    b = 2 * j - ell
    fo = data["fo"].reshape(3, -1)
    t = np.eye(n * m)
    for i, v in enumerate(w):
        env = data["hessian"] - np.eye(3) * (
            v**2 / probe.ce_light.inverse_mass(float(data["cell"]))
        )
        lhs = np.block(
            [[a - v * t, b, -fo.T], [b, a + v * t, -fo.T], [-2 * fo, -2 * fo, env]]
        )
        for axis, u in enumerate(probe.ce_modes._AXES):
            drive = data["dipole"][axis].ravel()
            sol = np.linalg.solve(lhs, -np.r_[drive, drive, u])
            x, y = sol[:-3].reshape(2, n, m)
            reference, _ = probe.ce_light.check(
                data,
                axis,
                v,
                (x + y) / 2,
                (x - y) / 2,
                sol[-3:],
                -np.linalg.solve(env, u),
            )
            np.testing.assert_allclose(terms[i, :, axis], reference, atol=1e-12, rtol=0)


def test_signed_slopes_are_gauge_covariant():
    rng = np.random.default_rng(721)
    mode = {"lines_cm1": rng.uniform(21000, 32000, size=(7, 2))}

    def complex_matrix(shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    def transform(m, left, right):
        return (
            left.conj().swapaxes(-2, -1) @ m.reshape(7, 2, 3, 2, 2) @ right
        ).reshape(7, 2, 12)

    a, b = complex_matrix((2, 7, 2, 12))
    left = np.linalg.qr(complex_matrix((1, 2, 1, 2, 2)))[0]
    right = np.linalg.qr(complex_matrix((7, 1, 1, 2, 2)))[0]
    old = dv.gram(a, b, mode)
    np.testing.assert_allclose(
        dv.gram(transform(a, left, right), transform(b, left, right), mode),
        old,
        rtol=0,
        atol=1e-12,
    )
    assert np.linalg.norm(dv.gram(transform(a, left, right), b, mode) - old) > 0.1
    d = {"bare": a, "static": a + b, "dynamic": a + b / 3}
    matrix = np.asarray(dv.pieces(mode, d)["gram"])
    np.testing.assert_allclose(
        matrix.sum((0, 1)),
        dv.gram(d["dynamic"], d["dynamic"], mode),
        rtol=0,
        atol=1e-12,
    )
    assert np.linalg.norm(matrix.trace(axis1=0, axis2=1) - matrix.sum((0, 1))) > 1
    with pytest.raises(ValueError):
        dv.unpack({"real": a.real, "imag": a.imag[:1]})


def test_two_sided_archived_response():
    d = _fixture()
    mode = dv._read(probe.MODES)["modes"]["16"]
    pairs = d["points"]
    deriv = dv.slopes(pairs, mode)
    assert set(deriv) == set(dv.CASES)
    for k, x in deriv.items():
        np.testing.assert_allclose(
            x, dv.unpack(d["derivatives"][k]), atol=1e-12, rtol=0
        )
    assert np.linalg.norm(deriv["dynamic"] - deriv["static"]) > 1e-6
    assert np.linalg.norm(deriv["dynamic"] - deriv["bare"]) > 1e-5
    np.testing.assert_allclose(
        dv.derive()["cross"]["dynamic"],
        d["model"]["cross"]["dynamic"],
        rtol=0,
        atol=1e-12,
    )
    for r in pairs:
        assert max(max(t["residual"]) for t in r["response"]["checks"]) < 1e-8
    with pytest.raises(ValueError):
        dv.slopes(pairs[::-1], mode)
    with pytest.raises(ValueError):
        dv.slopes([pairs[0], dict(pairs[1], frames=pairs[0]["frames"])], mode)
    with pytest.raises(AssertionError):
        dv._validate_gauge(mode, dv.unpack(d["dynamic_center"]), -deriv["bare"])
    pairs[0]["response"]["omega_Ha"][4] += 1e-5
    with pytest.raises(AssertionError):
        dv.slopes(pairs, mode)


def test_same_wavelength_replay_and_interference():
    d = _fixture()
    old = dv._read(probe.MODES)["modes"]["16"]
    t = dv._read(probe.FILM)["prediction"]["thermal"]
    x = dv.unpack(d["dynamic_center"])
    y = dv.unpack(d["derivatives"]["dynamic"])
    mode = dv.derive()
    for k in ("force_cm1_bohr2", "mass_me", "slopes_cm1_bohr", "lines_cm1"):
        assert mode[k] == old[k]
    pred = dv.ce_hot_dipole.partial(t, mode)
    for k, v in pred.items():
        np.testing.assert_allclose(
            v, d["absorption_cm_1"]["dynamic"][k], atol=1e-11, rtol=1e-8
        )
    w = dv.ce_transmit.resolved(t, mode, 295.0, ht=True)
    other = dv.ce_transmit.resolved(t, dv.with_slope(mode, x, -y), 295.0, ht=True)
    assert (
        max(abs(a["center"] - b["center"]) for a, b in zip(w, other, strict=True))
        > 1e-3
    )
    assert max(a["closure"] for a in w) < 1e-10


def test_film_replay(tmp_path):
    d = _fixture()
    db = tmp_path / "film.sqlite"
    dv.ce_transmit_run.ce_absorbance.build(db)
    t = dv._read(probe.FILM)["prediction"]["thermal"]
    r = dv.film(t, dv.derive(), db)
    for a, b in zip(r["films"], d["films"]["dynamic"]["films"], strict=True):
        np.testing.assert_allclose(
            a["substrate_blank"]["values"],
            b["substrate_blank"]["values"],
            atol=1e-10,
            rtol=1e-8,
        )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Dynamic breathing slope slightly worsens both fixed-wavelength errors versus bare",
)
def test_both_wavelengths_against_bare_derivative():
    """A full derivative should lower both hot-curve errors at fixed wavelength."""
    comp = _fixture()["comparison"]
    old, new = (comp[k]["scores"]["total"]["channels"] for k in ("bare", "dynamic"))
    assert all(
        b["beats_constant"] and b["mae"] < a["mae"]
        for a, b in zip(old, new, strict=True)
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="The 340 nm Ce-only loss samples the tail of an excessively narrow branch",
)
def test_ce_dissipation_trend_against_constant():
    assert _fixture()["comparison"]["dynamic"]["scores"]["ce"]["both"]


def test_spectator_axis():
    d = dv._read(dv.ARCHIVE)
    thermal = dv._read(dv.probe.FILM)["prediction"]["thermal"]
    mode = dv.derive()
    mu = dv.unpack(d["dynamic_center"])
    first = dv.unpack(d["derivatives"]["dynamic"])
    k = mode["force_cm1_bohr2"]
    g = mode["slopes_cm1_bohr"]
    # Rotate both force field and signed derivative. No physical dependence on the second normal coordinate.
    axes = np.array([[0.6, 0.8], [0.8, -0.6]])
    raw = dict(
        hessian_cm1_bohr2=axes @ np.diag([k, 1.75 * k]) @ axes.T,
        gap_hessian_cm1_bohr2=np.zeros((2, 2, 9)),
        slopes_cm1_bohr=axes[:, :1] * g,
    )
    derivative = axes[:, 0, None, None, None] * first[None]
    for t in (0.0, 123.0, 295.0, 473.0):
        reference = dv.ce_transmit.resolved(thermal, mode, t, ht=True)
        candidate = ce_moment.resolved(
            thermal, mode, raw, t, mu, derivative, distinct=True
        )
        for key in ("center", "sigma", "population", "area"):
            a = np.asarray([v[key] for v in reference])
            b = np.asarray([v[key] for v in candidate])
            np.testing.assert_allclose(a, b, atol=1e-13, rtol=1e-10)
