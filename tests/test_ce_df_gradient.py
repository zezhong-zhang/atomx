"""DF derivative and embedding terms with independent algebra and displacements."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from docs.branch_physics import ce_df_gradient as d


@pytest.fixture(scope="module")
def water():
    pytest.importorskip("pyscf")
    from pyscf import gto, scf

    # Off-axis O f shell, general contractions, nonzero xy and xz products.
    m = gto.M(
        atom="O 0 0 0; H 0.1 .2 .9; H 1.0 -.4 .6",
        verbose=0,
        basis={"O": "cc-pvtz", "H": "sto3g"},
    )
    mf = scf.RHF(m).density_fit().run()
    assert mf.converged
    return mf


def test_full_df_derivative_and_occupied_gauge(water):
    m = water.mol
    dm = water.make_rdm1()
    grad = water.nuc_grad_method()
    j, k = grad.get_jk(m, dm, hermi=1)
    aux = (j.aux - 0.5 * k.aux)[0, 0]
    primary = np.array(
        [
            2 * np.einsum("xij,ij->x", (j - 0.5 * k)[:, i:h], dm[i:h])
            for i, h in m.aoslice_by_atom()[:, 2:]
        ]
    )
    occ = water.mo_coeff[:, :5]
    basis = water.with_df.auxmol
    rot, _ = np.linalg.qr(np.random.default_rng(314).normal(size=(5, 5)))
    for frame, workers in [(occ, 1), (occ @ rot, 2)]:
        p, a = d.df_gradient(m, basis, frame, workers)
        np.testing.assert_allclose(p, primary, atol=2e-10, rtol=0)
        np.testing.assert_allclose(a, aux, atol=2e-10, rtol=0)
        np.testing.assert_allclose((p + a).sum(axis=0), 0, atol=2e-10, rtol=0)
    assert np.linalg.norm(aux) > 1e-5
    with pytest.raises(ValueError):
        d.df_gradient(m, basis, 0.98 * occ)
    with pytest.raises(ValueError):
        d.df_gradient(m, basis, occ.astype(complex))
    with pytest.raises(ValueError):
        d.df_gradient(m, _shift(basis, 0.01), occ)


def _shift(m, x):
    coords = m.atom_coords()
    coords[0, 1] += x
    return m.set_geom_(coords, unit="Bohr", inplace=False)


def _central(fn, step=1e-5):
    return (fn(step) - fn(-step)) / (2 * step)


def test_fourier_bra(water):
    from pyscf.gto.ft_ao import ft_aopair

    m = water.mol
    f = SimpleNamespace(
        reciprocal=np.array([[0.0, 0.0, 0.0], [1.1, -2.2, 0.3]]),
        coefficients=np.array([0.4, -0.8 + 1.2j]),
    )
    a, b, start, stop = m.aoslice_by_atom()[0]
    bra = d._fourier(m, f, (a, b))
    grad = np.zeros((m.nao, m.nao))
    grad[start:stop] = -bra[1]

    def value(t):
        pair = ft_aopair(_shift(m, t), f.reciprocal)
        return np.einsum("gij,g->ij", pair, f.coefficients).real

    np.testing.assert_allclose(grad + grad.T, _central(value), atol=3e-9, rtol=0)


def test_dipole_both_legs_and_nuclei(water):
    m = water.mol
    p = np.array([[0.6, -1.7, 1.1], [-1.2, 1.9, -0.2]])
    mu = np.array([[1.0, -0.25, -0.8], [1.2, 0.6, -1.1]])
    a, b, start, stop = m.aoslice_by_atom()[0]
    bra = d._dipole(m, p, mu, (a, b, 0, m.nbas))
    grad = np.zeros((m.nao, m.nao))
    grad[start:stop] = bra[1]

    def electronic(t):
        from pyscf import lib

        field = d.ce.ce_bath._fields(_shift(m, t), p)
        return -lib.unpack_tril(mu.ravel() @ field)

    def nuclei(t):
        sources = d.ce.ce_bath._sources(p, _shift(m, t).atom_coords(), m.atom_charges())
        return -mu.ravel() @ sources

    np.testing.assert_allclose(grad + grad.T, _central(electronic), atol=3e-9, rtol=0)
    nuclear = d._dipole_nuclear(m.atom_coords(), p, mu)
    np.testing.assert_allclose(
        nuclear[0, 1] * m.atom_charge(0), _central(nuclei), atol=3e-9, rtol=0
    )


def test_ewald_nuclear_sites():
    p = np.array([[0.0, 0.0, 0.0], [0.6, 1.4, 1.9]])
    field = d.ce.ewald([5, 5, 5], p, [3, -3], p[:1], 0.7, 9, 4.5)
    x = np.array([p[0], [0.5, 0.2, 0.1]])
    step = np.array([0.3, -0.9, 0.2])
    g = d._nuclear_field(field, x)
    fd = _central(lambda t: field.at(x + t * step))
    np.testing.assert_allclose(g @ step, fd, atol=1e-9, rtol=0)
    with pytest.raises(ValueError):
        d._nuclear_field(field, p)


def test_real_surface_gate():
    p = json.loads((d.HERE / "ce_df_gradient.json").read_bytes())
    rows = json.loads(d.REFERENCE.read_bytes())["rows"]
    assert p["modes"] == ["q", "s"]
    assert p["source"]["reference_sha256"] == d.ce_structure.sha(d.REFERENCE)
    assert p["source_sha256"] == d.ce_structure.sha(d.__file__)
    assert p["ground"]["free"]["retained_gradient_Ha"] < 1e-10
    assert p["ground"]["free"]["dipole_residual"] < 1e-10
    for k in ("geometry_sha256", "basis_sha256", "nao", "naux", "dipoles"):
        assert p["ground"][k] == rows[0]["ground"][k]
    comparison = d.differences(rows)
    assert comparison == p["difference_Ha_bohr"]
    parts = p["components_Ha_bohr"]
    actual = np.sum(list(parts.values()), axis=0)
    np.testing.assert_allclose(p["total_Ha_bohr"], actual, atol=1e-12, rtol=0)
    err = actual - comparison["extrapolated"]
    np.testing.assert_allclose(err, p["error_Ha_bohr"], atol=1e-12, rtol=0)
    assert np.max(np.abs(err)) < 1e-6
    assert np.linalg.norm(p["translation_Ha_bohr"]) < 1e-8
    for name, val in p["pyscf_Ha_bohr"].items():
        np.testing.assert_allclose(parts[name], val, atol=1e-8, rtol=0)
    with pytest.raises(ValueError):
        d.differences(rows[:-1])
    with pytest.raises(ValueError):
        d.differences(rows + [rows[0]])


def _mixed_error(sign):
    p = json.loads((d.HERE / "ce_df_gradient.json").read_bytes())
    rows = json.loads(d.REFERENCE.read_bytes())["rows"]
    host = {(r["q_bohr"], r["s_bohr"]): r["ground"]["free"]["energy_Ha"] for r in rows}
    h = d.ce_ygauss.sample.H

    def diff(t):
        return (host[t, sign * t] - host[-t, -sign * t]) / (2 * t)

    return np.dot(p["total_Ha_bohr"], [1, sign]) - (4 * diff(h) - diff(2 * h)) / 3


def test_short_bonds_only():
    assert abs(_mixed_error(1)) < 1e-6


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Long-bond path q=t, s=−t misses the 1e-6 derivative threshold",
)
def test_long_bonds_only():
    assert abs(_mixed_error(-1)) < 1e-6
