"""Explicit full resolvents, signed counterexamples and He-like optical moments."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import linalg as la

from atomx.methods import pair_dyson as pair
from atomx.methods.pair_response import PairResponse
from docs.nist_causal.gw import parent


def toy(h, source, primary):
    # Only the real odd-sector Hamiltonian, E1 source and partition enter F.
    return pair.Transition(
        None,
        (),
        {},
        0.0,
        np.empty(0),
        np.array(h, float),
        np.array(source, float),
        np.array(primary, bool),
        0.0,
        0.0,
        0.0,
    )


def full(model, z):
    return model.source @ la.solve(z * np.eye(len(model.h)) - model.h, model.source)


@pytest.fixture(scope="module", params=[(2, 0.826 + 0.017j), (18, 115.5 + 0.1j)])
def physical(request):
    Z, frequency = request.param
    root = parent(Z, 60)
    assert root.converged
    model = pair.build(root, lmax=2, radial=7)
    try:
        assert model.h.shape == (245, 245) and model.primary.sum() == 14
        yield model, PairResponse(model).prepare_response(), frequency
    finally:
        model.reference.cache.release_shared_banks()


def test_physical_retarded_response_and_spectral_sum(physical):
    model, prepared, frequency = physical
    omega, states = la.eigh(model.h)
    assert omega[0] > 0
    strengths = (2 / 3) * omega * (model.source @ states) ** 2
    for z in (
        0.0,
        0.5 * omega[0],
        0.75j * omega[0],
        frequency,
        -frequency.conjugate(),
        (1.2 + 0.1j) * omega[0],
    ):
        exact = full(model, z)
        alpha = np.sum(strengths / (omega**2 - z * z))
        for response in (PairResponse(model), prepared):
            actual = response.dipole_resolvent(z)
            value = response.alpha(z)
            assert_allclose(actual, exact, rtol=1e-10, atol=1e-11)
            assert_allclose(value, alpha, rtol=1e-10, atol=1e-11)
            if z.imag > 0:
                assert actual.imag < 0
                assert value.imag * z.real > 0 if z.real else value.imag == 0
        if z == frequency:
            direct = model.fold(z)
            folded = prepared.fold(z)
            for left, right in zip(direct, folded, strict=True):
                assert_allclose(left, right, rtol=1e-10, atol=1e-11)
            assert np.min(la.eigvalsh(folded[0].imag)) >= z.imag - 1e-12
            assert folded[2].imag < 0


def test_physical_residue_and_sum_rules(physical):
    model, prepared, _ = physical
    omega, states = la.eigh(model.h)
    weights = (model.source @ states) ** 2
    strengths = (2 / 3) * omega * weights
    selected = model.solve(count=4, audit=4)
    assert_allclose(strengths[:4], selected["strength"], atol=1e-10, rtol=1e-10)
    assert_allclose(strengths.sum(), selected["fsum"], rtol=1e-10)
    # The second isolated root is bright. Extract its residue from the
    # frequency-dependent response, independent of the projected-root audit.
    eta = 1e-5 * min(np.diff(omega[:3]))
    z = omega[1] + 1j * eta
    xi = 1e5 * omega[-1]
    for response in (PairResponse(model), prepared):
        assert_allclose(response.alpha(0), selected["alpha"], rtol=1e-10)
        assert_allclose(-eta * response.dipole_resolvent(z).imag, weights[1], rtol=1e-9)
        assert_allclose(
            2 * eta * omega[1] * response.alpha(z).imag, strengths[1], rtol=1e-9
        )
        assert_allclose(
            -xi * response.dipole_resolvent(1j * xi).imag, weights.sum(), rtol=1e-9
        )
        assert_allclose(xi**2 * response.alpha(1j * xi), strengths.sum(), rtol=1e-9)


def test_both_vertices_and_exactly_one_direct_background(physical):
    model, prepared, z = physical
    p = model.primary
    m, vertex, bg = prepared.fold(z)
    xp = la.solve(m, vertex)
    bare = model.source[p]
    exact = full(model, z)
    self_energy = z * np.eye(p.sum()) - model.h[np.ix_(p, p)] - m
    errors = [
        vertex @ xp,  # no direct Q propagation
        vertex @ xp + 2 * bg,  # double Q propagation
        bare @ xp + bg,  # bare left vertex
        vertex @ la.solve(m, bare) + bg,  # bare right vertex
        vertex.conj() @ xp + bg,  # wrong frequency on the left
        vertex @ la.solve(m - self_energy, vertex) + bg,  # double self-energy
    ]
    assert_allclose(prepared.dipole_resolvent(z), exact, rtol=1e-10, atol=1e-11)
    assert all(abs(value - exact) > 1e-9 for value in errors)
    assert abs(prepared.alpha(z) + exact / 3) > 1e-9  # missing negative-frequency term


def test_dark_and_degenerate_q_modes_and_snapshot_ownership():
    model = toy(
        [[2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]],
        [0.0, 0.4, -0.3],
        [True, False, False],
    )
    # The degenerate pair has no P coupling but carries all optical strength.
    z = 2.96 + 0.01j
    prepared = PairResponse(model).prepare_response()
    for response in (PairResponse(model), prepared):
        assert_allclose(response.dipole_resolvent(z), 0.25 / (z - 3), rtol=1e-13)
        assert_allclose(response.alpha(z), 0.5 / (9 - z * z), rtol=1e-13)
    model.h[:] = 0
    model.source[:] = 0
    model.primary[:] = False
    assert_allclose(prepared.alpha(z), 0.5 / (9 - z * z), rtol=1e-13)
    for array in (
        prepared.h_pp,
        prepared.source_p,
        prepared.auxiliary.v,
        prepared.auxiliary.poles,
    ):
        with pytest.raises(ValueError):
            array.setflags(write=True)


def test_invalid_partition_input_frequency_and_budget(monkeypatch):
    model = toy([[2.0, 0.3], [0.3, 3.0]], [0.1, 0.7], [True, False])
    for response in (PairResponse(model), PairResponse(model).prepare_response()):
        for z in (-0.01j, np.nan, np.inf, complex(1, np.nan)):
            with pytest.raises(ValueError, match="retarded"):
                response.alpha(z)
        with pytest.raises(ValueError, match="pole"):
            response.dipole_resolvent(3.0)
        # Here the two Q terms diverge separately. A naive sum can reverse
        # the sign of the absorption even though the full inverse is smooth.
        assert full(model, 3 + 1e-12j).imag < 0
        with pytest.raises(ArithmeticError, match="causal"):
            response.dipole_resolvent(3 + 1e-12j)
    for invalid in (
        replace(model, h=np.array([[1.0, 0.1], [0.3, 2.0]])),
        replace(model, primary=np.array([0, 1])),
        replace(model, primary=np.array([True, True])),
        replace(model, source=np.array([1.0, np.nan])),
        replace(model, source=model.source.astype(complex)),
    ):
        with pytest.raises(ValueError, match="partition"):
            PairResponse(invalid).dipole_resolvent(1j)
        with pytest.raises(ValueError, match="partition"):
            PairResponse(invalid).prepare_response()
    monkeypatch.setattr(
        pair.la, "eigh", lambda *a, **kw: pytest.fail("must reject before eigh")
    )
    with pytest.raises(ValueError, match="budget"):
        PairResponse(model).prepare_response(max_bytes=True)
    with pytest.raises(MemoryError, match="estimate"):
        PairResponse(model).prepare_response(max_bytes=1)
