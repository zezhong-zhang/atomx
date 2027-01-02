"""L-edge thermal loss must follow the incoming state, including energy gain."""

import numpy as np
import pytest

from atomx.embedding import charge_transfer_multiplet as ct
from atomx.embedding import core_spectra as cs

LOSS = np.arange(-100, 101) * 0.001
SCAN = dict(omega_in_eV=np.array([0.04, -0.01]), loss_eV=LOSS, gamma_core_eV=0.3, loss_fwhm_eV=0.005)
XAS = dict(omega_eV=LOSS, gamma_l3_eV=0.3, gamma_l2_eV=0.3, l3_l2_split_eV=1.0)


def _model(mixed=False):
    h = np.diag([0.04, 0.0, -1.0, -1.1, -1.2]).astype(complex)
    if mixed:
        h[1, 0] = 0.009 + 0.004j
        h[0, 1] = h[1, 0].conjugate()
    return ct.BlockParameters(h, 0.0, 0.0, 0.0, 0.013 if mixed else 0.0,
                              zeta_p=0.07 if mixed else 0.0, spin_field=0.012 if mixed else 0.0)


def _blocks():
    return ct.ras_states(9, 6, 0, False), ct.ras_states(9, 5, 0, False)


def _gaussian(delta):
    sigma = SCAN["loss_fwhm_eV"] / np.sqrt(8 * np.log(2))
    return np.exp(-0.5 * (delta / sigma)**2) / (sigma * np.sqrt(2 * np.pi))


def _reference(model, temperature, cut=1e-3, gamma=None):
    """Scalar determinant assembly, independent signed operator and direct resolvents."""
    si, sn = _blocks()
    eg, vg = np.linalg.eigh(ct.build_block(si, model, fast=False).toarray())
    hn = ct.build_block(sn, model, fast=False).toarray()
    ops = [
        cs._one_body_sparse(si, sn, [(d, p, v) for (d, p, q), v in ct.dipole_cubic().items() if q == pol]) @ vg
        for pol in (-1, 0, 1)
    ]
    w = np.exp(-(eg - eg[0]) / (temperature * ct.KB_EV)) if temperature else (eg - eg[0] < 1e-8).astype(float)
    w /= w.sum()
    w[w <= cut] = 0
    w /= w.sum()
    if gamma is None:
        gamma = 0.3 * np.eye(len(sn))
    result = np.zeros((len(SCAN["omega_in_eV"]), len(LOSS)))
    totals = np.zeros(len(result))
    for g in np.flatnonzero(w):
        profile = _gaussian(LOSS[:, None] - (eg - eg[g]))
        for j, omega in enumerate(SCAN["omega_in_eV"]):
            denom = (omega + eg[g]) * np.eye(len(sn)) - hn + 0.5j * gamma
            for tin in ops:
                psi = np.linalg.solve(denom, tin[:, g])
                for tout in ops:
                    sticks = w[g] * abs(tout.conj().T @ psi)**2
                    result[j] += profile @ sticks
                    totals[j] += sticks.sum()
    return result, totals, w[w > 0]


def _check_sticks(result, ref, totals, n_rows):
    np.testing.assert_allclose(result.map, ref, rtol=1e-10, atol=2e-9)
    assert result.final_weights.shape == (n_rows, len(result.final_energies_eV))
    assert np.all(np.diff(result.final_energies_eV) >= 0)
    replay = result.final_weights @ _gaussian(LOSS[None, :] - result.final_energies_eV[:, None])
    np.testing.assert_allclose(replay, ref[:n_rows], rtol=1e-10, atol=2e-9)
    np.testing.assert_allclose(result.final_weights.sum(axis=1), totals[:n_rows], rtol=1e-11)


@pytest.mark.parametrize("temperature", [300.0, 1.0, 0.0])
@pytest.mark.parametrize("solver", ["direct", "lanczos"])
def test_signed_loss_against_direct_resolvent(temperature, solver):
    model = _model()
    ref, totals, _ = _reference(model, temperature)
    if solver == "direct":
        r = ct.rixs_map(9, model, model, **SCAN, temperature_K=temperature)
    else:
        r = ct.rixs_lanczos(*_blocks(), model, model, **SCAN, temperature_K=temperature, workers=1)
    _check_sticks(r, ref, totals, 2 if solver == "direct" else 1)
    anti = r.final_weights[0, r.final_energies_eV < -0.02].sum()
    if temperature == 300.0:
        assert anti > 0.1
        assert r.map[0, 60] > 1
    else:
        assert anti == 0
        assert r.map[0, 60] < 1e-40


def test_one_preparation_for_complex_dipoles_and_matrix_core_width(monkeypatch):
    model = _model(mixed=True)
    ref, totals, weights = _reference(model, 300)
    gamma = np.diag(np.linspace(0.2, 0.4, 6)).astype(complex)
    gamma[1, 3], gamma[3, 1] = 0.04j, -0.04j
    ref_g, totals_g, _ = _reference(model, 300, gamma=gamma)
    xas = ct.l23_spectrum(9, model, model, **XAS)
    assert np.max(np.abs(ref_g - ref)) > 1.0
    diagonalizations = []
    eigh = np.linalg.eigh

    def track(h):
        diagonalizations.append(h.shape)
        return eigh(h)

    monkeypatch.setattr(np.linalg, "eigh", track)
    prepared = ct.prepare_l23(9, model, model)
    assert prepared.dims == (10, 6)
    np.testing.assert_allclose(prepared.ground_weights, weights, rtol=1e-11)
    assert prepared.ground_weights.sum() == pytest.approx(1.0)
    for values in (prepared.ground_weights, prepared.ground_energies_eV):
        with pytest.raises(ValueError):
            values.setflags(write=True)

    def no_rebuild(*args, **kwargs):
        pytest.fail("prepared Hamiltonian rebuilt")

    monkeypatch.setattr(ct, "build_block", no_rebuild)
    model.h_d[:] = 0
    actual = prepared.l23_spectrum(**XAS)
    np.testing.assert_allclose(actual.spectrum, xas.spectrum, rtol=1e-12)
    np.testing.assert_array_equal(actual.ground_weights, prepared.ground_weights)
    monkeypatch.setattr(ct, "apply_dipole", no_rebuild)
    _check_sticks(prepared.rixs_map(**SCAN), ref, totals, 2)
    _check_sticks(prepared.rixs_lanczos(**SCAN, workers=1), ref, totals, 1)
    _check_sticks(prepared.rixs_lanczos(**{**SCAN, "gamma_core_eV": gamma}, workers=1), ref_g, totals_g, 1)
    assert diagonalizations == [(10, 10), (6, 6)]


@pytest.mark.parametrize("mixed", [False, True])
def test_sparse_initial_and_final_blocks(mixed):
    model = _model(mixed)
    ref, totals, w = _reference(model, 300)
    dense = ct.prepare_l23(9, model, model, n_ground=4, initial_solver="dense")
    sparse = ct.prepare_l23_blocks(*_blocks(), model, model, n_ground=4, initial_solver="sparse")
    assert sparse.initial_solver == "sparse"
    np.testing.assert_allclose(sparse.ground_weights, w, rtol=1e-11)
    np.testing.assert_allclose(sparse.ground_energies_eV, dense.ground_energies_eV, atol=1e-12, rtol=0)
    xas = sparse.l23_spectrum(**XAS)
    np.testing.assert_allclose(xas.spectrum, dense.l23_spectrum(**XAS).spectrum, rtol=1e-11)
    assert xas.sum_rule == pytest.approx(dense.l23_spectrum(**XAS).sum_rule, rel=1e-11)
    _check_sticks(sparse.rixs_lanczos(**SCAN, workers=1), ref, totals, 1)
    with pytest.raises(ValueError, match="dense"):
        sparse.rixs_map(**SCAN)


def test_weak_ritz_channel_is_not_suppressed():
    h = ct.build_block(_blocks()[0], _model(True))
    phi = np.linspace(1j, 2, h.shape[0]) * 1e-18
    e, r = ct._lanczos_complex_start(h, phi, h.shape[0])
    assert len(e) > 1
    np.testing.assert_allclose(r.sum(), np.vdot(phi, phi), atol=0, rtol=1e-12)
    np.testing.assert_allclose(e @ r, np.vdot(phi, h @ phi), atol=0, rtol=1e-12)


@pytest.mark.parametrize("kwargs, message", [
    ({"temperature_K": -1}, "temperature"),
    ({"boltzmann_cut": 0.99}, "entire ensemble"),
    ({"n_ground": 0}, "n_ground"),
    ({"n_ground": 1}, "degenerate"),
    ({"n_ground": 3, "initial_solver": "sparse"}, "degenerate"),
    ({"initial_solver": "sparse"}, "dimension"),
])
def test_invalid_thermal_preparation(kwargs, message):
    model = _model()
    with pytest.raises(ValueError, match=message):
        ct.prepare_l23(9, model, model, **kwargs)


def test_invalid_sector_and_broadening():
    model = _model()
    si, sn = _blocks()
    for a, b in ((si[::-1], sn), (sn, si), (si, sn + sn)):
        with pytest.raises(ValueError, match="sorted unique"):
            ct.prepare_l23_blocks(a, b, model, model)
    p = ct.prepare_l23(9, model, model)
    with pytest.raises(ValueError, match="matrix"):
        p.rixs_lanczos(**{**SCAN, "gamma_core_eV": np.eye(5)}, workers=1)
    for method in (p.rixs_map, p.rixs_lanczos):
        with pytest.raises(ValueError):
            method(**{**SCAN, "loss_fwhm_eV": -1.0})
    with pytest.raises(ValueError, match="n_final"):
        p.rixs_map(**SCAN, n_final=1)
    with pytest.raises(ValueError, match="n_lanczos"):
        p.l23_spectrum(**XAS, n_lanczos=0)
    with pytest.raises(ValueError):
        p.l23_spectrum(**{**XAS, "gamma_l2_eV": -0.3})


@pytest.mark.parametrize("solver", ["dense", "sparse"])
def test_reduced_xas_reuse_is_local_and_step_sensitive(monkeypatch, solver):
    model = _model(mixed=True)
    scans = [
        XAS,
        dict(omega_eV=LOSS[::2], gamma_l3_eV=0.1, gamma_l2_eV=0.4, l3_l2_split_eV=0.01),
        dict(omega_eV=LOSS[::-3], gamma_l3_eV=0.2, gamma_l2_eV=0.6, l3_l2_split_eV=-0.02),
    ]
    reference = [ct.l23_spectrum(9, model, model, n_lanczos=6, **scan) for scan in scans]
    p = ct.prepare_l23(9, model, model, n_ground=4, initial_solver=solver)
    calls = []
    coefficients = ct.lanczos_coefficients

    def track(h, t, steps):
        calls.append(steps)
        return coefficients(h, t, steps)

    monkeypatch.setattr(ct, "lanczos_coefficients", track)
    for scan, expected in zip(scans, reference, strict=True):
        result = p.l23_spectrum(n_lanczos=6, **scan)
        np.testing.assert_allclose(result.spectrum, expected.spectrum, rtol=1e-11)
        assert result.sum_rule == pytest.approx(expected.sum_rule, rel=1e-11)
    channels = 3 * len(p.ground_weights)
    assert calls == [6] * channels
    short = p.l23_spectrum(n_lanczos=1, **XAS)
    assert np.max(abs(short.spectrum - reference[0].spectrum)) > 1e-3
    p.l23_spectrum(n_lanczos=6, **XAS)
    # Only the last order fits the cache. A different preparation is disjoint.
    ct.prepare_l23(9, model, model).l23_spectrum(n_lanczos=6, **XAS)
    assert calls == [6] * channels + [1] * channels + [6] * (2 * channels)


def test_prepared_arrays_are_read_only():
    model = _model()
    p = ct.prepare_l23(9, model, model)
    p.l23_spectrum(**XAS)
    arrays = [p._Vi, p._Ei, *p._core_eigenpairs, p._incoming[0][0]]
    for h in (p._Hi, p._Hf):
        arrays.extend([h.data, h.indptr, h.indices])
    for values in arrays:
        with pytest.raises(ValueError):
            values.setflags(write=True)


def test_core_matrix_must_be_passive_and_hermitian():
    model = _model(mixed=True)
    p = ct.prepare_l23(9, model, model)
    gamma = np.eye(6, dtype=complex) * 0.3
    gamma[0, 1] = 0.4j
    with pytest.raises(ValueError, match="Hermitian"):
        p.rixs_lanczos(**{**SCAN, "gamma_core_eV": gamma}, workers=1)
    gamma[1, 0] = -0.4j  # Positive diagonals do not ensure passivity.
    for scale in (1.0, 1e-15):
        with pytest.raises(ValueError, match="positive semidefinite"):
            p.rixs_lanczos(**{**SCAN, "gamma_core_eV": gamma * scale}, workers=1)
    gamma[0, 1], gamma[1, 0] = 0.3j, -0.3j  # A dark channel is allowed.
    ref, totals, _ = _reference(model, 300, gamma=gamma)
    _check_sticks(p.rixs_lanczos(**{**SCAN, "gamma_core_eV": gamma}, workers=1), ref, totals, 1)


def test_oversized_lanczos_table_streams_without_retaining_state():
    model = _model(mixed=True)
    p = ct.prepare_l23(9, model, model)
    stream = p._xas_coefficients(6, max_bytes=1)
    assert iter(stream) is stream
    fresh = tuple(stream)
    assert not p._last_xas
    saved = p._xas_coefficients(6)
    for incoming, expected in zip(saved, fresh, strict=True):
        for (a, b, n), (x, y, norm) in zip(incoming, expected, strict=True):
            np.testing.assert_array_equal(a, x)
            np.testing.assert_array_equal(b, y)
            assert n == norm
            for values in (a, b):
                with pytest.raises(ValueError):
                    values.setflags(write=True)


def test_zero_width_exact_resonance_rejected():
    model = _model()
    model.h_d[:] = 0
    p = ct.prepare_l23(9, model, model)
    with pytest.raises(ValueError, match="zero-width"):
        p.rixs_lanczos(omega_in_eV=[0.0], loss_eV=LOSS, gamma_core_eV=np.zeros((6, 6)), workers=1)
