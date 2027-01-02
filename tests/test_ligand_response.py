"""Finite Hermitian ligand response against independent full-space inverses."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from atomx.embedding.ligand_response import LigandResponse


def problem():
    rng = np.random.default_rng(1968)

    def complex_matrix(shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    h = complex_matrix((7, 7))
    return h + h.conj().T, complex_matrix((7, 3)), complex_matrix((7, 4))


def green(h, z):
    return np.linalg.inv(z * np.eye(len(h)) - h)


def check(actual, expected):
    assert_allclose(actual, expected, atol=2e-11, rtol=2e-11)


@pytest.mark.parametrize("p", [[5, 0, 3], [2]])
def test_complex_retarded_legs_and_background(p):
    h, a, b = problem()
    q = [i for i in range(len(h)) if i not in p]
    model = LigandResponse(h, p)
    pp, pq, qp, qq = (h[np.ix_(r, s)] for r, s in ((p, p), (p, q), (q, p), (q, q)))
    for z in (-2.4 + 0.14j, 0.3 + 0.1j, 1.2j):
        rq = green(qq, z)
        sigma = pq @ rq @ qp
        m, right, left, bg = model.fold(z, a, b)
        check(m, z * np.eye(len(p)) - pp - sigma)
        check(right, a[p] + pq @ rq @ a[q])
        check(left, b[p].conj().T + b[q].conj().T @ rq @ qp)
        check(bg, b[q].conj().T @ rq @ a[q])
        exact = b.conj().T @ green(h, z) @ a
        xp = np.linalg.solve(m, right)
        check(xp, (green(h, z) @ a)[p])
        check(left @ xp + bg, exact)
        check(model.response(z, a, b), exact)
        # The left leg has a retarded denominator. Taking the adjoint of
        # the outgoing right leg would give an advanced one instead.
        advanced = model.fold(z, b, b)[1].conj().T
        for wrong in (
            advanced @ xp + bg,
            b[p].conj().T @ xp + bg,
            left @ np.linalg.solve(m, a[p]) + bg,
            left @ xp,
            left @ xp + 2 * bg,
            left @ np.linalg.solve(m - sigma, right) + bg,
        ):
            assert np.linalg.norm(wrong - exact) > 1e-3


def test_optical_theorem_and_null_channels():
    h, a, _ = problem()
    a = np.column_stack((a, 1j * a[:, 1], np.zeros(len(h))))
    z = 0.2 + 0.091j
    model = LigandResponse(h, [3, 6, 2])
    exact_wave = green(h, z) @ a
    optical = model.response(z, a, a)
    loss = (optical.conj().T - optical) / (2j)
    check(loss, z.imag * exact_wave.conj().T @ exact_wave)
    assert np.linalg.eigvalsh(loss).min() > -2e-11
    assert_array_equal(optical[-1], 0)
    assert_array_equal(optical[:, -1], 0)
    check(optical[:, 3], 1j * optical[:, 1])
    check(optical[3], -1j * optical[1])


def test_unitary_basis_and_channel_phases():
    h, a, b = problem()
    p = [4, 6, 0]
    q = [1, 2, 3, 5]
    z = -0.3 + 0.7j
    rotation = np.eye(7, dtype=complex)
    for rows in (p, q):
        rotation[np.ix_(rows, rows)] = np.linalg.qr(h[np.ix_(rows, rows)])[0]
    phase_a = np.exp(0.31j * np.arange(a.shape[1]))
    phase_b = np.exp(-0.45j * np.arange(b.shape[1]))
    transformed = LigandResponse(rotation.conj().T @ h @ rotation, p)
    actual = transformed.response(
        z, (rotation.conj().T @ a) * phase_a, (rotation.conj().T @ b) * phase_b
    )
    check(actual, phase_b.conj()[:, None] * (b.conj().T @ green(h, z) @ a) * phase_a)


def test_degenerate_decoupled_q_is_not_dark_to_photons():
    h = np.diag([3.0, 2.0, 3.0])
    a = np.array([[1j, 0.0], [0.0, 0.0], [0.3, -0.5j]])
    b = np.array([[0.6j], [0.0], [0.7 + 0.9j]])
    z = 3.0 + 0.04j
    model = LigandResponse(h, [1])
    m, right, left, bg = model.fold(z, a, b)
    expected = b.conj().T @ a / (z - 3)
    check(m, [[z - 2]])
    assert_array_equal(right, 0)
    assert_array_equal(left, 0)
    check(bg, expected)
    check(model.response(z, a, b), expected)
    # A weak channel remains a coherent amplitude, even far below 1e-15.
    assert_allclose(
        model.response(z, a * 1e-22, b), expected * 1e-22, atol=0, rtol=1e-13
    )


def test_zero_q_dimension_preserves_supplied_order():
    h, a, b = problem()
    p = np.arange(len(h))[::-1]
    z = 0.45 + 0.31j
    model = LigandResponse(h, p)
    m, right, left, bg = model.fold(z, a, b)
    check(m, z * np.eye(len(h)) - h[np.ix_(p, p)])
    assert_array_equal(right, a[p])
    assert_array_equal(left, b[p].conj().T)
    assert_array_equal(bg, np.zeros((4, 3)))
    check(model.response(z, a, b), b.conj().T @ green(h, z) @ a)


def test_owned_h_and_live_sources(monkeypatch):
    from atomx.embedding import ligand_response

    h, a, b = problem()
    p = np.array([2, 0, 6])
    model = LigandResponse(h, p)
    old = h.copy()
    h[:] = 0
    p[:] = 0
    assert_array_equal(model.retained, [2, 0, 6])
    with pytest.raises(ValueError):
        model.retained.setflags(write=True)
    with pytest.raises(FrozenInstanceError):
        model.max_bytes = 1
    monkeypatch.setattr(
        ligand_response.linalg,
        "eigh",
        lambda *args, **kw: pytest.fail("must reuse the Q eigensystem"),
    )
    z = 0.71 + 0.21j
    saved = model.fold(z, a, b)
    originals = [x.copy() for x in saved]
    for point in (z, z, -z.conjugate()):
        a[:, 2] *= 1j
        b[0] *= -1
        aa, bb = a.copy(), b.copy()
        check(model.response(point, a, b), b.conj().T @ green(old, point) @ a)
        assert_array_equal(a, aa)
        assert_array_equal(b, bb)
        for x, original in zip(saved, originals, strict=True):
            assert_array_equal(x, original)


@pytest.mark.parametrize(
    "indices", [[], [0, 0], [-1], [7], [True], [False, 2], [1.0], [[2]], 2]
)
def test_invalid_partition(indices):
    with pytest.raises(ValueError, match="retained"):
        LigandResponse(problem()[0], indices)


def test_invalid_model_sources_and_frequencies():
    h, a, b = problem()
    changed = h.copy()
    changed[0, 2] += 0.01j
    for bad in (changed, h.astype(object), h[:, :-1], np.empty((0, 0)), [[np.nan]]):
        with pytest.raises(ValueError):
            LigandResponse(bad, [0])
    model = LigandResponse(h, [0])
    for z in (True, 1.0, 1 + 0j, -1j, np.nan + 1j, 1 + np.inf * 1j, [1j]):
        with pytest.raises(ValueError, match="positive imaginary"):
            model.fold(z, a, b)
    for invalid in (a[:, 0], a[1:], a[:, :0], a.astype(object), a * np.nan):
        with pytest.raises(ValueError):
            model.fold(1j, invalid, b)
        with pytest.raises(ValueError):
            model.response(1j, b, invalid)


def test_budget_before_preparation_or_channel_allocation(monkeypatch):
    from atomx.embedding import ligand_response

    h, a, b = problem()
    model = LigandResponse(h, [0], max_bytes=1 << 16)
    for invalid in (0, -1, True, 2.5):
        with pytest.raises(ValueError, match="budget"):
            LigandResponse(h, [0], max_bytes=invalid)
    monkeypatch.setattr(
        ligand_response.linalg,
        "eigh",
        lambda *args, **kw: pytest.fail("must reject before eigh"),
    )
    with pytest.raises(MemoryError, match="estimate"):
        LigandResponse(h, [0], max_bytes=1)
    wide = np.broadcast_to(b[:, :1], (len(h), 10000))
    with pytest.raises(MemoryError, match="estimate"):
        model.response(1j, a, wide)


def test_near_auxiliary_pole_does_not_silently_return_a_corrupted_wave():
    h = np.array([[2.0, 0.3], [0.3, 3.0]])
    d = np.array([[0.1], [0.7]])
    z = 3 + 1e-12j
    assert (d.T @ green(h, z) @ d)[0, 0].imag < 0
    with pytest.raises(ArithmeticError, match="residual"):
        LigandResponse(h, [0]).response(z, d, d)


def test_reciprocity_requires_reversing_complex_phases_at_fixed_retarded_z():
    h, a, b = problem()
    p = [1, 4, 2]
    z = 0.95 + 0.24j
    model = LigandResponse(h, p)
    forward = model.response(z, a, b)
    exchanged = model.response(z, b, a)
    # Transpose the original resolvent equation. Reversing all matrix
    # phases keeps the retarded frequency. A plain exchange is insufficient.
    reversed_phase = LigandResponse(h.conj(), p).response(z, b.conj(), a.conj())
    check(forward, reversed_phase.T)
    assert np.linalg.norm(forward - exchanged.T) > 1e-2
    assert np.linalg.norm(forward - exchanged.conj().T) > 1e-2
    check(forward, (a.conj().T @ green(h, z.conjugate()) @ b).conj().T)


def test_empty_q_sources_still_retain_dynamic_self_energy():
    h, a, b = problem()
    p = [3, 6]
    q = [0, 1, 2, 4, 5]
    z = 0.8 + 0.2j
    a[q], b[q] = 0.0, 0.0
    model = LigandResponse(h, p)
    _, right, left, bg = model.fold(z, a, b)
    assert_array_equal(right, a[p])
    assert_array_equal(left, b[p].conj().T)
    assert_array_equal(bg, 0.0)
    response = model.response(z, a, b)
    check(response, b.conj().T @ green(h, z) @ a)
    assert np.linalg.norm(response - left @ green(h[np.ix_(p, p)], z) @ right) > 0.1
