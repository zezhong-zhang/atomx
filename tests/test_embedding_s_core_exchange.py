"""Signed s-hole exchange in a scalar Bloch basis, before occupations."""

import numpy as np
import pytest

from atomx.embedding.s_core_exchange import SCoreExchange


def test_complex_oracle_and_unmasked_second_action():
    rng = np.random.default_rng(781)
    p = rng.normal(size=(2, 3, 13)) + 1j * rng.normal(size=(2, 3, 13))
    radial = [np.array([[2., -.3], [-.3, 1.]]), np.array([[1., .4], [.4, -.2]]),
              np.array([[4.]])]
    w = np.array([.3, .7])
    op = SCoreExchange(p, radial, w, cell_volume_bohr3=17.)
    # Direct angular sum over pairs of states, independent of the low-rank action.
    dense = np.zeros((24, 24), complex)
    for i, j in np.ndindex(dense.shape):
        if i % 4 not in (0, 3) or j % 4 not in (0, 3):
            continue
        a, b = p[i // 12, (i // 4) % 3], p[j // 12, (j // 4) % 3]
        value = np.vdot(a[:2], radial[0] @ b[:2])
        for n in (2, 4, 6):
            value += np.vdot(a[n:n+2], radial[1] @ b[n:n+2]) / 3
        value += 4 * np.vdot(a[8:], b[8:]) / 5
        dense[i, j] = value * np.sqrt(w[i // 12] * w[j // 12]) / 17
    v = rng.normal(size=(24, 7)) + 1j * rng.normal(size=(24, 7))
    original = v.copy()
    first = op.apply(v)
    np.testing.assert_allclose(first, dense @ v, atol=2e-14, rtol=2e-14)
    np.testing.assert_allclose(op.apply(first), dense @ dense @ v, atol=5e-14, rtol=5e-14)
    np.testing.assert_array_equal(v, original)
    phase = np.exp(1j * rng.normal(size=(2, 3)))
    other = SCoreExchange(p * phase[..., None], radial, w, cell_volume_bohr3=17.)
    gauge = phase.ravel().conj().repeat(4)
    np.testing.assert_allclose(other.apply(v[:, 0] * gauge), first[:, 0] * gauge, atol=2e-14)
    p.fill(0)
    radial[0].fill(0)
    np.testing.assert_allclose(op.apply(v), first)


def test_equal_spin_trace_and_signed_table():
    op = SCoreExchange([[[1j]]], [[[-3]]], [1], cell_volume_bohr3=2.)
    np.testing.assert_array_equal(op.apply([1, 2j, 3, -1]), 0.)
    np.testing.assert_array_equal(op.apply([1, 0, 0, 1]), [-3, 0, 0, -3])


@pytest.mark.parametrize("replacement", [
    {"overlaps": [[[np.nan]]]}, {"overlaps": np.ones((1, 1, 2))},
    {"radial_eV": [[[1., 2.], [3., 1.]]], "overlaps": np.ones((1, 1, 2))},
    {"radial_eV": [[[1j]]]}, {"radial_eV": [[[np.inf]]]}, {"radial_eV": []},
    {"k_weights": [.5]}, {"k_weights": [1j]}, {"cell_volume_bohr3": -1.},
    {"cell_volume_bohr3": [1.]}, {"cell_volume_bohr3": np.inf},
])
def test_invalid_carrier(replacement):
    args = dict(overlaps=[[[1]]], radial_eV=[[[1]]], k_weights=[1], cell_volume_bohr3=1.)
    with pytest.raises(ValueError):
        SCoreExchange(**{**args, **replacement})


def test_small_asymmetric_tables_do_not_define_hermitian_exchange():
    p = np.eye(2)[None]
    with pytest.raises(ValueError, match="symmetric"):
        SCoreExchange(p, [[[0., 5e-13], [0., 0.]]], [1], cell_volume_bohr3=1.)
    table = np.array([[2., 1.], [np.nextafter(1., 2.), -1.]])
    op = SCoreExchange(p, [table], [1], cell_volume_bohr3=1.)
    image = op.apply(np.eye(8))
    np.testing.assert_array_equal(image, image.conj().T)


def test_small_channel_is_not_hidden_by_large_radial_entry():
    table = np.array([[1.e12, 1.e-10], [0., -1.e12]])
    with pytest.raises(ValueError, match="symmetric"):
        SCoreExchange(np.eye(2)[None], [table], [1], cell_volume_bohr3=1.)


def test_invalid_columns_and_overflow():
    op = SCoreExchange([[[1.]]], [[[3.]]], [1], cell_volume_bohr3=1.)
    for v in (np.ones(3), np.ones((4, 0)), np.ones((4, 1, 1)), [1, np.nan, 0, 1]):
        with pytest.raises(ValueError):
            op.apply(v)
    with pytest.raises(FloatingPointError):
        op.apply([1.e308, 0., 0., 0.])
