import numpy as np
import pytest

from atomx.embedding.bloch_source import contract_bloch_source


def test_bloch_source_matches_explicit_complex_translation_sum():
    rng = np.random.default_rng(814)
    k = np.array([[0.0, 0.0, 0.0], [0.25, 0.125, -0.5], [-0.375, 0.25, 0.125]])
    translations = np.array([[0, 0, 0], [1, -2, 0], [-1, 0, 2], [2, 1, -1]])
    rows = rng.normal(size=(4, 3, 7)) + 1j * rng.normal(size=(4, 3, 7))
    coeff = rng.normal(size=(3, 7, 5)) + 1j * rng.normal(size=(3, 7, 5))

    actual = contract_bloch_source(coeff, k, translations, rows)
    expected = np.empty((3, 5, 3), complex)
    for ik in range(len(k)):
        for istate in range(coeff.shape[-1]):
            for isource in range(rows.shape[1]):
                expected[ik, istate, isource] = sum(
                    np.exp(2j * np.pi * (k[ik] @ r))
                    * (rows[ir, isource] @ coeff[ik, :, istate])
                    for ir, r in enumerate(translations)
                )

    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=2e-14)


def test_gamma_point_is_sum_of_cell_translated_rows():
    rows = np.arange(60).reshape(3, 4, 5).astype(float)
    coeff = np.arange(20).reshape(1, 5, 4).astype(float)
    actual = contract_bloch_source(coeff, np.zeros((1, 3)), np.eye(3, dtype=int), rows)
    np.testing.assert_allclose(actual[0], coeff[0].T @ rows.sum(axis=0).T)


@pytest.mark.parametrize(
    "coeff,k,translations,rows",
    [
        (np.ones((2, 4, 3)), np.zeros((1, 3)), np.zeros((1, 3), int), np.ones((1, 2, 4))),
        (np.ones((1, 4, 3)), np.zeros((1, 2)), np.zeros((1, 3), int), np.ones((1, 2, 4))),
        (np.ones((1, 4, 3)), np.zeros((1, 3)), np.array([[0, 0, 0], [0, 0, 0]]), np.ones((2, 2, 4))),
        (np.ones((1, 4, 3)), np.zeros((1, 3)), np.array([[0.0, 0.0, 0.5]]), np.ones((1, 2, 4))),
        (np.ones((1, 4, 3)), np.zeros((1, 3)), np.zeros((1, 3), int), np.ones((1, 2, 5))),
        (np.ones((1, 4, 3)), np.zeros((1, 3)), np.zeros((1, 3), int), np.full((1, 2, 4), np.nan)),
        (np.ones((1, 4, 3)), np.full((1, 3), 1.01), np.zeros((1, 3), int), np.ones((1, 2, 4))),
    ],
)
def test_rejects_ambiguous_or_nonfinite_lattice_source(coeff, k, translations, rows):
    with pytest.raises(ValueError):
        contract_bloch_source(coeff, k, translations, rows)


@pytest.mark.parametrize(
    "k, cells",
    [
        (np.full((1, 3), 0.2j), np.zeros((1, 3), int)),
        (np.zeros((1, 3)), np.full((1, 3), np.iinfo(np.int64).min)),
        (np.full((1, 3), np.iinfo(np.int64).min), np.zeros((1, 3), int)),
    ],
)
def test_rejects_nonphysical_lattice_coordinates(k, cells):
    with pytest.raises(ValueError):
        contract_bloch_source(np.ones((1, 1, 1)), k, cells, np.ones((1, 1, 1)))


def test_interference_and_bloch_ket_phase():
    cells = np.array([[0, 0, 0], [1, 0, 0]])
    k = np.array([[0., 0., 0.], [.5, 0., 0.], [-.75, 0., 0.]])
    rows = np.ones((2, 1, 1))
    ket = np.ones((3, 1, 1))
    phase = np.exp(.37j)
    amp = contract_bloch_source(phase * ket, k, cells, rows)
    np.testing.assert_allclose(amp[:, 0, 0], phase * np.array([2, 0, 1+1j]), atol=1.e-14)
    shifted = contract_bloch_source(ket, k, cells + np.array([1, 0, 0]), rows)
    np.testing.assert_allclose(phase * shifted[:, 0, 0],
                               np.exp(2j*np.pi*k[:, 0]) * amp[:, 0, 0], atol=1.e-14)
