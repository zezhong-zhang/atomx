"""Signed, orientation-sensitive checks of AO density-fitting contractions."""

import numpy as np
import pytest

from atomx.numerics.df import DFTensor
from atomx.providers.pyscf_df import from_pyscf_df


def _frozen(a):
    a = np.array(a)
    a.flags.writeable = False
    return a


@pytest.mark.parametrize("block_size", [1, 2, 8])
def test_density_fitting_full_pair_reference(block_size):
    # The off-diagonal signs, one-sided density and pure imaginary component
    # distinguish an unwanted Hermitian projection or conjugation.
    full = np.array([[[1, 2], [2, 0]], [[0, -1], [-1, 3]], [[1, 0], [0, -4]]], float)
    tensor = DFTensor(
        _frozen([[1.0, 2, 0], [0, -1, 3], [1, 0, -4]]), nao=2, basis_id="pair"
    )
    eri = np.einsum("pij,pkl->ijkl", full, full)
    dm = np.array([[1j, 2], [0, -1]])
    batch = np.stack([dm, dm.T, dm.conj(), dm.conj().T]).reshape(2, 2, 2, 2)
    for d in (dm, batch):
        j, k = tensor.jk(d, block_size=block_size)
        np.testing.assert_array_equal(j, np.einsum("ijkl,...lk->...ij", eri, d))
        np.testing.assert_array_equal(k, np.einsum("iklj,...kl->...ij", eri, d))
        assert not np.array_equal(k, k.swapaxes(-1, -2))


def test_identity_and_auxiliary_slices():
    b = _frozen(np.arange(15.0).reshape(5, 3))
    tensor = DFTensor(b, nao=2, basis_id="A")
    assert (tensor.naux, tensor.nbytes) == (5, b.nbytes)
    assert tensor.sha256 == DFTensor(b, nao=2, basis_id="A").sha256
    assert tensor.sha256 != DFTensor(b, nao=2, basis_id="B").sha256
    assert tensor.sha256 != DFTensor(_frozen(-b), nao=2, basis_id="A").sha256
    blocks = list(tensor.blocks(2))
    assert [s for s, _ in blocks] == [slice(0, 2), slice(2, 4), slice(4, 5)]
    for sl, data in blocks:
        assert np.shares_memory(b, data) and not data.flags.writeable
        np.testing.assert_array_equal(data, b[sl])
    with pytest.raises(ValueError):
        tensor.packed.flags.writeable = True
    for size in (0, False, 1.5):
        with pytest.raises(ValueError, match="block_size"):
            list(tensor.blocks(size))


def test_reject_invalid_factors_and_densities():
    b = np.ones((2, 3))
    view = b.view()
    view.flags.writeable = False
    for invalid in (
        b,
        view,
        _frozen(b.astype(complex)),
        _frozen(b.astype("f")),
        _frozen(b[:, :2]),
        _frozen(b)[:, ::-1],
        _frozen(b * np.nan),
    ):
        with pytest.raises(ValueError):
            DFTensor(invalid, nao=2, basis_id="pair")
    with pytest.raises(ValueError, match="basis"):
        DFTensor(_frozen(b), nao=2, basis_id=" ")
    tensor = DFTensor(_frozen(b), nao=2, basis_id="pair")
    for dm in (b, np.eye(2, dtype="f"), np.full((2, 2), np.inf), np.empty((0, 2, 2))):
        with pytest.raises(ValueError, match="density"):
            tensor.jk(dm)


def _pyscf_fit(distance=0.7):
    pyscf = pytest.importorskip("pyscf")
    mol = pyscf.gto.M(atom=f"H 0 0 0; H 0 0 {distance}", basis="cc-pvdz", verbose=0)
    return pyscf.scf.RHF(mol).density_fit().with_df.build()


def test_pyscf_public_loop_and_oriented_jk():
    fit = _pyscf_fit()
    copied = from_pyscf_df(fit, max_bytes=2**22, copy=True)
    # Mirror the frozen in-core CeO16 owner, outside the public adapter.
    fit._cderi.flags.writeable = False
    borrowed = from_pyscf_df(fit, max_bytes=copied.nbytes)
    assert borrowed.sha256 == copied.sha256
    assert np.shares_memory(fit._cderi, borrowed.packed)
    assert not np.shares_memory(fit._cderi, copied.packed)
    rng = np.random.default_rng(210)
    x, y = rng.normal(size=(2, 3, borrowed.nao, borrowed.nao))
    for dm in (x, x + 1j * y):
        j0, k0 = fit.get_jk(dm, hermi=0)
        for size in (1, 7, 100):
            j, k = borrowed.jk(dm, block_size=size)
            np.testing.assert_allclose(j, j0, atol=1e-12, rtol=0)
            np.testing.assert_allclose(k, k0, atol=1e-12, rtol=0)


def test_pyscf_geometry_identity_and_admission():
    fit = _pyscf_fit()
    with pytest.raises(MemoryError, match="exceed"):
        from_pyscf_df(fit, max_bytes=1, copy=True)
    with pytest.raises(ValueError, match="copy=True"):
        from_pyscf_df(fit, max_bytes=2**22)
    with fit.mol.with_range_coulomb(0.2), pytest.raises(ValueError, match="Coulomb"):
        from_pyscf_df(fit, max_bytes=2**22)
    factors = from_pyscf_df(fit, max_bytes=2**22, copy=True)
    other = _pyscf_fit(0.701)
    assert factors.basis_id != from_pyscf_df(other, max_bytes=2**22, copy=True).basis_id
    fit.mol = other.mol
    with pytest.raises(ValueError, match="centers"):
        from_pyscf_df(fit, max_bytes=2**22, copy=True)
    with pytest.raises(TypeError, match="scalar"):
        from_pyscf_df(object(), max_bytes=1)
