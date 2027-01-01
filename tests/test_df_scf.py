"""D2 resident RHF exchange against PySCF in two different molecular metrics."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from atomx.numerics.df import DFTensor
from atomx.numerics.df_scf import ScalarDF
from docs.branch_physics import ce_batch_gpu, ce_ground


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    torch = pytest.importorskip("torch")
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return request.param


def _trial(x, counts, device, pool):
    from pyscf import gto

    mol = gto.M(atom=[("O", [x, 0, 0]), ("O", [-x, 0, 0])], basis="cc-pvdz", verbose=0)
    ref = ce_ground._reference(mol)
    ref.with_df.build()
    ref.with_df._cderi.flags.writeable = False
    frame = ce_ground._basis(mol)
    op = ce_batch_gpu.Factors(ref, frame, pool, device=device)
    rng = np.random.default_rng(72)
    occupied = []
    for sl, count in zip(op.parts, counts, strict=True):
        c = frame[0][:, sl]
        u = np.linalg.qr(rng.normal(size=(c.shape[1], count)))[0]
        occupied.append(c @ u)
    c = np.column_stack(occupied)
    dm = 2 * c @ c.T
    j, k = ref.get_jk(dm=dm)
    return op, dm, j - k * 0.5


def test_distinct_displacements_and_independent_convergence(device):
    pytest.importorskip("pyscf")
    from pyscf import lib

    with lib.with_omp_threads(1), ThreadPoolExecutor(2) as pool:
        ops, dm, direct = zip(
            _trial(0.6, [3, 2, 3, 0], device, pool),
            _trial(0.64, [2, 2, 2, 2], device, pool),
            strict=True,
        )
        assert ops[0].basis_id != ops[1].basis_id
        assert all(op.report["df_forbidden"] < 1e-8 for op in ops)
        if device == "cuda":
            assert ops[0].stream != ops[1].stream
        # Caller can re-order the remaining states or retire a converged one.
        for order in ([0, 1], [1, 0], [1]):
            f = pool.submit(
                ScalarDF.batch, [ops[i] for i in order], [dm[i] for i in order], 16
            )
            for v, i in zip(f.result(), order, strict=True):
                np.testing.assert_allclose(v, direct[i], rtol=0, atol=1e-10)
        np.testing.assert_allclose(
            ops[0].scalar(dm[0], 16), direct[0], rtol=0, atol=1e-10
        )
        with pytest.raises(ValueError, match="count"):
            ScalarDF.batch(ops, dm, 14)
        with pytest.raises(ValueError, match="idempotent"):
            ScalarDF.batch(ops, dm[::-1], 16)
        with pytest.raises(ValueError):
            ScalarDF.batch(ops, dm[:1], 16)
        for invalid in (dm[0] * 0.9, dm[0].astype(complex), dm[0].astype(np.float32)):
            with pytest.raises(ValueError):
                ops[0].scalar(invalid, 16)
        mix = ops[0].c[:, :8].copy()
        mix[:, 0] += ops[0].c[:, -1]
        with pytest.raises(ValueError, match="D2"):
            ops[0].scalar(2 * mix @ mix.T, 16)


def test_refuse_nonorthogonal_or_wrong_symmetry_assignment(device):
    data = np.zeros((4, 10))
    data[1, 0] = 1
    data.flags.writeable = False
    factors = DFTensor(data, nao=4, basis_id="four synthetic sectors")
    frame = np.eye(4), np.eye(4), np.arange(4)
    with pytest.raises(ArithmeticError, match="D2 leakage"):
        ScalarDF(factors, frame, np.eye(4), frame[2], device=device, block=1)
    with pytest.raises(ValueError, match="nonorthogonal"):
        ScalarDF(factors, frame, np.ones((4, 4)), frame[2], device=device)
