"""Check stationary-shell reuse, distinct whitening and SCF rendezvous."""

from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from types import SimpleNamespace

import numpy as np
import pytest

from docs.branch_physics import ce_pack as pack


def _water(v=0.1, *, fixed=0.6, basis="cc-pvdz", auxbasis="weigend"):
    pytest.importorskip("pyscf")
    from pyscf import df, gto

    m = gto.M(atom=f"O 0 0 0; H 0.2 1 {v}; H -1 -0.3 {fixed}", basis=basis, verbose=0)
    return m, df.addons.make_auxmol(m, auxbasis)


def test_both_integral_permutations_and_no_recomputed_block(monkeypatch):
    mol, aux = _water()
    from pyscf import df

    fixed = [0, 2]
    cache = pack.Fixed(mol, aux, fixed)
    original = cache.raw.copy()
    assert not cache.raw.flags.writeable
    i = sum(mol.bas_atom(k) in fixed for k in range(mol.nbas))
    p = sum(aux.bas_atom(k) in fixed for k in range(aux.nbas))
    kernel = pack._block
    visited = []

    def record(m, a, lo, hi, start, end):
        # No integral of three stationary shells may be evaluated again.
        assert lo >= i or start >= p
        visited.append((lo, hi, start, end))
        return kernel(m, a, lo, hi, start, end)

    monkeypatch.setattr(pack, "_block", record)
    for v in (0.1, 0.12):
        m, a = _water(v)
        raw, index, pair = cache.assemble(m, a)
        assert np.any(index != np.arange(len(index)))
        assert np.any(pair != np.arange(len(pair)))
        np.testing.assert_array_equal(
            raw[: len(original), : original.shape[1]], original
        )
        ref = df.incore.aux_e2(m, a, aosym="s2ij").T
        np.testing.assert_allclose(raw[index][:, pair], ref, rtol=0, atol=1e-12)
    assert (0, i, p, aux.nbas) in visited
    assert any(lo == i and start == 0 for lo, _, start, _ in visited)
    np.testing.assert_array_equal(cache.raw, original)


def test_multiple_moving_shell_panels_cover_every_packed_ao_pair():
    pytest.importorskip("pyscf")
    from pyscf import df, gto

    # Five moving H centres span 15 cc-pVDZ shells, including a final
    # partial panel. The one stationary H is interior in both orderings.
    m = gto.M(atom=[("H", (i, 0, 0)) for i in range(6)], basis="cc-pvdz", verbose=0)
    a = df.addons.make_auxmol(m, "weigend")
    raw, index, pair = pack.Fixed(m, a, [3]).assemble(m, a)
    ref = df.incore.aux_e2(m, a, aosym="s2ij").T
    np.testing.assert_allclose(raw[index][:, pair], ref, rtol=0, atol=1e-12)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_whitening_per_geometry_and_metric(device):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    inputs = [_water(v) for v in (0.1, 0.12)]
    from pyscf import df, lib

    cache = pack.Fixed(*inputs[0], [0, 2])
    lock = Lock()
    with lib.with_omp_threads(1), ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(cache.whiten, m, a, lock, device=device) for m, a in inputs]
        frozen = []
        for job, (m, a) in zip(jobs, inputs, strict=True):
            b = job.result()
            assert (
                b.dtype == np.float64 and b.flags.c_contiguous and not b.flags.writeable
            )
            ref = df.incore.cholesky_eri(m, auxmol=a)
            np.testing.assert_allclose(b, ref, atol=1e-11, rtol=0)
            raw = df.incore.aux_e2(m, a, aosym="s2ij").T
            l = np.linalg.cholesky(a.intor("int2c2e", hermi=1))
            np.testing.assert_allclose(l @ b, raw, rtol=0, atol=1e-11)
            # Atom 2 is fixed but follows the moving H in the original
            # auxiliary order. Its whitened block must respond to the motion.
            _, index, pair = cache.assemble(m, a)
            stationary = np.ix_(index < cache.raw.shape[0], pair < cache.raw.shape[1])
            np.testing.assert_allclose(raw[stationary], cache.raw, rtol=0, atol=1e-12)
            frozen.append(b[stationary])
        assert np.max(abs(frozen[0] - frozen[1])) > 1e-8


def test_reject_changed_shells_and_mismatched_geometry():
    m, a = _water()
    for fixed in ([], [0, 1, 2], [0, 3]):
        with pytest.raises(ValueError, match="fixed and moving"):
            pack.Fixed(m, a, fixed)
    cache = pack.Fixed(m, a, [0, 2])
    from pyscf import gto

    # Perturb an exponent while preserving AO and shell counts.
    hydrogen = gto.basis.load("cc-pvdz", "H")
    hydrogen[0][1][0] *= 1.01
    for changes in (
        {"fixed": 0.63},
        {"basis": {"H": hydrogen, "O": "cc-pvdz"}},
        {"basis": {"H": "sto-3g", "O": "cc-pvdz"}},
        {"auxbasis": "def2-universal-jkfit"},
    ):
        with pytest.raises(ValueError, match="stationary geometry or basis"):
            cache.assemble(*_water(**changes))
    with pytest.raises(ValueError, match="auxiliary geometry"):
        cache.assemble(m, _water(0.12)[1])
    with m.with_range_coulomb(0.2), pytest.raises(ValueError, match="full Coulomb"):
        cache.assemble(m, a)
    m.cart = True
    with pytest.raises(ValueError, match="spherical"):
        cache.assemble(m, a)


def _ops():
    return [
        SimpleNamespace(
            i=i, c=object(), off=object(), parts=object(), sc=object(), pool=object()
        )
        for i in range(5)
    ]


def test_uneven_rounds_keep_operator_and_history_order():
    ops = _ops()
    counts = [2, 0, 4, 1, 3]
    calls = []

    def action(i, request):
        for attr in ("c", "sc", "off", "parts", "pool"):
            assert getattr(request, attr) is getattr(ops[i], attr)
        state = i
        for _ in range(counts[i]):
            state = request.scalar(state, 186)
        return state

    def evaluate(items, densities, ne):
        assert ne == 186
        calls.append([op.i for op in items])
        return [10 * d + op.i for op, d in zip(items, densities, strict=True)]

    values, widths = pack.joint(ops, action, batch=evaluate)
    assert widths == [4, 3, 2, 1]
    assert calls == [[0, 2, 3, 4], [0, 2, 4], [2, 4], [2]]
    assert values == [0, 1, 22222, 33, 4444]


@pytest.mark.parametrize("failure", ["solver", "worker", "mixed", "short"])
def test_rendezvous_drains_workers_on_error(failure):
    closed = []

    def action(i, request):
        try:
            if failure == "worker" and i == 2:
                raise ArithmeticError("worker")
            return request.scalar(i, 26 if failure == "mixed" and i == 1 else 186)
        finally:
            closed.append(i)

    def evaluate(items, densities, ne):
        if failure == "solver":
            raise ArithmeticError("solver")
        if failure == "short":
            return list(densities[:-1])
        return list(densities)

    if failure in ("mixed", "short"):
        msg = "mixed SCF stages" if failure == "mixed" else "incomplete SCF batch"
        with pytest.raises(ValueError, match=msg):
            pack.joint(_ops(), action, batch=evaluate)
    else:
        with pytest.raises(ArithmeticError, match=failure):
            pack.joint(_ops(), action, batch=evaluate)
    assert sorted(closed) == list(range(5))
