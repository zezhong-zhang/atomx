"""Gate the resident action against dense time orders and PySCF's DF J/K."""

import numpy as np
import pytest

from atomx.numerics.df_response import ResidentResponse
from docs.branch_physics import ce_light, ce_modes


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    torch = pytest.importorskip("torch")
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return request.param


def _frame():
    # Real D2 drives, a rotated two-site bath, and a last partial DF block.
    rng = np.random.default_rng(1701)
    n, m = 4, 8
    labels = np.arange(n + m) % 4
    irrep = labels[:, None] ^ labels

    def factors(indices, scale):
        a = rng.normal(size=(len(indices), n + m, n + m)) * scale
        return (a + a.swapaxes(1, 2)) * (irrep == indices[:, None, None])

    b = factors(np.arange(13) % 4, 0.02)
    d = factors(np.arange(1, 4), 0.15)
    axes = ce_modes._AXES
    f = factors(np.tile(np.arange(1, 4), 2), 0.03)
    f = (np.kron(np.eye(2), axes.T) @ f.reshape(6, -1)).reshape(f.shape)
    active = np.linalg.qr(rng.normal(size=(m, 5)))[0].T
    return dict(
        oo=b[:, :n, :n],
        ov=b[:, :n, n:],
        vv=b[:, n:, n:],
        cell=np.array(22.7),
        gaps=rng.uniform(0.8, 1.1, size=(n, m)),
        active=active,
        bare=active @ d[:, n:, n:] @ active.T,
        dipole=d[:, :n, n:],
        hessian=np.kron(np.array([[1.2, 0.02], [0.02, 1.3]]), np.eye(3)),
        fo=f[:, :n, n:],
        ft=active @ f[:, n:, n:] @ active.T,
    )


def _solve(data, w, axis, inv_mass):
    """Independent full X/Y pencil, no symmetry restriction or z/m elimination."""
    gap = data["gaps"]
    n, m = gap.shape
    size = gap.size
    ov = data["ov"]
    j = np.einsum("pia,pjb->iajb", ov, ov).reshape(size, size)
    k = np.einsum("pij,pab->iajb", data["oo"], data["vv"]).reshape(size, size)
    ell = np.einsum("pib,pja->iajb", ov, ov).reshape(size, size)
    a = np.diag(gap.ravel()) + 2 * j - k
    b = 2 * j - ell
    f = data["fo"].reshape(6, -1)
    u = np.tile(ce_modes._AXES[axis], 2)
    d = data["dipole"][axis].ravel()
    result = []
    for freq in w:
        v = freq * np.eye(size)
        bath = data["hessian"] - np.eye(6) * freq**2 / inv_mass
        lhs = np.block([[a - v, b, -f.T], [b, a + v, -f.T], [-2 * f, -2 * f, bath]])
        sol = np.linalg.solve(lhs, -np.r_[d, d, u])
        x, y = sol[:-6].reshape(2, n, m)
        result.append(((x + y) / 2, (x - y) / 2, sol[-6:], -np.linalg.solve(bath, u)))
    return [np.stack(column) for column in zip(*result, strict=True)]


def test_all_shifts_and_signed_terms(device):
    import torch

    data = _frame()
    mass = ce_light.inverse_mass(float(data["cell"]))
    w = np.r_[0.0, -0.18, 0.18, np.linspace(0.04, 0.17, 12)]
    factors = {
        key: torch.tensor(data[key], device=device).contiguous()
        for key in ("oo", "ov", "vv")
    }
    r = ResidentResponse(
        {**data, **factors}, axes=ce_modes._AXES, inv_mass=mass, device=device
    )
    assert all(getattr(r, k).data_ptr() == v.data_ptr() for k, v in factors.items())
    for axis in range(3):
        args = _solve(data, w, axis, mass)
        terms, checks = r.check(axis, w, *args)
        assert terms.shape == (15, 5, 5, 5) and len(checks) == 15
        for i, freq in enumerate(w):
            expected, report = ce_light.check(data, axis, freq, *(x[i] for x in args))
            np.testing.assert_allclose(terms[i], expected, rtol=0, atol=1e-11)
            for key, value in report.items():
                np.testing.assert_allclose(checks[i][key], value, rtol=0, atol=1e-11)
        np.testing.assert_allclose(terms[1], terms[2].swapaxes(-1, -2), atol=1e-12)
        assert checks[1]["exchange_skew"] > 1e-6
    # Inject an error even in an optically dark sector and the final shift.
    for value in args:
        old = value[-1].flat[0]
        value[-1].flat[0] += 1e-5
        with pytest.raises(ArithmeticError, match="residual"):
            r.check(2, w, *args)
        value[-1].flat[0] = old


def test_independent_nonsymmetric_pyscf_action(device):
    pytest.importorskip("pyscf")
    from pyscf import gto, lib, scf

    with lib.with_omp_threads(1):
        mol = gto.M(atom="Li 0 0 0; H 0.1 -0.2 1.57", basis="sto-3g", verbose=0)
        mf = scf.RHF(mol).density_fit().run()
        assert mf.converged
        n = mol.nelectron // 2
        o, v = mf.mo_coeff[:, :n], mf.mo_coeff[:, n:]
        m = v.shape[1]
        b = lib.unpack_tril(np.vstack(list(mf.with_df.loop())))
        data = dict(
            oo=o.T @ b @ o,
            ov=o.T @ b @ v,
            vv=v.T @ b @ v,
            active=np.eye(m),
            gaps=mf.mo_energy[None, n:] - mf.mo_energy[:n, None],
            fo=np.zeros((3, n, m)),
            ft=np.zeros((3, m, m)),
            hessian=np.eye(3),
            bare=np.zeros((3, m, m)),
            dipole=np.zeros((3, n, m)),
        )
        r = ResidentResponse(
            data, axes=np.eye(3), inv_mass=1.0, device=device, block_size=7
        )
        z, odd = np.random.default_rng(542).normal(size=(2, 5, n, m))
        dm = v @ (z + odd).swapaxes(1, 2) @ o.T + o @ (z - odd) @ v.T
        j, k = mf.get_jk(dm=dm, hermi=0)
        f = 2 * j - k
        expected = [
            (v.T @ f @ o).swapaxes(1, 2),
            o.T @ f @ v,
            v.T @ (2 * j) @ v,
            -v.T @ k @ v,
        ]
        # Mutating the original NumPy frame must not corrupt the resident copy.
        data["ov"].fill(0)
        for actual, ref in zip(r.contract(z, odd), expected, strict=True):
            np.testing.assert_allclose(actual, ref, rtol=0, atol=1e-11)


def test_reject_bad_inputs_before_device_allocation():
    for key, bad in (("axes", np.ones((3, 3))), ("inv_mass", 0.0), ("block_size", 0)):
        opts = dict(axes=np.eye(3), inv_mass=1.0, device="cpu")
        opts[key] = bad
        with pytest.raises(ValueError):
            ResidentResponse(_frame(), **opts)


def test_reject_invalid_representation(device):
    import torch

    data = _frame()
    opts = dict(axes=ce_modes._AXES, inv_mass=1.0, device=device)
    vv = data["vv"]
    for bad in (
        vv[:-1],
        vv.astype(np.complex128),
        vv.astype(np.float32),
        vv * np.nan,
        torch.ones(vv.shape, device=device, dtype=torch.float32),
    ):
        with pytest.raises(ValueError):
            ResidentResponse(dict(data, vv=bad), **opts)
    r = ResidentResponse(data, **opts)
    z = data["dipole"]
    for bad in (z[0], z[:0], z.astype(np.complex128), np.full_like(z, np.inf)):
        with pytest.raises(ValueError):
            r.contract(bad, z)
