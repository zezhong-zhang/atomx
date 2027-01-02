"""Independent plane-wave and resolvent controls for a shared L-edge cluster."""

import dataclasses

import numpy as np
import pytest
from scipy.special import spherical_jn

from atomx.angular.spinor_harmonics import _Y
from atomx.embedding import charge_transfer_multiplet as ct
from atomx.embedding import l23_loss as loss


@pytest.fixture(scope="module")
def parent():
    h = ct.cubic_crystal_field(1.1).astype(complex)
    h[0, 1] = 0.25 - 0.04j
    h[1, 0] = h[0, 1].conjugate()
    args = dict(h_d=h, F0dd=0, F2dd=10, F4dd=5.5, zeta_d=0.1, spin_field=0.03)
    initial = ct.BlockParameters(**args)
    final = ct.BlockParameters(
        **args, zeta_p=10.5, pd={"F0pd": 0, "F2pd": 6, "G1pd": 5, "G3pd": 3}
    )
    return ct.prepare_l23(
        8, initial, final, temperature_K=450, n_ground=45, boltzmann_cut=0.0001
    )


def plane_wave(parent, q):
    """Direct angular integral of exp(i q.r) on a unit sphere, then determinant action."""
    mu, w = np.polynomial.legendre.leggauss(30)
    theta = np.arccos(mu)[:, None]
    phi = 2 * np.pi * np.arange(64)[None, :] / 64
    phase = np.exp(
        1j
        * (
            np.sin(theta) * (q[0] * np.cos(phi) + q[1] * np.sin(phi))
            + q[2] * mu[:, None]
        )
    )
    # Build spinless bra and ket functions in the CT convention.
    bra = ct.cubic_to_spherical_5() @ np.array(
        [_Y(2, m, theta, phi).ravel() for m in range(-2, 3)]
    )
    ket = np.array([_Y(1, m, theta, phi).ravel() for m in range(-1, 2)])
    integral = (bra.conj() * (phase * w[:, None] * 2 * np.pi / 64).ravel()) @ ket.T
    # Count occupied bits explicitly and build a dense determinant operator.
    mat = np.zeros(parent.dims[::-1], complex)
    rows = {mask: i for i, mask in enumerate(parent._st_f)}
    for j, mask in enumerate(parent._st_i):
        for d in range(10):
            if mask & (1 << d):
                continue
            for p in range(3):
                core = 20 + p + 3 * (d % 2)
                sign = (-1) ** (
                    (mask >> (d + 1)) & ((1 << (core - d - 1)) - 1)
                ).bit_count()
                i = rows[(mask ^ (1 << core)) | (1 << d)]
                mat[i, j] = sign * integral[d // 2, p]
    return mat @ parent._Vi[:, : len(parent.ground_weights)]


def channel(parent, **overrides):
    q = np.array([1.3, -0.8, 1.6])
    a, b = spherical_jn([1, 3], np.linalg.norm(q))
    options = dict(q_bohr_inv=q, radial_l1=a, radial_l3=b, core_offset_eV=60.0)
    return loss.prepare_loss(parent, **(options | overrides))


def test_direct_plane_wave_signed_sources_and_interference(parent):
    p = channel(parent)
    q = p.q_bohr_inv
    ref = plane_wave(parent, q)
    np.testing.assert_allclose(
        loss._density_columns(parent, q, p.radial_l1, p.radial_l3),
        ref,
        atol=2e-15,
        rtol=1e-13,
    )
    np.testing.assert_allclose(
        loss._density_columns(parent, -q, p.radial_l1, p.radial_l3),
        -ref,
        atol=2e-15,
        rtol=1e-13,
    )
    d, w = p.eels_sticks()
    _, dip = channel(parent, radial_l3=0).eels_sticks()
    _, octupole = channel(parent, radial_l1=0).eels_sticks()
    assert np.max(abs(w - dip - octupole)) > 1e-3
    _, reverse = channel(parent, radial_l3=-p.radial_l3).eels_sticks()
    np.testing.assert_allclose(w + reverse, 2 * (dip + octupole), atol=1e-15)
    np.testing.assert_allclose(
        w.sum(), np.vdot(parent.ground_weights, np.linalg.norm(ref, axis=0) ** 2)
    )
    assert d.shape == w.shape == (parent.dims[1] * 3,)


def test_two_retarded_branches_against_full_thermal_inverse(parent):
    p = channel(parent)
    d, w = p.eels_sticks()
    j = np.argmax(w)
    omega = np.array([-d[j], 0.0, d[j], d[j] + 1.0, d.max() + 5.0])
    chi, screened = p.response(omega, eta_eV=0.13, bare_eV=2.5)
    src = plane_wave(parent, p.q_bohr_inv)
    h = parent._Hf.toarray()
    ident = np.eye(len(h))
    result = np.zeros(omega.size, complex)
    for g, weight in enumerate(parent.ground_weights):
        gap = h + (60 - parent.ground_energies_eV[g]) * ident
        for i, z in enumerate(omega + 0.13j):
            x = np.linalg.solve(z * ident - gap, src[:, g])
            y = np.linalg.solve(z * ident + gap, src[:, g])
            result[i] += weight * np.vdot(src[:, g], x - y)
    np.testing.assert_allclose(chi, result, atol=5e-13, rtol=1e-11)
    np.testing.assert_allclose(screened, 2.5 + 2.5**2 * result, atol=5e-12, rtol=1e-11)
    np.testing.assert_allclose(chi[0], chi[2].conj())
    assert chi[1].real < 0 and chi[1].imag == 0
    assert np.all(chi[2:].imag < 0)
    assert np.all(screened[2:].imag < 0)
    x, _ = p.response([1e8], eta_eV=0.13, bare_eV=0.0)
    np.testing.assert_allclose(x[0] * (1e8 + 0.13j) ** 2, 2 * (d @ w), rtol=1e-11)


def test_dipole_limit_matches_parent_absorption_and_reuses_snapshot(parent):
    e, u = parent._core_eigenpairs
    omega = np.linspace(e.min() - parent._Ei[0] - 1, e.max() - parent._Ei[0] + 1, 67)
    # Exact thermal XAS on the supplied Hamiltonian.  A continued
    # fraction of order 60 on this complex d8 case differs from this
    # inverse by 2.56e-8, larger than the finite-q correction itself.
    h = parent._Hf.toarray()
    ident = np.eye(len(h))
    direct = np.zeros_like(omega)
    for g, weight in enumerate(parent.ground_weights):
        src = np.array(parent._incoming[g]).T
        for j, z in enumerate(omega + parent.ground_energies_eV[g] + 0.2j):
            direct[j] -= (
                weight * np.vdot(src, np.linalg.solve(z * ident - h, src)).imag / np.pi
            )
    value = np.zeros_like(omega)
    q = 1e-5
    for direction in np.eye(3):
        p = channel(
            parent,
            q_bohr_inv=q * direction,
            radial_l1=spherical_jn(1, q),
            radial_l3=spherical_jn(3, q),
        )
        d, w = p.eels_sticks()
        value += (0.2 / np.pi / ((omega[:, None] + 60 - d) ** 2 + 0.2**2)) @ (w / q**2)
    assert p.parent._core_eigenpairs[1] is u
    np.testing.assert_allclose(value, direct, atol=1e-12, rtol=1e-9)


def test_immutable_q_and_blocked_response(parent):
    q = np.array([1.3, -0.8, 1.6])
    p = channel(parent, q_bohr_inv=q, max_bytes=1_000_000)
    q[:] = 0.0
    np.testing.assert_array_equal(p.q_bohr_inv, [1.3, -0.8, 1.6])
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.radial_l1 = 1
    for a in (p.q_bohr_inv, *p.eels_sticks()):
        with pytest.raises(ValueError):
            a.flags.writeable = True
    # Exercise both pole and frequency slicing with a residual budget
    # smaller than the number of poles for a single frequency.
    axis = np.linspace(0, 80, 7700)
    got = p.response(axis, eta_eV=0.02, bare_eV=3)
    full = channel(parent).response(axis, eta_eV=0.02, bare_eV=3)
    np.testing.assert_allclose(got, full, rtol=5e-14, atol=5e-14)
    with pytest.raises(MemoryError):
        p.response(np.arange(10000), eta_eV=0.1, bare_eV=0)
    with pytest.raises(MemoryError):
        channel(parent, max_bytes=128)


@pytest.mark.parametrize(
    "invalid",
    [
        dict(q_bohr_inv=[0.0, 0.0, 0.0]),
        dict(q_bohr_inv=[1, 2]),
        dict(q_bohr_inv=[0, 1, np.nan]),
        dict(core_offset_eV=-1000),
        dict(core_offset_eV=np.inf),
        dict(radial_l1=[1]),
        dict(radial_l3=1j),
        dict(max_bytes=False),
    ],
)
def test_bad_projection_inputs(parent, invalid):
    with pytest.raises(ValueError):
        channel(parent, **invalid)


@pytest.mark.parametrize(
    "axis,eta,v",
    [
        ([], 0.1, 2),
        ([np.inf], 0.1, 2),
        ([1j], 0.1, 2),
        ([0], 0, 2),
        ([0], np.nan, 2),
        ([0], 0.1, -1),
        ([0], 0.1, 1j),
    ],
)
def test_bad_response_inputs(parent, axis, eta, v):
    p = channel(parent)
    with pytest.raises(ValueError):
        p.response(axis, eta_eV=eta, bare_eV=v)
