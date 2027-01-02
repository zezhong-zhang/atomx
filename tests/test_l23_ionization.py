"""Ionized XPS/XES, exact multiplets, and a determinant-space reference."""

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

from atomx.embedding import charge_transfer_multiplet as ct
from atomx.embedding import l23_ionization as ion


def block():
    return ct.BlockParameters(np.zeros((5, 5)), 0.0, 0.0, 0.0, 0.0, eps_p=-20.0)


@pytest.fixture(scope="module")
def parent():
    a = replace(block(), h_d=np.diag(np.arange(5)), spin_field=0.02)
    return ct.prepare_l23(
        1, a, block(), temperature_K=300.0, n_ground=10, boltzmann_cut=0.0
    )


def test_exact_thermal_strength_and_ionic_energy_sign(parent):
    snapshot = ion.prepare_ionization(parent, 1, block())
    gaps, weights = snapshot.xps_sticks()
    assert gaps.size == 10 * 60
    assert weights.sum() == pytest.approx(6.0)
    np.testing.assert_allclose(
        weights.reshape(10, 60).sum(axis=1),
        6 * parent.ground_weights,
        rtol=2e-14,
        atol=0,
    )
    np.testing.assert_allclose(
        gaps.reshape(10, 60),
        np.repeat((-100.0 - parent.ground_energies_eV)[:, None], 60, axis=1),
    )
    out, rate = snapshot.xes_sticks(block())
    # Uniform incoherent 2p hole, one d electron. The angular sum over
    # p<-d dipoles is l/(2l+1) = 2/5 for each 3d spin-orbital.
    np.testing.assert_allclose(out, [20.0])
    np.testing.assert_allclose(rate, [2.0 / (5 * 6)])
    other, _ = snapshot.xes_sticks(replace(block(), eps_p=-21.0))
    np.testing.assert_allclose(other, [26.0])


def test_coherent_degenerate_subspace_survives_unitary_rotation(parent, monkeypatch):
    ref = ion.prepare_ionization(parent, 1, block())
    n = len(ref.hole_eV)
    rng = np.random.default_rng(10)
    rot, _ = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
    orig = ion._solve
    calls = []

    def rotated(states, params):
        calls.append(len(states))
        e, v = orig(states, params)
        return e, v @ rot if len(e) == n else v

    monkeypatch.setattr(ion, "_solve", rotated)
    snapshot = ion.prepare_ionization(parent, 1, block())
    # Two distinct probes share one ionic diagonalization.
    _, weights = snapshot.xps_sticks()
    out, rate = snapshot.xes_sticks(block())
    assert calls == [60, 1]
    np.testing.assert_allclose(
        weights.reshape(10, 60).sum(axis=1),
        6 * parent.ground_weights,
        rtol=3e-14,
        atol=0,
    )
    np.testing.assert_allclose(out, [20.0])
    np.testing.assert_allclose(rate, [2.0 / (5 * 6)])
    # Dephasing inside this multiplet would give a basis-dependent answer.
    st = ct.ras_states(0, 6, 0, False)
    decay = [
        sum(
            abs(ct.apply_dipole_dagger(v, ref._states, st, q)[0]) ** 2
            for q in (-1, 0, 1)
        )
        for v in snapshot._vectors.T
    ]
    diagonal = weights.reshape(10, 60).sum(axis=0) @ decay / 6
    assert abs(rate[0] - diagonal) > 1e-4


def test_detached_ion_two_probes_match_direct_determinants():
    rng = np.random.default_rng(2718)
    x = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
    a = replace(
        block(),
        h_d=0.02 * (x + x.conj().T),
        zeta_d=0.16,
        spin_field=0.23,
        F2dd=5.0,
        F4dd=2.0,
    )
    b = replace(a, zeta_p=1.4, pd=dict(F0pd=0.2, F2pd=0.9, G1pd=0.7, G3pd=0.5))
    p = ct.prepare_l23(9, a, b, n_ground=10, temperature_K=800.0, boltzmann_cut=0.0)
    snapshot = ion.prepare_ionization(p, 9, b)
    x, w = snapshot.xps_sticks()
    y, r = snapshot.xes_sticks(a)

    # Build both charged Hamiltonians independently, using scalar ladder ops
    # rather than the fast bitset builder. Spin/SOC/field lift all degeneracies.
    core = ct.ras_states(8, 5, 0, False)
    final = ct.ras_states(8, 6, 0, False)
    eh, vh = np.linalg.eigh(ct.build_block(core, b, fast=False).toarray())
    ef, vf = np.linalg.eigh(ct.build_block(final, a, fast=False).toarray())
    assert len(eh) == 60 and len(ef) == 45 and min(np.diff(eh)) > 1e-8
    np.testing.assert_allclose(
        x, (eh[None, :] - p.ground_energies_eV[:, None]).ravel(), rtol=0, atol=1e-11
    )
    np.testing.assert_allclose(y, (eh[:, None] - ef).ravel(), rtol=0, atol=1e-11)
    removal = np.zeros((len(p.ground_weights), len(eh)))
    for orb in range(20, 26):
        # At fixed occupancy the annihilation phase for each 2p orbital
        # is constant, so a separate incoherent contraction cancels it.
        idx = [core.index(s ^ (1 << orb)) for s in p._st_i]
        removal += abs(p._Vi.conj().T @ vh[idx]) ** 2
    removal *= p.ground_weights[:, None]
    np.testing.assert_allclose(w, removal.ravel(), rtol=1e-8, atol=1e-11)
    expected = np.zeros((len(eh), len(ef)))
    for j, v in enumerate(vh.T):
        for q in (-1, 0, 1):
            out = ct.apply_dipole_dagger(v, core, final, q)
            expected[j] += abs(vf.conj().T @ out) ** 2
    expected *= removal.sum(axis=0)[:, None] / 6
    np.testing.assert_allclose(r, expected.ravel(), rtol=1e-8, atol=1e-11)


def test_explicit_boundaries_and_immutable_state(parent):
    for n in [True, 0, 1.0, 10]:
        with pytest.raises(ValueError, match="n_d"):
            ion.prepare_ionization(parent, n, block())
    for base, n in [(parent, 2), (replace(parent, _st_i=parent._st_i[::-1]), 1)]:
        with pytest.raises(ValueError, match="isolated"):
            ion.prepare_ionization(base, n, block())
    with pytest.raises(TypeError, match="BlockParameters"):
        ion.prepare_ionization(parent, 1, None)

    hole = block()
    snapshot = ion.prepare_ionization(parent, 1, hole)
    hole.h_d[:] = np.nan
    gap, weights = snapshot.xps_sticks()
    assert weights.sum() == pytest.approx(6)
    assert np.isfinite(gap).all()
    with pytest.raises(FrozenInstanceError):
        snapshot.n_d = 2
    for arr in (
        snapshot.parent_eV,
        snapshot.hole_eV,
        snapshot._vectors,
        snapshot._source,
    ):
        with pytest.raises(ValueError):
            arr.setflags(write=True)
    for bad in [
        hole,
        replace(block(), V_dL=np.eye(5)),
        replace(block(), F0dd=np.nan),
        replace(block(), pd={}),
        replace(block(), h_d=np.triu(np.ones((5, 5)))),
    ]:
        with pytest.raises(ValueError):
            ion.prepare_ionization(parent, 1, bad)
        with pytest.raises(ValueError):
            snapshot.xes_sticks(bad)


def test_multiplets_use_only_numerical_degeneracy():
    assert ion._multiplets(np.array([-0.3, -0.3 + 1e-15, -0.3 + 1e-9])) == (
        slice(0, 2),
        slice(2, 3),
    )
    with pytest.raises(ArithmeticError, match="ambiguous"):
        ion._multiplets(np.array([0.0, 2e-14, 4e-14]))


def test_invalid_or_incomplete_parent_channel(parent):
    bad = replace(parent, ground_weights=parent.ground_weights * 0.25)
    with pytest.raises(ValueError, match="thermal preparation"):
        ion.prepare_ionization(bad, 1, block())
    vectors = parent._Vi.copy()
    vectors[:, -1] = 0
    with pytest.raises(ArithmeticError, match="closure"):
        ion.prepare_ionization(replace(parent, _Vi=vectors), 1, block())
