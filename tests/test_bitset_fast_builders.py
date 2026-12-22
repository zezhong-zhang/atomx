"""Vectorised multi-word bitset builders agree with the per-determinant reference paths."""
from __future__ import annotations

import numpy as np

from atomx.embedding import bitset as bs
from atomx.embedding import charge_transfer_multiplet as ai


def test_bitset_roundtrip_order_and_signs():
    rng = np.random.default_rng(1)
    states = sorted({int(rng.integers(0, 2**62)) | (int(rng.integers(0, 2**40)) << 150) for _ in range(300)})
    S = bs.to_words(states)
    assert bs.from_words(S) == states
    K = bs.keys(S)
    assert np.array_equal(np.argsort(K, kind="stable"), np.arange(len(K)))   # numeric order across words
    pos, found = bs.lookup(K, S[::-1])
    assert found.all() and np.array_equal(pos, np.arange(len(states))[::-1])
    for bit in (3, 63, 64, 151, 170):
        S2, sg, ok = bs.apply_ops(S, [(bit, False)])
        for x, y, g, o in zip(states, bs.from_words(S2), sg, ok, strict=True):
            assert o == bool((x >> bit) & 1)
            if o:
                assert y == x ^ (1 << bit)
                assert g == (-1) ** bin(x & ((1 << bit) - 1)).count("1")


def _herm(rng, n, scale):
    a = rng.normal(size=(n, n))
    return scale * (a + a.T)


def _random_block(nsh, rng):
    """Random d + chain block; nsh = number of ligand shells (L1, L2, L3, chain...)."""
    chain = [(_herm(rng, 5, 0.3), rng.normal(size=(5, 5)) * 0.4) for _ in range(max(0, nsh - 3))]
    return ai.BlockParameters(
        h_d=_herm(rng, 5, 0.2), F0dd=6.0, F2dd=9.0, F4dd=6.0, zeta_d=0.08,
        h_L=_herm(rng, 5, 0.3) - 3.0, V_dL=rng.normal(size=(5, 5)) * 0.8, eps_p=-850.0, zeta_p=11.0,
        pd=dict(F0pd=7.0, F2pd=5.0, G1pd=3.5, G3pd=2.0), spin_field=0.05,
        h_L2=_herm(rng, 5, 0.3) if nsh >= 2 else None, V_LL2=rng.normal(size=(5, 5)) * 0.5 if nsh >= 2 else None,
        h_L3=_herm(rng, 5, 0.3) if nsh >= 3 else None, V_L2L3=rng.normal(size=(5, 5)) * 0.5 if nsh >= 3 else None,
        bath_chain=chain or None)


def test_fast_builder_equals_reference():
    rng = np.random.default_rng(7)
    for nsh in (1, 3, 6):
        par = _random_block(nsh, rng)
        for core in (6, 5):
            st = ai.ras_states(8, core, 2, nsh if nsh > 1 else True)
            Hf = ai.build_block(st, par, fast=True)
            Hr = ai.build_block(st, par, fast=False)
            assert abs(Hf - Hr).max() < 1e-14 * abs(Hr).max()        # round-off of the -850 eV core level
