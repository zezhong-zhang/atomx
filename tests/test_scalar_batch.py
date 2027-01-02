"""Sparse scalar lifts against dense CSF tensors and a signed one-electron limit."""

import numpy as np
import pytest

from atomx.angular.csf_hamiltonian import csf_signature
from atomx.config.csf import CSF, enumerate_jj_csfs, get_shared_orbital_basis
from atomx.config.subshell import Subshell
from atomx.physics.csf.one_body import scalar_one_body_expectations
from atomx.physics.csf.scalar_batch import _candidates, scalar_expectations


def test_all_couplings_occupations_and_rectangular_mixing():
    csfs = [
        c
        for cfg in (
            "1s2 2p2",
            "1s2 2p1 3p1",
            "1s2 3p2",
            "1s2 2s1 2p1",
            "1s1 2s1 2p1 3p1",
        )
        for c in enumerate_jj_csfs(cfg)
    ]
    keys = tuple(reversed(sorted(get_shared_orbital_basis(csfs))))
    rng = np.random.default_rng(6087)
    mixing = np.linalg.qr(rng.normal(size=(len(csfs), 7)))[0]
    a, b = rng.standard_normal((2, len(keys), len(keys)))
    ops = {"one": a + a.T, "two": b + b.T, "number": np.eye(len(keys))}
    values = scalar_expectations(csfs, mixing, keys, ops)
    for name, r in ops.items():
        expected = scalar_one_body_expectations(csfs, mixing, keys, r)
        np.testing.assert_allclose(values[name], expected, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(values["number"], 4, rtol=1e-13)
    sigs = [csf_signature(c) for c in csfs]
    pairs = list(_candidates(csfs, sigs))
    assert len(pairs) == len(set(pairs)) < len(csfs) * (len(csfs) + 1) // 2
    assert any(
        sigs[i].pattern == sigs[j].pattern and sigs[i].coupling != sigs[j].coupling
        for i, j in pairs
    )


def test_zero_occupancy_and_weak_paths():
    csfs = [
        CSF([Subshell(1, -1, 1), Subshell(3, -1, 0)], total_J2=1),
        CSF([Subshell(2, -1, 1)], total_J2=1),
    ]
    keys = [(2, -1), (1, -1)]
    eps = 2e-15
    c = np.array([[1.0, 1.0, 1.0], [1.0, -1.0, eps]])
    v = np.array([[0.0, 2.0], [2.0, 0.0]])
    result = scalar_expectations(csfs, c, keys, {"v": v})["v"]
    np.testing.assert_allclose(result, [4.0, -4.0, 4 * eps], rtol=1e-14, atol=0)
    np.testing.assert_allclose(
        result, scalar_one_body_expectations(csfs, c, keys, v), rtol=1e-14, atol=0
    )


def test_reject_incompatible_scalar_inputs():
    csfs = enumerate_jj_csfs("1s2")
    c = np.ones((1, 1))
    keys = [(1, -1)]
    assert scalar_expectations(csfs, c, keys, {}) == {}
    with pytest.raises(ValueError, match="missing"):
        scalar_expectations(csfs, c, [(2, -1)], {"v": c})
    with pytest.raises(ValueError, match="duplicate"):
        scalar_expectations(csfs, c, keys * 2, {"v": np.eye(2)})
    for invalid in (c * 1j, np.full_like(c, np.inf), np.eye(2)):
        with pytest.raises(ValueError, match="mixing"):
            scalar_expectations(csfs, invalid, keys, {"v": c})
        with pytest.raises(ValueError, match="symmetric"):
            scalar_expectations(csfs, c, keys, {"v": invalid})
    with pytest.raises(ValueError, match="symmetric"):
        scalar_expectations(csfs, c, keys + [(2, -1)], {"v": [[1, 0], [1, 1]]})
