"""Vectorised fermionic determinant arithmetic on multi-word bitsets.

Cluster bases with long bath chains exceed 64 spin-orbitals (L2,3 cluster with a 16-shell chain:
176 bits; explicit 3p bits can sit at bit 400).  Determinants are stored as an (n, W) uint64
array, word 0 = bits 0..63.  The structured "key" view compares words from the most significant
one down, so its order equals the numeric order of the Python-int determinants and
``np.searchsorted`` works on it directly.
"""
from __future__ import annotations

import numpy as np

_U64 = np.uint64


def n_words(max_bit: int) -> int:
    return max_bit // 64 + 1


def to_words(states, W: int | None = None) -> np.ndarray:
    states = [int(s) for s in states]
    if W is None:
        W = n_words(max((s.bit_length() for s in states), default=1))
    mask = (1 << 64) - 1
    out = np.empty((len(states), W), dtype=_U64)
    for w in range(W):
        out[:, w] = np.fromiter(((s >> (64 * w)) & mask for s in states), dtype=_U64, count=len(states))
    return out


def from_words(S: np.ndarray) -> list[int]:
    return [sum(int(x) << (64 * w) for w, x in enumerate(row)) for row in S]


def keys(S: np.ndarray) -> np.ndarray:
    """Structured view ordered most-significant word first (numeric order of the determinants)."""
    W = S.shape[1]
    dt = np.dtype([(f"w{k}", _U64) for k in range(W)])
    return np.ascontiguousarray(S[:, ::-1]).view(dt).ravel()


def lookup(sorted_keys: np.ndarray, S: np.ndarray):
    """Positions of the rows of S in the sorted key array and a found mask."""
    if len(S) == 0:
        return np.zeros(0, np.int64), np.zeros(0, bool)
    k = keys(S)
    pos = np.searchsorted(sorted_keys, k)
    pos_c = np.minimum(pos, len(sorted_keys) - 1)
    found = (pos < len(sorted_keys)) & (sorted_keys[pos_c] == k)
    return pos_c, found


def test(S: np.ndarray, i: int) -> np.ndarray:
    return ((S[:, i >> 6] >> _U64(i & 63)) & _U64(1)).astype(bool)


def flip(S: np.ndarray, i: int) -> np.ndarray:
    out = S.copy()
    out[:, i >> 6] ^= _U64(1) << _U64(i & 63)
    return out


def parity_below(S: np.ndarray, i: int) -> np.ndarray:
    """Number of occupied spin-orbitals below bit i, mod 2 (the fermion sign exponent)."""
    w, b = i >> 6, i & 63
    cnt = np.bitwise_count(S[:, w] & _U64((1 << b) - 1)).astype(np.int64)
    for v in range(w):
        cnt += np.bitwise_count(S[:, v]).astype(np.int64)
    return cnt & 1


def apply_ops(S: np.ndarray, ops):
    """Apply a sequence of (bit, create) ladder operators right-to-left order as given (first
    element acts first).  Returns (S', sign, ok) with ok marking rows where no op annihilated."""
    ok = np.ones(len(S), bool)
    sign = np.ones(len(S), np.int64)
    S = S.copy()
    for bit, create in ops:
        occ = test(S, bit)
        ok &= ~occ if create else occ
        sign *= 1 - 2 * parity_below(S, bit)
        S[:, bit >> 6] ^= _U64(1) << _U64(bit & 63)
    return S, sign, ok
