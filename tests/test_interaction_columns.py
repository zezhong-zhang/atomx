"""Compare exact input-column restriction against unrestricted signed actions."""

import numpy as np
import pytest

from atomx.embedding import charge_transfer_multiplet as ct
from atomx.embedding import ed_dmft as ed


def test_subset_matches_every_entry_and_keeps_output_masks():
    v = np.zeros((10,) * 4, complex)
    rng = np.random.default_rng(35)
    ijkl = rng.integers(0, 10, size=(4, 47))
    v[tuple(ijkl)] = rng.standard_normal(47) + 1j * rng.standard_normal(47)
    v[7, 8, 0, 1] = 1.2j
    all_columns = ed.interaction_table(v)
    assert len(all_columns) == 1024
    single = ed.interaction_table(v, columns=(3,))
    assert single[3] and single[3] == all_columns[3]
    assert any(output == 384 and amplitude.imag for output, amplitude in single[3])
    for n in range(11):
        indices = tuple(st for st in all_columns if st.bit_count() == n)
        assert ed.interaction_table(v, columns=indices) == {
            s: all_columns[s] for s in indices
        }
    for bad in (-1, 1024, 2.2, True):
        with pytest.raises(ValueError):
            ed.interaction_table(v, columns=(bad,))
    with pytest.raises(TypeError):
        ed.interaction_table(v, columns=iter([0]))


def test_restricted_cache_identity_and_signed_blocks(monkeypatch):
    calls = []
    action = ct.interaction_table

    def collect(v, *, columns=None):
        calls.append(columns)
        return action(v, columns=columns)

    monkeypatch.setattr(ct, "interaction_table", collect)
    model = ct.BlockParameters(np.eye(5, dtype=complex), 0.0, 8.2517, 5.3314, 0.12)
    ct._dd_table.cache_clear()
    for core, size in [(6, 45), (5, 10)]:
        states = ct.ras_states(8, core, 0, False)
        actual = ct.build_block(states, model)
        assert len(calls[-1]) == size
        assert tuple(sorted({s & 1023 for s in states})) == calls[-1]
        count = len(calls)
        again = ct.build_block(states, model)
        assert len(calls) == count
        np.testing.assert_array_equal(actual.toarray(), again.toarray())
        full = ct.build_block(states, model, fast=False)
        np.testing.assert_allclose(
            actual.toarray(), full.toarray(), atol=2e-14, rtol=2e-14
        )
    assert [len(c) if c is not None else 1024 for c in calls] == [45, 1024, 10]
    ct._dd_table.cache_clear()
