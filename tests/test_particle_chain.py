"""charge_transfer_multiplet particle (empty) chain: ras_states_ph without particle shells == ras_states, and a
decoupled particle chain leaves the low spectrum unchanged."""
from __future__ import annotations

import numpy as np
import scipy.sparse.linalg as spla

from atomx.embedding import charge_transfer_multiplet as ai


def _block(rng):
    a = rng.normal(size=(5, 5))
    return ai.BlockParameters(h_d=0.1 * (a + a.T), F0dd=6.0, F2dd=9.0, F4dd=6.0, zeta_d=0.08,
                              h_L=-3.0 * np.eye(5) + 0.1 * np.diag(rng.normal(size=5)), V_dL=np.diag([2.1, 1.2, 1.2, 2.1, 1.2]),
                              h_L2=-4.0 * np.eye(5), V_LL2=np.eye(5))


def test_ras_ph_reduces_to_ras():
    for core in (6, 5):
        assert ai.ras_states_ph(8, core, 2, 2, 0) == ai.ras_states(8, core, 2, 2)


def test_decoupled_particle_chain_is_inert():
    rng = np.random.default_rng(2)
    par = _block(rng)
    st0 = ai.ras_states(8, 6, 2, 2)
    E0 = np.sort(spla.eigsh(ai.build_block(st0, par), k=6, which="SA")[0])
    par.particle_chain = [(200.0 * np.eye(5), 0.0 * np.eye(5)), (201.0 * np.eye(5), np.eye(5))]
    st1 = ai.ras_states_ph(8, 6, 2, 2, 2)
    E1 = np.sort(spla.eigsh(ai.build_block(st1, par), k=6, which="SA")[0])
    assert np.allclose(E0, E1, atol=1e-9)
    par.particle_chain[0] = (200.0 * np.eye(5), 3.0 * np.eye(5))
    E2 = np.sort(spla.eigsh(ai.build_block(st1, par), k=6, which="SA")[0])
    assert E2[0] < E1[0] - 1e-4                        # coupling to empty states lowers the ground state
