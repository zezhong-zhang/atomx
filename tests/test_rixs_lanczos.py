"""charge_transfer_multiplet.rixs_lanczos (Lanczos continued fraction, no final eigenvectors) == rixs_map."""
from __future__ import annotations

import numpy as np

from atomx.embedding import charge_transfer_multiplet as ai


def test_rixs_lanczos_matches_rixs_map():
    rng = np.random.default_rng(5)
    ini = ai.ConfigIntegrals(config="3d8", F2dd=10.0, F4dd=6.3, zeta_d=0.083)
    fin = ai.ConfigIntegrals(config="2p5 3d9", F2dd=10.6, F4dd=6.6, zeta_d=0.10, zeta_p=11.5, F2pd=6.2,
                             G1pd=4.6, G3pd=2.6)
    h_d = np.diag([0.6, 0.0, 0.0, 0.6, 0.0]).astype(complex)
    h_L = np.diag([-3.0, -3.4, -3.4, -3.0, -3.4]).astype(complex)
    V = np.diag([2.1, 1.2, 1.2, 2.1, 1.2]).astype(complex) + 0.01 * rng.normal(size=(5, 5))
    m = ai.mlft_setup(8, h_d, h_L, V, ini, fin, U_dd=7.0, U_pd=8.5, n_d_target=8.2, double_counting="delta",
                      delta_target=4.5)
    loss = np.arange(-0.5, 6.0, 0.02)
    om = np.array([-1.0, 0.5])
    r0 = ai.rixs_map(8, m.initial, m.final, omega_in_eV=om, loss_eV=loss, gamma_core_eV=0.3, with_ligands=True,
                     n_final=190)
    st_i, st_f = ai.ras_states(8, 6, 2, True), ai.ras_states(8, 5, 2, True)
    r1 = ai.rixs_lanczos(st_i, st_f, m.initial, m.final, omega_in_eV=om + 0.0, loss_eV=loss, gamma_core_eV=0.3,
                         n_ground=24)
    assert np.abs(r0.map - r1.map).max() < 1e-9 * r0.map.max()
