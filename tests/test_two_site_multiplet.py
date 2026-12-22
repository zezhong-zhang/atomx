"""Two-site L2,3 cluster: a decoupled neighbour must leave the single-site physics unchanged."""
import numpy as np
import pytest

from atomx.embedding import charge_transfer_multiplet as ai
from atomx.embedding import two_site_multiplet as ts

pytestmark = pytest.mark.filterwarnings("ignore")


def _params(final: bool):
    hd = ai.cubic_crystal_field(1.0) + 2.0 * np.eye(5)
    hL = np.diag([-2.0, -2.5, -2.5, -2.0, -2.5]).astype(complex)
    V = np.diag([2.0, 1.2, 1.2, 2.0, 1.2]).astype(complex)
    pd = {"F0pd": 8.0, "F2pd": 7.0, "G1pd": 5.0, "G3pd": 3.0} if final else None
    zp = 11.0 if final else 0.0
    one = ai.BlockParameters(h_d=hd, F0dd=7.0, F2dd=10.0, F4dd=6.2, zeta_d=0.08, h_L=hL, V_dL=V,
                             zeta_p=zp, pd=pd)
    if final:
        one.h_d = one.h_d - ai.closed_core_shift(pd) * np.eye(5)
    h1 = np.zeros((20, 20), complex)
    h1[0:5, 0:5], h1[5:10, 5:10], h1[0:5, 5:10], h1[5:10, 0:5] = one.h_d, hL, V, V.conj().T
    h1[10:15, 10:15] = ai.cubic_crystal_field(1.3)              # isolated B d8, no hybridisation
    h1[15:20, 15:20] = -20.0 * np.eye(5)                        # B ligands far below: inert
    two = ts.TwoSiteParameters(h1=h1, F0dd_A=7.0, F2dd_A=10.0, F4dd_A=6.2, F0dd_B=7.0, F2dd_B=10.0, F4dd_B=6.2,
                               zeta_d=0.08, zeta_p=zp, pd=pd)
    return one, two


def test_decoupled_neighbour_reproduces_single_site_xas():
    oi, ti = _params(False)
    of, tf = _params(True)
    w = np.linspace(-15, 25, 400)
    kw = dict(omega_eV=w, gamma_l3_eV=0.4, gamma_l2_eV=0.4, l3_l2_split_eV=1e9, temperature_K=1.0)
    r1 = ai.l23_spectrum(8, oi, of, with_ligands=True, max_ligand_holes=1, n_ground=12, **kw)
    r2 = ts.two_site_spectrum(8, ti, tf, max_ligand_holes=1, n_ground=24, **kw)
    eB = np.linalg.eigvalsh(ai.build_block(ai.ras_states(8, 6, 0, False),
                                           ai.BlockParameters(h_d=ai.cubic_crystal_field(1.3), F0dd=7.0, F2dd=10.0,
                                                              F4dd=6.2, zeta_d=0.08)).toarray())[0]
    assert r2.ground_energies_eV[0] - 10 * (-20.0) == pytest.approx(r1.ground_energies_eV[0] + eB, abs=1e-8)
    s1, s2 = r1.spectrum / r1.spectrum.sum(), r2.spectrum / r2.spectrum.sum()
    assert np.max(np.abs(s1 - s2)) < 1e-6 * s1.max() + 1e-9


def test_vectorised_block_matches_single_site_builder_on_site_A():
    """With B frozen out, the vectorised two-site builder reproduces charge_transfer_multiplet.build_block."""
    oi, ti = _params(False)
    e1 = np.linalg.eigvalsh(ai.build_block(ai.ras_states(8, 6, 1, True), oi).toarray())[:5]
    st = ts.two_site_states(8, 6, 1)
    import scipy.sparse.linalg as spla
    e2 = np.sort(spla.eigsh(ts.build_block(st, ti), k=4, which="SA")[0])
    eB = np.linalg.eigvalsh(ai.build_block(ai.ras_states(8, 6, 0, False),
                                           ai.BlockParameters(h_d=ai.cubic_crystal_field(1.3), F0dd=7.0, F2dd=10.0,
                                                              F4dd=6.2, zeta_d=0.08)).toarray())[0]
    assert e2[0] + 200.0 == pytest.approx(e1[0] + eB, abs=1e-8)
