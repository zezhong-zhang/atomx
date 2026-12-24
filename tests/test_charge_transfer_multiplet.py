"""Exact anchors of the RAS L2,3 cluster builder (atomx.embedding.charge_transfer_multiplet).

A1  zeta_p = 0: the 2p6 + 2p5 blocks reproduce every eigenvalue of the validated
    core_spectra.build_core_sector (d8 + full ligand shell, same eps/V/Slater/p-d).
A1b with 2p SOC and p-d Coulomb: both core blocks and the isotropic XAS per degenerate
    final-state group agree with core_spectra (EDRIXS-validated conventions, f58a2457).
A2  the 2p spin-orbit matrix commutes with J_z in the core bit order and has
    eigenvalues {-zeta (x2), +zeta/2 (x4)}.
A3  d9 + closed 2p5 3d10 final shell: two lines, 1.5 zeta_p apart, intensity 2:1.
A4  dipole sum rule: sum_q <g|T_q^+ T_q|g> is proportional to the number of 3d holes.
A5  the Lanczos continued fraction equals the exact stick spectrum (Lorentzian sum).
"""
import numpy as np
import pytest

from atomx.embedding import charge_transfer_multiplet as ai
from atomx.embedding import core_spectra as cs
from atomx.embedding.ed_dmft import coulomb_cubic, interaction_table

PD = {"F0pd": 7.5, "F2pd": 7.4, "G1pd": 5.5, "G3pd": 3.15}
EPS = np.array([-0.3, 0.5, 0.5, -0.3, 0.5])           # cubic order, eg/t2g split
EB = np.array([-3.0, -3.6, -3.6, -3.0, -3.6])
VB = np.array([2.0, 1.1, 1.1, 2.0, 1.1])
SL = {"F0": 6.0, "F2": 10.0, "F4": 6.3}


def _blocks(zeta_p, pd=PD):
    par = ai.BlockParameters(h_d=np.diag(EPS), F0dd=SL["F0"], F2dd=SL["F2"], F4dd=SL["F4"], zeta_d=0.08,
                             h_L=np.diag(EB), V_dL=np.diag(VB), eps_p=-100.0, zeta_p=zeta_p, pd=pd)
    st6 = ai.ras_states(8, 6, 2, True)
    st5 = ai.ras_states(8, 5, 2, True)
    return np.concatenate([np.linalg.eigvalsh(ai.build_block(st6, par).toarray()),
                           np.linalg.eigvalsh(ai.build_block(st5, par).toarray())])


def test_A1_matches_core_spectra_without_core_terms():
    """Valence part (CF, ligands, hybridisation, d-d, d SOC) against core_spectra; A1b adds
    the core terms (2p SOC, p-d Coulomb)."""
    table = interaction_table(coulomb_cubic(SL))
    st, H = cs.build_core_sector(18 + 6, EPS, EB, VB, table, {}, zeta_p=0.0, zeta_d=0.08,
                                 eps_p=-100.0, core_window=(5, 6), subtract_core_mf=False)
    ref = np.sort(np.linalg.eigvalsh(H))
    mine = np.sort(_blocks(0.0, pd=None))
    assert len(mine) == len(ref)
    assert np.max(np.abs(mine - ref)) < 1e-9


def test_A1b_matches_core_spectra_with_core_terms():
    """Full L2,3 multiplet (2p SOC + p-d Coulomb) against core_spectra, whose angular
    conventions were validated against EDRIXS in f58a2457: every eigenvalue of both core
    blocks and the isotropic XAS intensity of each degenerate final-state group agree."""
    table = interaction_table(coulomb_cubic(SL))
    st, H = cs.build_core_sector(18 + 6, EPS, EB, VB, table, cs.pd_coulomb(PD), zeta_p=11.5, zeta_d=0.08,
                                 eps_p=-100.0, core_window=(5, 6), subtract_core_mf=False)
    assert np.max(np.abs(H - H.conj().T)) < 1e-12
    par = ai.BlockParameters(h_d=np.diag(EPS), F0dd=SL["F0"], F2dd=SL["F2"], F4dd=SL["F4"], zeta_d=0.08,
                             h_L=np.diag(EB), V_dL=np.diag(VB), eps_p=-100.0, zeta_p=11.5, pd=PD)
    st6, st5 = ai.ras_states(8, 6, 2, True), ai.ras_states(8, 5, 2, True)
    H6, H5 = ai.build_block(st6, par).toarray(), ai.build_block(st5, par).toarray()
    nc = cs._popcount(np.asarray(st, dtype=np.int64) >> cs.NS)
    for ncore, Ha in ((6, H6), (5, H5)):
        idx = np.nonzero(nc == ncore)[0]
        ref = np.sort(np.linalg.eigvalsh(H[np.ix_(idx, idx)]))
        assert np.max(np.abs(np.sort(np.linalg.eigvalsh(Ha)) - ref)) < 1e-9

    w_c, a_c, _ = cs.xas_sticks_blocked(H, st, cs.dipole_tensor(), temperature=0.0)
    E6, V6 = np.linalg.eigh(H6)
    E5, V5 = np.linalg.eigh(H5)
    assert E6[1] - E6[0] > 1e-6                        # non-degenerate d8 ground state
    w_a = np.concatenate([E5 - E6[0]] * 3)
    a_a = np.concatenate([np.abs(V5.conj().T @ ai.apply_dipole(V6[:, 0], st6, st5, q)) ** 2 for q in (-1, 0, 1)])

    def grouped(w, a):
        levels = np.unique(np.round(w, 6))
        return levels, np.array([a[np.abs(w - e) < 1e-5].sum() for e in levels])

    lc, ic = grouped(w_c, a_c)
    la, ia = grouped(w_a, a_a)
    assert np.array_equal(lc, la)
    assert np.max(np.abs(ic - ia)) < 1e-10


def test_A2_core_soc_commutes_with_jz():
    soc = ai.core_soc_matrix(1.0)
    jz = np.zeros(6)
    for m in (-1, 0, 1):
        for s in (0, 1):
            jz[cs.core_index(m, s) - cs.NS] = m + (0.5 if s == 0 else -0.5)
    assert np.max(np.abs(soc @ np.diag(jz) - np.diag(jz) @ soc)) < 1e-14
    assert np.allclose(np.sort(np.linalg.eigvalsh(soc)), [-1, -1, 0.5, 0.5, 0.5, 0.5])


def _sticks(n_d, ten_dq=1.5, zeta_p=8.0, pd=None):
    h = ai.cubic_crystal_field(ten_dq)
    ini = ai.BlockParameters(h_d=h, F0dd=0.0, F2dd=9.0, F4dd=5.6, zeta_d=0.0)
    fin = ai.BlockParameters(h_d=h, F0dd=0.0, F2dd=9.0, F4dd=5.6, zeta_d=0.0, zeta_p=zeta_p, pd=pd)
    st6, st5 = ai.ras_states(n_d, 6, 0, False), ai.ras_states(n_d, 5, 0, False)
    Ei, Vi = np.linalg.eigh(ai.build_block(st6, ini).toarray())
    Ef, Vf = np.linalg.eigh(ai.build_block(st5, fin).toarray())
    g = np.flatnonzero(Ei - Ei[0] < 1e-9)
    w = np.zeros(len(Ef))
    for gi in g:
        for q in (-1, 0, 1):
            w += np.abs(Vf.conj().T @ ai.apply_dipole(Vi[:, gi], st6, st5, q)) ** 2 / len(g)
    return Ef - Ei[0], w, (ini, fin)


def test_A3_d9_two_lines_ratio_two():
    zeta = 8.0
    E, w, _ = _sticks(9, zeta_p=zeta)
    lines = sorted({round(e, 6): 0 for e in E[w > 1e-10]})
    assert len(lines) == 2
    assert lines[1] - lines[0] == pytest.approx(1.5 * zeta, abs=1e-9)
    w3 = w[np.isclose(E, lines[0])].sum()
    w2 = w[np.isclose(E, lines[1])].sum()
    assert w3 / w2 == pytest.approx(2.0, rel=1e-10)


def test_A4_sum_rule_scales_with_holes():
    s = {n: _sticks(n)[1].sum() for n in (5, 8, 9)}
    assert s[8] / s[9] == pytest.approx(2.0, rel=1e-10)
    assert s[5] / s[9] == pytest.approx(5.0, rel=1e-10)


def test_A5_lanczos_equals_sticks():
    E, w, (ini, fin) = _sticks(8, pd=PD)
    om = np.linspace(E[w > 1e-10].min() - 3, E[w > 1e-10].max() + 3, 400)
    res = ai.l23_spectrum(8, ini, fin, omega_eV=om, gamma_l3_eV=0.4, gamma_l2_eV=0.4, l3_l2_split_eV=1e9,
                          temperature_K=1e-3, n_lanczos=500)
    lor = (w[None, :] * (0.2 / np.pi) / ((om[:, None] - E[None, :]) ** 2 + 0.2**2)).sum(1)
    assert np.max(np.abs(res.spectrum - lor)) < 1e-8 * lor.max()


def test_A6_gaunt_matches_quadrature_and_sum_rule():
    from scipy.special import sph_harm_y
    x, w = np.polynomial.legendre.leggauss(60)
    th, ph = np.arccos(x), 2 * np.pi * np.arange(120) / 120
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    W2 = w[:, None] * (2 * np.pi / 120)
    for l1, k, l2 in ((2, 2, 2), (2, 4, 2), (1, 2, 1), (2, 1, 1), (2, 3, 1)):
        for m1 in range(-l1, l1 + 1):
            for m2 in range(-l2, l2 + 1):
                q = m1 - m2
                if abs(q) > k:
                    continue
                quad = np.sum(W2 * np.conj(sph_harm_y(l1, m1, TH, PH)) * np.sqrt(4 * np.pi / (2 * k + 1))
                              * sph_harm_y(k, q, TH, PH) * sph_harm_y(l2, m2, TH, PH))
                assert ai.gaunt(l1, m1, k, l2, m2) == pytest.approx(quad.real, abs=1e-12)


def _pd_matrix(terms, n_core, n_d):
    states = ai.ras_states(n_d - (6 - n_core), n_core, 0, False)
    idx = {s: i for i, s in enumerate(states)}
    H = np.zeros((len(states), len(states)), complex)
    for n, s in enumerate(states):
        for i, j, k, l, v in terms:
            s4, g = ai._apply4(s, i, j, l, k)
            if s4 is not None and s4 in idx:
                H[idx[s4], n] += v * g
    return states, H


def _jz(states):
    lz_d = np.kron(ai.lz_d_cubic(), np.eye(2))
    sz_d = np.kron(np.eye(5), np.diag([0.5, -0.5]))
    jz_core = np.zeros(6)
    for m in (-1, 0, 1):
        for s in (0, 1):
            jz_core[cs.core_index(m, s) - cs.NS] = m + (0.5 if s == 0 else -0.5)
    one = np.zeros((26, 26), complex)
    one[:10, :10] = lz_d + sz_d
    one[20:, 20:] = np.diag(jz_core)
    idx = {s: i for i, s in enumerate(states)}
    J = np.zeros((len(states), len(states)), complex)
    for n, s in enumerate(states):
        for i in range(26):
            for j in range(26):
                if abs(one[i, j]) < 1e-14 or not (s >> j) & 1:
                    continue
                if i != j and (s >> i) & 1:
                    continue
                s1, g1 = ai._apply_c(s, j)
                s2, g2 = ai._apply_cdag(s1, i)
                if s2 in idx:
                    J[idx[s2], n] += one[i, j] * g1 * g2
    return J


def test_A7_pd_coulomb_hermitian_rotation_invariant_and_centroid():
    F0, F2, G1, G3 = 7.0, 7.4, 5.5, 3.15
    terms = ai.pd_coulomb_terms(F0, F2, G1, G3)
    # p^1 d^1 (one 2p electron, one 3d electron) is the particle-hole image of 2p5 3d9
    states, H = _pd_matrix(terms, 1, 1)
    assert len(states) == 60
    assert np.max(np.abs(H - H.conj().T)) < 1e-12
    J = _jz(states)
    assert np.max(np.abs(H @ J - J @ H)) < 1e-12
    assert np.trace(H).real / 60 == pytest.approx(F0 - G1 / 15 - 3 * G3 / 70, abs=1e-12)
    # pure direct multipole (F2) has zero centroid; the d9 + p5 block is Hermitian too
    _, H2 = _pd_matrix(ai.pd_coulomb_terms(0.0, 1.0, 0.0, 0.0), 1, 1)
    assert abs(np.trace(H2)) < 1e-12
    st5, H5 = _pd_matrix(terms, 5, 10)
    assert np.max(np.abs(H5 - H5.conj().T)) < 1e-12


def test_A8_dipole_is_rank_one_tensor():
    t = ai.dipole_cubic()
    lz_d = ai.lz_d_cubic()
    for q in (-1, 0, 1):
        M = np.zeros((5, 3), complex)
        for (d, p, qq), v in t.items():
            if qq == q and d % 2 == 0:
                mp = [m for m in (-1, 0, 1) if cs.core_index(m, 0) == p][0]
                M[d // 2, mp + 1] = v
        assert np.max(np.abs(lz_d @ M - M @ np.diag([-1, 0, 1]) - q * M)) < 1e-13


def test_A9_rixs_elastic_far_off_resonance_and_dagger():
    """T^+ is the adjoint of T; RIXS summed over all final states and q_out equals
    <g|T G^+ (sum_q T_q T_q^+) G T|g> (checked against the dense formula)."""
    E, w, (ini, fin) = _sticks(8, pd=PD)
    st6, st5 = ai.ras_states(8, 6, 0, False), ai.ras_states(8, 5, 0, False)
    rng = np.random.default_rng(0)
    a = rng.normal(size=len(st6)) + 1j * rng.normal(size=len(st6))
    b = rng.normal(size=len(st5)) + 1j * rng.normal(size=len(st5))
    for q in (-1, 0, 1):
        lhs = np.vdot(b, ai.apply_dipole(a, st6, st5, q))
        rhs = np.vdot(ai.apply_dipole_dagger(b, st5, st6, q), a)
        assert abs(lhs - rhs) < 1e-12
    om = np.array([E[w > 1e-10].min()])
    res = ai.rixs_map(8, ini, fin, omega_in_eV=om, loss_eV=np.linspace(-1, 10, 50), gamma_core_eV=0.5,
                      temperature_K=1e-3, n_final=len(st6))
    Hf = ai.build_block(st5, fin).toarray()
    Hi = ai.build_block(st6, ini).toarray()
    Ei, Vi = np.linalg.eigh(Hi)
    g = np.flatnonzero(Ei - Ei[0] < 1e-9)
    ref = 0.0
    G = np.linalg.inv((om[0] + Ei[0] + 0.25j) * np.eye(len(st5)) - Hf)
    for gi in g:
        for qi in (-1, 0, 1):
            psi = G @ ai.apply_dipole(Vi[:, gi], st6, st5, qi)
            for qo in (-1, 0, 1):
                ref += np.linalg.norm(ai.apply_dipole_dagger(psi, st5, st6, qo)) ** 2 / len(g)
    assert res.final_weights.sum() == pytest.approx(ref, rel=1e-10)


def test_A10_spin_field_splits_d8_triplet_by_h():
    """3A2 (S=1) ground triplet of octahedral d8 in a field h sum s_z: levels -h, 0, +h."""
    h = 0.1
    par = ai.BlockParameters(h_d=ai.cubic_crystal_field(1.2), F0dd=0.0, F2dd=10.0, F4dd=6.2, zeta_d=0.0,
                             spin_field=h)
    E = np.sort(np.linalg.eigvalsh(ai.build_block(ai.ras_states(8, 6, 0, False), par).toarray()))
    assert E[1] - E[0] == pytest.approx(h, abs=1e-10)
    assert E[2] - E[0] == pytest.approx(2 * h, abs=1e-10)


def test_A11_decoupled_second_shell_reproduces_one_shell():
    """With V_LL2 = 0 the second bath shell is a filled spectator: the low spectrum is unchanged."""
    rng = np.random.default_rng(3)
    V = np.diag([2.0, 1.2, 1.2, 2.0, 1.2]).astype(complex)
    hL = np.diag([-3.0, -3.5, -3.5, -3.0, -3.5]).astype(complex)
    par1 = ai.BlockParameters(h_d=ai.cubic_crystal_field(0.8), F0dd=7.0, F2dd=10.0, F4dd=6.2, zeta_d=0.08,
                              h_L=hL, V_dL=V)
    par2 = ai.BlockParameters(h_d=ai.cubic_crystal_field(0.8), F0dd=7.0, F2dd=10.0, F4dd=6.2, zeta_d=0.08,
                              h_L=hL, V_dL=V, h_L2=np.diag(rng.uniform(-9, -8, 5)).astype(complex),
                              V_LL2=np.zeros((5, 5), complex))
    e1 = np.linalg.eigvalsh(ai.build_block(ai.ras_states(8, 6, 1, True), par1).toarray())[:6]
    H2 = ai.build_block(ai.ras_states(8, 6, 1, 2), par2).toarray()
    e2 = np.linalg.eigvalsh(H2)[:6]
    shift = 10 * np.mean(np.real(np.diag(par2.h_L2)))      # energy of the filled second shell
    assert np.allclose(e2 - shift, e1, atol=1e-9)


# ---------------------------------------------------------------------------
# QED wiring (task: screened SE+VP in the L-edge production path)
# ---------------------------------------------------------------------------

@pytest.mark.slow
class TestQEDWiring:
    """dirac_fock_ion(qed=True) records screened SE+VP per orbital; the
    Delta-SCF zeta_2p with QED moves by the per-orbital Lamb difference.

    Predeclared acceptance (2026-12-24): on Sc-like (Z=21, n_d=1,
    cheap basis; n_d=0 ions skip the initial-config solve by design,
    so the d0 initial legitimately carries no QED fields)
    (i) qed_shifts carries 2p1/2 and 2p3/2 with a negative 2p1/2 SE,
    (ii) qed=False leaves the dataclass at its defaults (backward compat),
    (iii) zeta_p(dscf_breit_qed) − zeta_p(dscf_breit) is positive and
    within [0.3, 3]x (2/3)|SE(2p1/2) − SE(2p3/2)| from the per-orbital
    breakdown (VP per-orbital and relaxation account for the slack).
    Reference (production Ni Z=28 n_d=8, ns=120): 2p1/2 SE −15.4 meV,
    2p3/2 SE +34.5 meV, edge QED shift +8 meV, zeta_2p shift ~+30 meV —
    recorded in dirac_fock_ion's docstring and docs/MIGRATION.md.
    """

    def test_qed_shifts_recorded_per_orbital(self):
        ion = ai.dirac_fock_ion(21, 1, ns=50, qed=True)
        for cfg in (ion.initial, ion.final):
            assert cfg.qed_shifts, f"{cfg.config}: no per-orbital QED shifts"
            assert cfg.qed_total is not None and abs(cfg.qed_total) < 200.0
        se = ion.final.qed_shifts
        assert "2p1/2" in se and "2p3/2" in se
        assert se["2p1/2"] < 0.0, f"2p1/2 Lamb shift must be negative, got {se['2p1/2']} eV"
        assert ion.provenance["qed"] is True

    def test_qed_off_leaves_defaults(self):
        ion = ai.dirac_fock_ion(21, 1, ns=50, qed=False)
        assert ion.initial.qed_shifts == {} and ion.initial.qed_total is None
        assert ion.final.qed_shifts == {} and ion.final.qed_total is None
        assert ion.provenance["qed"] is False

    def test_zeta_qed_moves_by_lamb_difference(self):
        ion_q = ai.dirac_fock_ion(21, 1, ns=50, qed=True, zeta_p_method="dscf_breit_qed")
        ion_0 = ai.dirac_fock_ion(21, 1, ns=50, qed=False, zeta_p_method="dscf_breit")
        dzeta = ion_q.final.zeta_p - ion_0.final.zeta_p
        se = ion_q.final.qed_shifts
        expected = (2.0 / 3.0) * abs(se["2p1/2"] - se["2p3/2"]) * 1e3  # meV
        assert 0.0 < dzeta * 1e3 < 3.0 * expected, (
            f"zeta QED shift {dzeta*1e3:.2f} meV outside (0, 3x] of the "
            f"per-orbital Lamb estimate {expected:.2f} meV"
        )
        assert dzeta * 1e3 > 0.3 * expected
