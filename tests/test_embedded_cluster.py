"""Embedded-cluster ligand-field methods (atomx.embedding.embedded_cluster).

Model-level tests need no PySCF; the wave-function tests run the real engine on the
"fast" basis and are skipped without PySCF.  Reference numbers: docs/FP_XAS_L23_zh.md
("嵌入 NiO6 簇的波函数计算"), produced by scripts/fp_nio_embedded_cluster.py.
"""
import importlib.util

import numpy as np
import pytest

from atomx.embedding import embedded_cluster as lf
from atomx.embedding.native_params import COWAN_NI2_FREE_ION
from atomx.providers.contract import ProviderContractError

HAS_PYSCF = importlib.util.find_spec("pyscf") is not None
needs_pyscf = pytest.mark.skipif(not HAS_PYSCF, reason="pyscf extra not installed")


def test_nio_embedding_partition_and_madelung():
    spec = lf.SYSTEMS["NiO"]
    s = spec.sites()
    assert len(s["ligands"]) == 6 and len(s["tips"]) == 18
    np.testing.assert_allclose(np.linalg.norm(s["ligands"], axis=1), spec.r0_angstrom)
    # cluster (+2 - 12) + TIPs (+36) + point charges = 0
    assert abs(spec.q_metal + 6 * spec.q_ligand + 18 * spec.q_metal + s["pc_q"].sum()) < 1e-9
    m = spec.madelung_check()
    assert m["max_error_meV"] < 1.0                     # 0.43 meV at half edge 6


def test_madelung_converges_with_half_edge():
    from dataclasses import replace

    spec = lf.SYSTEMS["NiO"]
    errs = [replace(spec, evjen_half_edge=n).madelung_check()["max_error_meV"] for n in (4, 6, 8)]
    assert errs[0] > errs[1] > errs[2] and errs[2] < 0.2


def test_tanabe_sugano_d8_limits_and_fit_roundtrip():
    # free ion: 3F (0) and 3P (15B); strong field: 10Dq and 20Dq
    _, f, p = lf.tanabe_sugano_d8_triplets(0.0, 0.13)
    assert abs(f) < 1e-12 and abs(p - 15 * 0.13) < 1e-12
    t2, f, p = lf.tanabe_sugano_d8_triplets(1.0, 0.0)
    assert (t2, f, p) == pytest.approx((10.0, 10.0, 20.0))
    t2, f, p = lf.tanabe_sugano_d8_triplets(0.11, 0.105)
    fit = lf.fit_d8_triplets(t2, f, p)
    assert fit["tenDq_eV"] == pytest.approx(1.1) and fit["B_eV"] == pytest.approx(0.105, abs=1e-6)
    assert abs(fit["residual_3T1F_eV"]) < 1e-6 and abs(fit["residual_3T1P_eV"]) < 1e-6


def test_method_registry_and_rejections():
    assert lf.DEFAULT_METHOD == "nevpt2" and lf.METHODS[lf.DEFAULT_METHOD].recommended
    assert [k for k, m in lf.METHODS.items() if m.recommended] == [lf.DEFAULT_METHOD]
    assert lf.METHODS["nevpt2"].active_space == "d+d'+L"
    assert "[default]" in lf.list_methods()[lf.DEFAULT_METHOD]
    with pytest.raises(ProviderContractError):
        lf.d_d_excitations("NiO", method="dft")
    with pytest.raises(ProviderContractError):
        lf.d_d_excitations("NiO", basis="huge")
    with pytest.raises(ProviderContractError):
        lf.d_d_excitations("CoO")
    import inspect

    sig = inspect.signature(lf.d_d_excitations).parameters        # most physical defaults
    assert (sig["relativity"].default, sig["spin_orbit"].default, sig["basis"].default) == ("x2c", True, "relativistic")
    with pytest.raises(ProviderContractError):
        lf.OctahedralEmbedding("Ni", "O", 2.0, -1.0, 2.086, 8)


@needs_pyscf
def test_free_ni2_casscf_3p_3f_matches_racah_15b():
    """CASSCF of the d8 free ion: E(3P) - E(3F) = 15 B of the HF-like radial function;
    against the independent Cowan free-ion F2/F4 (2.453 eV); measured 2.468 (def2-SVP)."""
    res = lf.free_ion("Ni", 2, 8, method="casscf-d", basis="def2-svp", relativity="none", spin_orbit=False, threads=4)
    assert [g["degeneracy"] for g in res.groups] == [7, 3]
    b15 = 15 * (COWAN_NI2_FREE_ION["F2"] / 49 - 5 * COWAN_NI2_FREE_ION["F4"] / 441)
    assert res.excitations()[0][1] == pytest.approx(b15, abs=0.05)


@needs_pyscf
def test_oh_ao_representation_is_an_orthogonal_homomorphism():
    """The 48 AO matrices built from the basis itself preserve the overlap and compose like Oh
    (R_g R_h = R_gh); before the D vs D^T fix these errors were 0.85 and 2.0."""
    from atomx.providers import pyscf_embedded_cluster as eng

    mol0, _, _ = eng.build_cluster_mol(lf.SYSTEMS["NiO"], "def2-svp", "def2-svp")
    mol = eng._d2h_copy(mol0)
    ops = eng.oh_operations()
    R = eng.oh_ao_representation(mol, ops)
    S = mol.intor("int1e_ovlp")
    assert len(ops) == 48 and max(np.abs(r.T @ S @ r - S).max() for r in R) < 1e-10
    key = {tuple(np.rint(o).astype(int).ravel()): k for k, o in enumerate(ops)}
    for i in (1, 7, 20, 33):
        for j in (2, 11, 40):
            k = key[tuple(np.rint(ops[i] @ ops[j]).astype(int).ravel())]
            # composition order of the AO action is fixed by the representation; accept either
            err = min(np.abs(R[i] @ R[j] - R[k]).max(), np.abs(R[j] @ R[i] - R[k]).max())
            assert err < 1e-10


@needs_pyscf
def test_active_space_is_complete_oh_shells():
    """d+d'+L: every orbital set is a complete degenerate Oh shell, so the core/active/virtual
    partition is Oh invariant (single-orbital ranking split a t2 triple: leak 1.0)."""
    from pyscf import mcscf, qmmm, scf

    from atomx.providers import pyscf_embedded_cluster as eng

    mol0, xyz, q = eng.build_cluster_mol(lf.SYSTEMS["NiO"], "def2-svp", "def2-svp")
    mol = eng._d2h_copy(mol0)
    mf = qmmm.mm_charge(scf.ROHF(mol), xyz, q)
    mf.conv_tol, mf.verbose = 1e-10, 0
    mf.init_guess = "atom"     # MINAO has no entry for basis-free ECP centres (TIPs)
    mf.kernel()
    R = eng.oh_ao_representation(mol)
    act, nel, _ = eng._select_active(mf, mol, "Ni", 8, "d+d'+L", cubic=True)
    mc = mcscf.CASSCF(mf, len(act), ((nel + 2) // 2, (nel - 2) // 2))
    assert len(act) == 12 and nel == 12
    assert eng._oh_space_leak(mol, R, mc.sort_mo(act, base=0), mc.ncore, len(act)) < 1e-4


@needs_pyscf
def test_nio_cluster_casscf_d_fast_regression():
    """Embedded NiO6, SA-CASSCF(8,5), def2-SVP: Oh pattern and E(3T2) 0.8954 eV
    (scripts/fp_nio_embedded_cluster.py, nio_embedded_cluster_def2-svp_N6.json)."""
    res = lf.d_d_excitations("NiO", method="casscf-d", basis="fast", relativity="none", spin_orbit=False, threads=4)
    assert [g["degeneracy"] for g in res.groups] == [1, 3, 3, 3]
    assert res.groups[0]["irreps"] == ["Ag#0"]
    assert max(g["spread_eV"] for g in res.groups) < 1e-4
    lfp = res.ligand_field
    assert lfp["E_3T2_eV"] == pytest.approx(0.8954, abs=2e-3)
    assert lfp["E_3T1F_eV"] == pytest.approx(1.5467, abs=2e-3)
    assert lfp["E_3T1P_eV"] == pytest.approx(3.5281, abs=2e-3)
    assert res.madelung["max_error_meV"] < 1.0
    assert all(p["Ni_d"] > 0.9 for p in res.active_populations)
    oh = res.provenance["active_selection"]["oh_constraint"]
    assert oh["final_space_leak"] < 1e-4


@needs_pyscf
@pytest.mark.slow
def test_nio_cluster_nevpt2_d_symmetry_defined_states():
    """SC-NEVPT2(8,5)/def2-SVP on D2h-pure components: every T group is {B1g, B2g, B3g} with
    identical corrections, E(3T2) 1.1070 eV.  (Davidson mixtures of the same degenerate
    components gave 1.29 eV: state-specific NEVPT2 is not rotation invariant inside a manifold.)"""
    res = lf.d_d_excitations("NiO", method="nevpt2-d", basis="fast", nevpt2_roots="all", relativity="none",
                              spin_orbit=False, threads=8)
    for g in res.groups[1:]:
        assert sorted(x.split("#")[0] for x in g["irreps"]) == ["B1g", "B2g", "B3g"]
        assert g["spread_eV"] < 1e-4
    assert res.ligand_field["E_3T2_eV"] == pytest.approx(1.1070, abs=2e-3)
    assert res.provenance["active_selection"]["nevpt2_ambiguous_groups"] == []


@needs_pyscf
@pytest.mark.slow
def test_nio_cluster_nevpt2_qd_d_common_canonical_states():
    """QD-NEVPT2 diagonal stage 1 (def2-SVP): one state-averaged canonical orbital set and a
    shared integral container serve every model state (no group representative; the state-
    independent Sijrs class is computed once).  E(3T2) 1.1143 eV.  The ~0.2 eV relaxation of
    E(3T1) relative to per-state canonical SC-NEVPT2 is the documented QD method change
    (SA denominators; Tanabe-Sugano 3T1 residuals improve 10x, B 0.152 -> 0.136 eV), and the
    0.1 meV in-group spread is the stage-1 residual the stage-2 off-diagonal H^(2) removes."""
    res = lf.d_d_excitations("NiO", method="nevpt2-qd-d", basis="fast", relativity="none",
                              spin_orbit=False, threads=8)
    for g in res.groups[1:]:
        assert sorted(x.split("#")[0] for x in g["irreps"]) == ["B1g", "B2g", "B3g"]
        assert g["spread_eV"] < 5e-4
    assert res.ligand_field["E_3T2_eV"] == pytest.approx(1.1143, abs=2e-3)
    assert res.ligand_field["E_3T1F_eV"] == pytest.approx(1.8910, abs=2e-3)
    qd = res.provenance["active_selection"]["qd_nevpt2"]
    assert qd["sijrs_shared_Ha"] < 0.0
    assert res.provenance["active_selection"]["nevpt2_ambiguous_groups"] == []


@needs_pyscf
@pytest.mark.slow
def test_nio_cluster_nevpt2_qd2_d_hermitised_heff():
    """QD-NEVPT2 stage 2 (def2-SVP): the Hermitised off-diagonal H^(2) is assembled per spin
    sector, diagonalised, and the eigenpairs replace the per-state corrections (eigenpairs
    matched to states by rotated-CI overlap, not raw eigenvalue order).  With the exact
    normalised-superposition transition norms (2026-12-24 fix), the 3T1(F)-3T1(P) coupling
    moves 3T1F -13.9 meV and 3T1P +13.9 meV from stage 1, cutting the Tanabe-Sugano fit
    residuals 8x (3T1F -17.2 -> -2.2 meV, 3T1P +1.5 -> +0.2 meV; B 0.1362 -> 0.1371 eV) —
    the defective transition-RDM norms (pre-fix) only reached -0.011 eV.  The
    within-multiplet eigenvalue spread shrinks to 0.14 meV (was 0.73 meV) because the exact
    norms are symmetric across the degenerate irreps; trace deviation and hermiticity error
    are exactly 0."""
    res = lf.d_d_excitations("NiO", method="nevpt2-qd-d", basis="fast", relativity="none",
                             spin_orbit=False, threads=8, qd_stage2=True)
    for g in res.groups[1:]:
        assert sorted(x.split("#")[0] for x in g["irreps"]) == ["B1g", "B2g", "B3g"]
        assert g["spread_eV"] < 5e-4    # measured 0.14 meV = stage-1 SC diagonal noise
    assert res.ligand_field["E_3T2_eV"] == pytest.approx(1.1143, abs=2e-3)
    assert res.ligand_field["E_3T1F_eV"] == pytest.approx(1.8771, abs=2e-3)
    assert res.ligand_field["E_3T1P_eV"] == pytest.approx(3.5244, abs=2e-3)
    assert res.ligand_field["residual_3T1F_eV"] == pytest.approx(-0.00225, abs=1e-3)
    qd = res.provenance["active_selection"]["qd_nevpt2"]["stage2"]
    assert qd["hermiticity_err_Ha"] < 1e-12
    assert qd["trace_dev_Ha"] < 1e-9
    assert qd["eig_spread_eV"] < 5e-4
    assert res.provenance["active_selection"]["nevpt2_ambiguous_groups"] == []


@needs_pyscf
def test_nio_cluster_spin_orbit_fast_regression():
    """casscf-d + X2C + SOMF on the fast basis: the 3A2g ground state stays a Gamma5 triplet
    (double group), all spins of d8 enter (10 triplets x 3 + 15 singlets = 45 components)."""
    res = lf.d_d_excitations("NiO", method="casscf-d", basis="fast", relativity="x2c", spin_orbit=True, threads=4)
    so = res.spin_orbit
    assert so["casscf"]["n_components"] == 45 and so["casscf"]["hso_hermiticity_error_Ha"] < 1e-12
    assert [lv["degeneracy"] for lv in so["casscf"]["levels"][:5]] == [3, 2, 3, 3, 1]
    assert so["casscf"]["levels"][1]["energy_eV"] == pytest.approx(0.854, abs=2e-3)
    assert [g["degeneracy"] for g in res.groups] == [1, 3, 3, 3]
    assert any("sfX2C" in a for a in res.approximations) and any("SOMF" in a for a in res.approximations)


@needs_pyscf
@pytest.mark.slow
def test_free_ni2_fine_structure_matches_atomx_dirac_coulomb_ci():
    """X2C + SOMF (SSO+SOO, one-electron picture change) on ANO-RCC, CASSCF diagonal: 3F3 and 3F2
    within 10 meV of atomx's own Dirac-Coulomb CI in the same 3d8 space (0.1729, 0.2916 eV;
    output/fp_xas/kappa_ci_ni3.json S0). Measured 0.1676, 0.2828 (NIST 0.1687, 0.2814)."""
    res = lf.free_ion("Ni", 2, 8, method="nevpt2-d", basis="ano-rcc[7s6p5d3f2g1h]", relativity="x2c",
                      spin_orbit=True, threads=8)
    lv = res.spin_orbit["casscf"]["levels"]
    assert [x["degeneracy"] for x in lv] == [9, 7, 5, 5, 5, 3, 1, 9, 1]
    assert lv[1]["energy_eV"] == pytest.approx(0.1729, abs=0.010)
    assert lv[2]["energy_eV"] == pytest.approx(0.2916, abs=0.010)
    corr = res.spin_orbit["correlated"]["levels"]
    assert [x["degeneracy"] for x in corr] == [9, 7, 5, 5, 5, 3, 1, 9, 1]
