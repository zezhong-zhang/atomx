"""Embedded-cluster ligand-field methods (atomx.embedding.ligand_field).

Model-level tests need no PySCF; the wave-function tests run the real engine on the
"fast" basis and are skipped without PySCF.  Reference numbers: docs/FP_XAS_L23_zh.md
("嵌入 NiO6 簇的波函数计算"), produced by scripts/fp_nio_embedded_cluster.py.
"""
import importlib.util

import numpy as np
import pytest

from atomx.embedding import ligand_field as lf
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
    assert lf.DEFAULT_METHOD == "nevpt2-d" and lf.METHODS[lf.DEFAULT_METHOD].recommended
    assert [k for k, m in lf.METHODS.items() if m.recommended] == [lf.DEFAULT_METHOD]
    assert lf.METHODS["nevpt2"].active_space == "d+d'+L"
    assert "[default]" in lf.list_methods()[lf.DEFAULT_METHOD]
    with pytest.raises(ProviderContractError):
        lf.d_d_excitations("NiO", method="dft")
    with pytest.raises(ProviderContractError):
        lf.d_d_excitations("NiO", basis="huge")
    with pytest.raises(ProviderContractError):
        lf.d_d_excitations("CoO")
    with pytest.raises(ProviderContractError):
        lf.OctahedralEmbedding("Ni", "O", 2.0, -1.0, 2.086, 8)


@needs_pyscf
def test_free_ni2_casscf_3p_3f_matches_racah_15b():
    """CASSCF of the d8 free ion: E(3P) - E(3F) = 15 B of the HF-like radial function;
    against the independent Cowan free-ion F2/F4 (2.453 eV); measured 2.468 (def2-SVP)."""
    res = lf.free_ion("Ni", 2, 8, method="casscf-d", basis="def2-svp", threads=4)
    assert [g["degeneracy"] for g in res.groups] == [7, 3]
    b15 = 15 * (COWAN_NI2_FREE_ION["F2"] / 49 - 5 * COWAN_NI2_FREE_ION["F4"] / 441)
    assert res.excitations()[0][1] == pytest.approx(b15, abs=0.05)


@needs_pyscf
def test_nio_cluster_casscf_d_fast_regression():
    """Embedded NiO6, SA-CASSCF(8,5), def2-SVP: Oh pattern and E(3T2) 0.8954 eV
    (scripts/fp_nio_embedded_cluster.py, nio_embedded_cluster_def2-svp_N6.json)."""
    res = lf.d_d_excitations("NiO", method="casscf-d", basis="fast", threads=4)
    assert [g["degeneracy"] for g in res.groups] == [1, 3, 3, 3]
    assert res.groups[0]["irreps"] == ["Ag#0"]
    assert max(g["spread_eV"] for g in res.groups) < 1e-4
    lfp = res.ligand_field
    assert lfp["E_3T2_eV"] == pytest.approx(0.8954, abs=2e-3)
    assert lfp["E_3T1F_eV"] == pytest.approx(1.5467, abs=2e-3)
    assert lfp["E_3T1P_eV"] == pytest.approx(3.5281, abs=2e-3)
    assert res.madelung["max_error_meV"] < 1.0
    assert all(p["Ni_d"] > 0.9 for p in res.active_populations)


@needs_pyscf
@pytest.mark.slow
def test_nio_cluster_nevpt2_d_symmetry_defined_states():
    """SC-NEVPT2(8,5)/def2-SVP on D2h-pure components: every T group is {B1g, B2g, B3g} with
    identical corrections, E(3T2) 1.1070 eV.  (Davidson mixtures of the same degenerate
    components gave 1.29 eV: state-specific NEVPT2 is not rotation invariant inside a manifold.)"""
    res = lf.d_d_excitations("NiO", method="nevpt2-d", basis="fast", nevpt2_roots="all", threads=8)
    for g in res.groups[1:]:
        assert sorted(x.split("#")[0] for x in g["irreps"]) == ["B1g", "B2g", "B3g"]
        assert g["spread_eV"] < 1e-4
    assert res.ligand_field["E_3T2_eV"] == pytest.approx(1.1070, abs=2e-3)
    assert res.provenance["active_selection"]["nevpt2_ambiguous_groups"] == []
