"""Spin-orbit coupling of CAS states (atomx.providers.pyscf_spin_orbit).

Anchors:
* hydrogenic Ni27+ 3d: the SOMF orbital term is zeta * L with zeta = alpha^2 Z^4 / 810 (exact
  Pauli value), fixing sign and normalisation of the operator;
* quasi-degenerate coupling over all 45 states of d8 CAS(8,5) equals an independent determinant
  SO-CI in the same CAS (different code path: explicit second quantisation);
* the M_S ladder produces spin eigenfunctions.
"""
import importlib.util
import itertools

import numpy as np
import pytest

HAS_PYSCF = importlib.util.find_spec("pyscf") is not None
pytestmark = pytest.mark.skipif(not HAS_PYSCF, reason="pyscf extra not installed")
HARTREE_EV = 27.211386245988


def _so_ci(h1, eri, w, norb, nelec, ecore):
    """Determinant SO-CI: spin-free h1/eri (chemist notation) + sum_k W^k s_k, all M_S."""
    dets = [sum(1 << i for i in c) for c in itertools.combinations(range(2 * norb), nelec)]
    index = {d: k for k, d in enumerate(dets)}

    def apply(det, i, j):                       # a+_i a_j, spin-orbital index 2p + sigma
        if not det >> j & 1:
            return 0, None
        s = (-1) ** bin(det & ((1 << j) - 1)).count("1")
        d = det ^ (1 << j)
        if d >> i & 1:
            return 0, None
        return s * (-1) ** bin(d & ((1 << i) - 1)).count("1"), d | (1 << i)

    pauli = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]])]
    one = np.kron(h1, np.eye(2)) + sum(np.kron(w[k], pauli[k] / 2) for k in range(3))
    # two-body: 1/2 sum v_pqrs (E_pq E_rs - delta_qr E_ps)
    one = one - 0.5 * np.kron(np.einsum("pqqs->ps", eri), np.eye(2))
    h = np.zeros((len(dets), len(dets)), complex)
    for k, d in enumerate(dets):
        for i, j in itertools.product(range(2 * norb), repeat=2):
            if one[i, j] != 0:
                s, d2 = apply(d, i, j)
                if s:
                    h[index[d2], k] += one[i, j] * s
        for p, q, r, t in itertools.product(range(norb), repeat=4):
            v = eri[p, q, r, t]
            if abs(v) < 1e-14:
                continue
            for a, b in itertools.product((0, 1), repeat=2):
                s1, d1 = apply(d, 2 * r + b, 2 * t + b)
                if s1:
                    s2, d2 = apply(d1, 2 * p + a, 2 * q + a)
                    if s2:
                        h[index[d2], k] += 0.5 * v * s1 * s2
    return np.linalg.eigvalsh(h) + ecore


def test_hydrogenic_zeta_anchor():
    from pyscf import gto

    from atomx.providers import pyscf_spin_orbit as so

    z_nuc = 28
    exps = 0.5 * 2.0 ** np.arange(0, 22)
    bas = [[2, [e, 1.0]] for e in exps]
    mol = gto.M(atom="Ni 0 0 0", basis={"Ni": bas}, charge=27, spin=1, verbose=0)
    import scipy.linalg

    e, c = scipy.linalg.eigh(mol.intor("int1e_kin") + mol.intor("int1e_nuc"), mol.intor("int1e_ovlp"))
    assert e[0] == pytest.approx(-z_nuc ** 2 / 18, rel=1e-5)          # 3d is the lowest d level
    c3 = c[:, :5]
    w = so.active_so_integrals(mol.intor("int1e_pnucxp", comp=3), c3)
    zeta, resid = so.zeta_from_w(w, c3, mol)
    assert resid < 1e-5
    assert zeta == pytest.approx(so.ALPHA ** 2 * z_nuc ** 4 / 810, rel=1e-4)


def test_quasi_degenerate_equals_determinant_so_ci_d8():
    from pyscf import ao2mo, fci, gto, mcscf, scf

    from atomx.providers import pyscf_embedded_cluster as eng
    from atomx.providers import pyscf_spin_orbit as so

    mol = gto.M(atom="Ni 0 0 0", basis="def2-svp", charge=2, spin=2, verbose=0)
    mf = scf.ROHF(mol).run()
    w3 = eng._minao_projector_weights(mol, mf.mo_coeff, "Ni", lambda lab: " 3d" in lab)
    mc = mcscf.CASSCF(mf, 5, (5, 3)).state_average_([0.1] * 10)       # spherical: all 3F + 3P
    mc.verbose = 0
    mc.kernel(mc.sort_mo(np.sort(np.argsort(-w3)[:5]), base=0))
    mo = mc.mo_coeff
    ncore = mc.ncore
    c = mo[:, ncore:ncore + 5]
    dm = 2 * mo[:, :ncore] @ mo[:, :ncore].T + 1.6 * c @ c.T
    w = so.active_so_integrals(so.somf_ao(mol, dm), c)
    states = []
    for two_s, n in ((2, 10), (0, 15)):
        cas = mcscf.CASCI(mf, 5, ((8 + two_s) // 2, (8 - two_s) // 2))
        if two_s == 0:
            cas.fcisolver = fci.addons.fix_spin_(cas.fcisolver, shift=1.0, ss=0)
        cas.fcisolver.nroots = n
        cas.fcisolver.conv_tol = 1e-13
        cas.verbose = 0
        cas.kernel(mo)
        for k, (e, v) in enumerate(zip(cas.e_tot, cas.ci, strict=True)):
            states.append({"label": f"{two_s}#{k}", "two_s": two_s, "nelec": cas.nelecas, "ci": v, "energy_Ha": e})
            for _two_m, ne, vec in so.spin_components(v, 5, cas.nelecas, two_s):
                ss = fci.spin_op.spin_square(vec, 5, ne)[0]
                assert ss == pytest.approx(two_s / 2 * (two_s / 2 + 1), abs=1e-8)
                assert np.linalg.norm(vec) == pytest.approx(1.0, abs=1e-10)
    res = so.quasi_degenerate(states, w, 5)
    assert res["n_components"] == 45 and res["hso_hermiticity_error_Ha"] < 1e-14
    h1, ecore = mcscf.CASCI(mf, 5, 8).get_h1eff(mo)
    eri = ao2mo.restore(1, mcscf.CASCI(mf, 5, 8).get_h2eff(mo), 5)
    ref = _so_ci(h1, eri, w, 5, 8, ecore)
    assert res["e_ground_Ha"] == pytest.approx(ref[0], abs=1e-9)
    np.testing.assert_allclose(res["energies_eV"], (ref - ref[0]) * HARTREE_EV, atol=1e-7)
    # Hund's third rule for a more-than-half-filled shell: 3F4 lowest, then 3F3, 3F2
    assert [lv["degeneracy"] for lv in res["levels"][:3]] == [9, 7, 5]


def test_x2c_hcore_with_ecp_centres_reduces_to_nonrelativistic_at_large_c():
    """Ghost-centre X2C (all-electron nuclei decoupled, ECP centres added non-relativistically)
    tends to T + V + ECP as c -> infinity, and equals PySCF's sfX2C without ECP centres."""
    from pyscf import gto, lib
    from pyscf.x2c import sfx2c1e

    from atomx.providers import pyscf_embedded_cluster as eng

    tight = [[0, [1.0e6, 1.0]]]
    common = dict(basis={"Ni": "def2-svp", "Mg@1": tight, "ghost-Mg@1": tight}, verbose=0, spin=2)
    mol = gto.M(atom=[["Ni", (0, 0, 0)], ["Mg@1", (0, 0, 5.5)]], ecp={"Mg@1": "lanl2dz"}, charge=4, **common)
    ghost = gto.M(atom=[["Ni", (0, 0, 0)], ["ghost-Mg@1", (0, 0, 5.5)]], charge=2, **common)
    nonrel = mol.intor("int1e_kin") + mol.intor("int1e_nuc") + mol.intor_symmetric("ECPscalar")
    light = lib.param.LIGHT_SPEED
    ni = slice(*mol.aoslice_by_atom()[0][2:])
    dev = {}
    try:
        for f in (30.0, 100.0):          # beyond ~100 x c the X2C decoupling loses digits to roundoff
            lib.param.LIGHT_SPEED = light * f
            dev[f] = np.abs(eng.x2c_hcore(mol, ghost) - nonrel)[ni, ni].max()
    finally:
        lib.param.LIGHT_SPEED = light
    assert dev[100.0] < 1e-3
    assert dev[30.0] / dev[100.0] == pytest.approx((100 / 30) ** 2, rel=0.02)   # relativistic terms ~ 1/c^2
    rel = eng.x2c_hcore(mol, ghost)
    assert np.abs(rel - nonrel)[ni, ni].max() > 1.0              # Ni 1s: relativity is not negligible
    ni_only = gto.M(atom=[["Ni", (0, 0, 0)]], basis="def2-svp", verbose=0, charge=2, spin=2)
    np.testing.assert_allclose(eng.x2c_hcore(ni_only), sfx2c1e.SpinFreeX2CHelper(ni_only).get_hcore(ni_only))


def test_ano_rcc_truncation():
    from atomx.providers import pyscf_embedded_cluster as eng

    b = eng.resolve_basis("ano-rcc[4s3p2d1f]", "O")
    assert [(sh[0], len(sh[1]) - 1) for sh in b] == [(0, 4), (1, 3), (2, 2), (3, 1)]
    assert eng.resolve_basis("def2-svp", "O") == "def2-svp"
    from atomx.providers.contract import ProviderContractError

    with pytest.raises(ProviderContractError):
        eng.resolve_basis("ano-rcc[30s]", "O")
