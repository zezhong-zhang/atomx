"""Physics and contract gates for the ORCA ligand-field adapter.

Gates
-----
  O1  Unitarity of real->spherical and spherical->jj transforms for l=0..3.
  O2  Relative row phases with atomx.embedding.abacus_cf.cubic_to_spherical_5.
  O3  Cubic d degeneracies and a synthetic spin-free f spectrum.
  O4  ORCA output parsers (version, coordinates, Loewdin/Mulliken charges,
      AILFT 5x5 d-block and 7x7 f-block in eV / cm^-1) and fail-closed guards.
  O5  ORCA 7.0.0 f-shell QDPT+SOC.
  O6  ORCA 7.0.0 d-shell spin-free and QDPT+SOC.
  O7  Low-symmetry couplings against all three ORCA LF-SOC generators.
"""

import numpy as np
import pytest

from atomx.constants import BOHR_RADIUS_M, HARTREE_CM1, HARTREE_EV
from atomx.embedding.abacus_cf import cubic_to_spherical_5
from atomx.providers.orca_adapter import (
    ligand_field_to_jj,
    orca_point_charges_bohr,
    parse_orca_ailft_matrix,
    parse_orca_atomic_charges,
    parse_orca_coordinates,
    parse_orca_version,
    real_to_spherical_transform,
    spherical_to_jj_transform,
)


@pytest.mark.parametrize("l", [0, 1, 2, 3])
def test_o1_transform_unitarity(l):
    """Real->spherical and spherical->jj transforms are strictly unitary."""
    T = real_to_spherical_transform(l)
    dim = 2 * l + 1
    assert T.shape == (dim, dim)
    assert np.allclose(T.conj().T @ T, np.eye(dim), atol=1e-14, rtol=0)
    assert np.allclose(T @ T.conj().T, np.eye(dim), atol=1e-14, rtol=0)

    U, labels = spherical_to_jj_transform(l)
    n_spin = 2 * dim
    assert U.shape == (n_spin, n_spin)
    assert len(labels) == n_spin
    assert np.allclose(
        np.einsum("ji,jk->ik", U.conj(), U), np.eye(n_spin), atol=1e-14, rtol=0
    )
    assert np.allclose(
        np.einsum("ij,kj->ik", U, U.conj()), np.eye(n_spin), atol=1e-14, rtol=0
    )


def test_o2_matches_abacus_cubic_to_spherical_5():
    """d-shell real->spherical transform matches abacus_cf up to dxz row sign."""
    T_orca = real_to_spherical_transform(2)
    T_abacus = cubic_to_spherical_5()
    # Both use Condon-Shortley; abacus_cf flips the overall phase of row 1 (dxz)
    row_signs = np.diag([1.0, -1.0, 1.0, 1.0, 1.0])
    assert np.allclose(T_orca, row_signs @ T_abacus, atol=1e-14, rtol=0)


def test_o3_oh_degeneracy_and_unit_conversion():
    """Preserve cubic 5d degeneracies and spin doubling of arbitrary 4f levels."""
    # O_h d-block: t2g (dxz, dyz, dxy) at -0.4 * 10Dq, eg (dz2, dx2-y2) at +0.6 * 10Dq
    ten_dq_cm1 = 16800.0  # synthetic input
    h_d = np.diag([+0.6, -0.4, -0.4, +0.6, -0.4]) * ten_dq_cm1
    h_jj, labels = ligand_field_to_jj(h_d, l=2, input_basis="orca_real", unit="cm-1")
    assert h_jj.shape == (10, 10)
    assert len(labels) == 10
    assert np.max(np.abs(h_jj - h_jj.conj().T)) < 1e-14

    evals_cm1 = np.linalg.eigvalsh(h_jj) * HARTREE_CM1
    # 6-fold degenerate t2g and 4-fold degenerate eg
    assert np.allclose(evals_cm1[:6], -0.4 * ten_dq_cm1, atol=1e-9, rtol=0)
    assert np.allclose(evals_cm1[6:], +0.6 * ten_dq_cm1, atol=1e-9, rtol=0)
    assert (evals_cm1[6] - evals_cm1[0]) == pytest.approx(ten_dq_cm1, rel=1e-12)

    # Synthetic f-block with arbitrary symmetric diagonal splitting preserves trace & spectrum
    h_f_ev = np.diag([-0.05, 0.01, 0.01, 0.02, -0.02, 0.015, 0.015])
    h_f_jj, f_labels = ligand_field_to_jj(
        h_f_ev, l=3, input_basis="orca_real", unit="eV"
    )
    assert h_f_jj.shape == (14, 14)
    assert len(f_labels) == 14
    evals_f_ev = np.linalg.eigvalsh(h_f_jj) * HARTREE_EV
    # Every spin-free level must be 2-fold Kramers degenerate
    expected = np.repeat(np.sort(np.diag(h_f_ev)), 2)
    assert np.allclose(evals_f_ev, expected, atol=1e-12, rtol=0)


def test_o4_orca_parsers_and_fail_closed():
    """Parse ORCA 7.0 coordinates, charges, and AILFT blocks; reject malformed input."""
    sample = """
                 Program Version 7.0.0  -  RELEASE   -

---------------------------------
CARTESIAN COORDINATES (ANGSTROEM)
---------------------------------
  Ce     0.000000    0.000000    0.000000
  Cl     2.750000    0.000000    0.000000
  Cl    -2.750000    0.000000    0.000000

-------------------------------------------
LOEWDIN ATOMIC CHARGES AND SPIN DENSITIES
-------------------------------------------
   0 Ce :    2.100000    0.980000
   1 Cl :   -0.850000    0.003000
   2 Cl :   -0.850000    0.003000

Sum of atomic charges:    0.400000

AILFT MATRIX ELEMENTS (eV)
                          0           1           2           3           4
    0               1.200000    0.000000    0.000000    0.000000    0.000000
    1               0.000000   -0.800000    0.000000    0.000000    0.000000
    2               0.000000    0.000000   -0.800000    0.000000    0.000000
    3               0.000000    0.000000    0.000000    1.200000    0.000000
    4               0.000000    0.000000    0.000000    0.000000   -0.800000
"""
    assert parse_orca_version(sample) == "7.0.0"
    coords = parse_orca_coordinates(sample)
    assert len(coords) == 3
    assert coords[0] == ("Ce", (0.0, 0.0, 0.0))
    assert coords[1] == ("Cl", (2.75, 0.0, 0.0))

    charges = parse_orca_atomic_charges(sample, scheme="loewdin")
    assert charges == [("Ce", 2.1), ("Cl", -0.85), ("Cl", -0.85)]

    r_site, ligs = orca_point_charges_bohr(coords, charges, center_index=0)
    assert r_site == (0.0, 0.0, 0.0)
    assert len(ligs) == 2
    expected_bohr = 2.75 / (BOHR_RADIUS_M * 1e10)
    assert ligs[0][0] == pytest.approx(-0.85)
    assert ligs[0][1][0] == pytest.approx(expected_bohr, rel=1e-12)

    mat_ha, unit = parse_orca_ailft_matrix(sample, shell="d")
    assert unit == "eV"
    assert mat_ha.shape == (5, 5)
    assert (mat_ha[0, 0] - mat_ha[1, 1]) * HARTREE_EV == pytest.approx(2.0, rel=1e-12)

    # Fail-closed checks
    with pytest.raises(ValueError, match="missing"):
        parse_orca_coordinates("no coordinates here")
    with pytest.raises(ValueError, match="not Hermitian"):
        ligand_field_to_jj(
            np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), l=1
        )
    with pytest.raises(ValueError, match="expected"):
        ligand_field_to_jj(np.eye(3), l=2)


# ORCA 7.0.0 fixed orbitals, job 133499578, 02b_cecl6_cas17_ailft.out
_F_BLOCK = """
AILFT MATRIX ELEMENTS (NEVPT2)
--------------------------------

Orbital          f0         f+1        f-1        f+2        f-2        f+3        f-3
  f0          -0.410212  -0.000007   0.000010   0.000002  -0.000001  -0.000014  -0.000023
  f+1         -0.000007  -0.411470   0.000000   0.000002   0.000007   0.001079   0.000001
  f-1          0.000010   0.000000  -0.411468   0.000002  -0.000007  -0.000001  -0.001080
  f+2          0.000002   0.000002   0.000002  -0.413074   0.000000  -0.000005   0.000006
  f-2         -0.000001   0.000007  -0.000007   0.000000  -0.414440   0.000012   0.000010
  f+3         -0.000014   0.001079  -0.000001  -0.000005   0.000012  -0.412201   0.000002
  f-3         -0.000023   0.000001  -0.001080   0.000006   0.000010   0.000002  -0.412200
"""

# ORCA 7.0.0 fixed orbitals, job 133502434, 04_cecl6_cas15_dorbs.out
_D_BLOCK = """
AILFT MATRIX ELEMENTS (NEVPT2)
--------------------------------

Ligand field one-electron matrix VLFT (a.u.) :
Orbital          dz2        dxz        dyz        dx2-y2     dxy
  dz2         -0.106467  -0.000010   0.000010   0.000001  -0.000002
  dxz         -0.000010  -0.195749   0.000000  -0.000008  -0.000000
  dyz          0.000010   0.000000  -0.195747  -0.000011  -0.000000
  dx2-y2       0.000001  -0.000008  -0.000011  -0.106852  -0.000001
  dxy         -0.000002  -0.000000  -0.000000  -0.000001  -0.195841
"""

# ORCA 7.0.0 optimized orbitals, job 133505883, opt_f7.out
_F_BLOCK_OPT = """
AILFT MATRIX ELEMENTS (NEVPT2)
--------------------------------

Orbital          f0         f+1        f-1        f+2        f-2        f+3        f-3
  f0          -0.434985   0.000001  -0.000000   0.000000  -0.000000   0.000002   0.000000
  f+1          0.000001  -0.436587  -0.000003  -0.000002   0.000000   0.001256  -0.000003
  f-1         -0.000000  -0.000003  -0.436609  -0.000009  -0.000000   0.000003  -0.001257
  f+2          0.000000  -0.000002  -0.000009  -0.437564   0.000000   0.000001  -0.000007
  f-2         -0.000000   0.000000  -0.000000   0.000000  -0.438743   0.000000   0.000000
  f+3          0.000002   0.001256   0.000003   0.000001   0.000000  -0.435935   0.000001
  f-3          0.000000  -0.000003  -0.001257  -0.000007   0.000000   0.000001  -0.435956
"""

# ORCA 7.0.0 optimized orbitals, job 133505884, opt_d5.out
_D_BLOCK_OPT = """
AILFT MATRIX ELEMENTS (NEVPT2)
--------------------------------

Ligand field one-electron matrix VLFT (a.u.) :
Orbital          dz2        dxz        dyz        dx2-y2     dxy
  dz2         -0.109422  -0.000000   0.000000   0.000001  -0.000000
  dxz         -0.000000  -0.193999  -0.000000  -0.000000   0.000000
  dyz          0.000000  -0.000000  -0.194001  -0.000000   0.000000
  dx2-y2       0.000001  -0.000000  -0.000000  -0.109425   0.000000
  dxy         -0.000000   0.000000   0.000000   0.000000  -0.194000
"""


def _check_qdpt_doublets(h, l, zeta, reference):
    # Compare a scalar SOC model to ORCA QDPT with NEVPT2 diagonal energies.
    jj, labels = ligand_field_to_jj(h, l)
    soc = np.diag([(l + 0.5) * zeta if k == -(l + 1) else 0 for k, _ in labels])
    e = np.linalg.eigvalsh(jj * HARTREE_CM1 + soc)
    np.testing.assert_allclose(e[::2], e[1::2], atol=1e-8, rtol=0)
    rms = np.sqrt(np.mean((e[::2] - e[0] - reference) ** 2))
    assert rms < 5.0, f"ORCA scalar SOC RMS={rms:.3f} cm^-1"


@pytest.mark.parametrize(
    "block, zeta, reference",
    [
        (
            _F_BLOCK,
            543.9,
            [0.0, 343.287, 569.217, 1886.326, 2193.064, 2343.109, 2598.899],
        ),
        (
            _F_BLOCK_OPT,
            547.8,
            [0.0, 443.001, 445.075, 1899.996, 2285.276, 2287.329, 2597.667],
        ),
    ],
    ids=["fixed", "optimized"],
)
def test_o5_real_orca7_cecl6_nevpt2_ailft_soc_gate(block, zeta, reference):
    h, tag = parse_orca_ailft_matrix(block, shell="f", method="NEVPT2")
    assert tag == "NEVPT2"
    assert h.shape == (7, 7)
    _check_qdpt_doublets(h, 3, zeta, reference)


@pytest.mark.parametrize(
    "block, zeta, reference, spin_free, gap",
    [
        (
            _D_BLOCK,
            474.9,
            [0.0, 15.731, 733.206, 19795.58, 19879.748],
            [0.0, 20.2, 20.6, 19530.8, 19615.3],
            19559.5,
        ),
        (
            _D_BLOCK_OPT,
            812.3,
            [0.0, 0.177, 1273.401, 19073.246, 19073.955],
            [0.0, 0.2, 0.3, 18562.3, 18563.0],
            18562.5,
        ),
    ],
    ids=["fixed", "optimized"],
)
def test_o6_real_orca7_cecl6_dorbs(block, zeta, reference, spin_free, gap):
    h, tag = parse_orca_ailft_matrix(block, shell="d", method="NEVPT2")
    assert tag == "NEVPT2"
    levels = np.linalg.eigvalsh(h) * HARTREE_CM1
    # ORCA prints six decimals in Ha and one in cm^-1.
    np.testing.assert_allclose(levels - levels[0], spin_free, atol=0.25, rtol=0)
    assert levels[3:].mean() - levels[:3].mean() == pytest.approx(gap, abs=0.25)
    _check_qdpt_doublets(h, 2, zeta, reference)


@pytest.mark.parametrize("l", [2, 3])
def test_o7_signed_low_symmetry_couplings(l):
    # Upper triangles of ORCA 7.0.0 LF-SOC-X/Y/Z, cm^-1, jobs 133502434
    # and 133499578. Each (row, column, value) refers to ORCA real order.
    if l == 2:
        a, b = 822.628131, 474.944573
        axes = [
            [(0, 2, a), (1, 4, b), (2, 3, -b)],
            [(0, 1, -a), (1, 3, -b), (2, 4, -b)],
            [(1, 2, -b), (3, 4, -949.889146)],
        ]
    else:
        a, b, c = 1332.239986, 859.957213, 666.119993
        axes = [
            [(0, 2, a), (1, 4, b), (2, 3, -b), (3, 6, -c), (4, 5, c)],
            [(0, 1, -a), (1, 3, -b), (2, 4, -b), (3, 5, c), (4, 6, c)],
            [(1, 2, -543.884697), (3, 4, -1087.769393), (5, 6, -1631.654090)],
        ]
    n = 2 * l + 1
    real = np.zeros((3, n, n), complex)
    for op, entries in zip(real, axes, strict=True):
        for i, j, value in entries:
            op[i, j], op[j, i] = 1j * value, -1j * value
    # Diagonalize Lz and fix the relative phases with positive ladder elements.
    # This reconstructs <a|m> independently of the adapter's sign table.
    x, y, z = real / (-axes[2][0][2])
    m, basis = np.linalg.eigh(z)
    np.testing.assert_allclose(m, np.arange(-l, l + 1), atol=1e-8, rtol=0)
    for j in range(n - 1):
        step = basis[:, j + 1].conj() @ (x + 1j * y) @ basis[:, j]
        basis[:, j + 1] *= step / abs(step)
    for i, j in zip(*np.triu_indices(n, 1), strict=True):
        h = np.zeros((n, n))
        h[i, j] = h[j, i] = 1.0
        actual, _ = ligand_field_to_jj(h, l)
        target, _ = ligand_field_to_jj(
            basis.conj().T @ h @ basis, l, input_basis="complex_spherical"
        )
        np.testing.assert_allclose(actual, target, atol=1e-8, rtol=0)


def test_orca_rejects_malformed_blocks():
    with pytest.raises(ValueError, match="incomplete"):
        parse_orca_ailft_matrix(
            "AILFT MATRIX ELEMENTS (eV)\n" + _D_BLOCK, shell="d", method="eV"
        )
    with pytest.raises(ValueError, match="unit"):
        parse_orca_ailft_matrix(_D_BLOCK.replace("NEVPT2", "kJ/mol"), shell="d")
    with pytest.raises(ValueError, match="finite"):
        parse_orca_ailft_matrix(_D_BLOCK.replace("-0.106467", "NaN"), shell="d")
    with pytest.raises(ValueError, match="finite"):
        ligand_field_to_jj(np.diag([np.nan, 0.0, 0.0]), 1)
    with pytest.raises(ValueError):
        parse_orca_coordinates(
            "CARTESIAN COORDINATES (ANGSTROEM)\nCe 0 0 0\nCl 1 *** 2"
        )
    with pytest.raises(ValueError):
        parse_orca_atomic_charges(
            "LOEWDIN ATOMIC CHARGES\n0 Ce: 1.0\n1 Cl: ***\n2 Cl: -0.5"
        )


def test_ailft_select_method_and_reorder_named_rows():
    casscf = _D_BLOCK.replace("NEVPT2", "CASSCF").replace("-0.106467", "-0.2")
    rows = casscf.strip().splitlines()
    # Reverse both rows and columns, leaving the following NEVPT2 table intact.
    for i in range(-6, 0):
        key, *values = rows[i].split()
        rows[i] = " ".join([key, *reversed(values)])
    rows[-5:] = reversed(rows[-5:])
    text = "\n".join(rows) + _D_BLOCK
    matrix, method = parse_orca_ailft_matrix(text, shell="d", method="casscf")
    assert method == "CASSCF"
    assert matrix[0, 0] == -0.2
    assert matrix[0, 2] == 0.000010
    final, method = parse_orca_ailft_matrix(text, shell="d")
    assert method == "NEVPT2" and final[0, 0] == -0.106467
    with pytest.raises(ValueError, match="incomplete"):
        parse_orca_ailft_matrix(text, shell="f")


def test_numeric_split_columns_and_invalid_entries():
    expected = np.diag(np.arange(7))
    lines = ["AILFT MATRIX ELEMENTS (cm^-1)"]
    for columns in (range(4), range(4, 7)):
        lines.append(" ".join(map(str, columns)))
        lines.extend(
            " ".join(map(str, [i, *row[columns]])) for i, row in enumerate(expected)
        )
    h, _ = parse_orca_ailft_matrix("\n".join(lines))
    np.testing.assert_allclose(h * HARTREE_CM1, expected, atol=1e-14, rtol=0)
    with pytest.raises(ValueError, match="duplicate"):
        parse_orca_ailft_matrix("\n".join(lines[:3] + lines[2:]))
    with pytest.raises(ValueError, match="symmetric"):
        parse_orca_ailft_matrix(_D_BLOCK.replace("-0.000010", "0.0", 1), shell="d")


def test_last_mulliken_block_and_nonzero_site():
    sample = """MULLIKEN ATOMIC CHARGES
0 Ce: 0.0

MULLIKEN ATOMIC CHARGES AND SPIN POPULATIONS
0 Cl: -0.72  0.00
1 Ce: +0.72  1.00
Sum of atomic charges: 0.0000
"""
    charges = parse_orca_atomic_charges(sample, scheme="mulliken")
    assert charges == [("Cl", -0.72), ("Ce", 0.72)]
    coords = [("Cl", (0, 0, 1)), ("Ce", (0, 1, 0))]
    site, ligands = orca_point_charges_bohr(coords, charges, center_index=1)
    assert site[1] == pytest.approx(1 / (BOHR_RADIUS_M * 1e10))
    assert ligands == [(-0.72, (0, 0, site[1]))]
    with pytest.raises(ValueError, match="mismatch"):
        orca_point_charges_bohr(coords, charges[::-1])
    with pytest.raises(ValueError, match="finite"):
        orca_point_charges_bohr(coords, [("Cl", np.inf), charges[1]])
