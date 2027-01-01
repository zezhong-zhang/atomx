"""Read ORCA ligand-field tables for atomx.

Bridges ORCA molecular calculations (geometry optimization, Mulliken/Loewdin
charges, and AILFT / effective d- or f-block ligand-field matrices) into
atomx's relativistic jj-spinor basis and crystal-field/chiroptical solvers.

This file reader does not implement ElectronicStructureProvider. The caller
validates job convergence, geometry, energy references and SOC coverage.

Conventions:
* Energies leave this module in **Hartree** atomic units.
* Coordinates leave point-charge helpers in **bohr** (conversion from ORCA
  Angstrom uses ``BOHR_RADIUS_M``).
* Real-harmonic to complex-spherical transformations use the Condon-Shortley
  phase convention matching ``atomx.methods.csf.crystal_field`` and
  ``atomx.embedding.abacus_cf``.
* Missing or malformed ORCA blocks fail closed with ``ValueError``.
"""

from __future__ import annotations

import math
import re
from typing import List, Optional, Sequence, Tuple

import numpy as np

from atomx.angular.clebsch import clebsch_gordan
from atomx.angular.recoupling import twoj_of_kappa
from atomx.constants import BOHR_RADIUS_M, HARTREE_CM1, HARTREE_EV

__all__ = [
    "ORCA_D_ORDER",
    "ORCA_F_ORDER",
    "ORCA_F_TO_CS_SIGN",
    "real_to_spherical_transform",
    "spherical_to_jj_transform",
    "ligand_field_to_jj",
    "parse_orca_version",
    "parse_orca_coordinates",
    "parse_orca_atomic_charges",
    "parse_orca_ailft_matrix",
    "orca_point_charges_bohr",
]

# Standard ORCA AILFT / real spherical harmonic ordering
ORCA_D_ORDER: Tuple[str, ...] = ("dz2", "dxz", "dyz", "dx2-y2", "dxy")
ORCA_F_ORDER: Tuple[str, ...] = ("f0", "f+1", "f-1", "f+2", "f-2", "f+3", "f-3")

# ORCA 7.0.0 LF-SOC-X/Y/Z integrals fix the relative f phases. Both
# |m|=3 harmonics change sign relative to the real CS combinations below.
ORCA_F_TO_CS_SIGN = (1, 1, 1, 1, 1, -1, -1)

_ANGSTROM_TO_BOHR = 1.0 / (BOHR_RADIUS_M * 1e10)


def real_to_spherical_transform(l: int) -> np.ndarray:
    """Unitary matrix ``T`` from ORCA real harmonics to complex ``|l, m>``.

    Rows follow ORCA real-harmonic order:
        ``m=0, (m=1 cos, m=1 sin), (m=2 cos, m=2 sin), ..., (m=l cos, m=l sin)``
    Columns follow complex spherical harmonics ``m = -l, ..., +l`` in
    Condon-Shortley phase convention (``Y_{l,-m} = (-1)^m conj(Y_{l,m})``):
        ``|l, m; c> = (|l, -m> + (-1)^m |l, +m>) / sqrt(2)``
        ``|l, m; s> = i (|l, -m> - (-1)^m |l, +m>) / sqrt(2)``

    Each row stores ket coefficients T[a,m] = <m|a>. The f rows also
    include ORCA_F_TO_CS_SIGN. Thus H_sph = T.T @ H_real @ T.conj().
    Using the adjoint on the left reflects the sine harmonics.
    """
    if l < 0:
        raise ValueError(f"angular momentum l must be >= 0, got {l}")
    dim = 2 * l + 1
    T = np.zeros((dim, dim), dtype=np.complex128)
    s2 = 1.0 / math.sqrt(2.0)
    # Row 0: m = 0
    T[0, l] = 1.0
    row = 1
    for m in range(1, l + 1):
        sign = -1.0 if (m % 2) else 1.0
        # cosine row: (|l,-m> + (-1)^m |l,+m>) / sqrt(2)
        T[row, l - m] = s2
        T[row, l + m] = sign * s2
        row += 1
        # sine row: i (|l,-m> - (-1)^m |l,+m>) / sqrt(2)
        T[row, l - m] = 1j * s2
        T[row, l + m] = -1j * sign * s2
        row += 1
    if l == 3:
        T *= np.asarray(ORCA_F_TO_CS_SIGN)[:, None]
    return T


def spherical_to_jj_transform(l: int) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """Unitary matrix ``U`` from ``|l, m_l, m_s>`` to relativistic ``|kappa, m2>``.

    Row order (spin-orbital basis): ``ml = -l..+l``, inner spin ``ms = +1/2, -1/2``.
    Column order (jj spinors):
        - for ``l > 0``: ``kappa = l`` (``j = l - 1/2``), then ``kappa = -(l+1)``
          (``j = l + 1/2``), each with ``m2`` in ascending order.
        - for ``l == 0``: ``kappa = -1`` (``j = 1/2``).

    A spin-free spherical operator ``H_sph`` (shape ``(2l+1, 2l+1)``) maps into
    the jj-spinor basis via ``H_jj = U.conj().T @ np.kron(H_sph, np.eye(2)) @ U``.
    """
    if l < 0:
        raise ValueError(f"angular momentum l must be >= 0, got {l}")
    kappas = [-1] if l == 0 else [l, -(l + 1)]
    jj_labels: List[Tuple[int, int]] = [
        (kap, m2)
        for kap in kappas
        for m2 in range(-twoj_of_kappa(kap), twoj_of_kappa(kap) + 1, 2)
    ]
    n_spin = 2 * (2 * l + 1)
    U = np.zeros((n_spin, n_spin), dtype=np.complex128)
    for col, (kap, m2) in enumerate(jj_labels):
        tj = twoj_of_kappa(kap)
        for im, ml in enumerate(range(-l, l + 1)):
            for ispin, ms2 in enumerate((1, -1)):
                row = 2 * im + ispin
                U[row, col] = clebsch_gordan(2 * l, 2 * ml, 1, ms2, tj, m2)
    return U, jj_labels


def _unit_to_hartree(unit: str) -> float:
    key = unit.strip().lower()
    if key in ("ha", "hartree", "eh", "au"):
        return 1.0
    if key in ("ev",):
        return 1.0 / HARTREE_EV
    if key in ("cm-1", "cm^-1", "cm1", "wavenumber"):
        return 1.0 / HARTREE_CM1
    raise ValueError(f"unsupported energy unit {unit!r}")


def ligand_field_to_jj(
    h_matrix: np.ndarray,
    l: int,
    *,
    input_basis: str = "orca_real",
    unit: str = "hartree",
) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """Convert a ``(2l+1) x (2l+1)`` ligand-field matrix into the jj-spinor basis.

    Parameters
    ----------
    h_matrix : ndarray, shape (2l+1, 2l+1)
        Hermitian one-electron effective ligand-field Hamiltonian.
    l : int
        Orbital angular momentum (2 for d-shell, 3 for f-shell).
    input_basis : {"orca_real", "complex_spherical"}
        Basis of ``h_matrix``.
    unit : {"hartree", "eV", "cm-1"}
        Energy unit of ``h_matrix``; output is always in **Hartree**.

    Returns
    -------
    h_jj : ndarray of complex128, shape (4l+2, 4l+2)
        Hermitian ligand-field matrix in the ``(kappa, m2)`` jj-spinor basis
        (in Hartree).
    jj_labels : list of (kappa, m2)
        Spinor ordering corresponding to rows/columns of ``h_jj``.
    """
    dim = 2 * l + 1
    H = np.asarray(h_matrix, dtype=np.complex128)
    if H.shape != (dim, dim):
        raise ValueError(f"expected ({dim}, {dim}) matrix for l={l}, got {H.shape}")
    if not np.isfinite(H).all():
        raise ValueError("expected finite ligand-field matrix elements")
    if not np.allclose(H, H.conj().T, rtol=1e-12, atol=1e-12):
        raise ValueError("input ligand-field matrix is not Hermitian")

    scale = _unit_to_hartree(unit)
    H = H * scale

    if input_basis == "orca_real":
        T = real_to_spherical_transform(l)
        H_sph = T.T @ H @ T.conj()
    elif input_basis == "complex_spherical":
        H_sph = H
    else:
        raise ValueError(
            f"input_basis must be 'orca_real' or 'complex_spherical', got {input_basis!r}"
        )

    U, jj_labels = spherical_to_jj_transform(l)
    H_spin = np.kron(H_sph, np.eye(2, dtype=np.complex128))
    # Explicit contractions keep the tiny complex products off BLAS paths
    # that raise spurious floating-point warnings on Apple arm64.
    right = np.einsum("ij,jb->ib", H_spin, U)
    H_jj = np.einsum("ia,ib->ab", U.conj(), right)
    # Round off residual asymmetry after checking the input.
    H_jj = 0.5 * (H_jj + H_jj.conj().T)
    return H_jj, jj_labels


def parse_orca_version(text: str) -> Optional[str]:
    """Extract ORCA program version string if present."""
    m = re.search(r"Program Version\s+([0-9]+\.[0-9]+\.[0-9]+)", text)
    return m.group(1) if m else None


def parse_orca_coordinates(text: str) -> List[Tuple[str, Tuple[float, float, float]]]:
    """Parse the last ``CARTESIAN COORDINATES (ANGSTROEM)`` block from ORCA output."""
    marker = "CARTESIAN COORDINATES (ANGSTROEM)"
    idx = text.rfind(marker)
    if idx < 0:
        raise ValueError(f"ORCA output missing {marker!r} block")
    lines = text[idx:].splitlines()
    coords: List[Tuple[str, Tuple[float, float, float]]] = []
    for line in lines[1:]:
        s = line.strip()
        if not s or set(s) <= {"-", "="}:
            if coords:
                break
            continue
        parts = s.split()
        if len(parts) != 4 or not parts[0].isalpha():
            raise ValueError(f"malformed ORCA coordinate row {line!r}")
        x, y, z = map(float, parts[1:])
        if not all(map(math.isfinite, (x, y, z))):
            raise ValueError("expected finite ORCA coordinates")
        coords.append((parts[0], (x, y, z)))
    if not coords:
        raise ValueError("failed to parse any atoms from ORCA coordinates block")
    return coords


def parse_orca_atomic_charges(
    text: str,
    *,
    scheme: str = "loewdin",
) -> List[Tuple[str, float]]:
    """Parse the last Mulliken or Loewdin atomic charge block from ORCA output."""
    scheme_key = scheme.strip().lower()
    if scheme_key not in {"loewdin", "mulliken"}:
        raise ValueError(f"scheme must be 'loewdin' or 'mulliken', got {scheme!r}")
    idx = text.rfind(f"{scheme_key.upper()} ATOMIC CHARGES")
    if idx < 0:
        raise ValueError(f"ORCA output missing {scheme_key} atomic charges block")

    charges: List[Tuple[str, float]] = []
    line_re = re.compile(r"(\d+)\s+([A-Za-z]+)\s*:\s*(\S+)(?:\s+\S+)?")
    for line in text[idx:].splitlines()[1:]:
        s = line.strip()
        if not s or set(s) <= {"-", "="}:
            if charges:
                break
            continue
        if s.startswith("Sum of atomic"):
            break
        m = line_re.fullmatch(s)
        if not m or int(m[1]) != len(charges):
            raise ValueError(f"malformed or out-of-order ORCA charge row {line!r}")
        q = float(m[3])
        if not math.isfinite(q):
            raise ValueError("expected finite ORCA charges")
        charges.append((m[2], q))
    if not charges:
        raise ValueError(f"failed to parse charges from ORCA {scheme_key} block")
    return charges


def parse_orca_ailft_matrix(
    text: str,
    *,
    shell: str = "f",
    method: Optional[str] = None,
) -> Tuple[np.ndarray, str]:
    """Parse an ORCA AILFT one-electron ligand-field matrix block.

    Supports both:
    * ORCA 7.0.0 AILFT tables headed ``AILFT MATRIX ELEMENTS (NEVPT2)`` or
      ``AILFT MATRIX ELEMENTS (CASSCF)`` with named orbital labels
      (``f0, f+1, ...`` or ``dxy, ...``), reported in **Hartree (a.u.)**.
    * Unit-tagged numeric tables headed ``AILFT MATRIX ELEMENTS (eV|cm-1|au)``.

    Parameters
    ----------
    text : str
        ORCA output or an excerpt. The caller must check job convergence.
    shell : {"f", "d"}
        Active shell (7x7 for ``f``, 5x5 for ``d``).
    method : str, optional
        Optional tag filter (e.g. ``"NEVPT2"`` or ``"CASSCF"``) when multiple
        AILFT blocks appear in the same output; by default uses the last block.

    Returns
    -------
    matrix_ha : ndarray of float64, shape (2l+1, 2l+1)
        Symmetric ligand-field matrix in **Hartree** (ordered as
        :data:`ORCA_F_ORDER` for ``f`` or :data:`ORCA_D_ORDER` for ``d``).
    declared_tag : str
        Header tag (e.g. ``"NEVPT2"``, ``"CASSCF"``, or unit string).
    """
    shell_key = shell.strip().lower()
    if shell_key == "d":
        dim = 5
        expected_labels = ORCA_D_ORDER
    elif shell_key == "f":
        dim = 7
        expected_labels = ORCA_F_ORDER
    else:
        raise ValueError(f"shell must be 'd' or 'f', got {shell!r}")

    header_re = re.compile(r"AILFT MATRIX ELEMENTS\s*\(([^)]+)\)", re.IGNORECASE)
    matches = list(header_re.finditer(text))
    if method is not None:
        matches = [
            m for m in matches if m.group(1).strip().lower() == method.strip().lower()
        ]
    if not matches:
        raise ValueError("ORCA output missing 'AILFT MATRIX ELEMENTS (...)' block")
    match = matches[-1]
    raw_tag = match.group(1).strip()

    scale = (
        1.0 if raw_tag.upper() in {"CASSCF", "NEVPT2"} else _unit_to_hartree(raw_tag)
    )
    # Stop before the next header even when a method filter excluded it.
    next_block = header_re.search(text, match.end())
    end = next_block.start() if next_block else len(text)
    lines = text[match.end() : end].splitlines()
    mat = np.zeros((dim, dim), dtype=float)
    filled = np.zeros((dim, dim), dtype=bool)
    label_to_idx = {lbl.lower(): idx for idx, lbl in enumerate(expected_labels)}
    col_indices: List[int] = []

    for line in lines:
        s = line.strip()
        if not s or set(s) <= {"-", "="}:
            continue
        if s.startswith("Ligand field one-electron matrix VLFT (a.u.)") and scale == 1:
            continue
        label, *values = s.lower().split()
        if not col_indices:
            if label == "orbital" and all(v in label_to_idx for v in values):
                col_indices = [label_to_idx[v] for v in values]
            elif all(v.isdigit() for v in [label, *values]):
                col_indices = list(map(int, [label, *values]))
            else:
                break
            if (
                not col_indices
                or len(set(col_indices)) != len(col_indices)
                or max(col_indices) >= dim
                or filled[:, col_indices].any()
            ):
                raise ValueError("invalid or repeated AILFT column")
            continue
        row = int(label) if label.isdigit() else label_to_idx.get(label, dim)
        if row >= dim or len(values) != len(col_indices):
            break
        if filled[row, col_indices].any():
            raise ValueError("duplicate AILFT row")
        mat[row, col_indices] = [float(v) for v in values]
        filled[row, col_indices] = True
        if filled.all():
            break
        if filled[:, col_indices].all():
            col_indices = []

    if not filled.all():
        raise ValueError(
            f"incomplete {dim}x{dim} ORCA AILFT matrix (parsed {int(filled.sum())}/{dim * dim} entries)"
        )
    if not np.isfinite(mat).all():
        raise ValueError("expected finite AILFT matrix")
    mat_ha = mat * scale
    if not np.allclose(mat_ha, mat_ha.T, rtol=0, atol=1e-12):
        raise ValueError("parsed ORCA AILFT matrix is not symmetric")
    return 0.5 * (mat_ha + mat_ha.T), raw_tag


def orca_point_charges_bohr(
    coords_ang: Sequence[Tuple[str, Tuple[float, float, float]]],
    charges: Sequence[Tuple[str, float]],
    *,
    center_index: int = 0,
) -> Tuple[Tuple[float, float, float], List[Tuple[float, Tuple[float, float, float]]]]:
    """Build ``(r_site_bohr, [(q, (x, y, z)_bohr), ...])`` excluding center atom."""
    if len(coords_ang) != len(charges):
        raise ValueError(
            f"coordinate count ({len(coords_ang)}) != charge count ({len(charges)})"
        )
    if not (0 <= center_index < len(coords_ang)):
        raise IndexError(f"center_index {center_index} out of range")
    for (_, xyz), (_, q) in zip(coords_ang, charges, strict=True):
        if len(xyz) != 3 or not all(map(math.isfinite, (*xyz, q))):
            raise ValueError("expected three finite coordinates and a finite charge")
    r_site_ang = coords_ang[center_index][1]
    r_site_bohr = tuple(v * _ANGSTROM_TO_BOHR for v in r_site_ang)
    ligands: List[Tuple[float, Tuple[float, float, float]]] = []
    for idx, ((sym_c, xyz), (sym_q, q)) in enumerate(
        zip(coords_ang, charges, strict=True)
    ):
        if sym_c != sym_q:
            raise ValueError(
                f"element mismatch at atom {idx}: coord={sym_c!r} vs charge={sym_q!r}"
            )
        if idx == center_index:
            continue
        xyz_bohr = tuple(v * _ANGSTROM_TO_BOHR for v in xyz)
        ligands.append((float(q), xyz_bohr))
    return r_site_bohr, ligands
