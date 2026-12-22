"""ABACUS LCAO real-space Hamiltonian -> k-space, Loewdin basis, correlated d projector.

Input: the H(R)/S(R) pair written with ``out_mat_hs2 1`` (H in Ry, S dimensionless;
``hr_sr_paths`` finds it), plus STRU and the .orb files to recover the orbital layout.

CSR block format before v3.11 (``data-HR-sparse_SPIN0.csr`` / ``data-SR-sparse_SPIN0.csr``):
header lines ``STEP``, ``Matrix Dimension``, ``Matrix number``; then per R: ``Rx Ry Rz nnz``;
if nnz > 0 three lines follow: values, column indices, row pointers (length N+1).
From v3.11 (``hrs1_nao.csr`` / ``sr_nao.csr``): a header with ``number of localized basis``
and the lattice, then per R the same three arrays under ``# CSR values`` / ``# CSR column
indices`` / ``# CSR row pointers``, wrapped over several lines (same values and units;
NiO PBE H(k) spectra agree with v3.10 to 5e-6 eV).  Eigenvalues: ``istate.info`` before
v3.11, ``eig_occ.txt`` from v3.11.  Hybrid-functional inputs were renamed in v3.11:
``exx_hybrid_alpha`` / ``exx_hse_omega`` -> ``exx_erfc_alpha`` / ``exx_erfc_omega``
(full-range Fock: ``exx_fock_alpha``).

ABACUS LCAO orbital order: for each atom (in STRU order), for L = 0..Lmax,
for each zeta N, for m in ABACUS order; for L = 2 the m order is
dz2, dxz, dyz, dx2-y2, dxy (same convention as ``abacus_cf``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from atomx.embedding.abacus_cf import ABACUS_TO_CUBIC_SIGN

RY_EV = 13.605693122994


def read_csr(path) -> dict:
    """{R: dense matrix} from an ABACUS sparse H(R)/S(R) file (units as written: Ry for H).

    Reads both the pre-3.11 layout (``data-HR-sparse_SPIN0.csr``: one line each of values,
    column indices and row pointers after ``Rx Ry Rz nnz``) and the v3.11 layout
    (``hrs1_nao.csr`` / ``sr_nao.csr``: a lattice header, then per R the three blocks under
    ``# CSR values`` / ``# CSR column indices`` / ``# CSR row pointers``, wrapped over lines)."""
    text = Path(path).read_text()
    if "# CSR values" in text:
        return _read_csr_v311(text)
    lines = text.split("\n")
    i = 0
    dim = None
    out = {}
    while i < len(lines):
        ln = lines[i].strip()
        if ln.startswith("Matrix Dimension"):
            dim = int(ln.split(":")[1])
            i += 1
            continue
        if not ln or ln.startswith("STEP") or ln.startswith("Matrix number"):
            i += 1
            continue
        parts = ln.split()
        if len(parts) == 4 and dim is not None:
            R = tuple(int(x) for x in parts[:3])
            nnz = int(parts[3])
            M = np.zeros((dim, dim))
            if nnz > 0:
                vals = np.array(lines[i + 1].split(), float)
                cols = np.array(lines[i + 2].split(), int)
                ptr = np.array(lines[i + 3].split(), int)
                for r in range(dim):
                    sl = slice(ptr[r], ptr[r + 1])
                    M[r, cols[sl]] = vals[sl]
                i += 4
            else:
                i += 1
            out[R] = M
            continue
        i += 1
    return out


def hr_sr_paths(out) -> tuple[Path, Path]:
    """H(R) and S(R) files of an ABACUS OUT.* directory: ``data-HR/SR-sparse_SPIN0.csr`` before
    v3.11, ``hrs1_nao.csr`` / ``sr_nao.csr`` from v3.11 (both read by read_csr)."""
    out = Path(out)
    for hr, sr in (("data-HR-sparse_SPIN0.csr", "data-SR-sparse_SPIN0.csr"), ("hrs1_nao.csr", "sr_nao.csr")):
        if (out / hr).exists() and (out / sr).exists():
            return out / hr, out / sr
    raise FileNotFoundError(f"no H(R)/S(R) csr pair in {out}")


def _read_csr_v311(text: str) -> dict:
    m = re.search(r"^\s*(\d+)\s*#\s*number of localized basis", text, re.M)
    if m is None:
        raise ValueError("v3.11 csr: no 'number of localized basis' header")
    dim = int(m.group(1))
    body = text[text.index("CSR Format"):]
    body = body[body.index("\n", body.rindex("#---")) + 1:]   # after the format box
    out, cur, block = {}, None, None
    parts: dict = {}

    def close():
        if cur is None:
            return
        R, nnz = cur
        M = np.zeros((dim, dim))
        if nnz:
            vals = np.array(parts["values"], float)
            cols = np.array(parts["column"], int)
            ptr = np.array(parts["row"], int)
            if len(vals) != nnz or len(ptr) != dim + 1:
                raise ValueError(f"v3.11 csr: inconsistent block at R={R}")
            for r in range(dim):
                sl = slice(ptr[r], ptr[r + 1])
                M[r, cols[sl]] = vals[sl]
        out[R] = M

    for ln in body.split("\n"):
        t = ln.strip()
        if not t:
            continue
        if t.startswith("#"):
            block = "values" if "values" in t else "column" if "column" in t else "row" if "row" in t else block
            continue
        tok = t.split()
        if block in (None, "row") and len(tok) == 4 and (cur is None or len(parts.get("row", [])) == dim + 1):
            close()
            cur, block, parts = (tuple(int(x) for x in tok[:3]), int(tok[3])), None, {"values": [], "column": [], "row": []}
            continue
        parts[block].extend(tok)
    close()
    return out


def orbital_counts(orb_file) -> list[int]:
    """Number of zetas per L from an ABACUS .orb header."""
    txt = Path(orb_file).read_text()
    counts = []
    for name in "SPDFGH":
        m = re.search(rf"Number of {name}orbital-->\s*(\d+)", txt)
        if not m:
            break
        counts.append(int(m.group(1)))
    return counts


@dataclass
class Layout:
    labels: list  # one entry per basis function: (atom_index, species, L, zeta, m)
    atoms: list  # [(species, frac_pos)]

    def index(self, atom, L, zeta=None):
        return [
            i
            for i, (a, _, l, z, _) in enumerate(self.labels)
            if a == atom and l == L and (zeta is None or z == zeta)
        ]


def parse_layout(stru, orbital_dir) -> Layout:
    txt = Path(stru).read_text().split("\n")
    species, orbs = [], []
    sec = None
    atoms = []
    i = 0
    while i < len(txt):
        ln = txt[i].strip()
        if ln in (
            "ATOMIC_SPECIES",
            "NUMERICAL_ORBITAL",
            "LATTICE_CONSTANT",
            "LATTICE_VECTORS",
            "ATOMIC_POSITIONS",
        ):
            sec = ln
            i += 1
            continue
        if sec == "ATOMIC_SPECIES" and ln:
            species.append(ln.split()[0])
        elif sec == "NUMERICAL_ORBITAL" and ln:
            orbs.append(ln.split()[0])
        elif sec == "ATOMIC_POSITIONS" and ln and ln not in ("Direct", "Cartesian"):
            sp = ln
            if sp in species:
                nat = int(txt[i + 2].split()[0])
                for k in range(nat):
                    pos = np.array(txt[i + 3 + k].split()[:3], float)
                    atoms.append((sp, pos))
                i += 3 + nat
                continue
        i += 1
    counts = {sp: orbital_counts(Path(orbital_dir) / o) for sp, o in zip(species, orbs, strict=True)}
    labels = []
    for a, (sp, _) in enumerate(atoms):
        for L, nz in enumerate(counts[sp]):
            for z in range(nz):
                for m in range(2 * L + 1):
                    labels.append((a, sp, L, z, m))
    return Layout(labels=labels, atoms=atoms)


def kmesh(n: int) -> np.ndarray:
    g = np.arange(n) / n
    return np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)


def fourier(MR: dict, ks: np.ndarray) -> np.ndarray:
    Rs = np.array(list(MR.keys()), float)
    Ms = np.stack(list(MR.values()))
    ph = np.exp(2j * np.pi * ks @ Rs.T)  # (nk, nR)
    return np.einsum("kr,rij->kij", ph, Ms, optimize=True)


def lowdin_hk(HR: dict, SR: dict, ks: np.ndarray):
    """Orthonormal (Loewdin) H(k) in eV, plus S^{-1/2} for projections."""
    Hk = fourier(HR, ks) * RY_EV
    Sk = fourier(SR, ks)
    Hk = 0.5 * (Hk + Hk.conj().transpose(0, 2, 1))
    Sk = 0.5 * (Sk + Sk.conj().transpose(0, 2, 1))
    w, U = np.linalg.eigh(Sk)
    if w.min() <= 0:
        raise ValueError(f"overlap not positive definite (min eig {w.min():.2e})")
    Sm12 = np.einsum("kij,kj,klj->kil", U, w**-0.5, U.conj(), optimize=True)
    Hl = Sm12 @ Hk @ Sm12
    return 0.5 * (Hl + Hl.conj().transpose(0, 2, 1)), Sm12


def natural_d_projector(
    Hl: np.ndarray, layout: Layout, atom: int, n_electrons: float, nspin_deg: int = 2
):
    """Correlated d subspace: for each cubic m, the zeta combination with the largest
    PBE occupation (natural orbital of the 2x2 zeta block). Returns W (nbasis x 5),
    columns in the atomx cubic basis (dz2, dxz, dyz, dx2-y2, dxy of
    cubic_to_spherical_5: gauge-fixed phase, ABACUS dxy sign converted), plus
    mu_PBE and n_d."""
    E, V = np.linalg.eigh(Hl)
    mu = fermi_level(E, n_electrons, nspin_deg)
    occ = (mu > E).astype(float)
    rho = np.einsum("kin,kn,kjn->ij", V, occ, V.conj(), optimize=True) / len(Hl)
    nb = Hl.shape[1]
    W = np.zeros((nb, 5), complex)
    zetas = sorted({z for (a, _, L, z, _) in layout.labels if a == atom and L == 2})
    for m in range(5):
        idx = [
            i
            for i, (a, _, L, z, mm) in enumerate(layout.labels)
            if a == atom and L == 2 and mm == m
        ]
        blk = rho[np.ix_(idx, idx)]
        ev, ec = np.linalg.eigh(blk)
        v = ec[:, -1]
        # eigh fixes each column only up to a phase; an arbitrary sign/phase
        # per cubic m scrambles the off-diagonal d-block (a gauge that is NOT a
        # rotation) -> wrong low-symmetry crystal fields.  Fix the gauge: the
        # first-zeta coefficient is real positive for every m, so all five
        # columns share the radial-function convention of the cubic harmonics.
        ph = v[0] / abs(v[0]) if abs(v[0]) > 1e-12 else 1.0
        # ABACUS dxy = -(atomx dxy): express the columns in the atomx cubic basis
        W[idx, m] = v / ph * ABACUS_TO_CUBIC_SIGN[m]
    n_d = nspin_deg * np.real(np.trace(W.conj().T @ rho @ W))
    return W, mu, float(n_d), len(zetas)


def fermi_level(E: np.ndarray, n_electrons: float, nspin_deg: int = 2) -> float:
    e = np.sort(E.ravel())
    nk = E.shape[0]
    n_states = int(round(n_electrons / nspin_deg * nk))
    return 0.5 * (e[n_states - 1] + e[n_states])
