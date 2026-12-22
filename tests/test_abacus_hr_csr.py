"""ABACUS sparse H(R)/S(R) reader: the pre-3.11 and the v3.11 layouts give the same matrices."""
import numpy as np

from atomx.embedding import abacus_hr as ah

RNG = np.random.default_rng(7)
DIM = 4
BLOCKS = {(0, 0, 0): RNG.normal(size=(DIM, DIM)), (1, 0, -1): np.zeros((DIM, DIM)),
          (-1, 2, 0): np.where(RNG.random((DIM, DIM)) < 0.4, RNG.normal(size=(DIM, DIM)), 0.0)}


def _csr(M):
    vals, cols, ptr = [], [], [0]
    for row in M:
        nz = np.nonzero(row)[0]
        vals += row[nz].tolist()
        cols += nz.tolist()
        ptr.append(len(vals))
    return vals, cols, ptr


def _old():
    out = ["STEP: 0", f"Matrix Dimension of H(R): {DIM}", f"Matrix number of H(R): {len(BLOCKS)}"]
    for R, M in BLOCKS.items():
        v, c, p = _csr(M)
        out.append(f"{R[0]} {R[1]} {R[2]} {len(v)}")
        if v:
            out += [" ".join(f"{x:.8e}" for x in v), " ".join(map(str, c)), " ".join(map(str, p))]
    return "\n".join(out) + "\n"


def _v311(wrap=3):
    def lines(xs, fmt):
        return [" " + " ".join(fmt(x) for x in xs[i:i + wrap]) for i in range(0, len(xs), wrap)]
    out = ["Ionic_Step 1  # ABACUS version: v3.11.0-beta15", " # print H matrix in real space H(R)",
           " 1 # number of spin directions", " 1 # spin index, E_Fermi = 15.3647 eV",
           f" {DIM} # number of localized basis", f" {len(BLOCKS)} # number of Bravais lattice vector R", "",
           " user_defined_lattice", " 4.17", " 0 0.5 0.5", "",
           " #------#", " #   CSR Format   #", " # values, column indices, row pointers. #", " #------#", ""]
    for R, M in BLOCKS.items():
        v, c, p = _csr(M)
        out.append(f" {R[0]} {R[1]} {R[2]} {len(v)}")
        out += [" # CSR values"] + lines(v, lambda x: f"{x:.8e}")
        out += ["", " # CSR column indices"] + lines(c, str)
        out += ["", " # CSR row pointers"] + lines(p, str)
    return "\n".join(out) + "\n"


def test_both_layouts_match(tmp_path):
    a, b = tmp_path / "data-HR-sparse_SPIN0.csr", tmp_path / "hrs1_nao.csr"
    a.write_text(_old())
    b.write_text(_v311())
    A, B = ah.read_csr(a), ah.read_csr(b)
    assert A.keys() == B.keys() == BLOCKS.keys()
    for R, M in BLOCKS.items():
        assert np.allclose(A[R], M, atol=1e-7)
        assert np.allclose(B[R], M, atol=1e-7)


def test_hr_sr_paths_prefers_existing_pair(tmp_path):
    (tmp_path / "hrs1_nao.csr").write_text("")
    (tmp_path / "sr_nao.csr").write_text("")
    hr, sr = ah.hr_sr_paths(tmp_path)
    assert (hr.name, sr.name) == ("hrs1_nao.csr", "sr_nao.csr")
