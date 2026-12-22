"""Gate: the ABACUS H(R)/S(R) written by out_mat_hs2 reproduce ABACUS's own Kohn-Sham eigenvalues.

For a hybrid functional this checks that the written H(R) contains the Fock (EXX) term: the
Loewdin-orthogonalised H(k) is diagonalised at ABACUS's irreducible k points and compared with
istate.info band by band (all nbands = nbasis bands).  Optionally compares two runs' H(R)
(same basis, e.g. two ABACUS versions with the same functional).

Usage: fp_abacus_hr_gate.py RUN_DIR [RUN_DIR_REF] [--nk N]   (prints one JSON line per run)
Acceptance (declared before running): max |dE| <= 0.01 eV over the O 2p / Ni 3d window
(E_F - 10 eV .. E_F + 5 eV); the full-band max is reported alongside.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from atomx.embedding import abacus_hr as ah  # noqa: E402


def out_dir(run: Path) -> Path:
    return next(run.glob("OUT.*"))


def matrices(run: Path):
    out = out_dir(run)
    hr, sr = ah.hr_sr_paths(out)
    return ah.read_csr(hr), ah.read_csr(sr), hr.name


def abacus_eigs(run: Path):
    """Irreducible k points (direct) and ABACUS eigenvalues (eV): kpoints + istate.info before
    v3.11, KPT.info + eig_occ.txt from v3.11."""
    out = out_dir(run)
    kfile = out / "kpoints" if (out / "kpoints").exists() else out / "KPT.info"
    ks = []
    for ln in kfile.read_text().splitlines():
        t = ln.split()
        if len(t) == 5 and t[0].isdigit():
            ks.append([float(x) for x in t[1:4]])
    eigs, cur = [], None
    efile = out / "istate.info" if (out / "istate.info").exists() else out / "eig_occ.txt"
    for ln in efile.read_text().splitlines():
        t = ln.strip()
        if t.startswith("BAND") or t.startswith("spin=") and "k-point=" in t:
            cur = []
            eigs.append(cur)
        elif cur is not None and t and t.split()[0].isdigit():
            cur.append(float(t.split()[1]))
    return np.array(ks), [np.array(e) for e in eigs]


def fermi(run: Path) -> float:
    hr = out_dir(run) / "hrs1_nao.csr"
    if hr.exists():
        m = re.search(r"E_Fermi\s*=\s*([-\d.eE+]+)\s*eV", hr.read_text()[:2000])
        if m:
            return float(m.group(1))
    txt = (out_dir(run) / "running_scf.log").read_text()
    m = re.findall(r"E_Fermi\s+[-\d.eE+]+\s+([-\d.eE+]+)", txt) or re.findall(r"EFERMI\s*=\s*([-\d.eE+]+)", txt)
    return float(m[-1]) if m else float("nan")


def gate(run: Path, nk: int):
    HR, SR, name = matrices(run)
    ks, ref = abacus_eigs(run)
    ks = ks[:nk]
    Hl, _ = ah.lowdin_hk(HR, SR, ks)
    mine = np.linalg.eigvalsh(Hl)
    ef = fermi(run)
    full, win = 0.0, 0.0
    for k in range(len(ks)):
        n = min(len(ref[k]), mine.shape[1])
        d = np.abs(mine[k, :n] - ref[k][:n])
        full = max(full, float(d.max()))
        sel = (ref[k][:n] > ef - 10.0) & (ref[k][:n] < ef + 5.0)
        if sel.any():
            win = max(win, float(d[sel].max()))
    return dict(run=str(run), file=name, n_k=len(ks), E_F_eV=ef, max_dE_window_eV=win, max_dE_all_eV=full,
                passed=bool(win <= 0.01))


def compare(a: Path, b: Path, nk: int):
    """Same-basis comparison of two runs' Loewdin H(k) spectra at a's k points."""
    (HA, SA, _), (HB, SB, _) = matrices(a), matrices(b)
    ks = abacus_eigs(a)[0][:nk]
    ea = np.linalg.eigvalsh(ah.lowdin_hk(HA, SA, ks)[0])
    eb = np.linalg.eigvalsh(ah.lowdin_hk(HB, SB, ks)[0])
    sh = float(np.mean(ea[:, :20] - eb[:, :20]))
    return dict(a=str(a), b=str(b), mean_shift_low20_eV=sh, max_dE_after_shift_low20_eV=float(np.abs(ea[:, :20] - eb[:, :20] - sh).max()))


if __name__ == "__main__":
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    nk = int(sys.argv[sys.argv.index("--nk") + 1]) if "--nk" in sys.argv else 10**6
    args = [x for x in args if not x.isdigit()]
    for r in args:
        print(json.dumps(gate(Path(r), nk)), flush=True)
    if len(args) == 2:
        print(json.dumps(compare(Path(args[0]), Path(args[1]), nk)), flush=True)
