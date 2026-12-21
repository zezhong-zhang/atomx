"""Threshold core-exciton position in rutile TiO2 from a Z+1 (Ti -> V) PBE supercell.

Fully screened equivalent core: one Ti replaced by V with its extra electron (neutral cell, spin
polarised, tot_magnetization = 1), vertical (ideal positions).  Kohn-Sham estimate of
x = eps(occupied V-d impurity level) - eps(conduction-band minimum), both from the same
supercell; the CBM is the lowest unoccupied minority-spin state with small V-d weight.  This
feeds the band-delocalisation width model (fp_xas_band_widths.py, its x parameter).

Pseudopotentials: ONCV (PBE, 3s3p semicore) generated with ~/opt/ocean/oncvpsp.x
(/data/runs/qe_tio2_zplus1/psp/*.in); O-high.UPF from the NiO OCEAN set.
Writes output/fp_xas/tio2_zplus1.json.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import numpy as np

QE = Path.home() / "opt/src/qe-7.2/bin"
MPIRUN = Path.home() / "miniconda3/envs/ocean/bin/mpirun"
RUN = Path("/data/runs/qe_tio2_zplus1")
OUT = Path(__file__).resolve().parents[1] / "output" / "fp_xas"
A_, C_, U_ = 4.594, 2.959, 0.3048          # rutile (exp. lattice, Burdett et al. 1987)
ECUT = 80


def rutile_atoms():
    ti = [(0, 0, 0), (0.5, 0.5, 0.5)]
    o = [(U_, U_, 0), (1 - U_, 1 - U_, 0), (0.5 + U_, 0.5 - U_, 0.5), (0.5 - U_, 0.5 + U_, 0.5)]
    return [("Ti", np.array(p)) for p in ti] + [("O", np.array(p)) for p in o]


def write(d: Path, atoms, cell, kpts, impurity: bool, calc="scf", nbnd=None):
    d.mkdir(parents=True, exist_ok=True)
    species = "Ti 47.867 Ti.UPF\nO 15.999 O-high.UPF" + ("\nV 50.942 V.UPF" if impurity else "")
    mag = ("nspin=2, tot_magnetization=1, starting_magnetization(3)=0.5," if impurity else "")
    nb = f"nbnd={nbnd}," if nbnd else ""
    txt = f"""&control
  calculation='{calc}', prefix='z', outdir='./tmp', pseudo_dir='{RUN / "psp"}'
/
&system
  ibrav=0, nat={len(atoms)}, ntyp={3 if impurity else 2}, ecutwfc={ECUT}, occupations='fixed', {mag} {nb}
/
&electrons
  conv_thr=1e-8, mixing_beta=0.3
/
ATOMIC_SPECIES
{species}
CELL_PARAMETERS angstrom
{chr(10).join(" ".join(f"{x:.6f}" for x in row) for row in cell)}
ATOMIC_POSITIONS crystal
{chr(10).join(f"{s} {p[0]:.8f} {p[1]:.8f} {p[2]:.8f}" for s, p in atoms)}
K_POINTS automatic
{kpts}
"""
    (d / f"{calc}.in").write_text(txt)


def run(d: Path, exe: str, inp: str, n=16, npool=4):
    out = d / inp.replace(".in", ".out")
    if out.exists() and "JOB DONE" in out.read_text():
        return out.read_text()
    pool = f"-npool {npool}" if npool else ""
    subprocess.run(f"cd {d} && OMP_NUM_THREADS=1 {MPIRUN} -n {n} {QE / exe} {pool} -in {inp} > {out.name} 2>&1",
                   shell=True, check=True)
    return out.read_text()


def bulk_gap():
    d = RUN / "bulk"
    cell = np.diag([A_, A_, C_])
    write(d, rutile_atoms(), cell, "6 6 9 0 0 0", False, nbnd=40)
    t = run(d, "pw.x", "scf.in")
    m = re.search(r"highest occupied, lowest unoccupied level \(ev\):\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)", t)
    return float(m.group(2)) - float(m.group(1))


def supercell():
    base = rutile_atoms()
    atoms = []
    for i in range(2):
        for j in range(2):
            for k in range(2):
                for s, p in base:
                    atoms.append([s, (p + (i, j, k)) / np.array([2, 2, 2])])
    atoms[0][0] = "V"
    return atoms, np.diag([2 * A_, 2 * A_, 2 * C_])


def parse_projwfc(txt):
    """Per (k, band, spin): energy and summed weight on V d states."""
    vd = set()
    for m in re.finditer(r"state #\s*(\d+): atom\s+\d+\s+\((\w+)\s*\).*?\(l=(\d)", txt):
        if m.group(2) == "V" and m.group(3) == "2":
            vd.add(int(m.group(1)))
    rows = []
    for blk in re.split(r"\n\s*==== e\(", txt)[1:]:
        e = float(re.match(r"\s*\d+\)\s*=\s*(-?\d+\.\d+)", blk).group(1))
        w = sum(float(a) for a, b in re.findall(r"([\d.]+)\*\[#\s*(\d+)\]", blk.split("|psi|^2")[0]) if int(b) in vd)
        rows.append((e, w))
    return rows


def main():
    gap = bulk_gap()
    print("bulk PBE gap (eV)", gap, flush=True)
    atoms, cell = supercell()
    d = RUN / "z1"
    write(d, atoms, cell, "2 2 3 0 0 0", True, nbnd=220)
    t = run(d, "pw.x", "scf.in")
    (d / "projwfc.in").write_text("&projwfc\n prefix='z', outdir='./tmp', filpdos='z'\n/\n")
    tp = run(d, "projwfc.x", "projwfc.in", npool=4)
    nel = float(re.search(r"number of electrons\s+=\s+(\d+\.\d+)", t).group(1))
    rows = parse_projwfc(tp)
    # spin blocks: projwfc prints k-points for spin up then spin down (LSDA)
    nk = len(re.findall(r"^\s*k =", tp, re.M))
    nb = len(rows) // nk
    E = np.array([r[0] for r in rows]).reshape(nk, nb)
    W = np.array([r[1] for r in rows]).reshape(nk, nb)
    nks = nk // 2
    n_up, n_dn = int((nel + 1) / 2), int((nel - 1) / 2)
    Eu, Wu, Ed, Wd = E[:nks], W[:nks], E[nks:], W[nks:]
    homo_up = Eu[:, n_up - 1]
    imp = float(homo_up.max())
    imp_w = float(Wu[:, n_up - 1].mean())
    cand = [(Ed[k, b], Wd[k, b]) for k in range(nks) for b in range(n_dn, nb) if Wd[k, b] < 0.1]
    cbm_dn = float(min(c[0] for c in cand))
    cand_u = [(Eu[k, b], Wu[k, b]) for k in range(nks) for b in range(n_up, nb) if Wu[k, b] < 0.1]
    cbm_up = float(min(c[0] for c in cand_u))
    res = dict(bulk_gap_eV=gap, impurity_level_eV=imp, impurity_Vd_weight=imp_w, cbm_minority_eV=cbm_dn,
               cbm_majority_eV=cbm_up, x_minority_eV=imp - cbm_dn, x_majority_eV=imp - cbm_up,
               method="Z+1 (Ti->V) PBE, 48-atom 2x2x2 rutile supercell, ideal positions, k 2x2x3, ecut 80 Ry")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tio2_zplus1.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
