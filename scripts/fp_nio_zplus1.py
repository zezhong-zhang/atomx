"""Core-hole lattice relaxation in NiO from a Z+1 (Ni -> Cu) PBE+U supercell; vibronic L3 width.

Fully screened equivalent-core approximation: the 2p hole on one Ni is replaced by a Cu nucleus
with its extra valence electron (cell stays neutral).  2x2x2 supercell of the AFM-II
rhombohedral cell (32 atoms), U = linear-response U (hp.x, nio.Hubbard_parameters.dat) on all
TM 3d (including Cu; declared choice).  Steps:

1. first ionic step at ideal positions: forces F_i (the ground-state forces vanish by symmetry).
2. relax positions -> E_rel = E(ideal) - E(relaxed), displacements u_i.
3. single effective mode along u: omega^2 = 2 E_rel / sum_i M_i |u_i|^2; Huang-Rhys S = E_rel/hbar omega;
   Gaussian vibronic variance sigma^2 = E_rel hbar omega coth(hbar omega / 2 kT).

Runs in /data/runs/qe_nio_zplus1/.  Writes output/fp_xas/nio_zplus1.json.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

QE = Path.home() / "opt/src/qe-7.2/bin/pw.x"
MPIRUN = Path.home() / "miniconda3/envs/ocean/bin/mpirun"
RUN = Path("/data/runs/qe_nio_zplus1")
OUT = Path(__file__).resolve().parents[1] / "output" / "fp_xas"
PSP = "/data/runs/ocean/nio/Common/psp/"
PSP_CU = "/data/runs/ocean/cuo/Common/psp/"
U = 6.0730
A = np.array([[7.8932, 3.9466, 3.9466], [3.9466, 7.8932, 3.9466], [3.9466, 3.9466, 7.8932]])  # bohr
BOHR_A = 0.529177210903
MASS = {"Ni1": 58.693, "Ni2": 58.693, "O": 15.999, "Cu": 63.546}


def supercell():
    base = [("Ni1", (0.0, 0.0, 0.0)), ("Ni2", (0.5, 0.5, 0.5)), ("O", (0.25, 0.25, 0.25)), ("O", (0.75, 0.75, 0.75))]
    atoms = []
    for i in range(2):
        for j in range(2):
            for k in range(2):
                for s, f in base:
                    atoms.append([s, (np.array(f) + (i, j, k)) / 2.0])
    atoms[0][0] = "Cu"                     # Ni1 at the origin -> Z+1 site (spin-up sublattice)
    return atoms


def write_input(d: Path, calc: str, atoms):
    d.mkdir(parents=True, exist_ok=True)
    pos = "\n".join(f"{s} {f[0]:.10f} {f[1]:.10f} {f[2]:.10f}" for s, f in atoms)
    txt = f"""&control
  calculation='{calc}', prefix='z1', outdir='./tmp', pseudo_dir='{d / "psp"}', tprnfor=.true.,
  forc_conv_thr=2e-4, etot_conv_thr=1e-6
/
&system
  ibrav=0, nat={len(atoms)}, ntyp=4, ecutwfc=90, occupations='fixed', tot_magnetization=-1,
  nspin=2, starting_magnetization(1)=0.5, starting_magnetization(2)=-0.5,
  starting_magnetization(3)=0.0, starting_magnetization(4)=0.3
/
&electrons
  conv_thr=1e-8, mixing_beta=0.3
/
&ions
/
ATOMIC_SPECIES
Ni1 58.693 Ni-sp-high.UPF
Ni2 58.693 Ni-sp-high.UPF
O   15.999 O-high.UPF
Cu  63.546 Cu-sp-high.UPF
CELL_PARAMETERS bohr
{chr(10).join(" ".join(f"{2 * x:.4f}" for x in row) for row in A)}
ATOMIC_POSITIONS crystal
{pos}
K_POINTS automatic
2 2 2 0 0 0
HUBBARD {{ortho-atomic}}
U Ni1-3d {U}
U Ni2-3d {U}
U Cu-3d {U}
"""
    (d / f"{calc}.in").write_text(txt)
    psp = d / "psp"
    psp.mkdir(exist_ok=True)
    for src in (Path(PSP) / "Ni-sp-high.UPF", Path(PSP) / "O-high.UPF", Path(PSP_CU) / "Cu-sp-high.UPF"):
        tgt = psp / src.name
        if not tgt.exists():
            tgt.symlink_to(src)


def run(d: Path, calc: str):
    out = d / f"{calc}.out"
    if out.exists() and "JOB DONE" in out.read_text():
        return out.read_text()
    env = "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1"
    subprocess.run(f"cd {d} && {env} {MPIRUN} -n 16 {QE} -npool 4 -in {calc}.in > {calc}.out 2>&1",
                   shell=True, check=True)
    return out.read_text()


def energies(txt):
    return [float(x) * 13.605693122994 for x in re.findall(r"!\s+total energy\s+=\s+(-?\d+\.\d+) Ry", txt)]


def final_positions(txt, n):
    blocks = txt.split("ATOMIC_POSITIONS (crystal)")
    lines = blocks[-1].strip().splitlines()[:n]
    return [(ln.split()[0], np.array([float(v) for v in ln.split()[1:4]])) for ln in lines]


def forces(txt, n):
    f = re.findall(r"atom\s+\d+\s+type\s+\d+\s+force =\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)", txt)
    return np.array(f[:n], float) * 13.605693122994 / BOHR_A     # eV/A


def main():
    atoms = supercell()
    n = len(atoms)
    write_input(RUN / "relax", "relax", atoms)
    t_rel = run(RUN / "relax", "relax")
    t_scf = t_rel                                   # first ionic step = ideal positions
    e_ideal, e_relax = energies(t_rel)[0], energies(t_rel)[-1]
    E_rel = e_ideal - e_relax
    F0 = forces(t_scf, n)
    fin = final_positions(t_rel, n)
    Asc = 2 * A * BOHR_A
    u = np.array([(fin[i][1] - atoms[i][1]) @ Asc for i in range(n)])          # Angstrom
    u -= u.mean(axis=0)
    M = np.array([MASS[s] for s, _ in atoms])
    amu, eV, hbar, kB = 1.66053906660e-27, 1.602176634e-19, 1.054571817e-34, 8.617333262e-5
    w = np.sqrt(2 * E_rel * eV / (np.sum(M[:, None] * u ** 2) * amu * 1e-20))
    hw = hbar * w / eV
    T = 300.0
    sigma = np.sqrt(E_rel * hw / np.tanh(hw / (2 * kB * T)))
    cu = np.array(atoms[0][1]) @ Asc
    nn = []
    for i, (s, f) in enumerate(atoms):
        if s != "O":
            continue
        dvec = (np.array(f) @ Asc) - cu
        frac = np.linalg.solve(Asc.T, dvec)
        frac -= np.round(frac)
        dvec = frac @ Asc
        if np.linalg.norm(dvec) < 2.3:
            nn.append(float(u[i] @ dvec / np.linalg.norm(dvec)))
    res = dict(E_ideal_eV=e_ideal, E_relaxed_eV=e_relax, E_rel_eV=E_rel, hbar_omega_eff_eV=hw,
               huang_rhys_S=E_rel / hw, sigma_vib_eV=sigma, fwhm_vib_eV=2.3548 * sigma,
               max_force_ideal_eV_per_A=float(np.abs(F0).max()),
               Cu_O_radial_displacements_A=nn, n_relax_steps=len(energies(t_rel)),
               method="Z+1 (Ni->Cu) PBE+U(LR 6.07 on Ni and Cu), 2x2x2 AFM-II supercell, 2x2x2 k, ecut 90 Ry")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "nio_zplus1.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    sys.exit(main())
