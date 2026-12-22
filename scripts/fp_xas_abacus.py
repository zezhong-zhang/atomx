#!/usr/bin/env python3
"""FP-D: ABACUS PBE (LCAO) ground states of the benchmark oxides, for the ligand-field model.

Non-spin-polarised PBE with ONCV pseudopotentials and the DZP-class GGA numerical
orbitals of the ABACUS test set; ``out_mat_hs2 1`` writes the real-space H(R),
S(R) that ``atomx.embedding.charge_transfer_multiplet`` Wannier-projects onto TM-3d / O-2p.
The NiO run already exists (~/data/dmft/nio_pm, 8x8x8 Gamma, same settings).

Structures: identical to scripts/fp_xas_feff_baseline.py (primitive cells).
Run with the hyperx venv (pymatgen).  ABACUS: ABACUS_BIN, MPI launcher: MPIRUN.
Outputs: /data/runs/abacus_l23/<oxide>/{STRU,INPUT,KPT,OUT.*}
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import numpy as np
from fp_xas_feff_baseline import STRUCTURES
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

RUNS = Path(os.environ.get("ABACUS_RUNS", "/data/runs/abacus_l23"))
ABACUS = os.environ.get("ABACUS_BIN", str(Path.home() / "code/abacus-develop/build/abacus"))
MPIRUN = os.environ.get("MPIRUN", str(Path.home() / "miniconda3/envs/qe/bin/mpirun"))
PP = Path.home() / "code/abacus-develop/tests/PP_ORB"
FILES = {
    "Ti": ("Ti_ONCV_PBE-1.0.upf", "Ti_gga_8au_100Ry_4s2p2d1f.orb", 47.867),
    "Fe": ("Fe_ONCV_PBE-1.0.upf", "Fe_gga_9au_100Ry_4s2p2d1f.orb", 55.845),
    "Cu": ("Cu_ONCV_PBE-1.0.upf", "Cu_gga_9au_100Ry_4s2p2d1f.orb", 63.546),
    "Ni": ("Ni_ONCV_PBE-1.0.upf", "Ni_gga_9au_100Ry_4s2p2d1f.orb", 58.693),
    "O": ("O_ONCV_PBE-1.0.upf", "O_gga_7au_100Ry_2s2p1d.orb", 15.999),
}
BOHR_PER_ANG = 1.0 / 0.529177210903
KMESH = {"rutile-TiO2": (6, 6, 9), "a-Fe2O3": (6, 6, 6), "CuO": (7, 7, 7)}


def stru_text(s) -> str:
    species = sorted({site.specie.symbol for site in s}, key=lambda e: e == "O")
    lines = ["ATOMIC_SPECIES"] + [f"{e} {FILES[e][2]} {FILES[e][0]}" for e in species]
    lines += ["", "NUMERICAL_ORBITAL"] + [FILES[e][1] for e in species]
    lines += ["", "LATTICE_CONSTANT", f"{BOHR_PER_ANG:.10f}", "", "LATTICE_VECTORS"]
    lines += ["  " + " ".join(f"{x:.10f}" for x in v) for v in s.lattice.matrix]
    lines += ["", "ATOMIC_POSITIONS", "Direct", ""]
    for e in species:
        sites = [site for site in s if site.specie.symbol == e]
        lines += [e, "0.0", str(len(sites))]
        lines += ["  " + " ".join(f"{x % 1.0:.10f}" for x in site.frac_coords) + " 1 1 1" for site in sites]
        lines.append("")
    return "\n".join(lines)


def input_text(name: str, nbands: int) -> str:
    return "\n".join(["INPUT_PARAMETERS", f"suffix {name}", f"pseudo_dir {PP}", f"orbital_dir {PP}",
                      "calculation scf", "ecutwfc 100", "scf_thr 1.0e-7", "scf_nmax 150", "basis_type lcao",
                      "ks_solver scalapack_gvx", "symmetry 1", "nspin 1", "smearing_method gaussian",
                      "smearing_sigma 0.01", "mixing_type broyden", "mixing_beta 0.3", f"nbands {nbands}",
                      "out_mat_hs2 1", "out_mul 1", ""])


def valence(e: str) -> int:
    return {"Ti": 12, "Fe": 16, "Cu": 19, "Ni": 18, "O": 6}[e]


def main():
    for name, (_metal, conv) in STRUCTURES.items():
        if name == "NiO":
            continue
        s = SpacegroupAnalyzer(conv, symprec=1e-3).get_primitive_standard_structure()
        d = RUNS / name
        d.mkdir(parents=True, exist_ok=True)
        nel = sum(valence(site.specie.symbol) for site in s)
        nbands = int(np.ceil(nel / 2 * 1.4))
        (d / "STRU").write_text(stru_text(s))
        (d / "INPUT").write_text(input_text(name, nbands))
        k = KMESH[name]
        (d / "KPT").write_text(f"K_POINTS\n0\nGamma\n{k[0]} {k[1]} {k[2]} 0 0 0\n")
        print(name, s.composition.reduced_formula, len(s), "atoms", nel, "electrons", nbands, "bands")
        if not (d / f"OUT.{name}" / "data-HR-sparse_SPIN0.csr").exists():
            env = dict(os.environ, OMP_NUM_THREADS="2")
            with open(d / "run.log", "w") as log:
                subprocess.run([MPIRUN, "-np", "8", ABACUS], cwd=d, stdout=log, stderr=subprocess.STDOUT,
                               env=env, check=False)
        print("   done:", (d / f"OUT.{name}" / "data-HR-sparse_SPIN0.csr").exists())


if __name__ == "__main__":
    main()
