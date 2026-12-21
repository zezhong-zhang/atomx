#!/usr/bin/env python3
"""FP-B1: FEFF10 L2,3 baseline for the four measured oxides.

Classic real-space multiple-scattering XANES (single-particle, final-state rule):
self-consistent muffin-tin potentials, RPA-screened core hole, full multiple
scattering.  The L3 and L2 edges are separate FEFF runs; the L2,3 spectrum is
their sum with statistical edge-step weights 2/3 : 1/3 on FEFF's absolute
energy axis.  No multiplet coupling: this is the reference the first-principles
multiplet route must beat.

Structures (room-temperature literature lattices):
  rutile TiO2  P4_2/mnm a=4.5937 c=2.9587 u=0.30478     (Burdett 1987)
  a-Fe2O3      R-3c a=5.0356 c=13.7489 Fe z=0.35530 O x=0.3059 (Finger & Hazen 1980)
  NiO          Fm-3m a=4.1769                            (rock salt)
  CuO          C2/c a=4.6837 b=3.4226 c=5.1288 beta=99.54, O y=0.4184 (Asbrink 1970)

Needs pymatgen (run with the hyperx venv) and FEFF10 (FEFF_BIN, default ~/code/feff10/bin/feff).
Outputs: output/fp_xas/feff/<oxide>/{L3,L2}/xmu.dat, feff_l23.npz
"""
from __future__ import annotations

import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from pymatgen.core import Lattice, Structure

OUT = Path(__file__).resolve().parents[1] / "output/fp_xas/feff"
FEFF = os.environ.get("FEFF_BIN", str(Path.home() / "code/feff10/bin/feff"))
RADIUS = 7.0

STRUCTURES = {
    "rutile-TiO2": ("Ti", Structure.from_spacegroup(
        "P4_2/mnm", Lattice.tetragonal(4.5937, 2.9587), ["Ti", "O"], [[0, 0, 0], [0.30478, 0.30478, 0]])),
    "a-Fe2O3": ("Fe", Structure.from_spacegroup(
        "R-3c", Lattice.hexagonal(5.0356, 13.7489), ["Fe", "O"], [[0, 0, 0.35530], [0.3059, 0, 0.25]])),
    "NiO": ("Ni", Structure.from_spacegroup(
        "Fm-3m", Lattice.cubic(4.1769), ["Ni", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]])),
    "CuO": ("Cu", Structure.from_spacegroup(
        "C2/c", Lattice.monoclinic(4.6837, 3.4226, 5.1288, 99.54), ["Cu", "O"], [[0.25, 0.25, 0], [0, 0.4184, 0.25]])),
}
Z = {"Ti": 22, "Fe": 26, "Ni": 28, "Cu": 29, "O": 8}
#: SCF card per oxide; a-Fe2O3 sloshes with mixing 0.2 (no pot.bin after 30 iterations)
SCF = {"a-Fe2O3": "SCF 5.0 0 100 0.05 3"}


def feff_inp(metal: str, s: Structure, edge: str, scf: str = "SCF 5.0 0 30 0.2 1") -> str:
    centre = next(site for site in s if site.specie.symbol == metal)
    nbrs = sorted(s.get_sites_in_sphere(centre.coords, RADIUS), key=lambda n: n.nn_distance)
    rows = []
    for n in nbrs:
        d = n.coords - centre.coords
        el = n.specie.symbol
        ipot = 0 if n.nn_distance < 1e-6 else (1 if el == metal else 2)
        rows.append(f"  {d[0]:10.5f} {d[1]:10.5f} {d[2]:10.5f}  {ipot}  {el}  {n.nn_distance:.5f}")
    return "\n".join([
        f"TITLE {metal} {edge} edge, atomx FP-B1 baseline",
        f"EDGE {edge}", "S02 1.0", "CONTROL 1 1 1 1 1 1", "PRINT 1 0 0 0 0 0",
        "COREHOLE RPA", "EXCHANGE 0 0.0 0.0", scf, "FMS 6.5 0",
        "XANES 4.0 0.05 0.1", "",
        "POTENTIALS", f"  0 {Z[metal]} {metal}", f"  1 {Z[metal]} {metal}", "  2 8 O", "",
        "ATOMS", *rows, "END", ""])


def run(job):
    d, text = job
    d.mkdir(parents=True, exist_ok=True)
    (d / "feff.inp").write_text(text)
    if not (d / "xmu.dat").exists():
        with open(d / "feff.log", "w") as log:
            subprocess.run([FEFF], cwd=d, stdout=log, stderr=subprocess.STDOUT, check=False)
    return d, (d / "xmu.dat").exists()


def read_xmu(path: Path):
    a = np.loadtxt([ln for ln in path.read_text().splitlines() if not ln.startswith("#")])
    return a[:, 0], a[:, 3]   # absolute energy omega (eV), normalised mu


def main():
    jobs = [(OUT / name / edge, feff_inp(metal, s, edge, SCF.get(name, "SCF 5.0 0 30 0.2 1")))
            for name, (metal, s) in STRUCTURES.items() for edge in ("L3", "L2")]
    with ThreadPoolExecutor(8) as ex:
        status = list(ex.map(run, jobs))
    for d, ok in status:
        print(d.relative_to(OUT), "ok" if ok else "FAILED")
    res = {}
    for name in STRUCTURES:
        e3, m3 = read_xmu(OUT / name / "L3/xmu.dat")
        e2, m2 = read_xmu(OUT / name / "L2/xmu.dat")
        E = np.arange(min(e3.min(), e2.min()), max(e3.max(), e2.max()), 0.05)
        mu = (2 / 3) * np.interp(E, e3, m3, left=0.0, right=m3[-1]) + (1 / 3) * np.interp(E, e2, m2, left=0.0, right=m2[-1])
        res[name + "_E"], res[name + "_mu"] = E, mu
    np.savez(OUT / "feff_l23.npz", **res)


if __name__ == "__main__":
    main()
