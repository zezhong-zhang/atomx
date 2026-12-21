"""NiO 180-degree superexchange J2 from DFT+U total energies with the linear-response U.

U: QE hp.x (DFPT, Timrov et al. PRB 98, 085127 (2018)), ortho-atomic Ni-3d projectors,
read from /data/runs/qe_nio_u/hp.out.  Total energies: AFM-II and FM (total moment fixed
to 4 muB/cell, S = 1 per Ni, so both states carry the same local spin) in the 4-atom
rhombohedral cell, plus AFM-I and FM in a 4-atom tetragonal cell.  H = sum_pairs J S_i.S_j,
S = 1: per Ni E_FM - E_AFM-II = 6 (J1 + J2), E_FM - E_AFM-I = 8 J1.
Comparison: J2 = 19.0 meV (Hutchings & Samuelsen, PRB 6, 3447 (1972)).
"""
import json
import re
import subprocess
import sys
from pathlib import Path

RUN = Path("/data/runs/qe_nio_u")
OUT = Path(__file__).resolve().parents[1] / "output" / "fp_xas" / "nio_j2.json"
QE = Path.home() / "opt/src/qe-7.2/bin/pw.x"
RY_EV = 13.605693122994


def lr_u() -> float:
    txt = (RUN / "hp.out").read_text()
    vals = [float(v) for v in re.findall(r"Ni[12]?-3d\s+\S*\s*([\d.]+)", txt)]
    m = re.findall(r"U\(\s*\d+\)\s*=\s*([\d.]+)", txt)
    if m:
        return float(m[0])
    if vals:
        return vals[0]
    raise ValueError("U not found in hp.out")


def run(tag: str, U: float, fm: bool, src: str | None = None) -> float:
    src = src or (RUN / "scf.in").read_text()
    src = src.replace("U Ni1-3d 1.0d-8", f"U Ni1-3d {U:.4f}").replace("U Ni2-3d 1.0d-8", f"U Ni2-3d {U:.4f}")
    src = src.replace("prefix='nio'", f"prefix='nio_{tag}'")
    if fm:
        src = src.replace("starting_magnetization(2)=-0.5", "starting_magnetization(2)=0.5").replace("tot_magnetization=0", "tot_magnetization=4")
    d = RUN / tag
    d.mkdir(exist_ok=True)
    (d / "scf.in").write_text(src.replace("outdir='./tmp'", "outdir='../tmp_" + tag + "'"))
    env = "OMP_NUM_THREADS=1 OMPI_MCA_btl='^openib' PATH=$HOME/miniconda3/envs/ocean/bin:$PATH"
    subprocess.run(f"cd {d} && {env} mpirun -n 8 {QE} -npool 4 -in scf.in > scf.out 2>&1", shell=True, check=True)
    out = (d / "scf.out").read_text()
    if "convergence has been achieved" not in out:
        raise RuntimeError(f"{tag} not converged")
    return float(re.findall(r"!\s+total energy\s+=\s+(-?[\d.]+) Ry", out)[-1]) * RY_EV


TET = """CELL_PARAMETERS bohr
 3.9466  3.9466 0.0
 3.9466 -3.9466 0.0
 0.0     0.0    7.8932
ATOMIC_POSITIONS crystal
Ni1 0.0 0.0 0.0
Ni2 0.5 0.5 0.5
O   0.5 0.5 0.0
O   0.0 0.0 0.5
K_POINTS automatic
8 8 6 0 0 0
"""


def run_tet(tag: str, U: float, fm: bool) -> float:
    """AFM-I (ferromagnetic (001) planes, alternating) or FM in the same 4-atom tetragonal cell:
    per Ni E_FM = 6 J1 + 3 J2, E_AFM-I = -2 J1 + 3 J2  ->  E_FM - E_AFM-I = 8 J1 (S = 1)."""
    src = (RUN / "scf.in").read_text()
    head, _ = src.split("CELL_PARAMETERS")
    hub = src[src.index("HUBBARD"):]
    src = head + TET + hub
    return run(tag, U, fm, src=src)


if __name__ == "__main__":
    U = float(sys.argv[1]) if len(sys.argv) > 1 else lr_u()
    e_afm, e_fm = run(f"afm_U{U:.2f}", U, False), run(f"fm_U{U:.2f}", U, True)
    dE = (e_fm - e_afm) / 2                       # = 6 J1 + 6 J2 per Ni
    e_afm1, e_fm_t = run_tet(f"afm1_tet_U{U:.2f}", U, False), run_tet(f"fm_tet_U{U:.2f}", U, True)
    dE1 = (e_fm_t - e_afm1) / 2                   # = 8 J1 per Ni
    J1 = dE1 / 8
    J2 = dE / 6 - J1
    res = {"U_LR_eV": U, "E_FM_minus_E_AFMII_per_Ni_eV": dE, "E_FM_minus_E_AFMI_per_Ni_eV": dE1,
           "J1_eV": J1, "J2_eV": J2, "J2_noJ1_eV": dE / 6, "J1_exp_eV": -0.0014, "J2_exp_eV": 0.019,
           "method": "PBE+U (QE 7.2, ortho-atomic), U from hp.x linear response; S=1 Heisenberg, "
                     "H = sum_pairs J S_i.S_j (J>0 AFM); exp Hutchings & Samuelsen 1972"}
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
