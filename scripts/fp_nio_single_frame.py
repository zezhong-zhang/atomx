"""Single-frame test of the NiO cubic splitting: the 3T2 d-d excitation (RIXS first d-d peak,
exp ~1.1 eV) of the ground-state cluster for bath constructions taken from ONE model (ABACUS
PBE + AFM ED-DMFT nb=3): d crystal field (traceless) from the ABACUS local Hamiltonian Hloc and
the hybridization Delta(w) in all windows (occupied O 2p, valence top, unoccupied) as Lanczos
chains; the unoccupied part as an EMPTY (particle) chain (charge_transfer_multiplet.particle_chain,
ras_states_ph).  Scalar Delta from the two-site J condition (4.669 eV), spin-averaged bath, no
exchange field (so the ground 3A2 is a clean triplet).  Writes nio_single_frame_3T2.json."""
import json
import sys
import time

import fp_xas_atomx as F
import numpy as np
import scipy.sparse.linalg as spla

from atomx.embedding import charge_transfer_multiplet as ai

HYB = "nio_dmft_hybridization_U6nb3.npz"
DELTA = 4.669


def chains(w, window, n, shift=None):
    a0r, b0r, exr = F.dmft_chain_inputs(w, n, spin=False, window=window, hyb_file=HYB, rigid=True)
    a0, b0, ex = F.dmft_chain_inputs(w, n, spin=False, window=window, hyb_file=HYB, rigid=False)
    s = float(np.real(np.diag(a0r - a0)).mean())
    return (a0, b0, ex.get("bath_chain", [])), s


def shifted(ch, s):
    a0, b0, rest = ch
    return [(a0 + s * np.eye(a0.shape[0]), b0)] + [(h + s * np.eye(h.shape[0]), v) for h, v in rest]


def t2_energy(variant, n_hole=8, n_part=4, max_exc=2):
    s = F.SYSTEMS["NiO"]
    w = F.wannier_inputs("NiO")
    ini, fin = F.ion_integrals(s["ion"])
    j = json.loads((F.OUT / "nio_delta_from_J_ULR.json").read_text())
    kdd, kpd = F.fpb_kappas("FP-B-JU-ci", "NiO")
    z = np.load(F.OUT / HYB)
    Hloc = np.real(z["Hloc"])
    occ_window = (-25.0, 0.5) if "vbtop" in variant else (-9.0, -1.75)
    occ, shift = chains(w, occ_window, n_hole)
    h_d = w["pd_h_d"]
    if "abacusCF" in variant:
        h_d = np.diag(Hloc - Hloc.mean()) + np.real(np.trace(w["pd_h_d"])) / 5 * np.eye(5)
    hole = shifted(occ, shift)
    m = ai.mlft_setup(s["n_d"], h_d, hole[0][0], hole[0][1], ini, fin, U_dd=j["U_dd"], U_pd=j["U_pd"], kappa=kdd,
                      kappa_pd=kpd, bath_chain=hole[1:] or None, n_d_target=float(w["pd_n_d"]),
                      double_counting="delta", delta_target=DELTA)
    n_p = 0
    if "particle" in variant:
        un, _ = chains(w, (0.5, 25.0), n_part)
        part = shifted(un, shift)
        pc = [(part[0][0], part[0][1])] + part[1:]
        m.initial.particle_chain = pc
        n_p = len(pc)
    st = ai.ras_states_ph(s["n_d"], 6, max_exc, n_hole, n_p) if n_p else ai.ras_states(s["n_d"], 6, max_exc, n_hole)
    t = time.time()
    H = ai.build_block(st, m.initial)
    E = np.sort(spla.eigsh(H, k=14, which="SA", tol=1e-10)[0])
    t3 = float(E[3:12].mean() - E[0:3].mean())
    return dict(variant=variant, dim=len(st), E_3T2=t3, low=(E[:14] - E[0]).round(3).tolist(), time_s=time.time() - t)


if __name__ == "__main__":
    out = []
    for v in sys.argv[1:] or ["base", "abacusCF", "abacusCF+particle", "abacusCF+particle+vbtop", "base+particle"]:
        r = t2_energy(v)
        print(f"{v:28s} dim {r['dim']:7d}  E(3T2) {r['E_3T2']:.3f} eV  (exp 1.1)  [{r['time_s']:.0f}s]", flush=True)
        out.append(r)
    (F.OUT / "nio_single_frame_3T2.json").write_text(json.dumps(out, indent=1))
