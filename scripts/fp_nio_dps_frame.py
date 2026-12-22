"""Single-frame NiO model from ONE set of projected Wannier functions (ABACUS PBE, paramagnetic):
O 2p + Ni 3d + Ni 4s + Ni 4p (12 WFs), projection-only disentanglement in an outer energy window.

Declared choices (fixed before looking at the 3T2 result):
* trials: O 2p and Ni 3d = natural orbitals of the occupied density (as wannier_l23); Ni 4s, 4p =
  natural orbitals of the UNOCCUPIED window density (excludes the 3s/3p semicore zetas);
* outer window = band indices s0 .. s0+nb from the bottom of the O 2p + Ni 3d block; nb = 12 (exactly
  the O 2p + 3d + 4s + 4p manifold, 4p bands average 12-18 eV above E_F), 13 and 14 reported as the
  disentanglement check (a W given in eV in an earlier draft was rank deficient: only 9 bands);
* host = all non-d Wannier functions of the lattice (O 2p, Ni 4s, 4p): Delta(w) of the central d
  is exact for that host, Delta = sum_k V_k (w - H_host(k))^-1 V_k^+;
* bath: occupied part of Gamma(w) (w < E_F) -> hole Lanczos chain, unoccupied -> particle chain,
  both in the same energy zero; the d crystal field is the Wannier on-site h_d; the scalar d level
  is fixed by the two-site-J Delta* (4.669 eV) referenced to the first hole-chain site, as before.
Observable: 3T2 - 3A2 of the cluster (first RIXS d-d peak, exp 1.1 eV; acceptance +-0.15 eV).
Writes output/fp_xas/nio_dps_frame{TAG}.json and nio_dps_hybridization{TAG}_nb*.npz.
Environment: FP_NIO_RUN = ABACUS run directory (default ~/data/dmft/nio_pm, PBE), FP_NIO_TAG = file
suffix (e.g. "_hse" for the HSE06 run in /data/runs/abacus_nio_hse/hse); everything else is fixed.
`fp_nio_dps_frame.py --factorial _pbe310 _hse 16` swaps h_d and Gamma(w) between two saved frames."""
import json
import os
import re
import sys
import time
from pathlib import Path

import fp_xas_atomx as F
import numpy as np
import scipy.sparse.linalg as spla

from atomx.embedding import abacus_hr as ah
from atomx.embedding import charge_transfer_multiplet as ai
from atomx.embedding import wannier_l23 as wl

RUN = Path(os.environ.get("FP_NIO_RUN", Path.home() / "data/dmft/nio_pm"))
TAG = os.environ.get("FP_NIO_TAG", "")
DELTA = 4.669


def natural(Hl, U, E, layout, atom, L, band_mask):
    """per m, the zeta combination with the largest weight in the selected bands (nk x nb mask)."""
    Uw = U * band_mask[:, None, :]
    rho = np.einsum("kin,kjn->ij", Uw, Uw.conj(), optimize=True) / len(Hl)
    cols = []
    for m in range(2 * L + 1):
        idx = [i for i, (aa, _, ll, _, mm) in enumerate(layout.labels) if aa == atom and ll == L and mm == m]
        ev, ec = np.linalg.eigh(rho[np.ix_(idx, idx)])
        v = np.zeros(Hl.shape[1], complex)
        v[idx] = ec[:, -1]
        cols.append(v)
    return np.array(cols).T


def atomic(nbasis, layout, atom, L, zeta):
    """Loewdin orbitals of one radial zeta (columns m = 0..2L), as fixed trial functions."""
    cols = []
    for m in range(2 * L + 1):
        i = [n for n, (aa, _, ll, zz, mm) in enumerate(layout.labels) if aa == atom and ll == L and zz == zeta and mm == m]
        v = np.zeros(nbasis, complex)
        v[i[0]] = 1.0
        cols.append(v)
    return np.array(cols).T


def build(W=12.0, kgrid=(8, 8, 8), kfine=24, eta=0.08, frame="dps", dtrial="natural"):
    """frame "dps": O 2p + Ni 3d + 4s + 4p (12 WFs), "pd": O 2p + Ni 3d (8 WFs, host = O 2p only);
    dtrial "natural" (occupied natural orbital of the two d zetas), "zeta0" / "zeta1" (one zeta)."""
    out = next(RUN.glob("OUT.*"))
    orb = re.search(r"^\s*orbital_dir\s+(\S+)", (RUN / "INPUT").read_text(), re.M)
    layout = wl.parse_layout(RUN / "STRU", orb.group(1) if orb else RUN)
    hr_path, sr_path = ah.hr_sr_paths(out)
    HR, SR = wl.read_csr(hr_path), wl.read_csr(sr_path)
    ks = wl.mp_grid(kgrid)
    Hl, _ = wl.lowdin_hk(HR, SR, ks)
    E, U = np.linalg.eigh(Hl)
    nocc = wl._n_occupied(out, layout)
    ef = 0.5 * (np.sort(E.ravel())[nocc * len(ks) - 1] + np.sort(E.ravel())[nocc * len(ks)])
    ni = [i for i, (sp, _) in enumerate(layout.atoms) if sp == "Ni"][0]
    ox = [i for i, (sp, _) in enumerate(layout.atoms) if sp == "O"][0]
    occ = ef > E
    G_op = natural(Hl, U, E, layout, ox, 1, occ)
    G_d = natural(Hl, U, E, layout, ni, 2, occ) if dtrial == "natural" else atomic(
        Hl.shape[1], layout, ni, 2, int(dtrial[-1]))
    pd = np.hstack([G_op, G_d])
    wb = (np.abs(np.einsum("kin,ij->knj", U.conj(), pd, optimize=True)) ** 2).sum(2).mean(0)
    s0 = max(range(E.shape[1] - 8), key=lambda s: wb[s:s + 8].sum())
    unocc = (ef < E) & (ef + W > E)
    G_s = natural(Hl, U, E, layout, ni, 0, unocc)
    G_p = natural(Hl, U, E, layout, ni, 1, unocc)
    G = np.hstack([G_op, G_d, G_s, G_p] if frame == "dps" else [G_op, G_d])   # O p(3), d(5)[, s(1), p(3)]
    nb = int(W)                                                # band-index window s0 .. s0+nb (rank-safe)
    win = np.zeros_like(E, bool)
    win[:, s0:s0 + nb] = True
    A = np.einsum("kin,ij->knj", U.conj(), G, optimize=True) * win[:, :, None]
    u, sv, vh = np.linalg.svd(A, full_matrices=False)
    Ao = u @ vh
    Hk = np.einsum("kni,kn,knj->kij", Ao.conj(), E, Ao, optimize=True)
    # per-spin density matrix of the d Wannier functions (nspin 1), ABACUS dxy sign -> atomx cubic basis
    sgn = np.asarray(ah.ABACUS_TO_CUBIC_SIGN, float)
    rho_d = np.real(np.einsum("kn,kni,knj->ij", (ef > E).astype(float), Ao[:, :, 3:8].conj(), Ao[:, :, 3:8],
                              optimize=True)) / len(ks)
    rho_d = sgn[:, None] * rho_d * sgn[None, :]
    Hk = 0.5 * (Hk + Hk.conj().transpose(0, 2, 1)) - ef * np.eye(Hk.shape[1])
    rng = range(-4, 5)
    Rs = np.array([(a, b, c) for a in rng for b in rng for c in rng], float)
    HWR = np.einsum("rk,kij->rij", np.exp(-2j * np.pi * Rs @ ks.T), Hk) / len(ks)
    kf = wl.mp_grid((kfine,) * 3)
    Hf = np.einsum("kr,rij->kij", np.exp(2j * np.pi * kf @ Rs.T), HWR)
    Hf = 0.5 * (Hf + Hf.conj().transpose(0, 2, 1))
    d, h = slice(3, 8), np.r_[0:3, 8:G.shape[1]]
    h_d = np.real(HWR[np.all(Rs == 0, 1)][0][d, d])
    eh, vhst = np.linalg.eigh(Hf[:, h][:, :, h])
    Vk = np.einsum("kab,kbn->kan", Hf[:, d][:, :, h], vhst)   # d -> host eigenstates
    w2 = np.abs(Vk) ** 2                                       # (k, 5, n)
    om = np.arange(-25.0, 25.0, 0.02)
    gam = np.zeros((5, om.size))
    for n in range(eh.shape[1]):
        for k0 in range(0, len(kf), 2000):
            e = eh[k0:k0 + 2000, n]
            lor = eta / np.pi / ((om[None, :] - e[:, None]) ** 2 + eta ** 2)
            gam += np.einsum("ka,kw->aw", w2[k0:k0 + 2000, :, n], lor) / len(kf)
    eg, t2 = [0, 3], [1, 2, 4]
    info = dict(n_bands=nb, E_F=float(ef), min_singular=float(sv.min()), mean_singular=float(sv.mean()), tenDq_hd=float(h_d.diagonal()[eg].mean() - h_d.diagonal()[t2].mean()),
                eps_d=float(np.trace(h_d) / 5))
    info["host_bandwidth_ev"] = [float(eh.min()), float(eh.max())]
    info["rho_d"] = rho_d.tolist()
    info["n_d"] = float(2 * np.trace(rho_d))
    return om, gam, h_d, info


def chain(om, g, n):
    a, b = np.zeros((n, 5)), np.zeros((n, 5))
    dw = om[1] - om[0]
    for o in range(5):
        v = np.sqrt(np.clip(g[o], 0, None) * dw)
        b[0, o] = np.linalg.norm(v)
        Q = [v / b[0, o]]
        for j in range(n):
            q = Q[-1]
            a[j, o] = q @ (om * q)
            if j + 1 == n:
                break
            r = om * q
            for _ in range(2):
                for qq in Q:
                    r = r - (qq @ r) * qq
            b[j + 1, o] = np.linalg.norm(r)
            Q.append(r / b[j + 1, o])
    return [(np.diag(a[j]).astype(complex), np.diag(b[j]).astype(complex)) for j in range(n)]


def t2(om, gam, h_d, n_hole=8, n_part=4, max_exc=2, gap=0.0):
    s = F.SYSTEMS["NiO"]
    w = F.wannier_inputs("NiO")
    ini, fin = F.ion_integrals(s["ion"])
    j = json.loads((F.OUT / "nio_delta_from_J_ULR.json").read_text())
    kdd, kpd = F.fpb_kappas("FP-B-JU-ci", "NiO")
    occ, emp = om < -gap, om > gap
    hole = chain(om[occ], gam[:, occ], n_hole)
    part = chain(om[emp], gam[:, emp], n_part)
    m = ai.mlft_setup(s["n_d"], h_d, hole[0][0], hole[0][1], ini, fin, U_dd=j["U_dd"], U_pd=j["U_pd"], kappa=kdd,
                      kappa_pd=kpd, bath_chain=hole[1:], n_d_target=float(w["pd_n_d"]),
                      double_counting="delta", delta_target=DELTA)
    m.initial.particle_chain = part
    st = ai.ras_states_ph(s["n_d"], 6, max_exc, n_hole, n_part)
    H = ai.build_block(st, m.initial)
    E = np.sort(spla.eigsh(H, k=14, which="SA", tol=1e-10)[0])
    return float(E[3:12].mean() - E[0:3].mean()), len(st), (E - E[0]).round(3).tolist()


def factorial(tag_a: str, tag_b: str, nb: float = 16.0) -> dict:
    """Post-hoc 2x2 decomposition: d levels h_d and hybridization Gamma(w) taken from two saved
    frames (e.g. "_pbe310" and "_hse"), plus frame-b h_d with its eg-t2g splitting removed."""
    A = np.load(F.OUT / f"nio_dps_hybridization{tag_a}_nb{nb:g}.npz")
    B = np.load(F.OUT / f"nio_dps_hybridization{tag_b}_nb{nb:g}.npz")
    if not np.allclose(A["om"], B["om"]):
        raise ValueError("frequency grids differ")
    res = {}
    for hn, hd in ((tag_a, A["h_d"]), (tag_b, B["h_d"])):
        for gn, g in ((tag_a, A["gam"]), (tag_b, B["gam"])):
            res[f"h_d={hn},Gamma={gn}"] = t2(A["om"], g, hd, 8, 4, 2)[0]
    sph = B["h_d"].copy()
    np.fill_diagonal(sph, np.trace(sph).real / 5)
    res[f"h_d={tag_b} spherical,Gamma={tag_b}"] = t2(A["om"], B["gam"], sph, 8, 4, 2)[0]
    (F.OUT / f"nio_dps_frame{tag_b}_factorial_nb{nb:g}.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    if sys.argv[1:2] == ["--factorial"]:
        print(json.dumps(factorial(sys.argv[2], sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else 16.0)))
        sys.exit(0)
    res = []
    for W in [float(x) for x in sys.argv[1:]] or [12.0, 13.0, 14.0]:
        t = time.time()
        om, gam, h_d, info = build(W)
        np.savez(F.OUT / f"nio_dps_hybridization{TAG}_nb{W:g}.npz", om=om, gam=gam, h_d=h_d,
                 rho_d=np.asarray(info["rho_d"]))
        occ = om < 0
        info["V2_occ_eg_t2g"] = [float(gam[[0, 3]][:, occ].sum(1).mean() * 0.02), float(gam[[1, 2, 4]][:, occ].sum(1).mean() * 0.02)]
        info["V2_emp_eg_t2g"] = [float(gam[[0, 3]][:, ~occ].sum(1).mean() * 0.02), float(gam[[1, 2, 4]][:, ~occ].sum(1).mean() * 0.02)]
        for nh, npt, mx in ((8, 4, 2), (12, 6, 2)):
            e3, dim, low = t2(om, gam, h_d, nh, npt, mx)
            info[f"E_3T2_h{nh}p{npt}x{mx}"] = e3
        info["time_s"] = time.time() - t
        info["run"] = str(RUN)
        print(json.dumps(info), flush=True)
        res.append(info)
    (F.OUT / f"nio_dps_frame{TAG}.json").write_text(json.dumps(res, indent=1))
