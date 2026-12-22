"""Band-delocalisation widths of NiO L2,3 final states (blind test of the TiO2 mechanism).

Predeclared before looking at the spectrum: no scan; x (threshold exciton relative to the CBM)
from the NiO Z+1 supercell at ideal positions; Delta from the AFM PBE+U(LR) projected DOS of
Ni1 (majority = up).  Criterion: the band widths must not lower r with respect to the same model
without them, in both Auger-width arms (ab initio relaxed widths; widths scaled to Krause-Oliver).

Delta_{s,m}(w) = w - eps_{s,m} - G_{s,m}(w)^-1,  G = int rho(e)/(w + i eta - e) de, from the
normalised Ni-d PDOS per spin and cubic orbital; only w > E_F enters the decay (Pauli).
Cluster: d-only FP-Aci with the PBE+U Weiss field (h = 6 J2); with h > 0 the cluster ground
state has s = 1 (bit spin index) as majority, so cluster spin 1 <-> PDOS up (majority).
"""

from __future__ import annotations

import glob
import json
import re
from pathlib import Path

import fp_xas_atomx as F
import fp_xas_auger_widths as A
import fp_xas_score as S
import numpy as np

from atomx.embedding import charge_transfer_multiplet as ai

AFM = "/data/runs/qe_nio_u/afm_U6.07"
Z1 = "/data/runs/qe_nio_zplus1/scf_ideal"
QE_M = ["z2", "zx", "zy", "x2-y2", "xy"]          # projwfc real-harmonic order for l = 2
EG = {"z2", "x2-y2"}


def fermi(path):
    t = Path(path).read_text()
    m = re.search(r"the Fermi energy is\s+(-?\d+\.\d+)", t) or re.search(
        r"the spin up/dw Fermi energies are\s+(-?\d+\.\d+)", t) or re.search(
        r"highest occupied, lowest unoccupied level \(ev\):\s+(-?\d+\.\d+)", t)
    return float(m.group(1))


def ni_d_pdos():
    f = [p for p in glob.glob(f"{AFM}/nio.pdos_atm#1(Ni1)_wfc#*(d)")][0]
    dat = np.loadtxt(f)
    E = dat[:, 0] - fermi(f"{AFM}/nscf.out")
    # columns: E, ldos_up, ldos_dw, then (pdos_up, pdos_dw) per m
    pd = {}
    for k, m in enumerate(QE_M):
        pd[(0, m)] = dat[:, 3 + 2 * k]          # up
        pd[(1, m)] = dat[:, 4 + 2 * k]          # down
    return E, pd


def hybridisation(E, pd, eta=0.1):
    """Delta[spin_pdos][class] on grid E (class 'eg'/'t2g', averaged over its orbitals)."""
    out = {}
    for s in (0, 1):
        for cls in ("eg", "t2g"):
            ms = [m for m in QE_M if (m in EG) == (cls == "eg")]
            rho = sum(pd[(s, m)] for m in ms) / len(ms)
            rho = rho / np.trapezoid(rho, E)
            eps = np.trapezoid(E * rho, E)
            G = np.array([np.trapezoid(rho / (w + 1j * eta - E), E) for w in E])
            D = E + 1j * eta - eps - 1.0 / G
            ImD = -np.imag(D)
            ImD[E < 0] = 0.0                     # only empty states accept the electron
            out[(s, cls)] = np.clip(ImD, 0, None)
    return out


def cbm_minority(E, pd, thresh=0.02):
    rho = sum(pd[(1, m)] for m in QE_M)
    above = (E > 0) & (rho > thresh * rho[E > 0].max())
    return float(E[above][0])


def zplus1_x():
    t = Path(f"{Z1}/projwfc.out").read_text()
    cu = set()
    for m in re.finditer(r"state #\s*(\d+): atom\s+\d+\s+\((\w+)\s*\).*?\(l=(\d)", t):
        if m.group(2) == "Cu" and m.group(3) == "2":
            cu.add(int(m.group(1)))
    rows = []
    for blk in re.split(r"\n\s*==== e\(", t)[1:]:
        e = float(re.match(r"\s*\d+\)\s*=\s*(-?\d+\.\d+)", blk).group(1))
        w = sum(float(a) for a, b in re.findall(r"([\d.]+)\*\[#\s*(\d+)\]", blk.split("|psi|^2")[0]) if int(b) in cu)
        rows.append((e, w))
    s = Path(f"{Z1}/scf.out").read_text()
    nel = float(re.search(r"number of electrons\s+=\s+(\d+\.\d+)", s).group(1))
    nk = len(re.findall(r"^\s*k =", t, re.M))
    nb = len(rows) // nk
    E = np.array([r[0] for r in rows]).reshape(nk, nb)
    W = np.array([r[1] for r in rows]).reshape(nk, nb)
    h = nk // 2
    # tot_magnetization = -1: one more down electron
    n_up, n_dn = int((nel - 1) / 2), int((nel + 1) / 2)
    Ed, Wd, Eu = E[h:], W[h:], E[:h]
    imp = float(Ed[:, n_dn - 1].max())
    imp_w = float(Wd[:, n_dn - 1].mean())
    cbm = float(min(Ed[k, b] for k in range(h) for b in range(n_dn, nb) if Wd[k, b] < 0.1))
    return dict(impurity_eV=imp, impurity_Cu_d_weight=imp_w, cbm_minority_eV=cbm, x_eV=imp - cbm,
                homo_up_eV=float(Eu[:, n_up - 1].max()))


def band_widths(bf, st_f, Ef, Vf, E, ImD, eg_idx, e0_axis):
    """Gamma per final eigenstate; electron energy of (i, j) on the PDOS axis:
    e = e0_axis + (E_i - E_f0) - (E_j - E_j0)."""
    st_j = sorted({int(t) for s in st_f for m in range(10) for t in [ai._apply_c(int(s), m)[0]] if t is not None})
    idx = {s: n for n, s in enumerate(st_j)}
    Ej, Vj = np.linalg.eigh(ai.build_block(np.array(st_j, dtype=np.int64), bf).toarray())
    C = {}
    for bit in range(10):
        M = np.zeros((len(st_j), len(st_f)))
        for n, s in enumerate(st_f):
            t, g = ai._apply_c(int(s), bit)
            if t is not None:
                M[idx[t], n] = g
        C[bit] = Vj.T.conj() @ M @ Vf
    Gam = np.zeros(len(Ef))
    for i in range(len(Ef)):
        e = e0_axis + (Ef[i] - Ef[0]) - (Ej - Ej[0])
        k = np.clip(np.searchsorted(E, e), 0, len(E) - 1)
        for a in range(5):
            cls = "eg" if a in eg_idx else "t2g"
            for s in (0, 1):
                pdos_spin = 0 if s == 1 else 1      # cluster s=1 majority <-> PDOS up
                imd = ImD[(pdos_spin, cls)][k]
                Gam[i] += 2 * np.sum(np.abs(C[2 * a + s][:, i]) ** 2 * imd)
    return Gam


def main():
    E, pd = ni_d_pdos()
    ImD = hybridisation(E, pd)
    cbm = cbm_minority(E, pd)
    z = zplus1_x()
    name = "NiO"
    w = F.wannier_inputs(name)
    eg_idx = set(np.argsort(np.real(np.diag(w["d_h_d"])))[-2:].tolist())
    bi, bf, st_i, st_f = A.fp_aci_blocks(name)
    h = 6 * json.loads((F.OUT / "nio_j2.json").read_text())["J2_eV"]
    bi.spin_field = bf.spin_field = h
    Ef, Vf = np.linalg.eigh(ai.build_block(st_f, bf).toarray())
    Gs, _ = A.relaxed_gammas_ion("Ni2+", st_f)
    Ga = sum(Gs.values())
    Gb = band_widths(bf, st_f, Ef, Vf, E, ImD, eg_idx, cbm + z["x_eV"])
    _, _, g0 = A.level_spectrum(bi, bf, st_i, st_f, Ga)
    ko = 0.48 / g0["L3"]
    res = dict(zplus1=z, cbm_minority_pdos_eV=cbm, eg_idx=sorted(eg_idx), spin_field_eV=h, KO_scale=ko, arms={})
    for arm, Gauger in (("auger_ab_initio", Ga), ("auger_KO_scaled", Ga * ko)):
        for tag, Gop in (("no_band", Gauger), ("with_band", Gauger + Vf @ np.diag(Gb) @ Vf.conj().T)):
            o, mu, g = A.level_spectrum(bi, bf, st_i, st_f, Gop)
            sc = S.score(name, o, mu)
            spl, rat = A.doublet(o, mu)
            res["arms"][f"{arm}/{tag}"] = dict(r=sc["pearson_r"], Gamma=g, L2_split=spl, L2_ratio=rat)
            print(arm, tag, res["arms"][f"{arm}/{tag}"], flush=True)
    (F.OUT / "nio_band_widths.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "arms"}, indent=1))


if __name__ == "__main__":
    main()
