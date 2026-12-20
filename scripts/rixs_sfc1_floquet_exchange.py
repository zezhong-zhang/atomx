"""SFC1: strong-field x strong-correlation — Floquet-renormalized exchange seen by L3 RIXS.

Two-site Hubbard model with Cu-like 2p cores (embedding.floquet_cluster.
HubbardDimerL3), pumped by a CW field entering as a Peierls phase
phi(t) = a sin(W t), a = e E0 d / (hbar W).  Compared:

  exact     Floquet ED with all Bessel harmonics (non-perturbative in A)
  bessel    sum_m J_m(a)^2 4 t^2 / (U + m W)   (Mentink-Balzer-Eckstein 2015)
  taylorN   Floquet ED with e^{i phi} truncated at order N in a (N = 1, 2, 4)
  a2        small-a expansion 4t^2/U [1 + (a^2/2) W^2/(U^2 - W^2)]

and the Floquet-KH L3 RIXS spectrum at q.d = pi, with the pump dressing
(i) final states only vs (ii) intermediate + final states.

Output: output/rixs_sfc1/report.json, sfc1.png
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import jv

from atomx.embedding import floquet_cluster as fc

OUT = Path(__file__).resolve().parents[1] / "output" / "rixs_sfc1"
OUT.mkdir(parents=True, exist_ok=True)

T_HOP, U, UC = 0.4, 4.0, 3.0                # eV
OMEGA = 1.5                                   # pump [eV]; U/W = 2.67 (off-resonant)
OMEGA_NEAR_RES = 1.3                          # U - 3W = 0.1 eV (three-photon near-resonance)
D_BOND_A = 3.9                                # Cu-Cu distance [Angstrom]
GAMMA = 0.6                                   # core-hole FWHM [eV]
NR, MMAX = (-14, 14), 12
EPS0, C0 = 8.8541878128e-12, 299792458.0


def model():
    return fc.HubbardDimerL3(t=T_HOP, U=U, Uc=UC)


def j_floquet(a, order=None):
    m = model()
    Hg, _ = m.harmonics(a, OMEGA, order, MMAX)
    ns, eps, Uv = fc.floquet_states(Hg, OMEGA, NR)
    _, v0 = m.ground_vector()
    g = fc._connected_state(Uv, Hg[0].shape[0], ns, v0[:, 0])
    return float(-eps[g])


def j_bessel(a):
    return sum(jv(k, a) ** 2 * 4 * T_HOP**2 / (U + k * OMEGA) for k in range(-40, 41))


def j_a2(a):
    return 4 * T_HOP**2 / U * (1 + 0.5 * a**2 * OMEGA**2 / (U**2 - OMEGA**2))


def rixs(a, dress_intermediate=True, qd=math.pi):
    m = model()
    Hg, HI = m.harmonics(a, OMEGA, None, MMAX)
    if not dress_intermediate:
        HI = {0: m.harmonics(0.0, OMEGA, None, 0)[1][0]}
    _, v0 = m.ground_vector()
    Din = m.dipole(np.array([1.0, 0, 0]), (1.0, np.exp(1j * qd)))
    HI0 = m.harmonics(0.0, OMEGA, None, 0)[1][0]
    EI, VI = np.linalg.eigh(HI0)
    e0, _ = m.ground_vector()
    w = np.abs(VI.conj().T @ (Din @ v0[:, 0])) ** 2
    lo = np.median(EI) > EI
    w_in = EI[lo][np.argmax(w[lo])] - e0[0]          # undriven L3 resonance
    loss_all, wt_all = [], []
    for eo in (np.array([0, 1.0, 0]), np.array([0, 0, 1.0])):
        Dout = m.dipole(eo)
        loss, wt, _ = fc.floquet_kh_sticks(Hg, HI, Din, Dout, w_in, GAMMA, OMEGA, NR, v0[:, 0])
        loss_all.append(loss)
        wt_all.append(wt)
    return np.concatenate(loss_all), np.concatenate(wt_all)


def lorentz(grid, loss, wt, eta=0.03):
    return (wt[None, :] * (eta / np.pi) / ((grid[:, None] - loss[None, :]) ** 2 + eta**2)).sum(1)


def exchange_curves(a_grid):
    rows = {"a": a_grid.tolist(), "exact": [], "bessel": [], "a2": [],
            "taylor1": [], "taylor2": [], "taylor4": [], "taylor12": []}
    for a in a_grid:
        rows["exact"].append(j_floquet(a))
        rows["bessel"].append(j_bessel(a))
        rows["a2"].append(j_a2(a))
        for N in (1, 2, 4, 12):
            rows[f"taylor{N}"].append(j_floquet(a, N))
    return rows


def error_summary(a_grid, rows):
    ex = np.array(rows["exact"])

    def rel(key, amax, normalized=False):
        sel = a_grid <= amax + 1e-12
        y = np.array(rows[key])
        if normalized:  # remove the a = 0 O(t^2/U^2) offset of the large-U formulas
            return float(np.max(np.abs((y[sel] / y[0]) / (ex[sel] / ex[0]) - 1)))
        return float(np.max(np.abs(y[sel] / ex[sel] - 1)))

    out = {}
    for k in ("bessel", "a2", "taylor1", "taylor2", "taylor4", "taylor12"):
        out[k] = {f"max_rel_err_a<={am}": rel(k, am) for am in (0.5, 1.5, 3.0)}
        if k in ("bessel", "a2"):
            out[k].update({f"normalized_max_rel_err_a<={am}": rel(k, am, True) for am in (0.5, 1.5, 3.0)})
    return out


def main():
    global OMEGA
    a_grid = np.linspace(0.0, 3.0, 61)
    curves, summaries = {}, {}
    for label, om in (("off_resonant", OMEGA), ("near_resonant", OMEGA_NEAR_RES)):
        saved, OMEGA = OMEGA, om
        curves[label] = exchange_curves(a_grid)
        summaries[label] = error_summary(a_grid, curves[label])
        OMEGA = saved
        print(f"--- W = {om} eV ({label}), J(0) = {curves[label]['exact'][0]*1e3:.2f} meV, "
              f"4t^2/U = {4*T_HOP**2/U*1e3:.2f} meV")
        for k, v in summaries[label].items():
            print(f"  {k:9s} " + "  ".join(f"{kk}={vv:.2e}" for kk, vv in v.items()))

    # RIXS spectra (off-resonant pump), q.d = pi (magnon) and q.d = 0 (sidebands)
    spectra, lines = {}, {}
    grid = np.linspace(-1.6, 1.9, 3501)
    for qd, qlab in ((math.pi, "q=pi"), (0.0, "q=0")):
        for a in (0.0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 2.4):
            for dress in (True, False):
                loss, wt = rixs(a, dress, qd)
                key = f"{qlab} a={a}" + ("" if dress else " final-only")
                Jx = j_floquet(a)
                f = lambda x, wt=wt, loss=loss: float(wt[np.abs(loss - x) < 1e-6].sum())  # noqa: E731
                lines[key] = {"J_exact_eV": Jx, "magnon": f(Jx), "sideband_+W": f(Jx + OMEGA),
                              "sideband_-W": f(Jx - OMEGA), "elastic": f(0.0)}
                if a in (0.0, 0.8, 1.6, 2.4):
                    spectra[key] = lorentz(grid, loss, wt).tolist()
                print(key, {k: f"{v:.4g}" for k, v in lines[key].items()})

    def L(k):
        return lines[k]
    # small-a law: one-photon sideband weight ~ a^2 (ratio -> 4 on halving a)
    sb_ratio = (L("q=0 a=0.1")["sideband_-W"] / L("q=0 a=0.05")["sideband_-W"])
    gates = {
        "G_s1_taylor_converges_to_exact": summaries["off_resonant"]["taylor12"]["max_rel_err_a<=3.0"] < 1e-3,
        "G_s2_linear_response_fails_by_a=1.5": summaries["off_resonant"]["taylor1"]["max_rel_err_a<=1.5"] > 0.2,
        "G_s3_undriven_has_no_sidebands": max(L("q=0 a=0.0")["sideband_-W"], L("q=pi a=0.0")["sideband_+W"]) < 1e-25,
        "G_s4_parity_q=pi_no_sidebands": max(L(f"q=pi a={a}")["sideband_-W"] + L(f"q=pi a={a}")["sideband_+W"]
                                             for a in (0.4, 0.8, 1.6)) < 1e-25,
        "G_s5_parity_q=0_no_magnon": max(L(f"q=0 a={a}")["magnon"] for a in (0.0, 0.8, 1.6)) < 1e-25,
        "G_s6_q=0_sideband_~a^2": abs(sb_ratio / 4 - 1) < 0.02,
        "G_s7_bessel_converges_small_a": summaries["off_resonant"]["bessel"]["normalized_max_rel_err_a<=0.5"] < 0.01,
    }
    print("sideband ratio a=0.1/0.05:", sb_ratio)
    print("gates:", gates)
    field = {f"a={a}": {"E0_V_per_A": a * OMEGA / D_BOND_A,
                        "I_W_per_cm2": 0.5 * C0 * EPS0 * (a * OMEGA / D_BOND_A * 1e10) ** 2 / 1e4}
             for a in (0.8, 1.6, 2.4)}
    print("pump field:", field)
    report = {"model": {"t": T_HOP, "U": U, "Uc": UC, "Omega": OMEGA, "Omega_near_res": OMEGA_NEAR_RES,
                        "Gamma_FWHM": GAMMA, "n_range": NR, "harmonics": MMAX, "bond_A": D_BOND_A},
              "exchange_vs_a": curves, "error_summary": summaries, "rixs_lines": lines,
              "pump_field": field, "gates": gates}
    (OUT / "report.json").write_text(json.dumps(report, indent=2))
    plot(a_grid, curves, grid, spectra)
    assert all(gates.values()), gates


def plot(a_grid, curves, grid, spectra):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    for axi, (label, om) in zip(ax[:2], (("off_resonant", OMEGA), ("near_resonant", OMEGA_NEAR_RES)), strict=True):
        rows = curves[label]
        J0 = rows["exact"][0]
        for k, st in (("exact", "k-"), ("bessel", "C0--"), ("a2", "C1:"), ("taylor1", "C2-"),
                      ("taylor2", "C3-"), ("taylor4", "C4-")):
            axi.plot(a_grid, np.array(rows[k]) / J0, st, label=k)
        axi.axhline(0, color="gray", lw=.5)
        axi.set_xlabel("drive a = eE0 d / hbar W")
        axi.set_ylabel("J_eff / J_exact(0)")
        axi.set_title(f"t={T_HOP}, U={U}, W={om} eV ({label})")
        axi.set_ylim(-1.5, 3.0)
        axi.legend(fontsize=8)
    norm = max(spectra["q=pi a=0.0"])
    for i, a in enumerate((0.0, 0.8, 1.6, 2.4)):
        ax[2].plot(grid, np.array(spectra[f"q=pi a={a}"]) / norm, color=f"C{i}", label=f"q=pi a={a}")
        ax[2].plot(grid, np.array(spectra[f"q=0 a={a}"]) / norm, ":", color=f"C{i}", label=f"q=0 a={a}")
    ax[2].set_yscale("log")
    ax[2].set_ylim(1e-6, 3)
    ax[2].set_xlabel("energy loss (eV)")
    ax[2].set_title(f"Floquet L3 RIXS (W={OMEGA} eV): magnon at q=pi, sidebands at q=0")
    ax[2].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "sfc1.png", dpi=130)


if __name__ == "__main__":
    main()
