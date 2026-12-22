"""Figures of the atomx x ABACUS XAS/RIXS report, drawn from stored output/fp_xas products (no recomputation).

Usage (repo root): .venv/bin/python docs/reports/atomx_abacus_xas_rixs_2026_12_22/make_figures.py
Experiment: Ritsumeikan BL-11 / NIMS MDR, read from the local copy (XAS_DB).
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from fp_xas_score import score  # noqa: E402

OUT, FIG = ROOT / "output/fp_xas", HERE / "figures"
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.unicode_minus": False, "mathtext.default": "regular"})
EXP, BLUE, ORANGE = "#222222", "#1f6fb4", "#d9731a"


def xas():
    models = {"rutile-TiO2": ("FP-Aci + 能带宽度", "atomx_FP-Aci-band_rutile-TiO2_min.npz", "omega", "mu"),
              "a-Fe2O3": ("FP-Aci", "atomx_FP-Aci_a-Fe2O3.npz", "omega", "mu"),
              "NiO": ("DMFT 浴 + 俄歇宽度", "nio_auger_on_bath_ch16o_U6nb3s_D4.669_J.npz", "omega", "mu"),
              "CuO": ("FP-Aci", "atomx_FP-Aci_CuO.npz", "omega", "mu")}
    title = {"rutile-TiO2": "TiO$_2$ (d$^0$)", "a-Fe2O3": "α-Fe$_2$O$_3$ (d$^5$)", "NiO": "NiO (d$^8$)", "CuO": "CuO (d$^9$)"}
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0))
    rs = {}
    for ax, (name, (lab, f, kx, ky)) in zip(axes.flat, models.items(), strict=True):
        z = np.load(OUT / f)
        a = score(name, z[kx], z[ky])
        o = np.load(OUT / ("ocean_rutile.npz" if name == "rutile-TiO2" else f"ocean_{name}.npz"))
        b = score(name, o["E"], o["mu"])
        g, ex, th = a["_curves"]
        ax.plot(g, ex, color=EXP, lw=1.6, label="实验 PEY")
        ax.plot(g, th, color=BLUE, lw=1.3, label=f"atomx {lab}, r={a['pearson_r']:.3f}")
        ax.plot(b["_curves"][0], b["_curves"][2], color=ORANGE, lw=0.9, ls="--", label=f"OCEAN, r={b['pearson_r']:.3f}")
        ax.set_title(title[name], loc="left", fontsize=10)
        ax.set_yticks([])
        ax.set_ylim(top=1.42 * max(ex.max(), th.max(), b["_curves"][2].max()))
        ax.legend(fontsize=6.8, frameon=False, loc="upper right")
        rs[name] = {"atomx": a["pearson_r"], "ocean": b["pearson_r"], "file": f}
    for ax in axes[1]:
        ax.set_xlabel("光子能量 (eV)")
    fig.tight_layout()
    fig.savefig(FIG / "xas.pdf")
    return rs


def rixs():
    fig, ax = plt.subplots(figsize=(7.2, 3.1))
    for i, (f, lab, c) in enumerate([("rixs_nio_FP-Aci+Jex", "d-only 簇 + 交换场（FP-Aci+Jex）", BLUE),
                                     ("rixs_nio_best_U6nb3s_D4.669_J", "电荷转移 + DMFT 浴（XAS 双峰达标）", ORANGE)]):
        z = np.load(OUT / f"{f}.npz")
        x, y = z["loss"], z["intensity"]
        y = y / y[x > 0.5].max()
        ax.plot(x, np.minimum(y, 1.15) + 1.25 * (1 - i), color=c, lw=1.3)
        ax.text(5.95, 1.25 * (1 - i) + 0.72, lab, color=c, ha="right", fontsize=8.5)
    for e, t in ((1.1, "$^3$T$_2$"), (1.8, "$^3$T$_1$/$^1$E"), (3.0, "$^3$T$_1$(P) 区")):
        ax.axvspan(e - 0.15, e + 0.15, color="#888888", alpha=0.18, lw=0)
        ax.text(e, 2.52, t, ha="center", fontsize=8.5)
    ax.set(xlim=(0, 6), ylim=(0, 2.75), yticks=[], xlabel="能量损失 (eV)")
    fig.tight_layout()
    fig.savefig(FIG / "rixs.pdf")


def tendq():
    f = json.loads((OUT / "nio_dps_frame_hse_factorial_nb16.json").read_text())
    rows = [("d+p+s 框架：PBE $h_d$，PBE 杂化", f["h_d=_pbe310,Gamma=_pbe310"]),
            ("d+p+s 框架：PBE $h_d$，HSE 杂化", f["h_d=_pbe310,Gamma=_hse"]),
            ("d+p+s 框架：HSE 球平均 $h_d$，HSE 杂化", f["h_d=_hse spherical,Gamma=_hse"]),
            ("混合框架：Wannier p–d + 粒子链（激发数 ≤3）", 0.964),
            ("d+p+s 框架：HSE $h_d$，HSE 杂化（未扣双计数）", f["h_d=_hse,Gamma=_hse"])]
    fig, ax = plt.subplots(figsize=(7.2, 2.3))
    ax.axvspan(0.95, 1.25, color="#888888", alpha=0.2, lw=0)
    ax.axvline(1.1, color=EXP, lw=1)
    for i, (_, v) in enumerate(rows[::-1]):
        ax.plot(v, i, "o", color=BLUE, ms=6)
        ax.text(v + 0.04, i, f"{v:.2f}", va="center", fontsize=8.5)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]], fontsize=8.5)
    ax.set(xlim=(0.3, 2.1), ylim=(-0.6, 4.9), xlabel="E($^3$T$_2$) (eV)；竖线为实验 1.1，灰带为 ±0.15 验收范围")
    fig.tight_layout()
    fig.savefig(FIG / "tendq.pdf")


if __name__ == "__main__":
    print(json.dumps(xas(), indent=1))
    rixs()
    tendq()
