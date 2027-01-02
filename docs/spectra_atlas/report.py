"""Typeset a vector report from the verified atlas snapshot (ReportLab + TTF)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from itertools import groupby
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = "https://github.com/zezhong-zhang/atomx/blob/"
ARCHIVE = BASE + "72cb5c2b9801b204cbfbbddb356d4a8f1712460d/docs/"
NOW = BASE + "main/docs/"
DOI = "https://doi.org/"
INK = "#142F44"
DARK = "#0D273B"
TEAL = "#00786F"
RUST = "#BA4C22"
GREY = "#456177"
GRID = "#D7E2E5"
LIGHT = "#EDF5F3"
WHITE = "#FFFFFF"
W, H = 595, 842
LEFT = 40
WIDTH = 515
SOURCE = ("全谱分项记录", ARCHIVE + "spectra_atlas/README.md")
CE = ("单模基准", NOW + "branch_physics/ce_thermal.md")
PREVIOUS = (
    "样品基线",
    BASE + "804cc0e58c75b2eee9ca5e0d091a027a3c4eac13/docs/branch_physics/ce_samples.md",
)
FILM = ("Gorbenko 等 · 图 3", DOI + "10.3390/ma16051869")
EFG = (
    "Páterek 等 · EFG",
    "https://www.sciencedirect.com/science/article/abs/pii/S0022231318323597",
)
NIST = (
    "NIST · SRD 128",
    "https://physics.nist.gov/PhysRefData/XrayTrans/Html/experimental.html",
)


def ce(k):
    return json.loads((HERE.parent / "branch_physics" / f"ce_{k}.json").read_bytes())


def load():
    d = json.loads((HERE / "evidence.json").read_bytes())
    for name, h in d["sha256"].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != h:
            raise ValueError("changed input " + name)
    return d["data"]


def runs(s, bold):
    latin = "DB" if bold else "DV"
    glyphs = pdfmetrics.getFont(latin).face.charWidths
    for f, g in groupby(str(s), lambda ch: latin if ord(ch) in glyphs else "CN"):
        v = "".join(g)
        if any(ord(ch) not in pdfmetrics.getFont(f).face.charWidths for ch in v):
            raise ValueError(f"missing glyphs {v}")
        yield f, v


def txt(x, y, s, size=10, color=INK, bold=False, align="left", width=None):
    chunks = list(runs(s, bold))
    length = sum(pdfmetrics.stringWidth(v, f, size) for f, v in chunks)
    if width and length > width:
        size *= width / length
        length = width
        if size < 7.5:
            raise ValueError((s, size))
    x -= length * dict(left=0, right=1, center=0.5)[align]
    if x < 20 or x + length > 575:
        raise ValueError((x, length, s))
    c.setFillColor(HexColor(color))
    for f, v in chunks:
        c.setFont(f, size)
        c.drawString(x, H - y, v)
        x += pdfmetrics.stringWidth(v, f, size)
    return length


def box(x, y, w, h, col):
    c.setFillColor(HexColor(col))
    c.rect(x, H - y - h, w, h, stroke=0, fill=1)


def rule(x, y, end, y2=None, col=GRID, thick=0.65):
    c.setStrokeColor(HexColor(col))
    c.setLineWidth(thick)
    c.line(x, H - y, end, H - (y if y2 is None else y2))


def begin(n, section, title, note):
    c.bookmarkPage(str(n))
    c.addOutlineEntry(title, str(n))
    box(40, 33, 5, 14, TEAL)
    txt(52, 45, "atomx", 14, INK, True)
    txt(111, 44, "/   实验谱与理论对照     ·     2027.01.02", 9, GREY)
    txt(555, 45, f"{n:02}   /   {section}", 9, TEAL, True, "right")
    rule(40, 59, 555)
    txt(40, 101, title, 23, INK, True, width=515)
    txt(40, 128, note, 10.5, GREY, width=515)


def finish(n, *links):
    rule(40, 776, 555)
    txt(40, 795, "来源", 8, GREY)
    x = 71
    for name, url in links:
        w = txt(x, 795, name, 8.4, TEAL)
        c.linkURL(url, (x, H - 799, x + w, H - 785), relative=0, thickness=0)
        rule(x, 798, x + w, col="#8ABFB8", thick=0.5)
        x += w + 17
    if x > 572:
        raise ValueError("sources overflow")
    txt(40, 818, "ATOMX     /     SPECTROSCOPY     +     EXPERIMENT", 7.7, GREY, True)
    txt(555, 818, f"{n:02}    /    53", 8, INK, True, "right")
    c.showPage()


def sub(y, title, tag=""):
    txt(40, y, title, 13, INK, True)
    txt(555, y, tag, 8.7, GREY, align="right")


def lines(y, *values):
    for i, s in enumerate(values):
        txt(40, y + i * 17, s, 10, GREY, width=515)


def takeaway(y, title, body):
    box(40, y, 515, 59, LIGHT)
    box(40, y, 3, 59, TEAL)
    txt(53, y + 22, title, 11, TEAL, True, width=489)
    txt(53, y + 43, body, 9.6, INK, width=489)


def table(y, widths, header, rows, h=25, size=9.5, left=(0,), em=()):
    assert sum(widths) == 515
    box(40, y, 515, h, INK)
    for i, row in enumerate([header, *rows]):
        if i and i % 2 == 0:
            box(40, y + i * h, 515, h, "#F2F6F7")
        x = 40
        for j, (w, v) in enumerate(zip(widths, row, strict=True)):
            col = WHITE if i == 0 else (TEAL if j in em else INK)
            if isinstance(v, tuple):
                v, col = v
            txt(
                x + 7 if j in left else x + w - 7,
                y + (i + 0.5) * h + 3.2,
                v,
                size,
                col,
                i == 0 or j in em,
                "left" if j in left else "right",
                w - 14,
            )
            x += w
    rule(40, y + (len(rows) + 1) * h, 555)


def graph(y, h, series, xt, yt, legend, xaxis, unit, markers=True):
    x0, x1 = 74, 545

    def scale(v, grid):
        return (v - grid[0]) / (grid[-1] - grid[0])

    def fx(v):
        return x0 + (x1 - x0) * scale(v, xt)

    def fy(v):
        return y + h * (1 - scale(v, yt))

    txt(40, y - 16, unit, 8.6, GREY)
    x = 545
    palette = [INK, TEAL, RUST]
    for i, lbl in reversed(list(enumerate(legend))):
        w = txt(x, y - 16, lbl, 8.6, palette[i], True, "right")
        x -= w + 6
        if i == 2:
            c.setDash(4, 2)
        rule(x - 15, y - 19, x, col=palette[i], thick=1.6)
        c.setDash()
        x -= 31
    for v in yt:
        rule(x0, fy(v), x1, col=GRID if v != 0 else "#90A6AE")
        txt(x0 - 7, fy(v) + 2.8, f"{v:g}", 8.1, GREY, align="right")
    for v in xt:
        rule(fx(v), y + h, fx(v), y + h + 3)
        txt(fx(v), y + h + 15, f"{v:g}", 8.3, GREY, align="center")
    txt(310, y + h + 31, xaxis, 8.7, GREY, align="center")
    c.saveState()
    p = c.beginPath()
    p.rect(x0 - 2, H - y - h - 2, x1 - x0 + 4, h + 4)
    c.clipPath(p, stroke=0, fill=0)
    for i, vals in reversed(list(enumerate(series[1:]))):
        points = [(fx(a), H - fy(b)) for a, b in zip(series[0], vals, strict=True)]
        p = c.beginPath()
        p.moveTo(*points[0])
        for a, b in points[1:]:
            p.lineTo(a, b)
        c.setStrokeColor(HexColor(palette[i]))
        c.setLineWidth(1.7 if i == 1 else 1.2 if i == 2 else 0.8)
        if i == 2:
            c.setDash(4, 2)
        c.drawPath(p)
        c.setDash()
        if i == 0 and markers:
            c.setFillColor(HexColor(INK))
            for a, b in points:
                c.circle(a, b, 1.7, stroke=0, fill=1)
    c.restoreState()


def overview(d):
    # Keep the large vector comparison and the following A4 details in a
    # single PDF. The front page also renders as the standalone overview.
    if __package__:
        from . import poster
    else:
        import poster

    poster.draw(c, d, runs)
    c.setPageSize((W, H))


def cerium(d, s):
    begin(
        2,
        "气相与晶体",
        "Ce 的线位误差从哪里开始增大",
        "晶体沿用预先指定的八氧量子簇与 32 个外氧。每个样品的两带各自满足 |误差| ≤ 1% 才算通过。",
    )
    sub(166, "气相 Ce IV 的三条跃迁", "本轮重算   /   132 样条 · L ≤ 20")
    gas = ce("df_clock")["arms"][0]["gas_lines"]
    rows = []
    for v in gas.values():
        rows.append(
            [
                f"{v['measured_nm']:.3f}",
                f"{1e7 / v['measured_nm']:.1f}",
                f"{v['theory_cm1']:.1f}",
                f"{v['error_cm1']:+.1f}",
                f"{v['relative']:+.3%}",
            ]
        )
    table(
        182,
        [103, 111, 109, 100, 92],
        ["实验 / nm", "实验 / cm⁻¹", "计算 / cm⁻¹", "差 / cm⁻¹", "相对误差"],
        rows,
        24,
        em=(2,),
    )
    lines(
        303,
        "Ce IV 是三价铈的光谱记号。三线 MAE 为 119.87 cm⁻¹，共用气相径向空间，未作能移。",
    )
    sub(343, "Ce³⁺ 掺杂 YAG 的双带波数", "归档重评   /   两列依次为第一带、第二带")
    names = [
        "Xu 单晶",
        "Assylbayev 单晶",
        "Páterek · EFG",
        "Gorbenko · 膜",
        "粉末 x006",
        "粉末 x170",
        "粉末 x210",
    ]
    rows = []
    ids = (
        "yag-xu-2007",
        "yag-assylbayev-2025",
        "paterek",
        "film",
        "x006",
        "x170",
        "x210",
    )
    samples = {r["name"]: r for r in ce("ionpanel")["samples"]}
    if set(samples) != set(ids):
        raise ValueError("changed Ce cohort")
    for label, k in zip(names, ids, strict=True):
        r = samples[k]
        a, b = r["observed"]
        u, v = r["joint"]
        rows.append(
            [
                label,
                f"{a:.0f} / {b:.0f}",
                f"{a * (1 + u):.0f} / {b * (1 + v):.0f}",
                (f"{u:+.2%}", RUST if abs(u) > 0.01 else TEAL),
                (f"{v:+.2%}", RUST if abs(v) > 0.01 else TEAL),
            ]
        )
    table(
        359,
        [116, 119, 118, 81, 81],
        ["样品", "实验 / cm⁻¹", "计算 / cm⁻¹", "第一带", "第二带"],
        rows,
        26,
    )
    lines(
        592,
        "粉末三行对应三个结构预测，共用一组近似峰位。EFG 峰位也是约数，差值精度受原文取整影响。",
        "四个单晶或薄膜样品使用各自成分插值得到的晶格与氧位。近邻笼仍取共同的 2.40 / 2.50 Å 约束。",
        "氧基组加密可改变是否达标。这里保留指定主计算，没有为不同样品各自选基组。",
    )
    takeaway(
        685,
        "Ce⁴⁺ 的电荷转移需要另一套验证",
        "Mg 补偿下，两个结构的垂直低根为 3.36 / 3.74 eV。振电棒谱在约 3.76 eV 实验起始以下已有强度，起始仍未解决。",
    )
    finish(
        2,
        ("气相三线", ARCHIVE + "branch_physics/ce_lines.json"),
        ("Xu", DOI + "10.1016/j.optmat.2006.11.043"),
        ("Assylbayev", DOI + "10.3390/cryst15080683"),
        EFG,
        FILM,
        ("粉末与 CT", ARCHIVE + "branch_physics/ce_lowdin.md"),
    )

    begin(
        3,
        "样品结构",
        "样品第一带相差约 412 cm⁻¹",
        "实验约为 450 与 458.5 nm。固定模型逐项改变结构，保留第二带和强度，不用观测值反推应变或缺陷比例。",
    )
    strain = ce("strain")["scores"]
    sub(162, "薄膜应变与 EFG 近邻的独立对照", "前期基线   /   32 个冻结外氧")
    rows = []
    for name, key in [
        ("参考膜 · 自由", "free"),
        ("膜 · 完全相干", "coherent"),
        ("膜 · 法向入射", "normal_incidence"),
        ("EFG · 原笼", "efg"),
        ("EFG · 反位 A", "antisite_a"),
        ("EFG · 反位 B", "antisite_b"),
        ("EFG · 文献键长", "radial"),
    ]:
        r = strain[key]
        rows.append(
            [
                name,
                *[f"{v:.1f}" for v in r["bands_cm1"]],
                *[f"{v:+.2%}" for v in r["relative"]],
                f"{r['ratio']:.4f}",
            ]
        )
    table(
        177,
        [114, 92, 92, 75, 75, 67],
        ["情景", "一带 / cm⁻¹", "二带 / cm⁻¹", "误差一", "误差二", "f₂/f₁"],
        rows,
        23,
        em=(1,),
    )
    lines(
        386,
        "按样品 1 的 (110) 衬底与完全相干边界，三类位点按 1∶1∶4 加权。预测差从 2.45 增至 47.86 cm⁻¹，",
        "约为观测差的 12%，且薄膜第一带刚好越界。0.245% 实测失配属于共掺样品 4，未用于参考膜。",
        "反位仅交换近邻 Y、Al 的有效芯势。另一算例只换两壳平均键长。均未测得本样品的缺陷浓度。",
    )
    sub(462, "把 8 个外氧纳入同一 186 电子变分空间", "CeO₁₆   /   同空间冻结与释放")
    cases = ce("mutual")["summary"]["predictions"]
    rows = []
    for k, p in cases.items():
        for mode, r in p.items():
            label = ("aug-DZ" if k.startswith("aug") else "DZ") + (
                " · 冻结" if mode == "clamped" else " · 联合"
            )
            rows.append(
                [
                    label,
                    *[
                        " / ".join(f"{v:.0f}" for v in r[tag]["bands_cm1"])
                        for tag in ("paterek", "film")
                    ],
                    f"{r['efg_minus_film_cm1'][0]:.2f}",
                    f"{r['film']['ratio']:.4f}",
                ]
            )
    table(
        478,
        [100, 127, 117, 90, 81],
        ["外氧基组", "EFG 两带", "膜两带", "第一带差", "膜 f₂/f₁"],
        rows,
        25,
        em=(3,),
    )
    lines(
        631,
        "波数单位为 cm⁻¹。释放 40 个占据轨道后，膜第一带对弥散函数的敏感度由 299 降到 147 cm⁻¹。",
        "两组变分都降低总能，样品差却都缩小。八个显式外氧替代对应点场和偶极，余下 152 处继续响应。",
    )
    takeaway(
        690,
        "两套环境不能直接叠加",
        "联合变分与应变计算的电子空间和边界不同。下一步需要同片局部 Ce–O 距离、残余应变与反位占比。",
    )
    finish(
        3,
        PREVIOUS,
        FILM,
        ("弹性张量", DOI + "10.1063/5.0024723"),
        ("反位结构 · 表 III", DOI + "10.1039/C2JM34479C"),
        EFG,
    )

    begin(
        4,
        "振子强度",
        "热布居能否解释薄膜第二带",
        "同片吸收曲线给出面积比。理论计算离散振子强度，未拟合折射率、线宽、能移或相对峰高。",
    )
    sub(164, "YAG:Ce 参考膜的室温吸收", "Gorbenko 等图 3 · CC BY 4.0 · 虚线质心数字化")
    graph(
        211,
        129,
        d["film"],
        [300, 350, 400, 450, 500, 550],
        [0, 0.25, 0.5, 0.75, 1],
        ["实测吸光度 · 截取两窗"],
        "波长 / nm",
        "相对吸光度",
    )
    lines(
        399,
        "在波数轴积分，第一窗为 400–550 nm，第二窗为 300–400 nm。端点连线背景保留负面积。",
        "主面积比为 295.08 / 1608.96 = 0.1834。较低端点平背景给出 0.3456，两者来自同片，不能当作置信区间。",
    )
    sub(456, "有限频率顶角压低权重，热占据提高权重", "CeO₈ 基线   /   第二窗相对第一窗")
    rows = []
    for k, name in [("film", "主膜 · DZ"), ("film_aug", "主膜 · aug-DZ")]:
        p = ce("light_" + k)["prediction"]
        for temperature in [0, 295]:
            r = (
                p["ratio"]
                if not temperature
                else {
                    key: v["window_ratio"] for key, v in p["thermal"]["models"].items()
                }
            )
            rows.append(
                [
                    name,
                    str(temperature),
                    *[
                        f"{r[m]:.4f}"
                        for m in ("bare", "exterior_only", "static", "dynamic")
                    ],
                ]
            )
    table(
        472,
        [126, 66, 73, 88, 78, 84],
        ["外氧", "初态 / K", "裸 E1", "仅外浴", "静态", "动态"],
        rows,
        23,
        em=(5,),
    )
    lines(
        613,
        "0 K 只占最低双重态。295 K 取晶格参考温度，论文仅注明室温。第二个双重态高 390 cm⁻¹，布居",
        "12.8%，却贡献第二带的 70.3%。动态比值 0.2525 比主背景高 37.7%。响应限于宿主和诱导场，",
        "未反馈到气相自能或显式外氧，也没有测量薄膜和衬底的透射函数。",
    )
    takeaway(
        690,
        "可用同片降温吸收检验的预测",
        "固定晶格、仅改变布居，77 K 动态比为 0.0731，约为 295 K 的 29%。增广外氧给出 0.0753。同片低温值仍缺。",
    )
    finish(
        4,
        FILM,
        ("原始数据和授权", ARCHIVE + "experimental_spectra/README.md"),
        ("窗口与背景", ARCHIVE + "branch_physics/ce_weight.py"),
        CE,
    )


def response(d):
    relax = ce("defect_relax")
    begin(
        5,
        "局域结构",
        "周期弛豫没有恢复第一带的样品差",
        "160 原子固定晶胞内移动原子。七个场景各做自由弛豫与键价约束弛豫，九组结构另算吸收。",
    )
    sub(162, "同一电子模型比较两种力学假设", "CeO₈ 与 32 个冻结外氧    /    cm⁻¹")
    rows = []
    for label, key in [
        ("无约束 · EFG", "raw_efg"),
        ("无约束 · 自由膜", "raw_free"),
        ("键价 3 · EFG", "efg"),
        ("键价 3 · 自由膜", "free"),
        ("键价 3 · 相干膜", "coherent"),
        ("键价 3 · 法向入射", "normal_incidence"),
        ("键价 3 · 反位 A", "antisite_a"),
        ("键价 3 · 反位 B", "antisite_b"),
    ]:
        row = relax["scores"][key]
        rows.append(
            [
                label,
                *[f"{x:.0f}" for x in row["bands_cm1"]],
                *[
                    (f"{x:+.2%}", TEAL if abs(x) <= 0.01 else RUST)
                    for x in row["relative"]
                ],
                f"{row['ratio']:.4f}",
            ]
        )
    table(
        178,
        [140, 78, 78, 74, 74, 71],
        ["假设与样品", "第一带", "第二带", "误差 1", "误差 2", "f₂/f₁"],
        rows,
        23.5,
    )
    gap = relax["efg_minus_film_cm1"]
    lines(
        417,
        f"实验第一带相差 {gap['observed'][0]:.1f} cm⁻¹。无约束的 EFG 减自由膜为 {gap['unconstrained_free'][0]:+.1f}，键价约束下为 {gap['free'][0]:+.1f}，",
        f"改为相干膜后为 {gap['coherent'][0]:+.1f} cm⁻¹。反位为两种近邻构型，未按实验峰位反推其浓度或取向。",
    )
    sub(485, "约束所得的三价构型有哪些限制", "以独立局域结构交叉检查")
    table(
        501,
        [154, 122, 239],
        ["参考或条件", "Ce–O 均距 / Å", "物理含义"],
        [
            ["独立 EXAFS", "2.450", "另一浓度，短键和长键各 4 个"],
            ["经验键价和等于 3", "至少 2.496", "八键距离有分散时还会增加"],
            ["EFG 约束驻点", "2.498", "允许方向力小，全力仍约 1.13 eV/Å"],
        ],
        24,
        9.3,
        (0, 2),
    )
    lines(
        624,
        "CHGNet 力场没有固定 Ce 价态。加入经验键价约束后，所有允许方向的最大力低于 0.01 eV/Å，",
        "被约束方向仍有明显受力。由指数函数的凸性，上述经验关系与参照短、长键均值无法同时满足。",
    )
    takeaway(
        690,
        "三类位点的任意非负混合，都不能让 EFG 两带重心同时达标",
        "第一带重心至少 22,570，第二带至多 28,756 cm⁻¹。反位 A、B 的非均匀畸变约 0.17、0.15 Å。",
    )
    finish(
        5,
        CE,
        ("EXAFS", DOI + "10.1021/cm401598n"),
        ("键价参数 · 表 4", "https://journals.iucr.org/b/issues/2015/05/00/yb5007/"),
        ("结构与光谱", NOW + "branch_physics/ce_defect_relax.json"),
        ("混合检验", NOW + "branch_physics/ce_limits.json"),
    )
    begin(
        6,
        "联合变分与响应",
        "第二带增减受初态布居和跃迁强度共同控制",
        "共同优化 CeO₁₆ 的 93 对电子。对同一宿主和 152 个环境偶极求解有限频率响应，再投影到附着态。",
    )
    sub(162, "同一空间的光学检验", "双带误差按各自实验峰位计算")
    rows = []
    for label, key in [
        ("膜 · 外氧 DZ", "film"),
        ("膜 · 外氧增广", "film_aug"),
        ("EFG · 外氧 DZ", "paterek"),
    ]:
        item = ce("joint_light_" + key)
        p = item["prediction"]
        rows.append(
            [
                label,
                *[f"{v:.0f}" for v in p["bands_cm1"]],
                *[
                    (f"{x:+.2%}", TEAL if abs(x) <= 0.01 else RUST)
                    for x in item["experiment"]["relative"]
                ],
                f"{p['thermal']['models']['dynamic']['window_ratio']:.4f}",
            ]
        )
    table(
        179,
        [124, 76, 76, 73, 73, 93],
        ["联合变分", "一 / cm⁻¹", "二 / cm⁻¹", "误差 1", "误差 2", "室温窗比"],
        rows,
        25,
    )
    lines(
        300,
        "每个样品按七个 4f 双重态到两个 5d 双重态的 14 个频率独立取值，三方向均核验正、反向方程。",
        "增广检验保留相同内层。表中带位为垂直跃迁，窗比为离散振子强度之比，尚未计算薄膜透射。",
    )
    sub(367, "为什么第二初态的跃迁更亮，总权重却降低", "同一名义膜   /   动态顶角")
    a, b = ce("light_film"), ce("joint_light_film")
    rows = []
    for name, data in (("CeO₈", a), ("CeO₁₆", b)):
        t = data["prediction"]["thermal"]
        m = t["models"]["dynamic"]
        pop = t["population"][1]
        f = m["f"][1][1]
        rows.append(
            [
                name,
                f"{t['initial_cm1'][1]:.1f}",
                f"{pop:.2%}",
                f"{1000 * f:.3f}",
                f"{1000 * f * pop:.3f}",
                f"{1000 * m['total'][1]:.3f}",
            ]
        )
    table(
        383,
        [75, 86, 85, 85, 94, 90],
        ["模型", "差 / cm⁻¹", "布居", "单态 f₂", "布居乘 f₂", "全带 f₂"],
        rows,
        26,
        9.4,
        em=(2, 5),
    )
    lines(
        485,
        "表中振子强度均乘 10³。第二初态贡献占 CeO₁₆ 第二带的 64.5%。能隙增大使布居下降，抵消了",
        "单态跃迁增强的作用。第一带总强度另有增加，进一步压低了室温窗比。",
    )
    sub(548, "第二带与第一带的积分比", "固定窗口   /   参考膜")
    table(
        564,
        [144, 110, 110, 151],
        ["动态响应", "77 K", "295 K", "冷态 / 室温"],
        [
            [
                label,
                *[
                    f"{v:.4f}"
                    for v in (
                        q["cold"]["ratio"],
                        q["room"]["ratio"],
                        q["cold_over_room"],
                    )
                ],
            ]
            for label, q in [
                ("CeO₈", ce("samples")["cooling"]["film"]),
                ("CeO₁₆", b["cooling"]),
            ]
        ],
        24,
    )
    takeaway(
        690,
        "样品差和氧基组仍需独立检验",
        "光学顶角改变强度。它没有重算附着态能量，也不能代替电声耦合、结构弛豫或薄膜传播。",
    )
    finish(
        6, CE, FILM, EFG, ("联合响应", NOW + "branch_physics/ce_joint_light_film.json")
    )
    film_page(d)
    temperature_page()


def film_page(d):
    begin(
        7,
        "单模基准 · 振电与薄膜",
        "稠密网格上的带面积掩盖了谱形误差",
        "参考膜 1 的厚度与基底光程未知。三种膜厚均按相同光学常数、2 mm 基底和法向入射计算。",
    )
    r = ce("transmit")["results"]["16"]
    curves = r["scenarios"]["condon_295"]["films"]
    ref = curves[1]["substrate_blank"]
    sub(163, "同一批波长上的实验与透射预测", "CeO₁₆    /    295 K   ·   膜厚情景 10 μm")

    def normalized(values):
        return [v / max(values) for v in values]

    sel = [i for i, x in enumerate(r["nm"]) if 300 <= x <= 550]
    measured = d["film"][1]
    theory = [
        ref["values"],
        r["scenarios"]["external_first_295"]["films"][1]["substrate_blank"]["values"],
    ]
    graph(
        208,
        137,
        [
            [r["nm"][i] for i in sel],
            *[normalized([a[i] for i in sel]) for a in [measured, *theory]],
        ],
        [300, 350, 400, 450, 500, 550],
        [-0.1, 0.2, 0.5, 0.8, 1.1],
        ["图 3 虚线质心", "单模", "第一带多模参照"],
        "波长 / nm",
        "各自峰高归一",
    )
    lines(
        399,
        "模型先算相干膜与相位平均的基底透射，再对空白取负对数。图上不做能移。原始虚线的间距",
        "可能漏掉模型中的窄峰。下表在同一实验波长上计算相关系数 r 与弦线扣底后的带面积比。",
    )
    sub(461, "膜厚改变传播，未能补齐缺失的振动模式", "面积比实验主值 0.1834")

    def fmt(x):
        return "非正" if x is None else f"{x:.2g}" if x < 0.001 else f"{x:.4f}"

    rows = []
    for variant in ["condon_295", "external_first_295"]:
        for a in r["scenarios"][variant]["films"]:
            v = a["substrate_blank"]
            rows.append(
                [
                    "单模" if variant.startswith("condon") else "一带多模",
                    f"{a['thickness_um']:g}",
                    " / ".join(f"{z:.0f}" for z in v["dense_peak_cm1"]),
                    fmt(v["dense"]["ratio"]),
                    fmt(v["sampled"]["ratio"]),
                    f"{v['pearson_300_550']:.3f}",
                ]
            )
    table(
        477,
        [92, 71, 135, 77, 78, 62],
        ["振动", "厚 / μm", "双峰 / cm⁻¹", "稠密比", "采样比", "r"],
        rows,
        23,
        9.3,
    )
    ht = r["scenarios"]["bare_slope_295"]["films"][1]["substrate_blank"]
    hot = ce("hot_dipole")["comparison"]["16"]["scores"]["total"]["channels"][0]
    lines(
        662,
        f"加入裸偶极导数后，10 μm 膜的采样比升至 {ht['sampled']['ratio']:.4f}，陶瓷 340 nm 高低温比仍只有 {hot['hot_over_cold']:.5f}。",
    )
    takeaway(
        690,
        "参照多模只替换第一带展宽",
        "第一带参照取自独立 DFT。第二带仍只有呼吸模。有符号面积非正时不报比值，所有膜厚都是条件情景。",
    )
    finish(
        7,
        CE,
        FILM,
        ("YAG 光学常数", DOI + "10.1364/OME.441088"),
        ("多模理论", DOI + "10.1021/acs.chemmater.0c02449"),
    )


def temperature_page():
    th = ce("thermal")
    observed = th["observed"]
    begin(
        8,
        "单模基准 · 独立变温实验",
        "升温使两条吸收曲线向相反方向变化",
        "本越伸二测量同一块 0.1 mol% Ce:YAG 陶瓷。图 1 的两个固定波长各有八点，实验数据与光学求解分离。",
    )
    sub(162, "从 123 K 到 473 K", "分别除以最低温吸收系数   /   以其余七点评分")
    rows = []

    def fmt(v):
        return "无效" if v is None else f"{v:.6f}" if abs(v) < 100 else f"{v:.1e}"

    rows.append(
        ["实验 · 陶瓷", *[f"{x:.4f}" for x in observed["hot_over_cold"]], "—", "—"]
    )
    rows.append(
        ["恒定基线", "1.0000", "1.0000", *[fmt(x) for x in observed["constant_mae"]]]
    )
    for label, size, key in [
        ("CeO₈", "8", "native"),
        ("CeO₁₆", "16", "native"),
        ("CeO₁₆ · 固定电子布居", "16", "cold_electrons"),
        ("CeO₁₆ · 固定声子", "16", "cold_phonons"),
        ("CeO₁₆ · 一带多模", "16", "dft_first"),
    ]:
        score = th["comparison"][size][key]["scores"]["total"]["channels"]
        rows.append(
            [
                label,
                *[fmt(z.get("hot_over_cold")) for z in score],
                *[
                    (fmt(z.get("mae")), TEAL if z["beats_constant"] else RUST)
                    for z in score
                ],
            ]
        )
    table(
        181,
        [153, 88, 88, 93, 93],
        ["模型与对照", "340 nm 倍数", "460 nm 倍数", "MAE 340", "MAE 460"],
        rows,
        24,
        9.2,
    )
    lines(
        397,
        "预测取总吸收系数。绿色表示方向正确且误差小于恒定基线，显示位数相同时可能只有末位差异。",
        "从参考膜转移电子结构，以固定室温 YAG 光学常数作宿主，未拟合陶瓷散射、热膨胀或谱宽。",
    )
    sub(459, "为什么还要检查两个波长之间的强度比", "α(340 nm) / α(460 nm)")
    rows = [
        [
            "实测陶瓷",
            *[f"{x:.4f}" for x in observed["endpoint_340_460"]],
            "同一试样、同一来源",
        ]
    ]
    for k in ("8", "16"):
        z = th["comparison"][k]["native"]["ratio_340_460"]
        f = th["predictions"][k]["integral_hot_cold_ratio"]
        rows.append(
            [
                "CeO₈" if k == "8" else "CeO₁₆",
                *[f"{x:.3g}" for x in (z[0], z[-1])],
                f"二带积分随升温增至 {f[0]:.2f} 倍",
            ]
        )
    table(
        474,
        [106, 87, 87, 235],
        ["来源", "123 K", "473 K", "补充信息"],
        rows,
        24,
        9.4,
        (0, 3),
    )
    lines(
        599,
        "吸收增量还包含折射率变化引起的宿主贡献。单一呼吸模在 340 nm 处的 Ce 吸收很弱，即使",
        "积分增强也不能据此确认该波长的热布居机制。单晶文献另给出约 52 meV 的双能级拟合间距，",
        "计算的 CeO₈ 与 CeO₁₆ 分别为 48 与 56 meV。该拟合未进入求解或评分。",
    )
    takeaway(
        690,
        "460 nm 的衰减支持热布居贡献，340 nm 的增幅未能重现",
        "陶瓷和参考膜来自不同样品。两种环境的积分趋势都需要同片、变温、可校准基线和厚度的谱形检验。",
    )
    finish(
        8,
        ("本越伸二 · 图 1", ce("temperature")["url"] + "#page=1"),
        ("单晶 · Arjoca 等", DOI + th["crystal_fit"]["doi"]),
        CE,
        ("数据提取", BASE + "main/scripts/experimental_sources/ce_temperature.py"),
    )


def condensed(d):
    begin(
        9,
        "吸收与精细结构",
        "L 边谱形和铜箔高 k 区最有优势",
        "19 条配对记录涵盖 9 种材料。逐条对齐后比较谱形，沿用归档的实验窗和模型，不能外推到绝对边位。",
    )
    sub(160, "3d 金属 L₂,₃ 边的平均相关系数 r", "归档重评   /   含开发扫描与代理谱")
    labels = [
        "NiO",
        "金红石 TiO₂",
        "α-Fe₂O₃",
        "铁橄榄石",
        "纤铁矿",
        "硫酸铁样品",
        "Cu₂O",
        "金属 Cu",
        "CuO",
    ]
    rows = []
    keys = (
        "NiO",
        "rutile-TiO2",
        "a-Fe2O3",
        "fayalite",
        "lepidocrocite",
        "iron_sulfate",
        "Cu2O",
        "Cu metal",
        "CuO",
    )
    if set(keys) != set(d["edges"]):
        raise ValueError("material cohort changed")
    for key, label in zip(keys, labels, strict=True):
        number, a, b, f = d["edges"][key]
        rows.append(
            [
                label,
                number,
                (f"{a:.3f}", TEAL if a > b else RUST),
                f"{b:.3f}",
                f"{f:.3f}",
            ]
        )
    rows.append(["按记录加权", 19, *[f"{v:.3f}" for v in d["groups"][0]["r"]["means"]]])
    table(
        174,
        [145, 70, 100, 100, 100],
        ["材料", "记录", "atomx", "OCEAN", "FEFF10"],
        rows,
        19.4,
        9.3,
        em=(2,),
    )
    lines(
        410,
        "外部 Kyushu TEY 四条记录的平均 r 分别为 0.895、0.824、0.540。分支比仅两条优于 OCEAN。",
        "另两条 LiCoO₂ 的 r 为 0.915 与 0.893，缺两套外码同窗结果，未加入配对组。",
    )
    sub(464, "铜箔 K 边 EXAFS 的带符号振荡", "293 K   /   61 点")
    graph(
        503,
        110,
        d["cu"],
        list(range(3, 10)),
        [-6, -4, -2, 0, 2, 4],
        ["实验", "atomx + 卫星", "FEFF10 原生"],
        "波数 k / Å⁻¹",
        "k²χ / Å⁻²",
    )
    lines(
        669,
        "3–9 Å⁻¹ 全窗 R 依次为 atomx 0.0824、原生 FEFF10 0.1528、FEFF10 加同一卫星核 0.0642。",
        "7–9 Å⁻¹ 为 0.0397、0.2572、0.0468。17 项相关对照中，高 k 均领先，全窗仅 8 项优于同核。",
        "NSLS 10 K 独立扫描的两个能零定义各胜一次。NiO K 边 300 K 的完整模型只匹配 0/8 次变号，",
        "静态 FEFF10 匹配 8/8。NiO 的 E2 前峰在三条 XANES 中未分辨。",
    )
    finish(
        9,
        ("L 边配对表", ARCHIVE + "spectra_atlas/matched.json"),
        (
            "Newville · 10 K",
            "https://www.xaslib.xrayabsorption.org/spectrum/91/",
        ),
        ("Kuzmin · 293 K", DOI + "10.5281/zenodo.15127434"),
        ("铜箔同核控制", ARCHIVE + "spectra_tier2/satellites/feff_control.md"),
        SOURCE,
    )

    begin(
        10,
        "介电响应与能损",
        "硅的主峰仍偏低，窗内谱权重偏高",
        "室温 n、k 实测 46 点直接换算为复介电函数。横轴无平移，纵轴按绝对量比较。",
    )
    sub(163, "晶体硅的介电函数虚部", "周期自洽计算   /   4³ 网格")
    graph(
        206,
        165,
        d["si"],
        [1.5, 2, 3, 4, 5, 6],
        [0, 20, 40, 60, 80, 100],
        ["实验", "动态屏蔽变分", "固定 W"],
        "光子能量 / eV",
        "ε₂",
    )
    table(
        422,
        [148, 126, 113, 128],
        ["模型", "峰位 / eV", "ε₂ 的 MAE", "窗积分比"],
        [
            ["Aspnes 与 Studna", "4.20", "—", "1.000"],
            ["固定 W", "3.50", "12.989", "1.563"],
            ["动态变分", "3.60", "11.935", "1.623"],
        ],
        22,
        em=(2,),
    )
    lines(
        536,
        "动态变分只覆盖三维光学子空间。6³ 另算零频响应，峰位到 3.80 eV。独立粒子 42³ 积分通过网格检查，",
        "激子谱仍未收敛。另一套 12³ 独立粒子计算的 ε₂ 残差 R 为 0.2079，exciting 为 0.2115，MAE 落后。",
    )
    sub(596, "电子能量损失与近边结构", "归档重评   /   EELS DB")
    table(
        612,
        [107, 203, 205],
        ["体系", "实验和计算", "尚未解决"],
        [
            [
                "Cu L₂,₃",
                "930–970 eV，r 从 0.315 到 0.901",
                "锚定 932.7 eV 并折入实测低损",
            ],
            [
                "hBN B K",
                "峰距同为 7.0 eV，R 为 0.1268",
                "IP 的 R 为 0.0880，首峰移约 23 eV",
            ],
            [
                "CeO₂ 吸收对照",
                "L₃ 从 SPring-8 到 APS，r 从 0.894 到 0.442",
                "平移 18.78 eV 跨束线迁移失败",
            ],
        ],
        26,
        9,
        (0, 1, 2),
    )
    lines(741, "Cu 的低损卷积依赖同次实验输入。hBN 的正确峰距也未转化为全窗谱形优势。")
    finish(
        10,
        ("Si · Aspnes 与 Studna", DOI + "10.1103/PhysRevB.27.985"),
        ("GW–BSE 网格", ARCHIVE + "gw_feedback/README.md"),
        ("EELS 记录", ARCHIVE + "non_xas/eels.md"),
        SOURCE,
    )

    begin(
        11,
        "共振非弹性散射",
        "RIXS 的峰位与谱形会反向变化",
        "保留每个模型原有的能量零点。La 以四膜同窗评分，N₂ 按六个入射能逐条评分。",
    )
    sub(163, "La N₄,₅  ·  La₂CuO₄ 薄膜", "入射 101.8 eV   /   室温")
    graph(
        204,
        122,
        d["la"]["lco"],
        [17.6, 18, 18.5, 19, 19.5, 20, 20.5],
        [0, 0.5, 1, 1.5, 2, 2.5],
        ["实验", "原入口", "扩展静态模型"],
        "能量损失 / eV",
        "窗内归一强度 / eV⁻¹",
    )
    lines(
        380,
        "原膜及 Ca、Sr、Ba 掺杂膜各 214 点。第一分量的局域一阶矩平均偏差由 1.213 降至 0.178 eV，",
        "留窗比例由 23.92% 增至 74.27%，但四膜平均 R 从 0.0655 恶化到 1.6753。保留原入口。",
    )
    sub(437, "气相 N₂  ·  振电干涉", "入射 401.75 eV   /   无泵")
    graph(
        476,
        105,
        d["n2"],
        [-0.25, 0, 0.5, 1, 1.5, 2, 2.5, 3],
        [-0.1, 0.2, 0.5, 0.8, 1.1],
        ["实验", "相干 KH", "两步模型"],
        "能量损失 / eV",
        "各自峰高归一",
    )
    lines(
        638,
        "六条扫描的平均 r 从两步模型 0.771 增到相干模型 0.907，21 个峰窗 MAE 从 28.12 升至 31.07 meV。",
        "半无限厚自吸收并按弹性峰定零后，峰位 MAE 降至 25.15 meV，平均 r 降至 0.885。",
    )
    takeaway(
        689,
        "NiO L₃ 的三个 d–d 损失峰",
        "文献约 1.1、1.8、3.0 eV，计算 1.010、1.815、2.990 eV。实验锚点附近找峰，尚未验证二维整图。",
    )
    finish(
        11,
        ("Kusch 等 · 原始薄膜数据", DOI + "10.5281/zenodo.17701942"),
        ("La 模型", ARCHIVE + "nist_causal/la.md"),
        ("Kjellsson 等 · 图 3 · CC BY 4.0", DOI + "10.1103/PhysRevA.103.022812"),
        ("N₂ 复算", ARCHIVE + "branch_physics/rixs.md"),
    )


def atomic():
    begin(
        12,
        "光电子与发射",
        "分子 1s 和原子 Kα 要分开评估",
        "XPS 以真空为能量零点，发射线按 NIST Direct 逐线配对。表中的 MAE 单位均为 eV。",
    )
    sub(164, "CORE65 分子 XPS", "原组与新增组各含 9 个分子")
    table(
        180,
        [117, 122, 122, 154],
        ["样本", "atomx + PySCF", "同组 evGW₀", "另一对照"],
        [
            ["原有 14 线", "0.116", "0.241", "ΔSCF 表列 0.247"],
            ["新增 16 线", "0.147", "0.285", "去收缩 SCAN 0.118"],
        ],
        27,
        em=(1,),
    )
    lines(
        287,
        "原组采用 sf-X2C PBE0 ΔSCF，去收缩后 MAE 为 0.088 eV。新增组最大误差 0.638 eV，臭氧中心氧",
        "和乙腈峰序仍有偏差。另一项末态自旋释放测试中，23 项自旋检查有 8 项越界。",
    )
    sub(347, "中性原子 Kα 的三种误差", "12 种元素 · 24 条线   /   同表 Theory 作参照")
    summary = json.loads((HERE.parent / "nist_causal/magnetic.json").read_bytes())[
        "report"
    ]["summary"]
    table(
        364,
        [164, 117, 117, 117],
        ["哈密顿量或参照", "绝对线位", "简并加权重心", "双线劈裂"],
        [
            [
                label,
                *[
                    f"{summary[k][v]:.3f}"
                    for v in ("mae_eV", "centroid_mae_eV", "split_mae_eV")
                ],
            ]
            for label, k in [
                ("原计算", "C"),
                ("加入磁相互作用", "C+B"),
                ("NIST Theory", "theory"),
            ]
        ],
        26,
        em=(3,),
    )
    lines(
        493,
        "劈裂 MAE 小于同表理论，但重心仍有约 0.50 eV 偏差。Hg 的重心低 2.242 eV。Ne 合并峰未拆成两条。",
        "Ca 另用逐母态闭通道，双线 MAE 为 0.064 eV，同表 Theory 为 0.654 eV。该结果没有替换总表的 Ca。",
    )
    sub(560, "单独核对的观测量")
    table(
        576,
        [146, 158, 211],
        ["体系", "实验或参照", "计算和边界"],
        [
            ["Ca Kβ", "NIST Direct", "逐母态模型仍高 1.516 eV"],
            ["Ne K 电离", "870.33 eV", "869.324 eV，低 1.006 eV"],
            ["Ne⁺ K 孔总宽", "0.261(5) eV", "0.28123 eV，偏高"],
            ["Ne⁺ 荧光产额", "0.0138(21)", "0.01453，在实验误差内"],
        ],
        25,
        9.3,
        (0, 1, 2),
    )
    lines(
        728,
        "旧跨谱比较仍固定为 37 条关联记录。NIST 后续新增的 14 条重元素测量单列核验，避免改写历史分母。",
    )
    finish(
        12,
        ("CORE65 · 表 S1", DOI + "10.1021/acs.jpclett.9b03423.s001"),
        NIST,
        ("磁相互作用", ARCHIVE + "nist_causal/magnetic.md"),
        ("Ca", ARCHIVE + "nist_causal/ca.md"),
        ("Ne", ARCHIVE + "non_xas/xfel.md"),
    )

    begin(
        13,
        "高精度原子谱",
        "类氦离子仍有系统性的低能偏差",
        "归档结果按各自哈密顿量和实验能标列出。精密线位、振子强度和等离子体线比是不同观测量。",
    )
    sub(165, "类氦体系的亮线", "原子径向与角向同时加密")
    table(
        181,
        [153, 119, 114, 129],
        ["比较", "前版", "atomx", "理论参照"],
        [
            ["Ar 2p 偏差 / meV", "−42.03", "−19.74", "−10.60"],
            ["Ti、Fe 四线 MAE / eV", "0.20784", "0.19836", "0.19032"],
            ["新增五元素七线 MAE / eV", "—", "0.35828", "0.34493"],
        ],
        26,
        em=(2,),
    )
    lines(
        311,
        "新增组为 K、Sc、V、Cr、Kr，共 17 次测量，按线等权。Ti、Fe 共 9 次测量。均未超过 Artemyev 对照。",
        "Ar 3p 主亮根算得 3683.840 eV，相对 PLT 低 124.58 meV，相对原 ASD 低 3.971 eV。两种标尺分列。",
        "He 的 3p 振子强度从 0.11031 降到 0.07340，双线进入实验区间，静态极化率仍偏高。",
    )
    sub(391, "多电子离子与极紫外光源", "历史实验与专门理论")
    table(
        406,
        [133, 117, 128, 137],
        ["观测量", "实验", "atomx", "论文理论或差距"],
        [
            ["Fe XVII 3C/3D", "3.51 ± 0.02 ± 0.07", "3.8134", "Kühn 等 3.55(2)"],
            ["Ne⁷⁺ q/r 偏差，meV", "908 eV 附近", "−8.90 / −13.88", "−1.9 / −8.6"],
            ["Yb⁺ 6s→5d，cm⁻¹", "22961 / 24333", "偏高 951 / 822", "偏高约 69 / 3"],
            ["Yb⁺ 6p₁/₂ 寿命", "8.12 ns", "6.23 ns", "低约 23%"],
            ["Yb⁺ 5d₃/₂ 寿命", "54.83 ms", "28.02 ms", "低约 49%"],
            ["Sn¹³⁺ 分裂，cm⁻¹", "13179(8)", "13143.8", "FSCC 13144"],
            ["Sn 等离子体峰，nm", "约 13.40–13.65", "Sn¹²⁺ 13.1096", "未配平离子混合"],
        ],
        25,
        9.1,
        em=(2,),
    )
    lines(
        630,
        "Fe 的两项误差依次是统计与系统误差。Yb⁺ 的寿命没有匹配同位素，不能与另一模型的能量合并。",
    )
    takeaway(
        684,
        "强场两电子屏蔽 QED 的边界",
        "点核 1s² 的九核对照进入理论表误差范围，联合网格通过 8/9。U 四线有两条入窗，不能推及中性高 Z 原子。",
    )
    finish(
        13,
        ("Machado 等", "https://arxiv.org/pdf/1802.05970#page=23"),
        (
            "Artemyev 等",
            "https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=912845#page=9",
        ),
        ("原子径向计算", ARCHIVE + "gw_feedback/radial.md"),
        ("Kühn 等", DOI + "10.1103/PhysRevLett.129.245001"),
        SOURCE,
    )


def limits():
    begin(
        14,
        "证据边界",
        "哪些方向还不能作实验排名",
        "这里的参照主要是外部代码、解析极限或合成谱。数字很小也可能只说明两套实现使用了相同输入。",
    )
    sub(162, "外部代码与模型对照", "归档结果   /   未作精度排名")
    table(
        178,
        [110, 193, 212],
        ["方向", "已验证的量", "参照和边界"],
        [
            [
                "Ni²⁺ RIXS",
                "四图相对 L₂ 差 ≤ 2.61×10⁻¹¹",
                "EDRIXS 同参 d⁸，未跑原生 Quanty",
            ],
            [
                "LiF 带 RIXS",
                "20 个入射能，强度差约 10⁻¹⁵",
                "BRIXS 共享 BSE 输入，未独立求屏蔽",
            ],
            [
                "E1 跃迁",
                "20 线能量最大相对差 0.124%",
                "FAC 受限组态，A 系数最大差 3.785%",
            ],
            [
                "光电离截面",
                "Ne、Ar 原生 HF 低 8.19%–20.38%",
                "若共用 FAC 场与阈值，最大差 0.0182%",
            ],
            [
                "荧光宽度",
                "六元素 K 宽度比 0.985–1.001",
                "同场 FAC，含 L 壳的比值最低 0.270",
            ],
            [
                "Auger 速率",
                "Ne⁺、Ar⁺ 总差 2.50%、1.42%",
                "共用动能，单通道差可达 48.39%",
            ],
            [
                "双电子复合",
                "类 Ne 的 Fe、Pb 各 237 共振",
                "四温总速率比 FAC 约 0.985–0.997",
            ],
            [
                "Ne XFEL 电荷",
                "平均电荷 4.829，对照为 5.932",
                "XATOM，缺匹配脉冲的实验分布",
            ],
            [
                "库仑尾传播",
                "复合截面改变小于 2.66×10⁻¹⁰",
                "Stobbe、Milne 与 sfac 数值检验",
            ],
        ],
        25,
        9.2,
        (0, 1, 2),
    )
    sub(464, "需要补齐的实验条件")
    table(
        480,
        [143, 372],
        ["方向", "现状与下一项独立检验"],
        [
            [
                "Kβ、L 发射及 VtC",
                "有卫星与选择定则检查。需要同仪器的线形、卫星比和价带发射。",
            ],
            [
                "XMCD、XNLD、EMCD",
                "轨道求和通过，自旋求和未过。还需同磁化方向及衍射几何。",
            ],
            [
                "手性光谱与奇阶晶场",
                "有合成镜像与局域氢两规范检验。需已知绝对构型的偏振实测谱。",
            ],
            [
                "tr-XAS、tr-RIXS",
                "有 Floquet 与长脉冲极限。缺同样品有泵和关泵时间序列。",
            ],
            ["XEOL 与分子价激发", "未建立 XEOL 端到端对照。QUEST 分子组未排名。"],
            [
                "碰撞辐射与合成谱",
                "有布居和速率回归。缺同等离子体、同仪器条件的外部检验。",
            ],
        ],
        25,
        9.4,
        (0, 1),
    )
    takeaway(
        690,
        "如何读外码差距",
        "共享轨道、阈值或 BSE 输入可以检验某一步计算。只有独立求解并与同一实验条件对照，才支持整条预测链的判断。",
    )
    finish(
        14,
        SOURCE,
        ("EDRIXS", "https://arxiv.org/abs/1812.05735"),
        ("XFEL 七档通量", ARCHIVE + "non_xas/xfel.md"),
        ("强场、手性和连续谱", ARCHIVE + "branch_physics/README.md"),
    )

    begin(
        15,
        "前期计时与重放",
        "把基态、动态光学和实验评分一起计时",
        "AMD Ryzen 9 9950X3D。BLAS 单线程。两种物理任务分别报告，缓存已编译，电子基态从头求解。",
    )
    sub(161, "CeO₈ 与 32 个外氧，气相 GW 和晶体并发", "每组四个新进程   /   秒")
    rows = []
    for k in (6, 12):
        d = ce(f"dispatch{k}")
        for name, ids in [("共享", [0, 3]), ("分区", [1, 2])]:
            runs = [d["runs"][i] for i in ids]

            def mean(path, runs=runs):
                v = runs
                for key in path.split("."):
                    v = [r[key] for r in v]
                return f"{sum(v) / len(v):.2f}"

            rows.append(
                [
                    f"{k} 核 · {name}",
                    *[
                        mean(x)
                        for x in (
                            "wall_s",
                            "cpu_s",
                            "ion.timing.wall_s",
                            "through_host_s",
                        )
                    ],
                    "通过" if d["load_ok"] else ("未通过", RUST),
                ]
            )
    table(
        178,
        [115, 79, 83, 83, 83, 72],
        ["两次平均", "墙钟", "CPU", "气相", "晶体", "负载"],
        rows,
        24,
        9.3,
        em=(1,),
    )
    for idx, k in enumerate((6, 12)):
        d = ce(f"dispatch{k}")
        times = "、".join(f"{r['wall_s']:.2f}" for r in d["runs"])
        status = (
            f"两对速度比 {d['pairs'][0]['end_to_end']:.3f} 与 {d['pairs'][1]['end_to_end']:.3f}"
            if d["load_ok"]
            else "负载超限，仅报实测耗时"
        )
        lines(323 + idx * 18, f"{k} 核按 A、B、B、A 次序为 {times} 秒。{status}。")
    lines(
        366,
        "A 共享全部可用核。B 将三分之一留给气相，其余运行外氧和宿主。两组都要达到十倍才通过。",
    )
    live = ce("live")
    op = live["optics"]
    sub(412, "CeO₁₆ 一次完整求解", "12 核    /    阶段并发，累计时间不可相加")
    table(
        428,
        [161, 91, 263],
        ["自启动至该阶段完成", "墙钟 / s", "本次计入范围"],
        [
            ["气相完成", f"{live['through_gas_s']:.2f}", "Ce V 基态与全部 GW 极点"],
            [
                "中心结构基态",
                f"{op['through_ground_s']:.2f}",
                "186 电子，冻结和释放两次变分",
            ],
            [
                "有限频率响应",
                f"{op['through_optics_s']:.2f}",
                "含变换与全部正反向残差检查",
            ],
            [
                "五个结构复算",
                f"{max(live['through_probes_s']):.2f}",
                "中心及两对位移，核对 Kramers 双重态",
            ],
            ["端到端", f"{live['wall_s']:.2f}", "含振电、薄膜透射、变温和实验评分"],
        ],
        23.5,
        9.3,
        (0, 2),
        em=(1,),
    )
    lines(
        598,
        f"全程 CPU 时间 {live['cpu_s']:.1f} 秒，工作负载读数 {min(live['load']):.1f}–{max(live['load']):.1f}。固定的膜几何为输入，未计周期力场搜索和数据提取。",
        "此处为前期单次计时。第 20 页对相同单模任务做共享中心与独立计算的交替复测。",
    )
    takeaway(
        690,
        "尚未验证十倍加速",
        "以完整计算和实验评分为终点。热布居、位置达标与整谱一致是三个问题，均保留未通过的样品和条件。",
    )
    finish(
        15,
        CE,
        ("完整流程", NOW + "branch_physics/ce_live.json"),
        ("六核", NOW + "branch_physics/ce_dispatch6.json"),
        ("十二核", NOW + "branch_physics/ce_dispatch12.json"),
        ("报告生成", NOW + "spectra_atlas/report.py"),
    )


FORCES = ("联合检验", NOW + "branch_physics/ce_force_chain.md")
FORCE = ("周期电荷与力", NOW + "branch_physics/ce_chargeforce.md")
VIB = ("两种氧振动", NOW + "branch_physics/ce_mforce.md")
HOT = ("动态导数", NOW + "branch_physics/ce_dvertex.md")


def charge_page():
    begin(
        16,
        "周期力与样品差",
        "配位距离接近实验，带位仍有偏差",
        "同一晶胞只替换一个 Y。仅放开四短键和四长键的两个径向坐标。电子与几何求解均不读取实验谱。",
    )
    one = ce("chargeforce")
    two = ce("chargeforce_gfn2")
    sub(163, "周期电荷自洽下的两种预测", "160 位点   /   768 电子   /   960 轨道")
    rows = []
    for label, model in (("GFN1", one), ("GFN2", two)):
        for k, name in (("efg", "EFG"), ("free", "自由膜")):
            g = model[k]["geometry"]
            a = g["Ce_O_A"]
            rows.append(
                [
                    label + " · " + name,
                    f"{g['final_ce_q']:+.3f}",
                    f"{a[0]:.4f} / {a[4]:.4f}",
                    f"{g['max_projected_eV_A']:.6f}",
                    f"{g['max_force_eV_A']:.3f}",
                ]
            )
    table(
        179,
        [121, 73, 125, 109, 87],
        ["几何", "Ce 电荷 / e", "短 / 长键 · Å", "投影梯度", "原子力"],
        rows,
        h=24,
        size=9.2,
    )
    lines(
        321,
        "梯度及力均为最大绝对值或最大模，单位 eV/Å。独立 EXAFS 的两组键长约为 2.40 / 2.50 Å，浓度不同。",
        "晶胞、电子数和原子位置固定，换回 Y 后重算核力。GFN1 的替位力使配位壳内收，GFN2 则向外扩张。",
        "两模型均为半经验紧束缚，Ce 只有 s、p、d 价轨道。部分电荷不能确认 4f 占据或形式价态。",
    )
    sub(395, "把周期坐标传给两种量子簇", "垂直跃迁   /   cm⁻¹")
    joint = ce("charge_joint")
    rows = []
    for label, model in (
        ("8 氧 · GFN1", one),
        ("8 氧 · GFN2", two),
        ("16 氧 · GFN2", joint),
    ):
        for k, name in (("efg", "EFG"), ("free", "膜")):
            row = model[k]
            b = (row["free"] if model is joint else row)["bands"]["bands_cm1"]
            rel = row["match"]["relative"]
            rows.append(
                [
                    label + " · " + name,
                    f"{b[0]:.1f}",
                    f"{b[1]:.1f}",
                    *[
                        (f"{100 * v:+.2f}%", TEAL if abs(v) <= 0.01 else RUST)
                        for v in rel[:2]
                    ],
                ]
            )
    table(
        412,
        [164, 90, 89, 86, 86],
        ["光学空间与结构", "第一带", "第二带", "误差 1", "误差 2"],
        rows,
        h=24,
    )
    gap = (
        joint["efg"]["free"]["bands"]["bands_cm1"][0]
        - joint["free"]["free"]["bands"]["bands_cm1"][0]
    )
    lines(
        608,
        f"EFG 减自由膜第一带，16 氧联合变分给出 {gap:+.2f} cm⁻¹，观测约 +412 cm⁻¹。两次求解均以相同的",
        "气相径向基和芯势为参照。只传递周期坐标，不把部分电荷叠加到已有晶格电荷，也不叠加振电带移。",
    )
    takeaway(
        690,
        "只有两个方向满足驻点条件",
        "全原子最大力远超 0.01 eV/Å。含 4f 的 8 组平面波输入已通过初始化，尚无收敛的周期 4f 力。",
    )
    finish(
        16,
        FORCES,
        FORCE,
        EFG,
        FILM,
        ("EXAFS", DOI + "10.1021/cm401598n"),
        ("4f", NOW + "branch_physics/ce_pw_pair.md"),
    )


def hot_page(d):
    m = ce("mforce")
    y = ce("force_chain")
    b = y["film"]["cases"]

    def profile(name):
        return b[name]["cases"][1]["substrate_blank"]

    begin(
        17,
        "振电耦合",
        "两组配位氧的反向运动拓宽了第二带",
        "CeO₁₆ 参考膜，295 K。图中按各自在显示窗内的峰高归一。误差与积分采用原始数值，共 56 个波长。",
    )
    sub(163, "与原图采样点逐点对照，图示 300–550 nm", "10 μm 膜   /   2 mm 基底")
    xx = d["film"][0]
    sel = [i for i, x in enumerate(xx) if 300 <= x <= 550]

    def norm(a):
        local = [a[i] for i in sel]
        return [v / max(local) for v in local]

    graph(
        210,
        155,
        [
            [xx[i] for i in sel],
            norm(d["film"][1]),
            norm(profile("distinct_dynamic")["values"]),
            norm(profile("external_first")["values"]),
        ],
        [300, 350, 400, 450, 500, 550],
        [-0.1, 0.2, 0.5, 0.8, 1.1],
        ["实验", "双模动态", "第一带外部多模"],
        "波长 / nm",
        "相对吸光度",
    )
    s = m["raw"]["slopes_cm1_bohr"]
    lines(
        424,
        f"第二带对呼吸与反相坐标的斜率分别为 {s[0][8]:+.0f}、{s[1][8]:+.0f} cm⁻¹/bohr。两组氧同向运动时，作用大幅抵消。",
        "各支在正负位移重求频率和偶极，逐双重态输运到中心规范。保持动态中心振幅，比较不同偶极导数。",
    )
    rows = []
    single = ce("transmit")["results"]["16"]["scenarios"]["condon_295"]
    for label, a, sigma in [
        (
            "呼吸 · 固定偶极",
            single["films"][1]["substrate_blank"],
            single["branches"][1]["sigma"],
        )
    ] + [
        (label, profile(key), b[key]["branches"][1]["sigma"])
        for label, key in [
            ("双模 · 固定偶极", "distinct_condon"),
            ("双模 · 裸导数", "distinct_bare"),
            ("双模 · 静态导数", "distinct_static"),
            ("双模 · 动态导数", "distinct_dynamic"),
            ("第一带外部多模", "external_first"),
        ]
    ]:
        ratio = a["sampled"]["ratio"]
        rows.append(
            [
                label,
                f"{sigma:.2f}",
                *[f"{100 * v:+.2f}%" for v in a["relative"]],
                f"{ratio:.5f}" if ratio is not None else "非正",
                f"{a['pearson_300_550']:.3f}",
            ]
        )
    table(
        470,
        [132, 80, 79, 79, 81, 64],
        ["谱形模型", "σ₂ / cm⁻¹", "误差 1", "误差 2", "采样比", "r"],
        rows,
        h=24,
        size=9.3,
    )
    lines(
        660,
        "σ₂ 指最低初态至第二带的标准差。原图采样的第二带与第一带面积比为 0.18340，背景选取另见第 4 页。",
    )
    takeaway(
        690,
        "线形仍由前两阶矩近似",
        "两种局域模不含完整声子谱。外部对照只替换第一带宽度，保留第二带预测。膜厚与基底厚度均为情景值。",
    )
    finish(
        17, FORCES, FILM, VIB, HOT, ("多模参照", DOI + "10.1021/acs.chemmater.0c02449")
    )


def test_page():
    z = ce("force_chain")
    test = z["observed"]
    scores = z["comparison"]
    times = test["temperature_K"]

    def y(key):
        v = z["thermal"][key]["total"]
        return [x[0] / v[0][0] for x in v]

    begin(
        18,
        "变温检验",
        "升温倍数偏大，低温时第二带尤其弱",
        "0.1 mol% 陶瓷的 8 个温度。将参考膜的电子与振动模型迁移至陶瓷，用实测波长逐点检验。",
    )
    sub(163, "340 nm 吸收随温度的变化", "以各自 123 K 为基准")
    curves = [
        y("distinct_dynamic"),
        y("distinct_dynamic_fixed_e"),
        y("distinct_dynamic_fixed_ph"),
    ]
    top = max(4, 2 * int(max(map(max, curves)) // 2 + 1))
    graph(
        207,
        142,
        [times, *curves],
        [120, 180, 240, 300, 360, 420, 480],
        list(range(0, top + 1, 2)),
        ["双模动态", "冻结电子布居", "冻结各支包络"],
        "温度 / K",
        "吸收倍数",
    )
    x = 74 + 471 * (times[-1] - 120) / 360
    y_obs = 207 + 142 * (1 - test["hot_over_cold"][0] / top)
    c.setFillColor(HexColor(RUST))
    c.circle(x, H - y_obs, 3.0, stroke=0, fill=1)
    txt(x - 6, y_obs + 14, "实验终点", 8.5, RUST, True, "right")
    rows = [
        [
            "实测",
            *[f"{v:.4f}" for v in (*test["hot_over_cold"], *test["endpoint_340_460"])],
        ]
    ]
    for label, key in (
        ("双模 · 固定偶极", "distinct_condon"),
        ("双模 · 动态导数", "distinct_dynamic"),
        ("冻结电子布居", "distinct_dynamic_fixed_e"),
        ("冻结各支包络", "distinct_dynamic_fixed_ph"),
        ("第一带外部多模", "external_first"),
    ):
        row = scores[key]
        r = row["ratio_340_460"]
        rows.append(
            [
                label,
                *[
                    f"{u['hot_over_cold']:.4f}"
                    for u in row["scores"]["total"]["channels"]
                ],
                f"{r[0]:.4f}",
                f"{r[-1]:.4f}",
            ]
        )
    table(
        410,
        [139, 91, 91, 97, 97],
        ["模型或对照", "340 nm 倍数", "460 nm 倍数", "冷态两带比", "热态两带比"],
        rows,
        h=24,
        size=9.2,
    )
    lines(
        602,
        "前两列为 473 K 除以 123 K。后两列为同温下 α₃₄₀ / α₄₆₀。冻结对照每次只将一个因素固定在 123 K。",
        "第二个 4f 双重态的布居从 0.48% 升至 18.92%，该态至第二带占 340 nm 总吸收的份额从 9.75% 升至 81.90%。",
    )
    a, b = [
        z["ceilings"][k][0]["max_ratio"] for k in ("distinct_dynamic", "external_first")
    ]
    takeaway(
        690,
        "只调第二带的高斯宽度无法恢复低温强度比",
        f"各支面积、中心和第一带给定时，冷态比值上限为 {a:.3f}。换用外部第一带宽度后上限为 {b:.3f}，实验约 0.339。",
    )
    finish(
        18,
        FORCES,
        ("陶瓷 · 原图", ce("temperature")["url"] + "#page=1"),
        ("上限推导", NOW + "branch_physics/ce_ceiling.py"),
        HOT,
    )


def ecp_page():
    z = ce("ygauss")
    begin(
        19,
        "位移收敛",
        "检查钇边界势对力常数的影响",
        "在相同的 17 个结构上重求 186 电子基态与附着能。保持气相径向基、核间相互作用和环境极化一致。",
    )
    sub(163, "长键氧移动时，单个积分跨过内部截断", "q = −s   /   长键位移为 2q")
    d = ce("mforce_check")
    p = d["rows"]
    lines(
        192,
        f"在 q = −0.010 和 −0.005 bohr，长键氧上一对原始高斯与边界 Y 的指数参数分别为 {p[0]['pD2']:.3f} 和 {p[1]['pD2']:.3f}。",
        "PySCF 2.14.0 在局域势的中间指数处以 460 截断。把指数合并后做分段积分，可避开这处不连续。",
        "对 12 个 Y 的局域 n = 2 通道改用解析三中心重叠，扣除原来的同一项。其余径向幂和非局域算符不变。",
    )
    sub(275, "两步长下的力常数与谐振频率", "步长 h = 0.005 bohr")
    cases = [("原积分", z["original"]), ("解析高斯", z["analytic"])]
    table(
        292,
        [127, 103, 101, 94, 90],
        ["全矩阵重算", "混合项 (h)", "混合项 (2h)", "相对差", "四阶差"],
        [
            [
                label,
                *[
                    f"{a[t]['hessian_cm1_bohr2'][0][1]:+,.1f}"
                    for t in ("raw", "coarse")
                ],
                f"{100 * a['relative_change']['hessian_cm1_bohr2']:.4f}%",
                f"{a['line']['free']['fourth_cm1']:+.5f}",
            ]
            for label, a in cases
        ],
        h=25,
        size=9.4,
    )
    lines(
        391,
        "混合项为最低态 q、s 的交叉力常数，单位 cm⁻¹/bohr²。相对差按完整 2×2 矩阵的范数计算。",
        "四阶差指 s = −q 轴的自由宿主五点能量差，单位 cm⁻¹。系数为 1、−4、6、−4、1，未除以步长幂。",
    )
    table(
        446,
        [127, 103, 101, 94, 90],
        ["边界积分", "双频 (h)", "双频 (2h)", "第一带", "第二带"],
        [
            [
                label,
                *[f"{v[0]:.1f} / {v[1]:.1f}" for v in a["omega_cm1"]],
                *[f"{v:,.2f}" for v in a["vertical_cm1"]],
            ]
            for label, a in cases
        ],
        h=25,
        size=9.3,
    )
    lines(
        548,
        "上表两频与带位均为 cm⁻¹。右两列是同一中心几何的垂直跃迁，不能与经过振动和薄膜传播的峰位混用。",
        f"17 点最小双重态重叠平方 {min(min(r['cos2']) for r in z['rows']):.4f}，电子驻定残差最大 {max(r['ground']['free']['retained_gradient_Ha'] for r in z['rows']):.2e} Ha。",
        "差分方格只验证局部曲率。名义中心仍需约束反力，高温热振幅也超出此方格。",
    )
    shifts = [
        new - old
        for new, old in zip(
            z["analytic"]["vertical_cm1"], z["original"]["vertical_cm1"], strict=True
        )
    ]
    sub(621, "力常数稳定后，带位变化有多大", "同构型比较")
    lines(
        647,
        f"两条垂直跃迁仅移动 {shifts[0]:+.4f}、{shifts[1]:+.4f} cm⁻¹。这个量级不足以解释观测到的样品差。",
    )
    takeaway(
        690,
        "积分改变后，响应算符也需要在同一空间重建",
        "第 17–18 页保留原模型的完整动态计算。未把新势面上的能量与原模型的有限频率偶极导数拼接。",
    )
    finish(
        19,
        FORCES,
        VIB,
        ("解析积分", NOW + "branch_physics/ce_ygauss.py"),
        ("两套曲面", NOW + "branch_physics/ce_ygauss.json"),
        (
            "PySCF",
            "https://github.com/pyscf/pyscf/blob/v2.14.0/pyscf/lib/gto/nr_ecp.c#L5807-L5826",
        ),
    )


def clock_page():
    begin(
        20,
        "并行调度与验收",
        "共享中心后，哪一步决定总耗时",
        "12 个 CPU，数学库单线程。每次重求气相 GW 与晶体基态，经过单模、光学、透射，直至变温实验评分。",
    )
    d = ce("share_clock")
    m = d["moments"]
    sub(163, "四次独立冷启动，按 A、B、B、A 顺序交替", "累计墙钟   /   秒")
    rows = []
    for i, r in enumerate(d["arms"], 1):
        t = max(r["probes_s"])
        rows.append(
            [
                f"{i}    " + ("B · 共享" if r["shared"] else "A · 独立"),
                *[
                    f"{v:.1f}"
                    for v in (
                        r["ground_s"],
                        r["transform_s"],
                        r["optics_s"],
                        t,
                        r["wall_s"],
                    )
                ],
                (f"{max(r['load']):.1f}", TEAL if max(r["load"]) < 16 else RUST),
            ]
        )
    table(
        180,
        [98, 65, 65, 72, 72, 73, 70],
        ["流程", "基态", "变换", "光学", "位移", "全程", "负载峰"],
        rows,
        h=26,
        size=9.2,
        em=(5,),
    )
    lines(
        337,
        "气相和晶体并行，表中基态为中心流程的累计计时。位移取两组中较晚的完成时刻。各列存在重叠。",
        "A 组独立求五点。B 组复用同次中心的驻定密度和投影，另四点仍各自收敛。两组均核对完整响应。",
        f"两对 A/B 原始耗时比为 {d['pairs'][0]:.3f}、{d['pairs'][1]:.3f}。总计比 {d['ratio']:.3f}。负载读数须全部小于 16，本轮未通过。",
    )
    sub(421, "双模谱矩的同题计时", "每次 9 个温度 × 10 遍   /   单核")
    table(
        438,
        [176, 110, 110, 119],
        ["算法", "第一次 / s", "第二次 / s", "最大负载"],
        [
            [
                name,
                *[f"{m['arms'][i]['wall_s']:.4f}" for i in ids],
                f"{max(max(m['arms'][i]['load']) for i in ids):.2f}",
            ]
            for name, ids in (("128 阶振动态求和", (0, 3)), ("4 × 4 节点热矩", (1, 2)))
        ],
        h=24,
    )
    lines(
        540,
        f"固定偶极、共享曲率下，两者线心和宽度最大差为 {max(m['error'][2:]):.2e} cm⁻¹。计时比为 {m['ratio']:.2f}，仅限谱矩计算。",
        "第一张表不含周期缺陷搜索、额外的双模位移及受驱位移。四次受驱求解各用 334–406 秒。",
        "这两次共享中心的任务均等待中心光学完成。第 22 页复测 GPU 求解后位移分支的实际耗时。",
    )
    stages = [v["response_s"] for v in d["arms"] if v["shared"]]
    sub(621, "中心变换完成后，求解和残差检查最耗时", "共享中心两次实测   /   秒")
    lines(
        647,
        f"方程求解 {stages[0]['solve_s']:.1f}、{stages[1]['solve_s']:.1f} 秒。完整残差检查 {stages[0]['check_s']:.1f}、{stages[1]['check_s']:.1f} 秒。加速时仍须保留全部频率与完整残差。",
    )
    takeaway(
        690,
        "逐样品双带和全程十倍加速均未通过",
        "仍需真实缺陷的局域占据和力、同片变温吸收、更多声子支，以及负载合格的完整任务复测。",
    )
    finish(
        20,
        FORCES,
        ("计时与等价性", NOW + "branch_physics/ce_share_clock.json"),
        ("谱矩", NOW + "branch_physics/ce_moment.py"),
        ("共享中心", NOW + "branch_physics/ce_shared.py"),
        ("报告重建", NOW + "spectra_atlas/README.md"),
    )


DF = ("实现与基准", NOW + "branch_physics/ce_df.md")
DF_GRAD = ("闭壳解析梯度", NOW + "branch_physics/ce_df_gradient.md")
DF_CLOCK = ("数值与计时", NOW + "branch_physics/ce_df_clock.json")


def df_page():
    stage = ce("df_clock")["controls"]
    film = stage["film"]
    begin(
        21,
        "Ce:YAG   /   双带与响应",
        "参考膜双带达标，EFG 第一带仍低 2.57%",
        "各行与各自的 CPU 基准使用相同的电子空间，增广行单独检验基组。误差按实验波数计算。",
    )
    rows = []
    for name, key in [
        ("参考膜", "film"),
        ("EFG", "paterek"),
        ("参考膜 · 弥散", "film_aug"),
    ]:
        case = stage[key]
        obs = case["experiment"]
        rows.append(
            [
                name,
                *[f"{v:,.0f}" for v in obs["observed_cm1"]],
                *[f"{v:,.0f}" for v in case["bands_cm1"]],
                *[
                    (f"{v:+.2%}", TEAL if abs(v) <= 0.01 else RUST)
                    for v in obs["relative"]
                ],
            ]
        )
    sub(164, "同一基态双重态出发的两条吸收带", "垂直跃迁   /   cm⁻¹")
    table(
        181,
        [99, 69, 69, 69, 69, 70, 70],
        ["样品", "实测一", "实测二", "计算一", "计算二", "偏差一", "偏差二"],
        rows,
        h=25,
        size=9.2,
    )
    split = stage["paterek"]["bands_cm1"][0] - film["bands_cm1"][0]
    target = (
        stage["paterek"]["experiment"]["observed_cm1"][0]
        - film["experiment"]["observed_cm1"][0]
    )
    lines(
        303,
        f"第一带 EFG 减参考膜的实验差为 {target:+.1f} cm⁻¹，垂直计算为 {split:+.1f} cm⁻¹。外氧增广后，参考膜两带均未通过。",
        "主基组参考膜从头计算。另两行在已核验的基态上重算多频响应。弥散基组对照使用同一张膜的实验。",
        f"第 17 页的双模透射给出另一个观测量。增广控制的 45 组最大残差为 {max(stage['film_aug']['residual']):.2e}，仍不能保证线位达标。",
    )
    sub(382, "薄膜的独立算子核验", "三方向 × 15 频率   /   逐方程范数上限")
    table(
        399,
        [123, 98, 98, 98, 98],
        ["方法", "正向 X", "反向 Y", "耦合偶极", "外部偶极"],
        [
            [name, *[f"{v:.2e}" for v in film[key]]]
            for name, key in (
                ("GPU 全空间", "residual"),
                ("PySCF 重算 J、K", "ao_residual"),
            )
        ],
        h=25,
    )
    lines(
        497,
        "PySCF 对同一非对称跃迁密度重新计算原子轨道 J 和 K。偶极浴用相同方程复核，未独立拟合或替换环境。",
        f"五项有符号光学张量与 CPU 最大差 {max(film['signed_error']):.2e}。两带动态振子强度分别为 {film['dynamic_f'][0]:.6f}、{film['dynamic_f'][1]:.6f}。",
    )
    bound = stage["paterek"]["splitting"]["minimum_decrease_cm1"]
    sub(556, f"EFG 的两带间距至少要缩小 {bound:.0f} cm⁻¹", "谱权重与峰位分别检验")
    lines(
        582,
        "EFG 第一带需升高至少 348 cm⁻¹，第二带最多可再升高 57 cm⁻¹。两带一起平移无法达到逐带 1% 的要求。",
        f"10 μm 薄膜的采样面积比为 {ce('df_clock')['arms'][1]['film_condon_295_10um']['sampled']['ratio']:.7f}，第 17 页的双模值为 0.1640，实验为 0.1834。双模另计。",
        "解析梯度目前只覆盖闭壳基态。下一步需在同一边界势上检验附着能、激发态力与光学矩阵元的联合导数。",
    )
    takeaway(
        689,
        "物理精度仍由跨样品检验决定",
        "全部频率的残差已低于 10⁻⁸。跨样品线位、弥散基组收敛与低温陶瓷的第二带吸收仍未通过。",
    )
    finish(21, DF, DF_CLOCK, FILM, EFG, FORCES)


def df_timing():
    z = ce("df_clock")
    grad = ce("df_gradient")
    long = ce("df_long")["comparison"]
    begin(
        22,
        "Ce:YAG   /   计算成本",
        "共享中心基态后的全程实测",
        "同一组 12 个 CPU 核，B 另用一张 GPU。冷启动包含气相 GW、五个几何点、光学、透射与实验评分。",
    )
    sub(164, "四次完整计算", "累计墙钟   /   秒")
    rows = []
    for i, r in enumerate(z["arms"], 1):
        rows.append(
            [
                f"{i}   " + ("B · CUDA" if r["resident"] else "A · CPU"),
                *[
                    f"{t:.1f}"
                    for t in [
                        r["ground_s"],
                        r["transform_s"],
                        r["optics_s"],
                        max(r["probes_s"]),
                        r["wall_s"],
                    ]
                ],
                (f"{max(r['load']):.1f}", TEAL if max(r["load"]) < 16 else RUST),
            ]
        )
    table(
        181,
        [95, 65, 65, 72, 72, 76, 70],
        ["路径", "基态", "变换", "光学", "位移", "全程", "负载峰"],
        rows,
        h=24,
        em=(5,),
    )
    lines(
        325,
        "累计时间有重叠。A、B 均重算四个位移。B 在中心收敛后将四个核转给第二组位移。",
        f"两次 GPU 计算中，最后的位移点分别比光学晚 {z['arms'][1]['probe_lag_s']:.1f} 和 {z['arms'][2]['probe_lag_s']:.1f} 秒。加速位移点已成为缩短全程的关键。",
        f"两对全程原始耗时比为 {z['pairs'][0]:.2f} 和 {z['pairs'][1]:.2f}。最高负载 {z['load_range'][1]:.2f}，超过 16 的上限，不能据此认定加速倍数。",
    )
    sub(387, "中心响应的耗时分解", "仅响应，含全部 45 组残差   /   秒")
    labels = [("Gram", "gram_s"), ("多频求解", "solve_s"), ("全空间检查", "check_s")]
    table(
        402,
        [115, 100, 100, 100, 100],
        ["阶段", "A · 第一次", "B · 第一次", "B · 第二次", "A · 第二次"],
        [[name, *[f"{a['checks'][k]:.2f}" for a in z["arms"]]] for name, k in labels],
        h=22,
        size=9.2,
    )
    sub(530, "原闭壳梯度检验，整壳复核见第 23 页", "修正 Y 局域积分   /   Ha 每 bohr")
    table(
        546,
        [130, 128, 128, 129],
        ["方向", "解析", "双步长外推", "差值"],
        [
            [
                name,
                f"{grad['total_Ha_bohr'][i]:.8f}",
                f"{grad['difference_Ha_bohr']['extrapolated'][i]:.8f}",
                f"{grad['error_Ha_bohr'][i]:+.2e}",
            ]
            for i, name in enumerate(["同向伸缩 q", "反向伸缩 s"])
        ],
        h=21,
        size=9.2,
    )
    lines(
        630,
        f"长键单独运动的误差由 {long['error_Ha_bohr'][0]:+.5e} 变为 {long['error_Ha_bohr'][1]:+.5e}，步长减半。两次检验均保留。",
        f"梯度另测，中心基态 {grad['scf']['wall_s']:.1f} 秒、导数 {grad['derivative']['wall_s']:.1f} 秒。梯度与上方光学计时使用不同的 Y 边界积分处理。",
    )
    takeaway(
        689,
        "全程十倍加速尚未验证",
        f"仅计 Ce 的 340 nm 热冷比未通过原绝对差门限。总吸收最大差 {max(max(arm['absorption_error_cm_1'].values()) for arm in z['arms']):.2e} cm⁻¹。PySCF 对照另计。",
    )
    finish(
        22,
        DF,
        DF_GRAD,
        DF_CLOCK,
        ("运行入口", NOW + "branch_physics/ce_live.py"),
        ("报告重建", NOW + "spectra_atlas/README.md"),
    )


PACK = ("批量计算与复现", NOW + "branch_physics/ce_pack.md")
PACK_CLOCK = ("完整计时", NOW + "branch_physics/ce_pack_clock.json")
SIDE = ("双模边带", NOW + "branch_physics/ce_sideband.md")
DCORR = ("差分关联", NOW + "branch_physics/ce_dcorr.md")


def response_gradients():
    g = ce("grad_probe")["results"]
    old = ce("df_long")["comparison"]["error_Ha_bohr"]
    ex = ce("exgrad")
    begin(
        23,
        "Ce:YAG   /   电子态响应",
        "长键误差来自哪里",
        "同一驻定密度下逐项拆解长键导数。用独立收敛的位移能量核验闭壳结果，再单独检查附着态响应。",
    )
    sub(164, "保留完整收缩壳，长键两档均通过", "闭壳梯度   /   Ha 每 bohr")
    table(
        182,
        [146, 112, 132, 125],
        ["运动方向", "解析导数", "原误差", "重算后误差"],
        [
            [n, f"{d:.9f}", f"{a:+.3e}", f"{b:+.3e}"]
            for n, d, a, b in zip(
                ["同向伸缩 q", "反向伸缩 s", "仅长键 · 原步长", "仅长键 · 半步长"],
                [*g["axes_Ha_bohr"], g["long_Ha_bohr"], g["long_Ha_bohr"]],
                [*ce("df_gradient")["error_Ha_bohr"], *old],
                [*g["axes_error_Ha_bohr"], *g["long_errors_Ha_bohr"]],
                strict=True,
            )
        ],
        h=23,
        em=(3,),
    )
    lines(
        323,
        "原实现分拆收缩壳求导，触发非局域赝势积分筛选。Y 的 d 通道贡献最大。恢复整壳后，",
        f"仅短键误差为 {g['short_error_Ha_bohr']:+.2e}，长键与固定密度拉格朗日量差 {g['frozen_long_error_Ha_bohr']:+.2e}。原阈值为 10⁻⁶。",
        "上表使用修正 Y 局域积分的闭壳曲面。下表沿用原光学曲面，两者没有混合计算。",
    )
    fine = ce("exgrad_refine")
    sub(
        414,
        "用十二个新自洽点复核高能 5d 的梯度",
        "附着能导数最大绝对差   /   Ha 每 bohr",
    )
    rows = []
    for name, r, new in zip(
        ["同向 q", "反向 s", "仅短键 q=s", "仅长键 q=−s"],
        ex["directions"] + ex["diagonal"],
        [None, fine["grid"][-1], *fine["diagonal"]],
        strict=True,
    ):
        x = r["max_error_Ha_bohr"]
        rows.append(
            [
                name,
                f"{r['retained_max_error_Ha_bohr']:.2e}",
                (f"{x:.2e}", RUST if x >= 1e-6 else TEAL),
                (
                    f"{new['max_error_Ha_bohr']:.2e}",
                    RUST if new["max_error_Ha_bohr"] >= 1e-6 else TEAL,
                )
                if new
                else "沿用原网格",
            ]
        )
    table(
        432,
        [144, 118, 117, 136],
        ["方向", "原网格 · 9 对", "原网格 · 12 对", "细网格 · 12 对"],
        rows,
        h=23,
    )
    q, s = ex["directions"]
    lines(
        574,
        "原网格步长为 0.005 bohr。另将 s、短键、长键步长缩至 0.00125 bohr。解析求解",
        "Kramers 双重态之间的混合，用四阶差分求哈密顿量、裸偶极和基组联络的导数。两斜向独立核验。",
        f"两带能差沿 q 的导数为 {q['gap_cm1_bohr'][7]:+.0f}、{q['gap_cm1_bohr'][8]:+.0f}，沿 s 为 {s['gap_cm1_bohr'][7]:+.0f}、{s['gap_cm1_bohr'][8]:+.0f} cm⁻¹/bohr。",
        f"冻结本征矢时，s 方向裸偶极导数的误差范数为 {s['fixed_vectors_error']:.2f}。保留两端响应后降至 {s['dipole_error']:.2e}。",
    )
    takeaway(
        689,
        "还需要核坐标的完整解析导数",
        f"s 步长两次减半，能量差分误差各约降 16 倍。由矩阵导数求出的斜率最大改变量仅 {max(fine['change_Ha_bohr']):.2e} Ha/bohr。",
    )
    finish(
        23,
        PACK,
        ("赝势误差分解", NOW + "branch_physics/ce_grad_probe.md"),
        ("激发态记录", NOW + "branch_physics/ce_exgrad.json"),
        ("细步长检查", NOW + "branch_physics/ce_exgrad_refine.json"),
        DF_GRAD,
    )


def correlation_page():
    z = ce("dcorr")["samples"]
    sb = ce("sideband")
    begin(
        24,
        "Ce:YAG   /   实验约束",
        "间距缩小了，两条带却都向高能移动",
        "用每片样品自己的实验波长核验两条垂直跃迁。下方另检验低温陶瓷 340 nm 附近的振电权重。",
    )
    sub(164, "三个径向 5d 与三个径向 4f 共用同一关联空间", "波数   /   cm⁻¹")
    rows = []
    for sample, key in [("参考膜", "film"), ("EFG", "paterek")]:
        a = z[key]
        lo, hi = a["observed_cm1"]
        rows.append(
            [sample + " · 实验", f"{lo:,.0f}", f"{hi:,.0f}", f"{hi - lo:,.0f}", "—"]
        )
        for k, n in [
            ("static", "静态"),
            ("electronic", "裸二阶"),
            ("folded", "含尾态"),
        ]:
            r = a["variants"]["3"][k]
            x, y = r["bands_cm1"][:2]
            rows.append(
                [
                    sample + " · " + n,
                    f"{x:,.0f}",
                    f"{y:,.0f}",
                    f"{y - x:,.0f}",
                    (
                        f"{100 * (x / lo - 1):+.2f}%",
                        TEAL if abs(x / lo - 1) <= 0.01 else RUST,
                    ),
                ]
            )
    table(
        182,
        [140, 90, 90, 90, 105],
        ["样品与模型", "第一带", "第二带", "间距", "第一带误差"],
        rows,
        h=21,
    )
    lines(
        395,
        "EFG 的裸二阶关联把间距缩小 468 cm⁻¹，同时对 4f 的稳定作用远强于 5d。第一带蓝移约",
        "23,646 cm⁻¹。纳入尾态重叠与归一化仍无法恢复绝对线位。两种结果均未用于修正静态谱。",
    )
    sub(460, "低温下，第二带的权重落在探测窗之外", "参考膜模型   /   339.5–340.5 nm")
    band = sb["fine"]["bands"]["340"]
    table(
        477,
        [91, 134, 145, 145],
        ["温度", "显式边带份额", "同矩高斯份额", "半数面积半宽"],
        [
            [
                f"{sb['temperature_K'][i]} K",
                f"{band['fraction'][i]:.3e}",
                f"{band['gaussian'][i]:.3%}",
                f"{band['median_radius_cm1'][i]} cm⁻¹",
            ]
            for i in [0, 3, 7]
        ],
        h=22,
        em=(1,),
    )
    lines(
        592,
        "保留双模旋转和偶极导数的相干干涉。123 K 最强组合线从振动激发态出发，约占窗内面积的 98%。",
        "表内为第二带偶极面积的比例。仪器带宽未知，不能将这个窗口积分换算成单点吸收系数。",
        f"陶瓷 123 K 实测 340/460 nm 吸收比为 {sb['observed']['endpoint_340_460'][0]:.4f}，前期双模高斯模型为 0.0208。",
    )
    takeaway(
        689,
        "低温吸收仍偏弱",
        "同样的总面积、均值与方差，可以对应截然不同的窗内权重。下一步需独立约束寿命、其余振动模式与局域配位。",
    )
    finish(24, DCORR, SIDE, FILM, EFG)


def pack_page():
    z = ce("pack_clock")
    arms = z["arms"]
    a, b, c2, d = arms
    begin(
        25,
        "CeO₁₆   /   性能复核",
        "五个几何一起算，省了多少时间",
        "两条路径都重算气相 GW 和五组基态，都使用 GPU 光学。B 共享固定壳积分，五组密度独立迭代。",
    )
    sub(164, "交替实测，同一组 12 核和一张 GPU", "从启动求解到实验评分   /   秒")
    rows = []
    for n, r in zip(
        ["A₁ · 分开", "B₁ · 批量", "B₂ · 批量", "A₂ · 分开"], arms, strict=True
    ):
        rows.append(
            [
                n,
                *[
                    f"{x:.2f}"
                    for x in [
                        r["gas_s"],
                        max(r["through_probes_s"]),
                        r["optics_s"],
                        r["wall_s"],
                        max(r["load"]),
                    ]
                ],
            ]
        )
    table(
        181,
        [100, 81, 88, 86, 82, 78],
        ["调度", "气相完成", "位移完成", "光学完成", "全程", "负载峰"],
        rows,
        h=24,
        em=(4,),
    )
    lines(
        329,
        f"各阶段有重叠。原始耗时比为 {z['pairs'][0]:.3f} 和 {z['pairs'][1]:.3f}，两次合计比为 {z['ratio']:.3f}。"
        + ("负载检查通过。" if z["load_ok"] else "负载检查未通过。"),
        f"试跑采用分片往返，用时 {z['pilot']['wall_s']:.2f} 秒。改为整块传输并行准备，准备最长时间从 {z['pilot']['preparation_s']:.2f} 降至",
        f"{max(b['preparation_s']):.2f} 和 {max(c2['preparation_s']):.2f} 秒。仅共享三端均固定的三中心积分。每个几何独立白化、更新密度和偶极。",
    )
    sub(411, "独立重建 PySCF 积分，检查电子响应", "B₁   /   不计入生产耗时")
    ctrl = z["control"]
    table(
        430,
        [170, 125, 115, 105],
        ["核验项", "范围", "最大差或残差", "原门槛"],
        [
            ["基态 J、K 矩阵", "五点各两态", f"{max(ctrl['jk_max']):.2e}", "10⁻⁹"],
            ["两时间方向及偶极浴", "45 组 × 4", f"{max(ctrl['residual']):.2e}", "10⁻⁸"],
            [
                "活动空间 2J 与 −K",
                "45 组 × 2",
                f"{max(ctrl['active_max']):.2e}",
                "10⁻⁹",
            ],
            [
                "带符号光学张量",
                "对历史记录",
                f"{b['reference_error']['tensors']:.2e}",
                "10⁻⁹",
            ],
        ],
        h=22,
        em=(2,),
    )
    lines(
        571,
        f"PySCF 另用 {z['oracle']['wall_s']:.1f} 秒在相同轨道和响应解上复算。这里检查方程残差，未另求一套独立激发谱。",
        f"B₁ 呼吸模频率与 A₁ 相差 {abs(b['omega_cm1'] - a['omega_cm1']):.2e} cm⁻¹。二阶差分放大能量末位差异，八温度总吸收",
        f"最大差为 {b['sensitivity']['native_error_cm_1']:.2e} cm⁻¹。诊断时只固定力常数后仍差 {b['sensitivity']['fixed_force_error_cm_1']:.2e}，超过 10⁻¹⁰。",
        "本页计时覆盖单模参考膜。第 24 页的多径向关联、双模振电求和及梯度各自计时。",
    )
    takeaway(
        689,
        "电子方程通过复核，完整谱形和十倍提速仍未达标",
        "批量计算保留为可选验证路径。总吸收和薄膜透射继续使用原有绝对差门槛，实验线位与相对强度分别验收。",
    )
    finish(
        25,
        PACK,
        PACK_CLOCK,
        ("独立 AO 复算", NOW + "branch_physics/ce_pack_oracle.py"),
        DF,
        ("全谱重建", NOW + "spectra_atlas/README.md"),
    )


POLE = ("动态极点", NOW + "branch_physics/ce_localpole.md")
FAST = ("矩阵收缩", NOW + "branch_physics/ce_fastpole.md")
HESS = ("曲率与留出检验", NOW + "branch_physics/ce_khess.md")
COLD = ("寿命与吸收", NOW + "branch_physics/ce_cold.md")
OVERLAP = ("调度复核", NOW + "branch_physics/ce_overlap.md")


def poles_page():
    z = ce("localpole")["samples"]
    ctrl = ce("df_clock")["controls"]
    begin(
        26,
        "CeO₁₆   /   双带位置",
        "带间距接近，绝对线位仍可偏离很远",
        "在同一 36 维标量空间，分别求晶体端与幽灵端的自能极点。先固定阶数和态序，再对照两份实验。",
    )
    sub(164, "第一带与第二带", "波数及间距偏差   /   cm⁻¹")
    rows = []
    for name, key in [("参考膜", "film"), ("EFG", "paterek")]:
        sample = z[key]
        a, b = sample["observed_cm1"]
        for label, pair in [
            ("文献值", (a, b)),
            ("静态主线", ctrl[key]["bands_cm1"]),
            ("五阶极点", sample["orders"]["5"]["bands_cm1"]),
        ]:
            x, y = pair[:2]
            rows.append(
                [
                    name,
                    label,
                    f"{x:,.1f}",
                    f"{y:,.1f}",
                    "—" if label == "文献值" else f"{y - x - (b - a):+,.1f}",
                ]
            )
    table(
        180,
        [80, 110, 105, 105, 115],
        ["样品", "比较", "第一带", "第二带", "间距偏差"],
        rows,
        h=22,
        left=(0, 1),
        em=(2,),
    )
    film, efg = (z[k]["orders"]["5"] for k in ("film", "paterek"))
    obs = z["paterek"]["observed_cm1"][0] - z["film"]["observed_cm1"][0]
    lines(
        357,
        f"EFG 第一带比膜高 {obs:.1f} cm⁻¹，五阶结果仅高 {efg['bands_cm1'][0] - film['bands_cm1'][0]:.2f} cm⁻¹。静态主线的膜双带在 1% 内，",
        f"EFG 第一带仍偏低 {abs(ctrl['paterek']['experiment']['relative'][0]):.3%}。五阶计算中，两个样品的第一带均偏高超过 15,000 cm⁻¹。",
    )
    sub(414, "为何两条线一起蓝移", "EFG 相对静态能级的位移   /   cm⁻¹")
    rows = [
        [label, *[f"{v:+,.0f}" for v in a]]
        for label, a in [
            ("晶体端投影", efg["diagonal_cm1"]["host"]),
            ("幽灵端投影", efg["diagonal_cm1"]["ghost"]),
            ("两端相减并混合", efg["shift_cm1"]),
        ]
    ]
    table(
        429,
        [155, 120, 120, 120],
        ["处理", "最低 4f", "第一 5d", "第二 5d"],
        rows,
        h=22,
        em=(1,),
    )
    bound = max(v["band_bound_cm1"] for v in (film, efg))
    lines(
        542,
        f"最低 4f 比第一 5d 多稳定了 {efg['error_cm1'][0] - ctrl['paterek']['experiment']['error_cm1'][0]:,.0f} cm⁻¹。固定模型内，按残差估计的五阶双带投影误差",
        f"上限为 {math.ceil(bound * 100) / 100:.2f} cm⁻¹，只覆盖精确算术下的极点压缩，无法解释蓝移。",
    )
    sub(600, "加速范围", "四个端点   /   秒")
    f = ce("fastpole")
    if not (f["passed"] and f["controlled"]):
        raise ValueError("uncontrolled pole timing")
    a, b, c2, d = [x["wall_s"] for x in f["trials"]]
    hash_s = sum(
        entry["hash_s"]
        for x in f["trials"][0]["endpoints"].values()
        for entry in x.values()
    )
    lines(
        626,
        f"单核两次 {a:.2f}、{d:.2f}，GPU 两次 {b:.2f}、{c2:.2f}。含因子读取、矩阵收缩和各阶投影，不含 SCF。",
        f"热态阶段提速 {d / c2:.2f} 倍。首轮单核仅文件校验就用了 {hash_s:.0f} 秒，冷态差异不能全部归因于 GPU。",
    )
    takeaway(
        689,
        "保留双端对照，不能单独拿出间距的改变量",
        "后续应在相同的 4f 和 5d 空间检验屏蔽与重复计数。现有结果无法支持用极点模型替换静态主线。",
    )
    finish(26, POLE, FAST, FILM, EFG)


def cold_page():
    z = ce("cold")
    obs = z["observed"]
    m = z["comparison"]
    begin(
        28,
        "CeO₁₆   /   陶瓷变温实验",
        "自然线宽能解释低温第二带吗",
        "固定 340 和 460 nm，比较含宿主的总吸收。14 组电子跃迁采用同一双模模型，未拟合寿命或线宽。",
    )
    sub(164, "跨波长比和变温比", "冷端 123 K   /   热端 473 K")

    def ratios(tag, model):
        return [
            tag,
            *[
                f"{v:.5f}"
                for v in [
                    model["ratio_340_460"][0],
                    model["ratio_340_460"][-1],
                    *[c["hot_over_cold"] for c in model["scores"]["total"]["channels"]],
                ]
            ],
        ]

    table(
        180,
        [101, 106, 106, 101, 101],
        ["来源", "冷 340/460", "热 340/460", "340 热/冷", "460 热/冷"],
        [
            [
                "实验",
                *[f"{v:.5f}" for v in obs["endpoint_340_460"] + obs["hot_over_cold"]],
            ],
            ratios("高斯谱矩", m["gaussian"]),
            ratios("自然线宽", m["radiative"]),
        ],
        h=24,
        em=(1, 3),
    )
    sub(311, "340 nm，改变哪一项布居会影响离子吸收", "各曲线除以自身冷端值")
    arr = z["fine"]["absorption_cm_1"]

    def relative(key):
        v = [x[0] for x in arr[key]["ce"]]
        return [x / v[0] for x in v]

    graph(
        358,
        121,
        [
            obs["temperature_K"],
            relative("radiative"),
            relative("fixed_e"),
            relative("fixed_ph"),
        ],
        obs["temperature_K"],
        [0, 1, 2, 3, 4],
        ["全布居", "冻结电子", "冻结振动"],
        "温度   /   K",
        "仅 Ce 耗散",
    )
    f = z["fine"]
    e = f["cold_largest"][0]
    limit = f["upper_max_hwhm_cm1"]
    need = z["necessary_max_hwhm_cm1"]["hot_cold_340"]
    lines(
        537,
        f"冷端主线距 340 nm 探测点 {e['detuning_cm1']:.2f} cm⁻¹，半宽仅 {e['hwhm_cm1']:.2e} cm⁻¹。热布居使 Ce 在此处的耗散",
        f"增至 {relative('radiative')[-1]:.3f} 倍，但冷端仅为 {arr['radiative']['ce'][0][0]:.2e} cm⁻¹。宿主主导总吸收，不能由离子的相对增幅推出实验增幅。",
    )
    sub(594, "固定谱线和宿主后，展宽需要多大", "洛伦兹半宽   /   cm⁻¹")
    lines(
        619,
        f"即使允许每条线分别展宽，匹配 340 nm 的热冷比仍需要至少一条半宽达到 {need:.5f}。",
        f"计入截断发射强度的真空电偶极半宽上界为 {limit:.3e}，相差超过 {int(need / limit / 100) * 100:,} 倍。",
    )
    takeaway(
        689,
        "自然展宽不足以解释温变信号",
        "下界仅适用于当前两模谱与宿主代理。新增近共振模式、无序和真实温变背景仍需独立验证。",
    )
    finish(
        28, COLD, SIDE, ("本越伸二 · 图 1", ce("temperature")["url"] + "#page=1"), CE
    )


def overlap_page():
    z = ce("overlap")
    arms = z["arms"]
    begin(
        29,
        "CeO₁₆   /   全流程计时",
        "提前启动位移能否缩短总耗时",
        "固定 12 核和一张 GPU。四次都从气相和五组晶体基态开始，使用同一单模模型，计时到实验评分。",
    )
    sub(164, "同一条数值路径，仅改变任务起点", "各阶段自开算起累计   /   秒")
    rows = []
    for name, row in zip(
        ["A₁ 原调度", "B₁ 提前", "B₂ 提前", "A₂ 原调度"], arms, strict=True
    ):
        peak = max(row["load"])
        rows.append(
            [
                name,
                *[
                    f"{v:.2f}"
                    for v in [
                        row["gas_s"],
                        row["ground_s"],
                        row["optics_s"],
                        max(row["through_probes_s"]),
                        row["wall_s"],
                    ]
                ],
                (f"{peak:.2f}", RUST if peak >= 16 else INK),
            ]
        )
    table(
        179,
        [86, 66, 72, 69, 75, 75, 72],
        ["任务", "气相", "中心态", "光学", "末位移", "全程", "负载峰值"],
        rows,
        h=24,
        em=(5,),
    )
    lines(
        323,
        "A 在气相结束后启动内侧两点，中心态发布后再启动外侧两点。B 让内侧两点与气相共用处理器，",
        "外侧两点在气相完成时启动。全部附着态投影均等待同一次气相解，未从其他轮次借用结果。",
    )
    sub(382, "各次完整耗时和累计完成点", "气相  /  中心  /  光学  /  全程")
    colors = [INK, "#42748C", TEAL, "#B6DCD9"]
    scale = 432 / max(r["wall_s"] for r in arms)
    for i, r in enumerate(arms):
        y = 401 + 21 * i
        txt(40, y + 10, ["A₁", "B₁", "B₂", "A₂"][i], 9, INK, True)
        for k, color in reversed(
            list(zip(("gas_s", "ground_s", "optics_s", "wall_s"), colors, strict=True))
        ):
            box(69, y, r[k] * scale, 12, color)
        txt(555, y + 10, f"{r['wall_s']:.1f} s", 9, INK, True, "right")
    lines(
        509,
        f"每次检查 19 个负载样本。实测范围 {z['load_range'][0]:.2f} 至 {z['load_range'][1]:.2f}，超过预设上限 16。保留原始用时，无法据此确认提速。",
    )
    sub(550, "原始光谱和独立方程检验", "3 个偏振 × 15 个频率")
    oracle = z["oracle"]
    lines(
        578,
        "五个几何的四组能量与带符号矩阵一致。56 个透射采样点和 8 个温度的双波长总吸收也一致。",
        f"另以 PySCF 重算中心基态，复用相同气相解，在完整 AO 空间重建响应方程。最大残差 {max(z['ao_residual']):.2e}，",
        f"单独用时 {oracle['wall_s']:.2f} 秒。该检查复用待检响应解，验证算符与方程，不能替代实验。",
    )
    takeaway(
        689,
        "数值一致性通过，含基态十倍加速未通过",
        "本页的 B 仍用逐点 CPU 自洽。第 25 页的 GPU 批量自洽和第 26 页的局域自能收缩是另外两组试验。",
    )
    finish(
        29,
        OVERLAP,
        ("四次计时核验", NOW + "branch_physics/ce_overlap.json"),
        ("PySCF 方程", NOW + "branch_physics/ce_df_control.py"),
        ("全谱重建", NOW + "spectra_atlas/README.md"),
    )


def hessian_page():
    d = ce("khess")
    control = d["extrapolated"][-1]
    m = d["matched"]
    trial = m["extrapolated"][-1]
    begin(
        27,
        "CeO₁₆   /   激发态响应",
        "让两种伸缩使用相同的步长",
        "新增四个同向位移，合计 33 个自洽几何。独立检查两个键长方向，保持参考膜原有光学曲面。",
    )
    sub(164, "能隙二阶导数的最大绝对误差", "门限 1.0e−6   /   Ha 每 bohr²")
    rows = []
    for label, r in [
        ("粗 q，细 s", d["grid"][-1]),
        ("粗 q，细 s 外推", control),
        ("等步长", m["grid"][-1]),
        ("等步长外推", trial),
    ]:
        values = [
            r[k][v]
            for k in ["retained_9", "full_12"]
            for v in ["tensor_max", "diagonal_max"]
        ]
        rows.append(
            [
                label,
                *[
                    (f"{v:.2e}", RUST if v >= d["tolerance_Ha_bohr2"] else TEAL)
                    for v in values
                ],
            ]
        )
    table(
        180,
        [119, 99, 99, 99, 99],
        ["输入网格", "九对张量", "九对留出", "十二对张量", "十二对留出"],
        rows,
        h=24,
    )
    lines(
        325,
        "q 为同向伸缩，s 为反向伸缩。粗 q 固定 0.005 bohr，细化方向用 0.0025、0.00125 bohr 外推。",
        "依次留出仅短键、仅长键的几何，用两轴及另一斜向预测被留出的曲率，再与直接对角化比较。",
        "九对包含全部七对 4f 和最低两对 5d。十二对还覆盖较高的三对 5d。",
    )
    sub(404, "四向等步长，末两档外推的双带曲率", "总量（其中态响应）  /  cm⁻¹ 每 bohr²")
    table_rows = []
    for label, i in [("第一带", 7), ("第二带", 8), ("带间距", None)]:
        vals = []
        for a, b in [(0, 0), (0, 1), (1, 1)]:
            total, mix = (
                v[i] if i is not None else v[8] - v[7]
                for v in [
                    trial[k][a][b] for k in ("gap_cm1_bohr2", "gap_mixing_cm1_bohr2")
                ]
            )
            vals.append(f"{total:+,.0f} ({mix:+,.0f})")
        table_rows.append([label, *vals])
    table(
        417,
        [83, 144, 144, 144],
        ["能差", "同向 q²", "混合 qs", "反向 s²"],
        table_rows,
        h=25,
        em=(2,),
    )
    mix = trial["gap_mixing_cm1_bohr2"][1][1][8]
    net = trial["gap_cm1_bohr2"][1][1][8]
    wall = [r["wall_excluding_gw_s"] for r in d["q_points"]]
    lines(
        546,
        f"第二带的反向曲率中，固定本征矢时为 {net - mix:+,.0f}，态响应为 {mix:+,.0f}，两项抵消约 {abs(mix / (net - mix)):.0%}。",
        "在投影矩阵的方向闭合差中，4f 与 5d 分块在低两带反号，第十一对同号。该分解依赖所用表示。",
    )
    sub(602, "解析部分与数值部分", "附着态响应   /   24 维自旋空间")
    lines(
        628,
        f"解析求解简并子空间的响应，输入矩阵的核坐标导数仍由位移得到。四个新点各用 {min(wall):.1f} 至 {max(wall):.1f} 秒，",
        "复用了气相解。曲率描述能差对几何的响应，不能由此推断绝对激发态力常数。",
    )
    slope = max(abs(v) for direction in trial["slope_error_Ha_bohr"] for v in direction)
    takeaway(
        689,
        "十二对的一阶导数通过，曲率的斜向检验仍超限",
        f"等步长外推后，一阶导最大误差 {slope:.2e} Ha/bohr。曲率留出误差 {trial['full_12']['diagonal_max']:.2e} Ha/bohr²，最低九对通过。",
    )
    finish(
        27,
        HESS,
        ("33 点重放", NOW + "branch_physics/ce_khess.json"),
        ("一阶响应", NOW + "branch_physics/ce_exgrad.py"),
        PACK,
    )


WSTAR = ("静态屏蔽与交换", NOW + "branch_physics/ce_wstar.md")
DRING = ("动态电荷响应", NOW + "branch_physics/ce_dring.md")
NUC = ("解析核响应", NOW + "branch_physics/ce_nucresp.md")
BATH = ("声子与位点", NOW + "branch_physics/ce_dephase.md")
REUSE = ("位移场复用", NOW + "branch_physics/ce_reuse.md")


def screening_page():
    w, d = (ce(k)["samples"] for k in ("wstar", "dring"))
    begin(
        30,
        "CeO₁₆   /   屏蔽自能",
        "屏蔽减轻了 4f 过度稳定，绝对线位仍偏高",
        "同一套晶体与幽灵轨道。保留两端各自的非对角自能，比较三种互斥的关联近似，不拼接能量修正。",
    )
    sub(164, "屏蔽后的第一带偏差仍大于样品差", "能量及间距误差   /   cm⁻¹")
    rows = []
    for sample, k in [("膜", "film"), ("EFG", "paterek")]:
        x, y = d[k]["observed_cm1"]
        for model, bands in [
            ("实验", (x, y)),
            ("静态主线", ce("df_clock")["controls"][k]["bands_cm1"]),
            ("裸极点", ce("localpole")["samples"][k]["orders"]["5"]["bands_cm1"]),
            ("静态屏蔽含交换", w[k]["orders"]["5"]["bands_cm1"]),
            ("动态直接环", d[k]["levels"]["2"]["dyson"]["bands_cm1"]),
        ]:
            u, v = bands[:2]
            rows.append(
                [
                    sample,
                    model,
                    f"{u:,.0f}",
                    f"{v:,.0f}",
                    "—"
                    if model == "实验"
                    else (f"{u / x - 1:+.2%}", RUST if abs(u / x - 1) > 0.01 else TEAL),
                    "—" if model == "实验" else f"{v - u - (y - x):+,.0f}",
                ]
            )
    table(
        180,
        [55, 115, 83, 83, 90, 89],
        ["样品", "比较", "第一带", "第二带", "第一带误差", "间距误差"],
        rows,
        h=20.5,
        left=(0, 1),
    )
    sub(441, "重复计数能排除到哪一步", "两个外顶角共享同一屏蔽因子")
    a = d["film"]["host"]
    lines(
        468,
        "静态计算在两条腿上各用逆介电矩阵的正平方根，保留直接与交换。直接项恰好还原一次静态环求和。",
        "两条腿都用完整屏蔽会再次削弱同一激发。静态检查无法排除动态交换以及气相与晶体之间的全部重复图。",
        f"参考膜晶体端的静态近似损失了 {a['charge_deficit_Ha2'] / a['trace_C_Ha2']:.2%} 的高频电荷矩。动态直接环还匹配一个虚频点的值和对频率平方的导数。",
    )
    sub(552, "保留平均场交换，未加关联交换顶角", "二级近似   /   每端 12,984 个浴极点")
    a, b = [d["film"]["levels"][k]["dyson"]["bands_cm1"][0] for k in ("1", "2")]
    lines(
        578,
        f"只约束零频和高频时，膜的第一带还要高 {a - b:,.1f} cm⁻¹。有限频率的分辨率仍在影响结果。",
        "直接环与含交换的静态方案同时改变了频率依赖和顶角，不能把线位差直接归因于交换。",
        f"四端点从已存的密度拟合因子构建和求根，共用 {ce('dring')['wall_s'] + ce('dring')['projection_s']:.2f} 秒，未计入基态。",
    )
    takeaway(
        689,
        "两种屏蔽都无法替换静态主线",
        "应在同一动态电荷空间检验反对称顶角、活性空间内的重复贡献和频率收敛。不能用实验反推扣除量。",
    )
    finish(30, WSTAR, DRING, POLE, FILM, EFG)


def cation_page():
    z = ce("nucresp")
    begin(
        31,
        "CeO₁₆   /   局部结构",
        "电子弛豫反转了第一带对 Al 位移的响应",
        "参考膜的两个轴向 Al 离子同时沿各自的键向外移动。使用连续 Y 赝势，固定 Ce、O、辅助基和诱导偶极位置。",
    )
    sub(165, "同一位移下的两条激发能斜率", "正值表示蓝移   /   cm⁻¹ 每 bohr")
    rows = []
    for label, v in zip(
        [
            "Al 单极与短程赝势",
            "直接诱导偶极",
            "密度与诱导偶极响应",
            "占据排除与径向基响应",
            "合计",
        ],
        [*z["components_cm1_bohr"], z["gap_cm1_bohr"]],
        strict=True,
    ):
        u, w = v[7:9]
        rows.append([label, f"{u:+,.2f}", f"{w:+,.2f}", f"{w - u:+,.2f}"])
    table(
        182,
        [170, 115, 115, 115],
        ["贡献", "第一带", "第二带", "间距"],
        rows,
        h=24,
        em=(1,),
    )
    lines(
        350,
        "各项在同一组中心态上投影。第一带的正负大项抵消，忽略电子密度的响应会预测红移。",
        "这里的斜率只在中心附近有效。EFG 缺少相同坐标上的位移测量，无法从该导数确定其真实应变。",
    )
    sub(
        406,
        "用四个独立位移的非线性自洽解核验",
        "12 对态   /   最大绝对误差   /   Ha 每 bohr",
    )
    rows = []
    for name, r in zip(["小步长", "大步长", "四阶外推"], z["differences"], strict=True):
        dx = [a - b for a, b in zip(r["levels"], z["levels_Ha_bohr"], strict=True)]
        rows.append(
            [
                name,
                *[
                    f"{n:.2e}"
                    for n in [
                        r["errors"]["free"],
                        r["errors"]["attachment"],
                        r["errors"]["levels"],
                        max(abs(x - dx[0]) for x in dx),
                    ]
                ],
            ]
        )
    table(
        421,
        [109, 96, 111, 98, 101],
        ["差分对照", "闭壳能", "矩阵元", "附着能", "激发能"],
        rows,
        h=24,
        em=(4,),
    )
    r = z["response"]
    lines(
        545,
        "步长为 0.0025 和 0.005 bohr。外推误差门槛 1.0e−6 Ha/bohr。求解 448 × 93 个轨道分量和 456 个偶极分量。",
        f"在相同响应密度上，以 PySCF 在 AO 空间重建密度拟合的库仑和交换作用，轨道残差 {r['oracle_ov']:.2e}，偶极残差 {r['dipole_residual']:.2e}。",
        f"含四次位移和校验共 {z['stages']['finish'][0]:.2f} 秒，沿用已收敛的中心与气相解。",
    )
    sub(625, "解析导数覆盖的物理范围", "保持 D₂ 对称性的单一核方向")
    lines(
        650,
        "从赝势、极化、密度响应和径向投影一直求导到自旋双重态。只在固定的 AO 中心上完成这条计算链。",
    )
    takeaway(
        689,
        "边界 Al 方向通过，移动氧基组的激发态解析梯度仍待验证",
        "第 27 页氧位移使用另一边界势及数值核导数。两者不能直接组合成某个样品的完整力场。",
    )
    finish(
        31,
        NUC,
        ("四点核验", NOW + "branch_physics/ce_nucresp.json"),
        HESS,
        ("连续 Y 势", NOW + "branch_physics/ce_ygauss.py"),
    )


def thermal_bath_page():
    z = ce("dephase")
    p, v = z["prediction"], z["validation"]
    obs = v["observed"]
    begin(
        32,
        "Ce:YAG   /   声子与温度",
        "低温双波长比值改善，升温幅度仍过大",
        "两带共用最低 5d 跃迁的外部 DFT 声子谱。沿用平衡点电子能量与振子强度，未叠加原双模及偶极导数。",
    )
    sub(164, "陶瓷总吸收，含宿主", "340 与 460 nm   /   冷端 123 K，热端 473 K")
    rows = [
        ["实验", *[f"{x:.4f}" for x in obs["endpoint_340_460"] + obs["hot_over_cold"]]]
    ]
    for label, case in [
        ("原双模", ce("cold")["comparison"]["gaussian"]),
        ("共享多模", v["comparison"]["count"]),
        ("电子布居冻结", v["comparison"]["fixed_e"]),
        ("声子分布冻结", v["comparison"]["fixed_ph"]),
    ]:
        y = case["ratio_340_460"]
        rows.append(
            [
                label,
                f"{y[0]:.4f}",
                f"{y[-1]:.4f}",
                *[
                    f"{r['hot_over_cold']:.4f}"
                    for r in case["scores"]["total"]["channels"]
                ],
            ]
        )
    table(
        181,
        [115, 100, 100, 100, 100],
        ["来源", "冷 340/460", "热 340/460", "340 热/冷", "460 热/冷"],
        rows,
        h=22,
        em=(1, 3),
    )
    sub(345, "分别冻结一个自由度，判断升温方向", "计算值   /   各曲线以 123 K 归一")
    series = [obs["temperature_K"]]
    for k in ("count", "fixed_e", "fixed_ph"):
        tr = p["absorption_cm_1"][k]["total"]
        series.append([row[0] / tr[0][0] for row in tr])
    graph(
        392,
        112,
        series,
        [123, 173, 223, 298, 373, 423, 473],
        [0, 1, 2, 3, 4],
        ["共享多模", "冻结电子布居", "冻结声子分布"],
        "温度 / K",
        "340 nm 归一吸收",
    )
    share = [sum(branch[0] for branch in a[1]) for a in p["ce_fractions"]]
    decay = [r["first_decay_fs"] for r in p["blocks"]]
    old = ce("cold")["fine"]["absorption_cm_1"]["gaussian"]["total"][0]
    new = p["absorption_cm_1"]["count"]["total"][0]
    lines(
        559,
        f"123 K 时，340 nm 总吸收从 {old[0]:.2f} 降到 {new[0]:.2f} cm⁻¹，460 nm 从 {old[1]:.2f} 降到 {new[1]:.2f} cm⁻¹。比值提高源于分母下降更多。",
        f"在此模型中，340 nm 的 Ce 耗散来自第二个 4f 初态的份额从 {share[0]:.2%} 增至 {share[-1]:.2%}。只让声子升温，吸收反而下降。",
        f"多模相关函数的模首次降到 1/e，冷端需 {decay[0]:.2f} fs，热端需 {decay[-1]:.2f} fs。谐振浴仍会复相，这不是不可逆寿命。",
        "按净声子数分别保留条件均值和方差，分离弹性线。高斯近似在低温弱分支上仍有详细平衡误差。",
        f"重放声子和实验算例用时 {z['wall_s']:.2f} 秒，复用已存电子态。陶瓷借用参考膜的电子结构，未引入实测缺陷比例。",
    )
    takeaway(
        689,
        "低温 340/460 nm 比值仍只有实测的约四分之一",
        "340 nm 七个非锚点的平均绝对误差为 0.9621，常量模型为 0.3064。第二带独立声子耦合仍未知。",
    )
    finish(
        32,
        BATH,
        COLD,
        ("本越伸二 · 图 1", ce("temperature")["url"] + "#page=1"),
        ("声子输入", NOW + "branch_physics/ce_transmit_phonons.json"),
    )


def sample_bath_page(d):
    z = ce("dephase")
    p, v = z["prediction"], z["validation"]
    old = ce("force_chain")["film"]["cases"]["distinct_dynamic"]["cases"][1][
        "substrate_blank"
    ]
    film = v["film"]["stack"][1]
    begin(
        33,
        "Ce:YAG   /   逐样品复核",
        "薄膜曲线更接近实验，第一带峰顶仍偏低",
        "295 K，膜厚按 10 μm 情景，扣除未掺杂基底。图中各自按窗内峰高归一，面积比在原采样位置积分。",
    )
    sub(164, "参考膜 1 的透射吸光度", "全谱 56 点   /   图示窗内 36 点")
    xx, yy = d["film"][:2]
    sel = [i for i, x in enumerate(xx) if 300 <= x <= 550]

    def norm(vals):
        a = [vals[i] for i in sel]
        return [x / max(a) for x in a]

    graph(
        210,
        115,
        [
            [xx[i] for i in sel],
            norm(yy),
            norm(p["film"]["stack"][1]["signal"]),
            norm(old["values"]),
        ],
        [300, 350, 400, 450, 500, 550],
        [-0.1, 0.2, 0.5, 0.8, 1.1],
        ["实验", "共享多模", "原双模"],
        "波长 / nm",
        "相对吸光度",
    )
    lines(
        385,
        f"第二带与第一带面积比从 {old['sampled']['ratio']:.4f} 变为 {film['areas']['ratio']:.4f}，实测 {v['film']['measured']['ratio']:.4f}。窗内相关系数从 {old['pearson_300_550']:.3f} 提至 {film['pearson_300_550']:.3f}。",
        "按波数插入端点，弦线扣底保留负值。膜厚未实测。归一后谱形更接近，不能据此判断绝对吸收。",
    )
    sub(443, "从垂直激发到连续声子边带的峰顶", "波数轴的振子强度密度   /   cm⁻¹")
    rows = []
    for name, k in [("参考膜", "film"), ("EFG", "paterek")]:
        for label, tag in [("垂直", "vertical"), ("边带", "count")]:
            err = v["positions"][k]["errors"][tag]
            rows.append(
                [
                    name,
                    label,
                    *[f"{x:,.0f}" for x in p["positions_cm1"][k][tag]],
                    *[
                        (f"{x:+.2%}", RUST if abs(x) > 0.01 else TEAL)
                        for x in err["relative"]
                    ],
                    f"{err['spacing_error_cm1']:+.1f}",
                ]
            )
    table(
        459,
        [67, 54, 75, 75, 79, 79, 86],
        ["样品", "比较", "第一带", "第二带", "一带误差", "二带误差", "间距偏差"],
        rows,
        h=22,
        left=(0, 1),
    )
    x = v["positions"]["paterek"]["observed_cm1"]
    geo = p["geometry"]
    lines(
        597,
        "边带峰不含离散零声子线，也未加仪器展宽。EFG 第一带相对膜仅高约 7 cm⁻¹，实测高约 412 cm⁻¹。",
        "另算较小的 CeO₈ 簇，保留周期弛豫的名义位点与两种反位。任意非负混合的冷态双带重心，",
        f"距离 EFG 实验至少 {geo['efg_min_cm1'][0] / x[0] - 1:.2%} 和 {1 - geo['efg_max_cm1'][1] / x[1]:.2%}。这些位点的实际含量未知，未将它们叠加到上图。",
    )
    takeaway(
        689,
        "带间距误差缩小，两个样品的第一带绝对误差都扩大",
        "垂直能差、连续边带峰顶和经薄膜传输后的极大值是三种观测量。逐样品双带 1% 目标仍未达到。",
    )
    finish(
        33, FILM, EFG, BATH, ("位点与结构", NOW + "branch_physics/ce_defect_relax.json")
    )


def reuse_page():
    z = ce("reuse")
    ao = ce("reuse_ao")
    peaks = [
        max(row["residual"][k] for axis in ao["ao"] for row in axis) for k in range(4)
    ]
    if (
        [len(a) for a in ao["ao"]] != [15] * 3
        or peaks != z["ao_residual"]
        or any(r["checks"]["axes"] != ao["checks"]["axes"] for r in z["arms"])
    ):
        raise ValueError("independent AO residuals do not match the timed vectors")
    begin(
        34,
        "CeO₁₆   /   计算成本",
        "复用不动的场，保留每次位移的独立自洽解",
        "固定 12 个逻辑 CPU、一张 GPU 和原单模光学模型。每次重算气相 GW 与五个几何的基态，计时至实验评分。",
    )
    sub(164, "相同的能量和原始谱，负载差异很大", "阶段列为从起点到阶段完成的秒数")
    rows = []
    for name, r in zip(
        ["A₁ 原路径", "B₁ 复用", "B₂ 复用", "A₂ 原路径"], z["arms"], strict=True
    ):
        values = [
            r["gas_s"],
            r["transform_s"],
            r["optics_s"],
            max(r["through_probes_s"]),
            r["wall_s"],
        ]
        peak = max(r["load"])
        rows.append(
            [
                name,
                *[f"{v:.2f}" for v in values],
                (f"{peak:.2f}", RUST if peak >= 16 else TEAL),
            ]
        )
    table(
        179,
        [90, 61, 77, 72, 73, 73, 69],
        ["运行", "气相", "中心变换", "光学", "末位移", "全程", "负载峰"],
        rows,
        h=24,
        em=(5,),
    )
    lines(
        323,
        f"两对全程时间之比分别是 {z['pairs'][0]:.3f} 和 {z['pairs'][1]:.3f}，总和比 {z['ratio']:.3f}。每次检查 19 个负载样本，任一达到 16 即超限。",
        "中心变换提前结束，最晚收敛的位移仍决定总用时。第一轮气相也明显更慢，不能把差值归因于场复用。",
    )
    sub(385, "固定场与位移场分开核验", "541 个 AO   /   152 个偶极   /   双精度")
    fields = z["fields"]["rows"][1:]
    rows = [
        [
            f"{r['q_bohr']:+.3f}",
            f"{r['full_s']:.3f}",
            f"{r['partial_s']:.3f}",
            f"{r['components']:,}",
        ]
        for r in fields
    ]
    table(
        401,
        [105, 127, 126, 157],
        ["位移 / bohr", "全场 / 秒", "分块重建 / 秒", "逐位相同的数值个数"],
        rows,
        h=21,
        em=(2,),
    )
    a, b = [sum(r[k] for r in fields) for k in ("full_s", "partial_s")]
    lines(
        532,
        f"四个非中心点的单核积分与重组共 {a:.2f} → {b:.2f} 秒。每点先全场后分块，未交替计时，未计完整自洽。",
        "复用 Ce 和外氧共 15,051 个固定 AO 对。移动内氧涉及的左右导数、极化源、白化和电子密度逐点重算。",
    )
    sub(592, "用本次气相解重建 PySCF 对照", "3 个偏振 × 15 个频率")
    lines(
        617,
        f"另用 {ao['wall_s']:.2f} 秒重建中心基态并检查 45 组全空间方程，最大残差 {max(peaks):.2e}。复用被检验的响应向量。",
        "独立核对的是库仑、交换作用及残差。第 30–33 页的屏蔽、核响应和多模谱另算，不计入本页四轮用时。",
    )
    takeaway(
        689,
        "数值复核通过，十倍加速与受控计时均未通过",
        "本轮只重用本次计算生成的场。结论限于参考膜的五点计算，未切换默认路径。",
    )
    finish(
        34,
        REUSE,
        ("独立复核", NOW + "branch_physics/ce_reuse_ao.json"),
        OVERLAP,
        ("全谱重建", NOW + "spectra_atlas/README.md"),
    )


def paired_emission(d):
    ka = d["pairs"]["ka"]
    m = ka["comparison"]
    begin(
        35,
        "Kα   /   独立代码",
        "逐孔磁响应改善线位，Hg 劈裂仍偏大",
        "NIST Direct 同一批 12 元素、24 条分辨线。先固定模型再重算全部线位，未按元素选择最优方案。",
    )
    sub(165, "总误差与两类误差来源", "单位 eV   /   线位、重心和劈裂均列 MAE")
    table(
        181,
        [157, 83, 90, 95, 90],
        ["方法", "线位", "重心", "劈裂", "最大误差"],
        [
            [
                label,
                *[
                    f"{m[key][col]:.4f}"
                    for col in ("mae_eV", "centroid_mae_eV", "split_mae_eV", "max_eV")
                ],
            ]
            for key, label in [
                ("C+B", "原 C+B"),
                ("paired", "逐孔静态磁响应"),
                ("theory", "NIST Theory"),
                ("fac", "FAC 单组态"),
            ]
        ],
        h=22,
        em=(1,),
    )
    lines(
        315,
        f"新方案的平均有符号偏差 {ka['signed_mean']:+.4f} eV，RMSE {ka['rmse']:.4f} eV。逐线误差小于 NIST Theory 的有 {ka['wins']} 条。",
        f"FAC 1.1.5 用 K 孔场与分组平均能修正。3200 到 4800 点最大变化 {ka['fac_drift']:.4f} eV。各码核模型和关联空间不同。",
    )
    sub(372, "双线偏差的变化", "ΔE = 理论 − 实测   /   eV")
    rows = []
    old = d["lines"]["ka"]["atomx"]["signed"]
    for el in ("Ca", "Ba", "Yb", "Hg"):
        i = ka["ids"].index(f"nist-{el.lower()}-kl2")
        a, b = ka["paired"][i : i + 2]
        x, y = old[i : i + 2]
        rows.append(
            [
                el,
                *[f"{v:+.4f}" for v in (a, b, (x + 2 * y) / 3, (a + 2 * b) / 3, b - a)],
            ]
        )
    table(
        388,
        [66, 84, 84, 96, 96, 89],
        ["元素", "新 KL₂", "新 KL₃", "旧重心", "新重心", "新劈裂"],
        rows,
        h=22,
        em=(4,),
    )
    q = ka["shifts"]
    dc = q["dc"]["centroid"] + q["breit"]["centroid"]
    rad = sum(q[k]["centroid"] for k in ("shabaev", "vp", "wk"))
    lines(
        523,
        f"Hg 重心的变化来自静态轨道和磁项 {dc:+.3f} eV、一阶辐射模型重评 {rad:+.3f} eV。有限频率项不足 0.002 eV。",
        "同一空穴能中扣除已计的静态部分。中性极点保持原传播子，强场两电子辐射顶角与材料效应仍缺失。",
        "最大误差在 Ca KL₃。另按相同 M 孔作差，Yb 与 Hg 的 8 个通道检查中有 3 个与 K 双线劈裂不相容。",
    )
    lo, hi = ka["spread"]
    sub(602, "计算范围与实验不确定度", "同一组线的回顾性重算")
    lines(
        626,
        f"四核重算 12 个中性基态、36 个孔态共 {ka['wall_s']:.2f} 秒。FAC 单核两档合计 {ka['fac_wall_s']:.2f} 秒，不能直接计算加速比。",
        "允许每条实验线在各自标注误差内独立移动，比较两个预测对同一移动后实测值的偏差。",
    )
    takeaway(
        688,
        "实验中心值上平均差更小，排名对实验不确定度敏感",
        f"新方案减 NIST Theory 的 MAE 差范围为 [{lo:+.4f}, {hi:+.4f}] eV，跨过零。此范围只表示敏感性。",
    )
    finish(
        35,
        NIST,
        ("磁响应与逐线账本", NOW + "nist_causal/hg_pair.md"),
        ("FAC 输入与核验", NOW + "spectra_atlas/fac_pair.md"),
    )


def paired_windows(d):
    begin(
        36,
        "Cu 和 Si   /   同条件复核",
        "铜箔的中段振幅与硅的采样窗口",
        "保留原始能轴和带符号信号。铜箔使用相同卫星核，硅的两种理论分别在两份实测表的原始波长上评分。",
    )
    cu = d["pairs"]["cu"]
    sub(164, "Cu K   /   293 K 全窗差额主要来自 5–7 Å⁻¹", "ΔR 为 atomx 减同核 FEFF10")
    rows = []
    for label, key in [
        ("[3,5)", "low"),
        ("[5,7)", "mid5"),
        ("[7,9]", "high"),
        ("[3,9]", "full"),
    ]:
        v = cu[key]
        rows.append(
            [
                label,
                f"{v['atomx']:.5f}",
                f"{v['feff']:.5f}",
                f"{v['share']:.2%}",
                f"{v['share'] * v['gap']:+.5f}",
            ]
        )
    table(
        181,
        [100, 91, 109, 106, 109],
        ["k / Å⁻¹", "atomx R", "同核 R", "实测平方占比", "贡献全窗 ΔR"],
        rows,
        h=22,
        em=(4,),
    )
    mid, full = cu["mid5"], cu["full"]
    a, b = mid["norm_ratios"]
    lines(
        316,
        f"5–7 Å⁻¹ 段，预测与实测的范数比为 {a:.3f} 和 {b:.3f}。方向项有利于 atomx，但不足以抵消振幅不足。",
        f"只改 k < 3 的输入，允许每点在两码差的幅度内任意增减。全窗 R 的宽松下界 {full['box_floor']:.5f} 仍高于同核值。",
        "结论限于这个变动范围。对 100 K 全窗不能排除逆转。统一减弱卫星又会损害 APS 92 的高波数段。",
    )
    si = d["pairs"]["si"]
    sub(398, "Si   /   12³ 网格，ε₂ 的排名随取样改变", "R 和 MAE 均越低越好")
    rows = []
    for label, item in [
        ("Aspnes 全表 · 46", d["losses"]["si"]),
        ("Jellison 全表 · 186", si["runs"]["12"]),
        ("Aspnes 共同点 · 38", si["common"]["aspnes"]["12"]),
        ("Jellison 共同点 · 38", si["common"]["jellison"]["12"]),
    ]:
        x, y = [
            item[k]["imag"] if "imag" not in item else item["imag"][k]
            for k in ("atomx", "exciting")
        ]
        rows.append(
            [
                label,
                f"{x['R']:.5f}",
                f"{y['R']:.5f}",
                f"{x['MAE']:.3f}",
                f"{y['MAE']:.3f}",
            ]
        )
    table(
        416,
        [142, 81, 86, 101, 105],
        ["实验与点数", "atomx R", "exciting R", "atomx MAE", "exciting MAE"],
        rows,
        h=23,
        em=(1, 2),
        size=9,
    )
    lines(
        560,
        "新增 Jellison 的室温 n 型 (100) 硅。实验 ε 由 (n + ik)² 得到。主检验使用 186 行，1.476 至 5.298 eV。",
        "附加检验在共同波段保留原 Aspnes 波长，将 Jellison 的 n、k 分别插值后再平方。它与原表共用观测。",
        "采用归档的 ABACUS 跃迁和 exciting 输出。计算未显式考虑掺杂、表面和晶向差异，两套理论均未重跑基态。",
        "两细网格上实部与虚部的 R 和 MAE 必须同时领先。8³ 到 12³ 的变化还未通过 5% 的网格检查。",
    )
    takeaway(
        688,
        "全表与共同网格并列，避免按有利窗口选结果",
        "只改变采样和覆盖区间就足以改变 ε₂ 的 R 排名。在本页列出的四种口径下，exciting 的 ε₂ MAE 都更小。",
    )
    finish(
        36,
        ("Kuzmin", DOI + "10.5281/zenodo.15127434"),
        ("Cu 分解", NOW + "spectra_atlas/cu_pair.md"),
        ("Jellison 1992", DOI + "10.1016/0925-3467(92)90015-F"),
        ("Si 原表与 CC0 转录", NOW + "spectra_atlas/si_pair.md"),
    )


def paired_thermal(d):
    begin(
        37,
        "Ce:YAG   /   振电耦合",
        "第二带权重增加，双带间距仍有偏差",
        "从 CeO₁₆ 两个局域模式的态间力差推算耦合比例。两支模型共享独立的最低带声子输入，未按实验校准。",
    )
    results = d["pairs"]["ce"]
    x, y, base = d["cover"]["ce"]["film"]["series"]
    a, b = results["shared"], results["transfer"]
    graph(
        185,
        119,
        [x, y, b["profile"], base],
        [300, 350, 400, 450, 500, 550],
        [-0.1, 0.2, 0.5, 0.8, 1.1],
        ["Gorbenko 等", "力比模型", "共享浴"],
        "波长 / nm",
        "参考膜   ·   10 μm 情景   /   峰高归一吸光度",
    )
    area = d["cover"]["ce"]["film"]["areas"][0]
    lines(
        362,
        f"显示窗内 36 点的相关系数 {a['r']:.4f} → {b['r']:.4f}。全部 56 点的带面积比 {a['area']:.4f} → {b['area']:.4f}，实验 {area:.4f}。",
        "连续边带峰仍低估第一带。实际缺陷分布与第二带独立声子输入未知。以下各行使用各自样品的实验峰位。",
    )
    rows = []
    for label, k in [("参考膜", "film"), ("EFG", "paterek")]:
        t = b["bands"][k]
        rows.append(
            [
                label,
                *[f"{v:+.3%}" for v in t["relative"]],
                f"{a['bands'][k]['spacing']:+.2f}",
                f"{t['spacing']:+.2f}",
            ]
        )
    table(
        396,
        [91, 89, 86, 122, 127],
        ["新峰位误差", "第一带", "第二带", "旧间距差 / cm⁻¹", "新间距差 / cm⁻¹"],
        rows,
        h=22,
    )
    sub(
        491,
        "陶瓷   /   123 K 的吸收与 473 K 的变化",
        "绝对值仅列模型   ·   比值与实验对照",
    )
    ratios = d["cover"]["ce"]["thermal"]["measured"]
    rows = [
        [
            label,
            *[f"{v:.4f}" for v in model["cold"]],
            f"{model['ratios'][0]:.4f}",
            f"{model['ratios'][2]:.4f}",
        ]
        for label, model in [("共享浴", a), ("力比模型", b)]
    ]
    rows.append(["实验", "—", "—", f"{ratios[0]:.4f}", f"{ratios[2]:.4f}"])
    table(
        507,
        [87, 110, 110, 103, 105],
        ["数据", "340 nm / cm⁻¹", "460 nm / cm⁻¹", "冷端 340/460", "340 热 / 冷"],
        rows,
        h=21,
        em=(3,),
    )
    t = results["wall_s"]
    lines(
        618,
        f"另算 4f 两模热迹。123 K 引入相干后，第二带积分偶极权重相对对角模型改变 {results['full_change']:+.2%}，不能解释点吸收。",
        f"2142 维复数与 1071 维实数计算的两次比值为 {t[0] / t[1]:.1f} 和 {t[3] / t[2]:.1f} 倍，积分权重最大相对差 {results['relative_error']:.2e}。",
        "该加速只覆盖局域热迹。压缩保留有限精度对称性残差，计时不含基态、各几何自洽或完整点吸收。",
    )
    takeaway(
        689,
        "低温比值的改善来自 340 nm 预测值增加，但还差约七成",
        "谱形、带面积比与温度比改善，两个样品间距误差扩大。保留共享浴对照及原有逐样品 1% 要求。",
    )
    finish(
        37,
        FILM,
        EFG,
        ("陶瓷变温", NOW + "branch_physics/ce_thermal.md"),
        ("力差与热迹", NOW + "branch_physics/ce_pair.md"),
    )


def paired_ionization(d):
    begin(
        38,
        "分子 XPS   /   同基组比较",
        "释放全部收缩后，位点误差明显减小",
        "CORE65 新增组每个网格从中性基态重算 23 个芯孔。固定初始轨道投影，按分子和化学位点对应实验。",
    )
    s = d["pairs"]["xps"]
    sub(164, "九个分子与十六条独立位点线", "绝对结合能误差   /   eV")
    rows = []
    for label, m in [
        ("UKS 3 · 仅释放非氢 s", s["previous"]),
        ("UKS 3 · 全释放", s["grid"]["3"]["metrics"]),
        ("UKS 4 · 全释放", s["grid"]["4"]["metrics"]),
        ("文献 SCAN · 全释放", s["reference"]),
    ]:
        rows.append(
            [
                label,
                *[
                    f"{m[k]:.4f}"
                    for k in ("mae_eV", "molecule_mae_eV", "max_abs_eV", "pair_mae_eV")
                ],
            ]
        )
    table(
        182,
        [151, 82, 93, 91, 98],
        ["方法", "逐线 MAE", "逐分子 MAE", "最大误差", "四对差 MAE"],
        rows,
        h=23,
        em=(1,),
    )
    lines(
        320,
        "UKS 3 与 4 使用相同的 SCAN 泛函。数字指积分网格等级。只在同一网格 3 下比较释放收缩的影响。",
        "全释放比较使用 def2-TZVP、相同实验位点和真空能零。Q-Chem 文献与本次求解的相对论及定域处理不同。",
        f"网格间最大漂移 {s['drift_eV']:.5f} eV，超过 0.01 eV。每档有 {s['grid']['4']['contaminated']}/23 个孔态的 S² 偏离双重态值超过 0.05。",
    )
    sub(403, "两组样本分别验收", "首图保留已验证的 PBE0 路线")
    a, b = (d["lines"][k] for k in ("xps14", "xps16"))
    table(
        420,
        [125, 94, 102, 91, 103],
        ["逐线 MAE / eV", "PBE0", "文献 SCAN", "文献 evGW₀", "优于 SCAN"],
        [
            [
                label,
                f"{r['atomx']['mae']:.4f}",
                f"{sc:.4f}",
                f"{gw:.4f}",
                f"{wins}/{r['n']}",
            ]
            for label, r, sc, gw, wins in [
                (
                    "原 14 线",
                    a,
                    s["scan14"]["mae"],
                    a["reference"]["mae"],
                    s["scan14"]["atomx_wins"],
                ),
                ("新增 16 线", b, b["reference"]["mae"], b["evGW0"]["mae"], b["wins"]),
            ]
        ],
        h=23,
        em=(1,),
    )
    lines(
        512,
        "末列按 PBE0 的绝对误差严格小于 SCAN 的线数统计。两组使用各自原有的基组约定，未合并打分。",
    )
    sub(559, "复用同一几何上的八重对称库仑积分", "N₂ 基态和两处独立芯孔   /   单核")
    t = s["timing"]
    lines(
        584,
        f"重算、共享、共享、重算四次墙钟依次为 {', '.join(f'{x:.3f}' for x in t['wall_s'])} 秒。每次均从几何开始。",
        f"两次配对比值为 {t['speedups'][0]:.3f} 和 {t['speedups'][1]:.3f}。并行负载下收益很小，不能外推至全部分子。",
        f"九分子全释放五核计算，两格用时分别为 {s['wall_s'][0]:.2f} 和 {s['wall_s'][1]:.2f} 秒。积分格改变，二者不做提速比较。",
    )
    takeaway(
        688,
        "主计算仍落后于新增组的文献 SCAN",
        "全释放 UKS 的逐分子和最大误差更小，但逐线均值、网格和自旋检查未全通过。没有更换生产默认值。",
    )
    finish(
        38,
        ("CORE65", DOI + "10.1021/acs.jpclett.9b03423.s001"),
        ("Jana 与 Herbert", DOI + "10.1063/5.0134459"),
        ("位点与自旋", NOW + "non_xas/uks.md"),
        ("计算与计时", NOW + "spectra_atlas/xps_pair.md"),
    )


def response_panel(d):
    new = d["coupled"]
    ka = new["ka"]
    begin(
        39,
        "Kα   /   残余离子",
        "双孔场减小最坏误差，却抬高平均误差",
        "按供体角动量重建双孔阈值，出射电子感受带电残余离子的直接与交换场。每列均使用相同 24 条实测线。",
    )
    sub(162, "主表仍采用逐孔磁响应", "对 NIST Direct 的绝对误差   /   eV")
    rows = []
    for key, label in [
        ("free", "逐孔磁响应"),
        ("threshold", "加双孔阈值"),
        ("direct", "阈值与直接场"),
        ("ion", "再加非局域交换"),
        ("theory", "NIST Theory"),
    ]:
        v = ka["summary"][key]
        rows.append(
            [
                label,
                *[
                    f"{v[t]:.4f}"
                    for t in ("mae_eV", "max_eV", "centroid_mae_eV", "split_mae_eV")
                ],
            ]
        )
    table(
        177,
        [152, 94, 86, 95, 88],
        ["方案", "线位 MAE", "最大偏差", "重心 MAE", "劈裂 MAE"],
        rows,
        23,
        em=(1,),
    )
    sub(354, "哪些能级发生了偏移", "重心按 1∶2 加权，劈裂取 KL₃ 减 KL₂   /   eV")
    rows = []
    for e in ("Ar", "Ca", "Yb", "Hg"):
        b, x = [ka["errors_eV"][m][e] for m in ("free", "ion")]
        rows.append(
            [
                e,
                *[
                    f"{v:+.4f}"
                    for v in (
                        b["centroid"],
                        x["centroid"],
                        b["splitting"],
                        x["splitting"],
                    )
                ],
            ]
        )
    table(
        369,
        [73, 111, 111, 110, 110],
        ["元素", "原重心差", "新重心差", "原劈裂差", "新劈裂差"],
        rows,
        24,
        em=(2, 4),
    )
    lines(
        516,
        "Ca 重心上移 0.136 eV，主要来自闭通道。相同作用也推高了 Ar。Hg 劈裂中闭、开通道的变化",
        "分别约为 −11 和 +10 meV。净差与网格、插值误差同量级，尚不能判为可靠改善。",
        f"160 与 200 样条之间的最大线位或间隔差为 {1000 * ka['max_grid_eV']['absolute']:.2f} meV。固定供体基，尚缺不同双孔态之间的混合。",
    )
    sub(
        597,
        "实测时间分开记录",
        "Hg 单元素   /   四个单线程进程   /   峰值负载 %.2f" % new["hg"]["peak_load"],
    )
    h = new["hg"]
    lines(
        621,
        f"双网格五组对照共 {new['ka_wall']:.2f} s，含 24 个中性场，复用逐孔和双虚态结果。负载偏高，仅记用时。",
        "Hg 另计含基态和三个孔态的墙钟。原序、并行、并行、原序依次为 "
        + "、".join(f"{v:.2f}" for v in h["wall"])
        + " s。",
        f"两对加速为 {h['speed'][0]:.2f} 和 {h['speed'][1]:.2f} 倍，极点及端点逐项相同。两种算法的总 CPU 时间相近。",
    )
    takeaway(
        687,
        "最坏线由 Ca KL₃ 转为 Hg KL₂",
        f"新方案在 {ka['wins']['theory']}/24 条线上比 NIST Theory 更接近实测，原方案为 16/24。保留两个完整版本。",
    )
    finish(
        39,
        NIST,
        ("双孔能量账本", NOW + "nist_causal/ka_response.md"),
        ("Hg 并行复算", NOW + "nist_causal/ka_fast.md"),
    )


def copper_panel(d):
    a = d["coupled"]
    begin(
        40,
        "Cu K   /   振幅约束",
        "中段所需的增幅会损害高波数精度",
        "同一套卫星核、能零和带符号的 k²χ。利用实测约束检验统一放大或统一减弱阻尼，两种改动均未用于预测。",
    )
    sub(163, "293 K 的全窗差距来自哪里", "R 越低越好   /   ΔR 为 atomx 减同核 FEFF10")
    rows = []
    for k, label in (
        ("low", "3 至 5"),
        ("mid5", "5 至 7"),
        ("high", "7 至 9"),
        ("full", "全窗 3 至 9"),
    ):
        v = d["pairs"]["cu"][k]
        rows.append(
            [
                label,
                f"{v['atomx']:.5f}",
                f"{v['feff']:.5f}",
                f"{v['share']:.1%}",
                f"{v['gap'] * v['share']:+.5f}",
            ]
        )
    table(
        179,
        [107, 89, 109, 109, 101],
        ["区间 / Å⁻¹", "atomx R", "同核 FEFF10", "实测平方占比", "对全窗贡献"],
        rows,
        24,
        em=(4,),
    )
    lines(
        324,
        "5–7 Å⁻¹ 的贡献超过全窗净差。7–9 Å⁻¹ 贡献为负，抵消了一部分差距。分段只在最后一段包含右端点。",
    )
    sub(367, "17 项共同满足的边界", "共同增益 g   /   有效方差减少量 d 以 10⁻³ Å² 计")
    rows = []
    for k, label in [
        ("full_high", "全窗和高段追平外码"),
        ("all", "再要求中段追平"),
        ("preserve", "再保住原高段精度"),
    ]:
        v = a["cu"][k]
        row = [label]
        for field, m in [("gain", 1), ("d", 1000)]:
            row.extend(f"{v[field][bound] * m:.4f}" for bound in ("minimum", "maximum"))
        rows.append(row + ["有" if v["d"]["feasible"] else "无"])
    table(
        384,
        [147, 70, 70, 82, 82, 64],
        ["条件", "g 下界", "g 上界", "d 下界", "d 上界", "交集"],
        rows,
        25,
        em=(5,),
    )
    lines(
        512,
        "先分别检验 z → g z 与 z → exp(2 k² d) z。室温中段给出下界，APS 92 导数峰能零的高段给出上界。",
        "若两种增强同时使用，g ≥ 1、d ≥ 0 时仍只有原谱能保住该高段。多个能零和温差不计作独立样品。",
    )
    sub(586, "晶格模型给出的变化方向", "110 最近邻纵向方差   /   293 K")
    r = a["msrd"]["293"]
    lines(
        613,
        f"Debye、两壳与六壳力常数模型分别为 {r['debye'] * 1000:.3f}、{r['lattice'] * 1000:.3f}、{r['six_shells'] * 1000:.3f} × 10⁻³ Å²。后两者均增大热方差。",
        "最近邻方差只作方向核对。整谱包含不同路径和回采动量，各自受声子协方差及电子损失影响。",
    )
    takeaway(
        687,
        "全窗对原生 FEFF10 占优，对同核 FEFF10 仍只有 8/17 项占优",
        "保持现有高波数结果，需要检验动量或路径依赖的干涉。上述边界仅用于排查机制，不作为校准参数。",
    )
    finish(
        40,
        ("原始测量", DOI + "10.5281/zenodo.15127434"),
        ("归因和扫描身份", NOW + "spectra_atlas/cu_pair.md"),
        ("边界与方差", NOW + "spectra_atlas/cu_bound.md"),
        ("晶格全阶核对", NOW + "spectra_tier2/lattice_full/README.md"),
    )


def modes_panel(d):
    v = d["coupled"]["ce"]
    begin(
        41,
        "Ce:YAG   /   变温吸收",
        "偶极导数只能解释低温缺口的一小部分",
        "从共同声子浴分出短、长键两个局域模式，加入位移引起的偶极变化与振动重叠之间的干涉。",
    )
    sub(162, "陶瓷 123 K 与 473 K", "340 和 460 nm 依次列出   /   实验仅提供比值")
    rows = [["陶瓷实测", "—", "—", "0.33933", "1.502", "0.616"]]
    for name, label in [
        ("condon", "固定偶极"),
        ("bare", "裸导数"),
        ("static", "静态屏蔽"),
        ("dynamic", "动态屏蔽"),
    ]:
        r = v[name]
        rows.append(
            [
                label,
                *[f"{x:.4f}" for x in r["cold"]],
                f"{r['ratios'][0]:.5f}",
                *[f"{x:.3f}" for x in r["ratios"][2:]],
            ]
        )
    table(
        179,
        [104, 79, 79, 83, 85, 85],
        ["方法", "冷 340", "冷 460", "冷端比", "340 热/冷", "460 热/冷"],
        rows,
        23,
        em=(3,),
    )
    inc = v["dynamic"]["oscillator"] / v["condon"]["oscillator"] - 1
    lines(
        345,
        f"前两数为预测吸收系数，单位 cm⁻¹。动态屏蔽导数使冷端第二带积分振子强度提高 {inc:.2%}。",
        "第二个 4f 双重态向第二带的 340 nm 贡献由冷端 0.095 升至热端 2.953 cm⁻¹，预测温变仍过强。",
    )
    sub(412, "膜和 EFG 需分别通过 1% 门槛", "连续边带峰   /   295 K")
    rows = []
    for name, label in (("film", "参考膜"), ("paterek", "EFG")):
        r = v["dynamic"]["bands"][name]
        rows.append(
            [label, *[f"{e:.3%}" for e in r["relative"]], f"{r['spacing']:+.2f}"]
        )
    table(
        427,
        [140, 109, 109, 157],
        ["样品", "第一带偏差", "第二带偏差", "间距偏差 / cm⁻¹"],
        rows,
        24,
        em=(1,),
    )
    lines(
        529,
        f"10 μm 薄膜情景下面积比 {v['dynamic']['area']:.5f}，实测 0.18340。两样品第一带峰差仅 6.87 cm⁻¹，实测约 412。",
        "EFG 的位移导数由膜迁移。各样品的中心能量和偶极分别计算，仍缺 EFG 独立的位移轨道。",
    )
    sub(598, "显式逐项求和与配对求和", "473 K   /   14 支跃迁   /   仅光学响应")
    times = d["coupled"]["ce_wall"]
    lines(
        623,
        "显式、配对、配对、显式的耗时依次为 "
        + "、".join(f"{v:.5f}" for v in times)
        + " 秒。",
        f"复响应相对差 1.59 × 10⁻¹⁵。加速 {times[0] / times[1]:.2f} 与 {times[3] / times[2]:.2f} 倍，仅计已知电子态后的光学响应。",
    )
    takeaway(
        687,
        "第二带的积分和固定波长吸收需要分开验收",
        "室温膜面积比接近实验，低温陶瓷吸收比仍仅达到实测约 29%。样品、光路与观测量不能互换。",
    )
    finish(
        41,
        ("双模与变温原件", NOW + "branch_physics/ce_modes2.md"),
        ("EFG", DOI + "10.1016/j.jlumin.2019.05.056"),
        ("薄膜实验", DOI + "10.3390/ma16051869"),
    )


def iron_panel(d):
    new = d["coupled"]
    fe = new["fe"]
    exp = new["fe_exp"]
    begin(
        42,
        "Fe XVII   /   新增实测",
        "八条线位与振子强度给出不同判断",
        "电子束离子阱中的 Fe¹⁶⁺。吸收跃迁从同一基态出发，逐线对照 Shah 等表 1。未平移或替换光子频率。",
    )
    sub(162, "理论减实验", "长度规范 E1   /   n ≤ 5 单激发   /   单位 eV")
    rows = []
    for i, label in enumerate(exp["ids"]):
        rows.append(
            [
                label,
                f"{exp['exp_eV'][i]:.3f}({exp['unc_meV'][i]})",
                *[
                    f"{fe[k]['signed'][i]:+.3f}"
                    for k in ("bq5", "facfixed5", "facfr5", "mbpt")
                ],
            ]
        )
    table(
        178,
        [53, 108, 71, 93, 95, 95],
        ["线", "实验", "atomx", "FAC 冻结", "FAC 弛豫", "FAC-MBPT"],
        rows,
        22,
        em=(2,),
    )
    table(
        379,
        [161, 71, 93, 95, 95],
        [
            "八线 MAE",
            *[f"{fe[k]['mae']:.3f}" for k in ("bq5", "facfixed5", "facfr5", "mbpt")],
        ],
        [],
        h=22,
    )
    lines(
        426,
        "括号是实验不确定度。FAC 前两列为本地有限波长计算，最后一列来自原论文。关闭组态弛豫后与",
        "atomx 的排名改变。论文大规模 CI 只报 n=3 六线，其 MAE 为 0.0125 eV。",
    )
    sub(
        488,
        "振子强度比 f(3C) / f(3D)",
        "Kühn 等实验 3.51 ± 0.02 ± 0.07，同文理论 3.55(2)",
    )
    table(
        504,
        [164, 91, 82, 83, 95],
        ["atomx 单激发", "八线 MAE", "长度比", "速度比", "含基态 / s"],
        [
            [
                label,
                f"{fe[k]['mae']:.3f}",
                f"{fe[k]['ratio']:.4f}",
                f"{fe[k]['velocity_ratio']:.4f}",
                f"{fe[k]['wall']:.2f}",
            ]
            for k, label in [
                ("dc4", "n ≤ 4  DC"),
                ("bq4", "n ≤ 4  DCB + 模型 QED"),
                ("bq5", "n ≤ 5  DCB + 模型 QED"),
            ]
        ],
        23,
        em=(2,),
    )
    speed = new["fe_speed"]
    wall = new["fe_wall"]
    lines(
        619,
        "两线速度与长度速率比均约 0.935，公共偏差在比值中抵消。高角动量自能使用近似。上表负载偏高。",
        "单核另测 n ≤ 4 含基态全程，先算所有能级对与直接求基态吸收交替计时，顺序为 A、B、B、A。",
        "依次为 "
        + "、".join(f"{v:.2f}" for v in wall)
        + f" s，提速 {speed[0]:.2f} 和 {speed[1]:.2f} 倍。基态吸收的全部有符号振幅相同。",
    )
    takeaway(
        687,
        "单激发空间扩至 n = 5 后，强度比仍偏高",
        "现有单激发模型的 3C/3D 随空间增大偏离实验。下一步应在共同轨道上比较能级混合与光学矩阵元。",
    )
    finish(
        42,
        ("Shah 等 · 2024 · CC BY 4.0", DOI + "10.3847/1538-4357/ad454b"),
        ("Kühn 等 · 2022", DOI + "10.1103/PhysRevLett.129.245001"),
        ("原生表与复核", NOW + "spectra_atlas/reference_set.md"),
    )


def propagation_pages(d):
    updates = d["propagate"]
    k = updates["ka"]
    begin(
        43,
        "Kα   /   非对角双孔耦合",
        "靶态混合缩小 Hg 劈裂偏差，重心仍偏低",
        "12 元素、24 条 NIST Direct 实验线。K、L₂、L₃ 使用同一套中间态，按理论减实验逐线比较。",
    )
    sub(163, "双孔靶与出射电子场", "前三列为绝对误差统计   /   eV")
    table(
        179,
        [143, 79, 85, 99, 109],
        ["模型", "线位 MAE", "最大偏差", "重心 MAE", "Hg 劈裂差"],
        [
            [
                name,
                *[
                    f"{k['summary'][a][m]:.4f}"
                    for m in ("mae_eV", "max_eV", "centroid_mae_eV")
                ],
                f"{k['errors_eV'][a]['Hg']['splitting']:+.4f}",
            ]
            for name, a in (
                ("逐孔磁响应 · 主表", "free"),
                ("中性场 · 对角阈值", "threshold"),
                ("中性场 · 完整靶", "ladder"),
                ("带电场 · 对角靶", "ion"),
                ("带电场 · 本征靶", "channel"),
                ("NIST Theory", "theory"),
            )
        ],
        24,
        em=(1,),
    )
    lines(
        375,
        "在每个角动量与宇称块中，连同零源坐标一起对角化反对称双孔矩阵。阈值和带符号源同时旋转。",
        "带电场按靶本征态的孔占据构造，直接项和非局域交换均保留。不同靶之间的出射场非对角项仍缺失。",
    )
    sub(439, "带电场本征靶的有符号残差", "单位 eV   /   重心按 1 比 2 加权")
    table(
        455,
        [105, 103, 103, 103, 101],
        ["元素", "KL₂", "KL₃", "重心", "劈裂"],
        [
            [
                name,
                *[
                    f"{k['errors_eV']['channel'][name][m]:+.5f}"
                    for m in ("KL2", "KL3", "centroid", "splitting")
                ],
            ]
            for name in ("Ca", "Ba", "Yb", "Hg")
        ],
        23,
        em=(4,),
    )
    lines(
        596,
        "相对逐对带电场，20 条线更准。Hg 的 KL₂ 绝对误差却增加约 4 meV。与逐孔主表相比仅 7 条更准。",
        "径向网格由 160 扩至 200，线位、重心和劈裂最大变动约 1.61 meV。该数值只衡量网格敏感性。",
        f"每个网格 20,686 个通道共享 15,718 次分解。两网格用时 {updates['ka_wall']:.2f} s，复用既有逐孔和双虚态账目。",
    )
    takeaway(
        687,
        "保留逐孔磁响应作为首页主结果",
        "本征靶的平均误差小于 NIST Theory，但最大误差更大。三项判据尚未同时满足。",
    )
    finish(
        43,
        ("双孔靶与原始误差", NOW + "nist_causal/ka_mix.md"),
        ("逐孔磁响应", NOW + "nist_causal/hg_pair.md"),
        (
            "NIST Direct",
            "https://physics.nist.gov/PhysRefData/XrayTrans/Html/experimental.html",
        ),
    )

    fe = updates["fe"]
    m = fe["d4"]
    exp = d["coupled"]["fe_exp"]
    begin(
        44,
        "Fe XVII   /   关联与光学算符",
        "双激发将八线平均误差降低 57%",
        "共同 n ≤ 4 径向轨道，冻结 1s。基态与上态一并扩展，光子频率由两态能量差给出。",
    )
    sub(163, "理论减实验", "Shah 等表 1   /   单位 eV   /   冻结 FAC 为本地重算")
    table(
        179,
        [58, 88, 85, 90, 99, 95],
        ["谱线", "实测", "单激发", "含双激发", "FAC 同空间", "FAC-MBPT"],
        [
            [
                name,
                f"{exp['exp_eV'][i]:.3f}",
                *[
                    f"{q['signed'][i]:+.3f}"
                    for q in (fe["s"], m, fe["facd4"], d["coupled"]["fe"]["mbpt"])
                ],
            ]
            for i, name in enumerate(exp["ids"])
        ]
        + [
            [
                "MAE",
                "",
                *[
                    f"{q['mae']:.3f}"
                    for q in (fe["s"], m, fe["facd4"], d["coupled"]["fe"]["mbpt"])
                ],
            ]
        ],
        22,
        em=(3,),
    )
    lines(
        424,
        f"基态降低 {abs(m['ground_shift']):.3f} eV。3A、3B 仍贡献八线绝对误差之和的 {sum(m['signed'][4:6]) / (8 * m['mae']):.1%}。FAC-MBPT 取文献表值。",
        "增加两个 n = 4 电子的组态后，4D 和 4C 改善，其余六线退化。上态的关联空间仍需平衡。",
    )
    sub(485, "有限波长 E1 的四个相干分块", "3C/3D 实测 3.51   /   同文理论 3.55")
    table(
        501,
        [140, 95, 93, 94, 93],
        ["两态空间", "仅 PP", "长度规范", "速度规范", "FAC 长度"],
        [
            [
                name,
                f"{fe[a]['bare_ratio']:.5f}",
                f"{fe[a]['ratio']:.5f}",
                f"{fe[a]['velocity_ratio']:.5f}",
                f"{fe['fac' + a]['ratio']:.5f}",
            ]
            for name, a in (
                ("单激发", "s"),
                ("加 3² 与 3¹4¹", "d34"),
                ("再加 4²", "d4"),
            )
        ],
        23,
        em=(2,),
    )
    lines(
        616,
        "P 含基态组态和单激发，Q 含双激发。对 PP、PQ、QP、QQ 先加振幅再平方。磁量子数表象独立复核。",
        "相对仅保留 PP 的同一组本征矢，3C 和 3D 的强度各降约 1.8%，相除后大体抵消。",
        "两规范的强度比虽接近，单线速率仍相差约 2.5%。两码组态范围相同，中心场与辐射实现不同。",
    )
    takeaway(
        687,
        "3C/3D 的改善主要来自态混合，实验偏差仍有约 7.4%",
        "当前未覆盖三激发、1s 关联和更高径向轨道。能量和强度均未达到文献精度。",
    )
    finish(
        44,
        ("Shah 等 · CC BY 4.0", DOI + "10.3847/1538-4357/ad454b"),
        ("Kühn 等", DOI + "10.1103/PhysRevLett.129.245001"),
        ("能级与相干分块", NOW + "spectra_atlas/fe_double.md"),
    )

    cu = updates["cu"]
    begin(
        45,
        "Cu K 边   /   损失与路径",
        "低动量损失在两个实验窗口的作用相反",
        "沿用原有 17 项观测与有符号振荡。对每组内禀事件率的对数求导，保持实验、传播与温度不变。",
    )
    sub(163, "增加各动量组损失时，残差 R 如何变化", "正值使 R 上升   /   波数单位 Å⁻¹")
    cases = [
        ("293 K  全窗", "293", "full"),
        ("293 K  3–5", "293", "low"),
        ("293 K  5–7", "293", "mid5"),
        ("293 K  7–9", "293", "high"),
        ("APS #92  7–9", "aps92_derivative", "high"),
        ("NSLS #91  7–9", "nsls91_derivative", "high"),
    ]
    table(
        179,
        [135, 89, 110, 89, 92],
        ["样品与窗口", "q < kF", "kF 至 2kF", "q > 2kF", "合计"],
        [
            [name, *[f"{x:+.5f}" for x in (*cu[a][b]["by_q"], cu[a][b]["total"])]]
            for name, a, b in cases
        ],
        24,
        em=(1,),
    )
    lines(
        371,
        "在每个极点、每个能量箱内拆分动量。复合泊松卷积对阈值以上的可用概率归一，分母也参与求导。",
        "导数与直接微扰后重算的最大差小于 7.42 × 10⁻¹¹。两条 XASLIB 箔谱采用导数零点。",
    )
    sub(435, "同一导数按返回路径重新分解", "每一列都与完整残差做内积")
    table(
        451,
        [135, 91, 97, 97, 95],
        ["样品与窗口", "最近邻", "其余八壳", "高阶等余项", "低 k 节点"],
        [[name, *[f"{x:+.5f}" for x in cu[a][b]["paths"]]] for name, a, b in cases[2:]],
        23,
        em=(1,),
    )
    lines(
        592,
        f"293 K 中段的低动量与最近邻两列共有 {updates['intersection']:+.5f}，不能把两者相加。分解保留各路径间干涉。",
        "按输入样条节点分离 176 条往返路径。低于 3 Å⁻¹ 的节点完整保留。损失映射作用后再乘 k²。",
        f"离线重放用时 {updates['cu_wall']:.2f} s，含电子输入读取、返回路径与差分，不含电子结构和全阶传播求解。",
    )
    takeaway(
        687,
        "293 K 全窗 R 仍为 0.0824，附加同一损失核的 FEFF10 为 0.0642",
        "导数用于定位误差。没有据此拟合强度，路径依赖外禀自能与内外禀干涉仍待求解。",
    )
    finish(
        45,
        ("动量与路径分项", NOW + "spectra_atlas/cu_path.md"),
        ("同核协议", NOW + "spectra_atlas/cu_pair.md"),
        ("Kuzmin · CC BY 4.0", DOI + "10.5281/zenodo.15127434"),
    )

    ce = updates["ce"]
    samples = ce["samples"]
    film = samples["film"]
    efg = samples["paterek"]
    cases = [
        ("薄膜", film),
        ("EFG", efg),
        ("EFG + 反位 A", ce["defects"]["antisite_a"]),
        ("EFG + 反位 B", ce["defects"]["antisite_b"]),
    ]
    begin(
        46,
        "Ce:YAG   /   独立位移与缺陷",
        "两种样品的第一带只分开约 7 cm⁻¹",
        "两种样品各自计算两个方向的一阶导数、对角曲率与四角混合曲率。缺陷只作冻结结构对照。",
    )
    sub(163, "295 K 双带峰位与相对实验的误差", "峰位、间距误差单位 cm⁻¹")
    rows = []
    for label, case in cases:
        s = case["independent"]["scores"]["screened"]
        rows.append(
            [
                label,
                *[f"{v:.1f}" for v in s["peaks_cm1"]],
                *[f"{v:+.3%}" for v in s["relative"]],
                f"{s['spacing_error_cm1']:+.1f}",
            ]
        )
    table(
        179,
        [110, 84, 84, 77, 77, 83],
        ["样品", "第一带", "第二带", "第一带差", "第二带差", "间距差"],
        rows,
        25,
        em=(3,),
    )
    obs = efg["observed_cm1"][0] - film["observed_cm1"][0]
    lines(
        331,
        f"第一带实测相差 {obs:.2f} cm⁻¹。独立位移计算的双模梯度相对变化为 {ce['gradient_relative_change']:.3%}，第二带偏差较小。",
        "由中心、四个轴向点和四个角点重建 EFG 响应。中心诱导偶极随态旋转，未重算每个位移的动态屏蔽。",
        "两组 Y 与 Al 反位仅在投影空间改变离子势，沿用母体曲率。缺陷几何和浓度未经样品测定。",
    )
    sub(
        401,
        "变温吸收比   /   340 nm 与 460 nm",
        "独立陶瓷实验   ·   不用于拟合反位占比",
    )
    t = ce["thermal"]
    table(
        417,
        [165, 108, 113, 129],
        ["响应来源", "123 K", "473 K", "低温值 / 实测"],
        [
            [
                name,
                *[f"{t[a]['ratio'][i]:.5f}" for i in (0, -1)],
                f"{t[a]['ratio'][0] / t['observed'][0]:.1%}",
            ]
            for name, a in (
                ("膜 · 含动态偶极导数", "complete"),
                ("膜 · 中心屏蔽", "screened"),
                ("EFG · 中心屏蔽", "paterek"),
                ("EFG + 反位 A", "antisite_a"),
                ("EFG + 反位 B", "antisite_b"),
            )
        ]
        + [["陶瓷实测", *[f"{x:.5f}" for x in t["observed"]], "100%"]],
        22,
        em=(1,),
    )
    times = ce["clock"]["wall_s"]
    lines(
        597,
        "变温陶瓷与室温双带来自不同样品。两组反位均提高了低温比值，仍不足实测的三分之一。",
        f"EFG 17 个含基态电子结构任务分别耗时 {min(times):.1f} 至 {max(times):.1f} s。并发负载超过上限，不推算整链提速。",
        "步长翻倍后 EFG 能隙斜率变动 0.012%，绝对曲率矩阵变动 9.13%，混合项变号。曲率尚未收敛。",
    )
    takeaway(
        687,
        "逐样品双带 1% 目标尚未通过",
        "优先区分缺陷弛豫和位移屏蔽的贡献。需要样品的实测局域结构与相同位移上的动态响应。",
    )
    finish(
        46,
        ("位移与反位", NOW + "branch_physics/ce_efg.md"),
        ("参考膜与变温", NOW + "branch_physics/ce_modes2.md"),
        ("逐样品来源", NOW + "branch_physics/ce_samples.md"),
    )

    speed = updates["speed"]
    begin(
        47,
        "性能   /   含基态的实测",
        "从公共基态到 CI 和光学强度",
        "Fe XVII，同一处理器逻辑核，数学库单线程。每次启动新进程，计入导入、求解、输出和进程退出。",
    )
    sub(163, "四次交替计时", "A 为原实现，B 为轨道交换与 Gaunt 复用   /   秒")
    cases = [("89 个 CSF", speed["single"]), ("860 个 CSF", speed["double"])]
    table(
        179,
        [122, 74, 74, 74, 74, 97],
        ["规模", "A₁", "B₁", "B₂", "A₂", "合计比值"],
        [
            [
                name,
                *[f"{v:.2f}" for v in q["wall"]],
                f"{q['ratios'][2]:.2f} 倍" if q["controlled"] else "负载超限",
            ]
            for name, q in cases
        ],
        27,
        em=(5,),
    )
    lines(
        286,
        "两种规模都从同一 n ≤ 4 轨道清单出发。小空间计算全部基态吸收，大空间另含双激发与磁张量核验。",
        "A、B 都只求本项所需的跃迁。沿用编译与文件系统缓存，首轮预热的高负载数据另列，不合并。",
        "各阶段分别计时。合计比值按两次 A 的总时间除以两次 B 的总时间计算，不连乘各阶段的比值。",
    )
    sub(
        361,
        "同一计算内的时间与资源",
        "阶段列为各自合计加速比   /   峰值为四次中的最大值",
    )
    table(
        377,
        [130, 69, 69, 72, 77, 98],
        ["规模", "基态 DF", "CI", "CPU", "负载峰值", "RSS / MiB"],
        [
            [
                name,
                *[
                    (f"{q[k][2]:.2f}" if q["controlled"] else "—")
                    for k in ("df", "ci", "cpu")
                ],
                f"{q['peak']:.2f}",
                f"{max(q['rss_MiB']):.1f}",
            ]
            for name, q in cases
        ],
        27,
        em=(1, 2),
    )
    lines(
        485,
        "公共冻结场可显式选择逐轨道分解交换。静态 Gaunt 项按轨道分量对复用密度和径向势，缓存限于本次 CI。",
        "逐对保留双向求积。真空极化与自能共享角系数，只跳过守恒律与占据禁止的连接。",
        "每秒采样主机负载。起止或过程采样达到 16 即排除受控加速声明，保留原始墙钟。",
    )
    sub(562, "物理等价性", "对照旧实现   /   两规范保留符号")
    a = speed["single"]
    b = speed["double"]["d4_differences"]
    lines(
        589,
        f"89 态最大本征能差 {a['states_Ha']:.2e} Ha，线位最大差 {a['max_line_difference'][0]:.2e} eV。逐根核对角动量与宇称。",
        f"860 个 CSF 的基态差 {b[0]:.2e} Ha，14 条主导跃迁最大线位差 {b[1]:.2e} eV。",
        f"长度和速度规范逐项比较四个有符号振幅块，最大差 {b[3]:.2e}。八条实验线的匹配身份不变。",
    )
    takeaway(
        687,
        "含基态分别加速 1.67 和 1.49 倍，尚未达到十倍",
        "第 42 页对比全部能级对与仅求基态吸收。本页固定吸收任务，基线不同，不能将两个数字相乘。",
    )
    finish(
        47,
        ("交替计时与环境", NOW + "spectra_atlas/fe_fast.md"),
        ("双激发求解", NOW + "spectra_atlas/fe_double.md"),
        ("原基态吸收", NOW + "spectra_atlas/reference_set.md"),
    )


def paired_residuals(y, labels, sets, ticks):
    """Separate observations along x. Use no connecting line between states."""
    start, end = 73, 544
    lo, hi = ticks[0], ticks[-1]

    def fy(v):
        return y + 116 * (hi - v) / (hi - lo)

    pitch = (end - start) / len(labels)
    x = 542
    for label, _, color in reversed(sets):
        x -= txt(x, y - 14, label, 8.6, color, True, "right")
        box(x - 12, y - 20, 6, 6, color)
        x -= 28
    for v in ticks:
        txt(66, fy(v) + 3, f"{v:g}", 8.4, GREY, align="right")
        rule(start, fy(v), end, col=GRID if v else GREY)
    for j, label in enumerate(labels):
        pos = start + pitch * (j + 0.5)
        txt(pos, y + 133, label, 8.7, INK, align="center")
        for i, (_, values, color) in enumerate(sets):
            v = values[j]
            if len(values) != len(labels) or not lo <= v <= hi:
                raise ValueError("residual outside plot")
            col = pos + 7 * (i - (len(sets) - 1) * 0.5)
            rule(col, fy(0), col, fy(v), color, 1.2)
            box(col - 2.1, fy(v) - 2.1, 4.2, 4.2, color)


def static_pages(d):
    r = d["static"]
    k = r["ka"]
    begin(
        48,
        "Kα   /   跨靶出射场",
        "跨靶出射场对 Hg 劈裂的影响不足 1 meV",
        "先检验 Hg 和 Yb，再计算其余十元素。实验取 NIST Direct，逐线偏差按理论值减去实验值。",
    )
    sub(163, "线位与精细结构误差", "同一 24 线   /   单位 eV")
    table(
        179,
        [155, 89, 90, 93, 88],
        ["模型", "线位 MAE", "最坏绝对值", "重心 MAE", "劈裂 MAE"],
        [
            [
                title,
                *[
                    f"{k['summary'][tag][key]:.5f}"
                    for key in ("mae_eV", "max_eV", "centroid_mae_eV", "split_mae_eV")
                ],
            ]
            for title, tag in (
                ("逐孔磁响应 · 主表", "free"),
                ("对角场 · 原插值", "channel"),
                ("对角场 · 线性插值", "linear"),
                ("跨靶场 · 线性插值", "cross"),
                ("NIST Theory", "theory"),
            )
        ],
        23,
        em=(1,),
    )
    lines(
        339,
        "在双孔本征靶上求复频响应。跨靶算符扣除已包含的对角场，主值和吸收项使用相同的线性插值。",
        f"与同插值对角场相比，{k['wins']['linear']}/24 条线改善。只换插值就能使 Yb 劈裂移动 −1.72 meV，大于跨靶项。",
    )
    sub(397, "逐元素的两条线位偏差", "跨靶场   /   eV")
    e = k["errors_eV"]["cross"]
    paired_residuals(
        435,
        list(e),
        [
            (tag, [v[key] for v in e.values()], col)
            for tag, key, col in (("KL₂", "KL2", RUST), ("KL₃", "KL3", TEAL))
        ],
        [-1, -0.5, 0, 0.5, 1],
    )
    lines(
        603,
        f"Hg、Yb 四线 MAE 为 {k['primary']['summary']['cross']['mae_eV']:.5f} eV，NIST 为 0.44500 eV。最坏线和劈裂误差仍较大。",
        f"跨靶项令 Hg 劈裂改变 {1000 * k['components_eV']['Hg']['field']['splitting']:+.3f} meV，仍高出实验 {e['Hg']['splitting']:.4f} eV。跨靶增量的双网格差最大为 {1000 * k['max_grid_eV']['field']:.3f} meV。",
        f"两批用时 {k['wall_s']:.1f} 秒，复用逐孔能量和双虚态。尚缺多极极化、外向边界与完整屏蔽 QED。",
    )
    takeaway(
        687,
        "平均误差较低，最坏误差仍高于 NIST 理论",
        f"跨靶场在 {k['wins']['theory']}/24 条线上更接近实验中心值。主表保留逐孔磁响应。测量不确定度仍影响比较。",
    )
    finish(
        48,
        ("带电场与主值积分", NOW + "nist_causal/ka_cross.md"),
        ("双孔本征靶", NOW + "nist_causal/ka_mix.md"),
        (
            "NIST 实验线",
            "https://physics.nist.gov/PhysRefData/XrayTrans/Html/experimental.html",
        ),
    )

    fe = r["fe"]
    begin(
        49,
        "Fe XVII   /   全电子关联",
        "开放 1s 后，八线平均偏差几乎不变",
        "用相同的 n ≤ 4 轨道清单和同一组八条实验线。每个模型独立求基态、激发态及两种规范下的 E1。",
    )
    sub(163, "由 L 壳双激发增加到 K 壳双激发", "MAE 单位 eV   /   强度比实验值为 3.51")
    table(
        179,
        [125, 73, 73, 79, 84, 81],
        ["空间", "CSF 数", "MAE", "FAC MAE", "3C/3D 长度", "速度"],
        [
            [
                label,
                str(n),
                f"{fe[tag]['mae']:.6f}",
                f"{fe['fac' + tag]['mae']:.6f}",
                f"{fe[tag]['ratio']:.5f}",
                f"{fe[tag]['velocity_ratio']:.5f}",
            ]
            for tag, label, n in (
                ("d4", "固定 K 壳", 860),
                ("kl", "加 K 与 K–L", 1323),
                ("kk", "再加 K–K", 1366),
            )
        ],
        24,
        em=(2,),
    )
    lines(
        299,
        "3B 和 3A 的上态分别下降 22.05 和 21.91 meV，基态同时下降 13.53 meV。光子能量仅下降约 8 meV。",
        "其余六条线略有退化。两套代码的 3C/3D 接近，但都高于实测。两种规范自洽不能证明实验精度。",
    )
    sub(357, "全电子单、双激发的有符号偏差", "同组态范围   /   eV")
    paired_residuals(
        395,
        ["3G", "3F", "3D", "3C", "3B", "3A", "4D", "4C"],
        [
            ("atomx", fe["kk"]["signed"], TEAL),
            ("冻结 FAC", fe["fackk"]["signed"], RUST),
        ],
        [-0.5, 0, 0.5, 1, 1.5, 2],
    )
    sub(560, "在固定 K 壳的空间中分解两码差异", "atomx 减 FAC   /   meV")
    table(
        576,
        [65, 95, 85, 90, 95, 85],
        ["跃迁", "纯库仑", "Breit 增量", "模型 QED", "减 FAC 反冲", "总差"],
        [
            [
                name,
                *[
                    f"{1000 * fe['gap'][key][i]:+.1f}"
                    for key in ("dc", "breit", "model_qed", "minus_fac_mass", "total")
                ],
            ]
            for i, name in [(4, "3B"), (5, "3A")]
        ],
        23,
        em=(1, 5),
    )
    lines(
        665,
        f"全电子计算含基态和磁张量核验用时 {fe['kk']['wall']:.2f} 秒。FAC 为 {fe['fackk']['wall']:.2f} 秒。任务范围与系统负载不同。",
    )
    takeaway(
        687,
        "纯 Dirac–Coulomb 层已经出现 0.51 至 0.76 eV 的代码差异",
        "应分别核对各自的冻结场、径向基和库仑矩阵。3B 和 3A 的模型 QED 差反而缩小了偏差。",
    )
    finish(
        49,
        ("全电子与 FAC 重算", NOW + "spectra_atlas/fe_balance.md"),
        ("Shah 等 · CC BY 4.0", DOI + "10.3847/1538-4357/ad454b"),
        ("Kühn 等", DOI + "10.1103/PhysRevLett.129.245001"),
    )

    cu = r["cu"]
    begin(
        50,
        "Cu   /   动量与路径",
        "中段改善，高动量区的退化抵消了收益",
        "原 32 个损失极点，9 壳 176 条单散射返回。以原始有符号谱为输入，按同一阈值条件计算 R。",
    )
    sub(163, "293 K 铜箔", "k 单位 Å⁻¹   /   R 越小越好")

    def cells(label, w, n):
        a = cu["scores"][w][n]
        return [label, *[f"{a[k]:.5f}" for k in ("atomx", "turn", "line", "feff")]]

    header = ["观测", "原点孔", "转折点", "沿程均值", "FEFF10 原点孔"]
    widths = [131, 94, 94, 94, 102]
    table(
        179,
        widths,
        header,
        [
            cells(label, w, "293")
            for w, label in (
                ("full", "全窗 3–9"),
                ("middle", "中段 3–7"),
                ("mid5", "其中 5–7"),
                ("high", "高段 7–9"),
            )
        ],
        24,
        em=(2, 3),
    )
    lines(
        324,
        "相反点电荷的平面波振幅先相减，再取模平方并对方向平均。远离极限归一为 1，短距离下相消。",
        "分别将电荷间距固定为实际壳层半径，或沿直线往返对事件率平均。两种几何都保留九壳间的交叉项。",
        "仅改变单散射的损失权重。低于 3 的节点和其余全阶返回保持原核。没有按实测选择几何或调节幅度。",
    )
    sub(399, "独立扫描与处理敏感性", "全窗 3–9   /   同一扫描的两种处理不重复计样本")
    table(
        415,
        widths,
        header,
        [
            cells(label, "full", key)
            for label, key in (
                ("APS 89 · 导数", "aps89_derivative"),
                ("APS 89 · 表头", "aps89_scan_header"),
                ("APS 92 · 导数", "aps92_derivative"),
                ("APS 92 · 表头", "aps92_scan_header"),
                ("NSLS 91 · 导数", "nsls91_derivative"),
                ("NSLS 91 · 表头", "nsls91_nearest_header"),
            )
        ],
        23,
        em=(2, 3),
    )
    lines(
        602,
        f"转折点模型的中段 R 有 {cu['wins']['middle']['turn']['feff']}/17 项低于原点孔 FEFF10，全窗为 {cu['wins']['full']['turn']['feff']}/17 项。17 项含温差和重复处理。",
        "高段只有 2 项优于 atomx 原点孔。APS 两条扫描的两种处理全部退化。NSLS 的判断随能量零点改变。",
        f"离线用时 {r['cu_wall']:.2f} 秒，沿用已计算的多重散射结果。未计算新的基态或传播自能。",
    )
    takeaway(
        687,
        "静态相消能解释一部分中段误差，尚不能替换原点孔核",
        "还需区分发射时间相位、动态屏蔽和弯折路径的作用。FEFF10 仍用原公共核。",
    )
    finish(
        50,
        ("相消与交叉项", NOW + "spectra_atlas/cu_coherent.md"),
        ("谱源与能量零点", NOW + "spectra_atlas/cu_pair.md"),
        ("温变铜箔", DOI + "10.5281/zenodo.15127434"),
    )

    ce = r["ce"]
    begin(
        51,
        "Ce:YAG   /   样品与位移",
        "曲率收敛后，第一带偏差仍在",
        "薄膜与 EFG 各取中心和十六个位移。每个构型使用解析的 Y 局域高斯项，在各自中心求电子态。",
    )
    sub(163, "独立样品的双带位置", "单位 cm⁻¹   /   以带峰相对实验的有符号偏差评分")
    samples = [("薄膜", ce["samples"]["film"]), ("EFG", ce["samples"]["paterek"])]
    rows = []
    for name, q in samples:
        a, b = q["observed_cm1"]
        rows.append(
            [name + " · 实验", f"{a:.2f}", "—", f"{b:.2f}", "—", f"{b - a:.2f}"]
        )
        for tag, g in (
            ("共同曲率", q["independent"]["scores"]["screened"]),
            ("逐态曲率", q["variable"]["score"]),
        ):
            a, b = g["peaks_cm1"]
            rows.append(
                [
                    name + " · " + tag,
                    f"{a:.2f}",
                    f"{g['relative'][0]:+.2%}",
                    f"{b:.2f}",
                    f"{g['relative'][1]:+.2%}",
                    f"{b - a:.2f}",
                ]
            )
    table(
        179,
        [122, 88, 61, 88, 61, 95],
        ["样品与模型", "第一带", "偏差", "第二带", "偏差", "间距"],
        rows,
        23,
        em=(2, 4),
    )
    lines(
        366,
        f"用共同曲率，EFG 与膜第一带的差值为 {ce['first_shift_cm1']:.2f} cm⁻¹，实验为 {ce['observed_shift_cm1']:.2f} cm⁻¹。",
        "逐态曲率保留两模间的旋转，检验峰位对振动态近似的依赖。两套模型都保留中心诱导偶极项的近似。",
    )
    sub(430, "数值变化和低温迁移检验", "前两列为两种位移步长的 Hessian 相对差")
    table(
        446,
        [78, 105, 104, 116, 112],
        ["样品", "原积分", "解析积分", "冷端比 · 共同", "冷端比 · 逐态"],
        [
            [
                name,
                f"{q['previous_hessian_change']:.4%}",
                f"{q['coarse']['hessian_relative_change']:.5%}",
                f"{q['thermal']['ratio'][0]:.5f}",
                f"{q['variable']['ratio'][0]:.5f}",
            ]
            for name, q in samples
        ],
        25,
        em=(2, 4),
    )
    q = samples[1][1]
    lines(
        550,
        f"EFG 宿主长键四阶差由 {q['previous_fourth_cm1']:.3f} 降至 {q['coarse']['host_long_fourth_difference_cm1']:.5f} cm⁻¹。此量用于识别数值误差。",
        f"冷端比指 123 K 下 340 nm 与 460 nm 的吸收比，陶瓷实测 {ce['observed_ratio'][0]:.5f}。两种结构迁移均低估第二带。",
        "陶瓷测到的是含宿主的总吸收，不能据此认定薄膜和 EFG 各自的缺陷种类、含量或电荷补偿方式。",
        f"EFG 的 17 点并发用时 1100.13 秒，各点合计 {ce['clock']['sum_wall_s']:.0f} 秒，归并另用 3.97 秒。薄膜沿用原位移档。",
    )
    takeaway(
        687,
        "步长一致性提高，逐样品双带同时小于 1% 的目标未通过",
        "仍需独立测量样品的局域环境。解析 Y 项解决了长键曲率的数值问题，无法单独解释观测差值。",
    )
    finish(
        51,
        ("双样品检验", NOW + "branch_physics/ce_ygrid.md"),
        ("原独立位移", NOW + "branch_physics/ce_efg.md"),
        FILM,
        EFG,
    )

    virtual_page(r)

    speed = r["speed"]
    begin(
        53,
        "Fe XVII   /   静态矩阵装配",
        "跨角动量区块复用电子对的角系数",
        "两路都从基态开始，使用相同的逐轨道交换、冻结场和静态 Breit。依次运行旧、新、新、旧四个新进程。",
    )
    sub(163, "含基态和光学强度的实测", "A 为上一版本，B 为电子对分解   /   墙钟秒")
    cases = [("89 个 CSF", speed["single"]), ("860 个 CSF", speed["double"])]
    table(
        179,
        [112, 74, 74, 74, 74, 107],
        ["空间", "A₁", "B₁", "B₂", "A₂", "合计比值"],
        [
            [
                title,
                *[f"{v:.2f}" for v in s["wall"]],
                f"{s['ratios'][2]:.2f} 倍" if s["controlled"] else "负载超限",
            ]
            for title, s in cases
        ],
        26,
        em=(5,),
    )
    lines(
        282,
        "墙钟包括启动、基态、三次 CI、有限波长 E1 和输出。大空间还复核两种规范的四个有符号振幅块。",
        "每秒采样，起止或过程的一分钟负载达到 16 就不报告受控比值。保留编译缓存，单核、数学库单线程。",
    )
    sub(348, "阶段耗时和峰值内存", "两次运行的平均阶段秒数   /   每行的最大 RSS")
    table(
        364,
        [104, 78, 78, 78, 84, 93],
        ["空间", "基态 DF", "首次 CI", "三次 CI", "负载峰值", "RSS / MiB"],
        [
            [
                title + " · " + stage,
                *[f"{v:.2f}" for v in r["stages"][tag][stage]],
                f"{s['peak']:.2f}",
                f"{max(s['rss_MiB'][j] for j in indices):.1f}",
            ]
            for (title, s), tag in zip(cases, ("single", "double"), strict=True)
            for stage, indices in (("A", (0, 3)), ("B", (1, 2)))
        ],
        23,
        em=(2, 3),
    )
    a, b = speed["single"], speed["double"]["d4_differences"]
    sub(516, "电子对分解如何保持交换符号", "同一轨道布局 · 保留直接项与交换项")
    lines(
        544,
        "移去一个或两个电子，按剩余行列式相同的条件重组连接。反转磁量子数时同时变换四条腿的相位。",
        "0⁺ 和 1⁻ 两块共 1,659,378 条连接，合并为 92,715 种角系数组合。径向积分随每次轨道更新重新计算。",
        f"89 态最大本征能差 {a['states_Ha']:.2e} Ha。大空间基态差 {b[0]:.2e} Ha，最大线位差 {b[1]:.2e} eV。",
        f"14 个主导激发态的最大振幅差 {b[3]:.2e}，八条线仍按同样身份匹配。DF 阶段沿用上一版算法。",
    )
    x = speed["double"]
    title = (
        f"860 个 CSF 全程比值 {x['ratios'][2]:.2f} 倍，仍未达到十倍"
        if x["controlled"]
        else "本轮负载超限，不能据此声称取得受控加速"
    )
    takeaway(
        687,
        title,
        "三轮小空间合计比为 0.985，未见稳定提速。大空间 CI 为 6.66 倍。第 47 页基线不同，两轮不相乘。",
    )
    finish(
        53,
        ("交替实测与复算", NOW + "spectra_atlas/fe_blocks.md"),
        ("原实现", NOW + "spectra_atlas/fe_fast.md"),
        ("同一八线", NOW + "spectra_atlas/fe_double.md"),
    )


def virtual_page(r):
    f = r["virtual"]
    begin(
        52,
        "Fe XVII   /   虚轨道参考场",
        "零占据改善强度比，绝对线位退化",
        "在严格十电子闭壳层场中，对每个 κ 的占据正交补一次求出全部虚态。使用原八线与独立强度比实验。",
    )
    sub(163, "参考场与关联空间", "长度、速度均为 3C/3D 比值   /   能量单位 eV")
    table(
        179,
        [143, 82, 80, 80, 130],
        ["计算方案", "线位 MAE", "长度", "速度", "3C − 3D 劈裂误差"],
        [
            [
                label,
                f"{f[tag]['mae']:.5f}",
                f"{f[tag]['ratio']:.5f}",
                f"{f[tag]['velocity_ratio']:.5f}",
                f"{f[tag]['splittings'][1]:+.5f}",
            ]
            for tag, label in (
                ("old_s", "原场 · 单激发"),
                ("s", "零占据 · 单激发"),
                ("old_d4", "原场 · 单、双激发"),
                ("d4", "零占据 · 单、双激发"),
            )
        ],
        25,
        em=(1, 2),
    )
    lines(
        328,
        "实测比值为 3.51，统计误差 0.02、系统误差 0.07。Kühn 等的理论为 3.55(2)。零占据双激发的两种规范均接近实测。",
        "原场用 0.001 的小占据数生成虚轨道。自身配对项按目标占据归一后仍有 q − 1 的因子，不能自动忽略。",
        "新对照也改变了闭壳自洽场与虚态正交化。不能将全部谱线变化归结于单个自身项。",
    )
    sub(408, "逐线振子强度", "单、双激发   /   绝对 f 仅作两种算法的对照")
    table(
        424,
        [75, 104, 110, 113, 113],
        ["跃迁", "原场 · 长度", "零占据 · 长度", "原场 · 速度", "零占据 · 速度"],
        [
            [
                name,
                *[
                    f"{f[tag][op][i]:.6f}"
                    for op in ("f", "velocity_f")
                    for tag in ("old_d4", "d4")
                ],
            ]
            for i, name in ((2, "3D"), (3, "3C"))
        ],
        24,
        em=(2, 4),
    )
    lines(
        523,
        "3D 变强，3C 变弱。实验只检验二者比值，不能据此认定任一绝对强度已准确。",
        f"3B 和 3A 仍比实验高 {f['d4']['signed'][4]:.3f} 和 {f['d4']['signed'][5]:.3f} eV。绝对线位尚未达到同空间冻结 FAC 的精度。",
    )
    sub(579, "固定原占据轨道，只替换虚态", "保留 n ≤ 4 与同一组态集合")
    lines(
        604,
        f"固定原场占据轨道时，双激发强度比为 {f['fixed_d4']['ratio']:.5f}，八线 MAE 为 {f['fixed_d4']['mae']:.5f} eV。主要差异来自虚态构造。",
        "用十一电子的电子附着矩阵减去十电子闭壳能量，复核虚轨道本征值和非对角项。检验受约束空间的残差。",
        f"零占据双激发的基态和双规范计算用时 {f['d4']['wall']:.2f} 秒。该参考场与第 53 页的计时任务不同。",
    )
    takeaway(
        687,
        "强度比偏差 0.04468，仍略高于预设的 0.04 门槛",
        "长度和速度规范下的比值都落在实验误差范围内，但八线 MAE 增加约 0.23 eV。保留原主表。",
    )
    finish(
        52,
        ("零占据场与独立核验", NOW + "spectra_atlas/fe_virtual.md"),
        ("Kühn 等", DOI + "10.1103/PhysRevLett.129.245001"),
        ("Shah 等 · CC BY 4.0", DOI + "10.3847/1538-4357/ad454b"),
    )


def main(path):
    global c
    d = load()
    for k, file in [
        ("DV", "dejavu/DejaVuSans.ttf"),
        ("DB", "dejavu/DejaVuSans-Bold.ttf"),
        ("CN", "droid/DroidSansFallbackFull.ttf"),
    ]:
        pdfmetrics.registerFont(TTFont(k, "/usr/share/fonts/truetype/" + file))
    os.environ.setdefault("SOURCE_DATE_EPOCH", "1798761600")
    c = Canvas(str(path), pagesize=(W, H), invariant=1, pageCompression=1)
    c.setCreator("atomx · docs/spectra_atlas/report.py")
    c.setTitle("atomx | 谱学计算与实验的距离")
    c.setAuthor("atomx")
    c.setSubject("Ce:YAG · XAS · EXAFS · XPS · RIXS · EELS · GW–BSE")
    s = ce("samples")
    overview(d)
    cerium(d, s)
    response(d)
    condensed(d)
    atomic()
    limits()
    charge_page()
    hot_page(d)
    test_page()
    ecp_page()
    clock_page()
    df_page()
    df_timing()
    response_gradients()
    correlation_page()
    pack_page()
    poles_page()
    hessian_page()
    cold_page()
    overlap_page()
    screening_page()
    cation_page()
    thermal_bath_page()
    sample_bath_page(d)
    reuse_page()
    paired_emission(d)
    paired_windows(d)
    paired_thermal(d)
    paired_ionization(d)
    response_panel(d)
    copper_panel(d)
    modes_panel(d)
    iron_panel(d)
    propagation_pages(d)
    static_pages(d)
    c.save()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
