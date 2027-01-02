"""Single vector plate with native axes. Only the report renderer needs ReportLab."""

from __future__ import annotations

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics

W, H = 1720, 1378
PAD, STEP, WIDTH = 36, 418, 394
INK, NAVY, GREY = "#142F44", "#0C2B3E", "#405C70"
GRID, PALE, WHITE = "#D5E2E6", "#EFF6F6", "#FFFFFF"
AX, REF, CTRL, VIOLET = "#00796D", "#BD4F1F", "#4F65A3", "#82448B"
BASE = "https://github.com/zezhong-zhang/atomx/blob/main/docs/"


class Plate:
    def __init__(self, c, runs):
        self.c, self.runs = c, runs

    def text(self, x, y, text, size=12, col=INK, bold=False, align="left", limit=None):
        chunks = list(self.runs(str(text), bold))
        length = sum(pdfmetrics.stringWidth(v, f, size) for f, v in chunks)
        if limit and length > limit:
            size *= limit / length
            length = limit
        x -= length * {"left": 0, "center": 0.5, "right": 1}[align]
        if x < 10 or x + length > W - 10 or y < 10 or y > H - 8 or size < 9.5:
            raise ValueError(("poster text outside layout", x, y, size, text))
        self.c.setFillColor(HexColor(col))
        for f, v in chunks:
            self.c.setFont(f, size)
            self.c.drawString(x, H - y, v)
            x += pdfmetrics.stringWidth(v, f, size)
        return length

    def rect(self, x, y, w, h, col):
        self.c.setFillColor(HexColor(col))
        self.c.rect(x, H - y - h, w, h, fill=1, stroke=0)

    def rule(self, x, y, x1, y1, col=GRID, width=0.65):
        self.c.setStrokeColor(HexColor(col))
        self.c.setLineWidth(width)
        self.c.line(x, H - y, x1, H - y1)

    def marker(self, x, y, col, size=2.5):
        self.c.setFillColor(HexColor(col))
        if col in (REF, VIOLET):
            self.c.rect(x - size, H - y - size, 2 * size, 2 * size, fill=1, stroke=0)
        else:
            self.c.circle(x, H - y, size, fill=1, stroke=0)

    def link(self, x, y, label, path):
        w = self.text(x, y, label, 11, AX, True)
        self.c.linkURL(
            BASE + path, (x, H - y - 3, x + w, H - y + 11), relative=0, thickness=0
        )
        self.rule(x, y + 3, x + w, y + 3, "#93C0BD")
        return x + w + 24


class Chart:
    """Each panel states its own observation, processing and comparison scope."""

    def __init__(self, p, i, title, legend):
        x, y = PAD + ((i - 1) % 4) * STEP, 217 + ((i - 1) // 4) * 242
        self.p, self.x, self.y = p, x, y
        p.rule(x, y, x + WIDTH, y, INK, 1.05)
        p.text(x, y + 21, f"{i:02}", 12, AX, True)
        p.text(x + 27, y + 21, title, 15, INK, True, limit=WIDTH - 27)
        cursor = x
        for name, col in legend:
            p.marker(cursor + 3, y + 38, col, 2.65)
            cursor += 11 + p.text(cursor + 11, y + 42, name, 10.7, col, True) + 15
        if cursor - 15 > x + WIDTH:
            raise ValueError(("long legend", title))
        self.left, self.right = x + 30, x + WIDTH - 10
        self.top, self.bottom = y + 59, y + 158

    def axes(self, xs, ys, labels=None, domain=None):
        p = self.p
        a, b = domain or (xs[0], xs[-1])
        self.xrange = (a, b)
        self.yrange = (ys[0], ys[-1])
        self.fx = lambda v: self.left + (v - a) / (b - a) * (self.right - self.left)
        self.fy = lambda v: (
            self.bottom - (v - ys[0]) / (ys[-1] - ys[0]) * (self.bottom - self.top)
        )
        for v in ys:
            y = self.fy(v)
            p.rule(
                self.left,
                y,
                self.right,
                y,
                "#8099A3" if v == 0 else GRID,
                1 if v == 0 else 0.65,
            )
            p.text(self.left - 5, y + 3, f"{v:g}", 10, GREY, align="right")
        for v, name in zip(xs, labels or [f"{x:g}" for x in xs], strict=True):
            p.text(self.fx(v), self.bottom + 15, name, 10, GREY, align="center")

    def position(self, x, y):
        if not (
            self.xrange[0] <= x <= self.xrange[1]
            and self.yrange[0] <= y <= self.yrange[1]
        ):
            raise ValueError(
                ("point outside registered plot", x, y, self.xrange, self.yrange)
            )
        return self.fx(x), self.fy(y)

    def trace(self, xs, ys, col):
        p = self.p
        c = p.c
        path = c.beginPath()
        for i, (a, b) in enumerate(zip(xs, ys, strict=True)):
            x, y = self.position(a, b)
            (path.lineTo if i else path.moveTo)(x, H - y)
        c.saveState()
        c.setLineJoin(1)
        c.setStrokeColor(HexColor(col))
        c.setLineWidth(1.95 if col == AX else 1.35)
        if col in (REF, CTRL):
            c.setDash(4, 2)
        c.drawPath(path)
        c.restoreState()
        if col == INK and len(xs) <= 65:
            for a, b in zip(xs, ys, strict=True):
                p.marker(*self.position(a, b), col, 1.7)

    def spectra(self, series, third=None):
        x, measured, model, *other = series
        if third:
            self.trace(x, other[0], third)
        self.trace(x, model, AX)
        self.trace(x, measured, INK)

    def points(self, traces):
        for j, (values, col) in enumerate(traces):
            for i, val in enumerate(values, 1):
                x, y = self.position(i, val)
                offset = (3.3 if len(traces) == 4 else 4.1) * (
                    j - (len(traces) - 1) / 2
                )
                self.p.rule(x + offset, self.fy(0), x + offset, y, col, 0.72)
                self.p.marker(x + offset, y, col, 1.6 if len(traces) == 4 else 2.5)

    def bars(self, traces):
        for j, (values, col) in enumerate(traces):
            for i, val in enumerate(values, 1):
                x, y = self.position(i, val)
                x += 16 * (j - (len(traces) - 1) / 2)
                self.p.rect(x - 7, y, 14, self.fy(0) - y, col)
                self.p.text(
                    x,
                    y - 5,
                    f"{val:.3f}",
                    10,
                    col,
                    True,
                    align="right" if not j else "left",
                )

    def caption(self, lead, context):
        self.p.text(self.x, self.y + 198, lead, 12.5, INK, True, limit=WIDTH)
        self.p.text(self.x, self.y + 218, context, 11.5, GREY, limit=WIDTH)


def headline(p, z, lines, pairs, coupled, updates):
    p.rect(0, 0, W, 91, NAVY)
    p.rect(PAD, 25, 6, 40, "#68D4BE")
    p.text(PAD + 19, 54, "atomx    /    全谱实验偏差与领域代码对照", 30, WHITE, True)
    p.text(
        PAD + 20,
        77,
        "首页统计按谱类与观测量分组。偏差为理论减实验，下列六项主指标均越小越好。",
        12.5,
        "#C4DADC",
    )
    p.text(
        W - PAD, 42, "01   /   53     ·     2027.01.02", 13, "#96DDD1", True, "right"
    )
    p.text(
        W - PAD,
        72,
        "Fe XVII 的零占据虚轨道改善强度比，绝对线位退化。第 48–53 页。",
        13,
        WHITE,
        align="right",
    )
    g = z["edges"]["paired"]
    a, b, c = g["r"]["means"]
    cu = z["cu"]["full"]
    items = [
        (
            "L₂,₃ 吸收   /   19 条对齐谱",
            f"{1 - a:.3f}",
            "平均 1 − r",
            f"OCEAN {1 - b:.3f}     FEFF10 {1 - c:.3f}",
        ),
        (
            "铜箔 EXAFS   /   293 K 全窗",
            f"{cu['atomx']['R293']:.4f}",
            "R",
            f"FEFF10 原生 {cu['native']['R293']:.4f}    同核 {cu['kernel']['R293']:.4f}",
        ),
    ]
    for k, label, method in [
        ("xps14", "分子 1s XPS   /   原 14 线", "evGW₀"),
        ("xps16", "分子 1s XPS   /   新增 16 线", "SCAN"),
    ]:
        row = lines[k]
        items.append(
            (
                label,
                f"{row['atomx']['mae']:.3f}",
                "MAE / eV",
                f"{method} {row['reference']['mae']:.3f}    atomx 均差 {row['atomx']['mean']:+.3f}",
            )
        )
    ka = pairs["ka"]["comparison"]
    items.append(
        (
            "Kα 磁响应   /   12 元素 24 线",
            f"{ka['paired']['mae_eV']:.3f}",
            "MAE / eV",
            f"旧 {ka['C+B']['mae_eV']:.3f}    NIST {ka['theory']['mae_eV']:.3f}    FAC {ka['fac']['mae_eV']:.3f}",
        )
    )
    fe = updates["fe"]
    items.append(
        (
            "Fe XVII   /   8 线含双激发",
            f"{fe['d4']['mae']:.3f}",
            "MAE / eV",
            f"FAC 冻结 {fe['facd4']['mae']:.3f}    FAC-MBPT {coupled['fe']['mbpt']['mae']:.3f}",
        )
    )
    p.rect(0, 91, W, 105, PALE)
    for i, (name, v, unit, ref) in enumerate(items):
        x = PAD + 277 * i
        if i:
            p.rule(x - 17, 104, x - 17, 184, "#BDD2D5")
        p.text(x, 115, name, 13, GREY, True)
        w = p.text(x, 153, v, 30, AX, True)
        p.text(x + w + 14, 152, unit, 13, INK, True)
        p.text(x, 178, ref, 12, INK, limit=248)


def spectra(p, d):
    z, loss = d["cover"], d["losses"]
    edge = z["edges"]
    g = edge["paired"]
    q = Chart(
        p,
        1,
        "L₂,₃ XAS   ·   1 − r 与扫描序号",
        [("atomx", AX), ("OCEAN", REF), ("FEFF10", VIOLET)],
    )
    q.axes([1, 4, 7, 10, 13, 16, 19], [0, 0.4, 0.8, 1.2], domain=(0.4, 19.6))
    q.points(
        [
            (edge["distance"][k], col)
            for k, col in [("atomx", AX), ("OCEAN", REF), ("FEFF10", VIOLET)]
        ]
    )
    q.caption(
        f"逐谱对齐后，{g['r']['wins'][0]}/19 优于 OCEAN，{g['r']['wins'][1]}/19 优于 FEFF10",
        f"9 种材料，含开发记录和代理谱。分支比 MAE {g['branching_error']['means'][0]:.3f}。",
    )
    q = Chart(
        p,
        2,
        "Cu K EXAFS   ·   k²χ 对 k / Å⁻¹",
        [("实验", INK), ("atomx + 卫星", AX), ("FEFF10 同核", REF)],
    )
    q.axes(range(3, 10), [-6, -3, 0, 3, 5])
    q.spectra([*d["cu"][:3], d["cu_kernel"]], REF)
    h = z["cu"]["high"]
    q.caption(
        f"7–9 Å⁻¹ 的 R 为 {h['atomx']['R293']:.4f}，FEFF10 同核 {h['kernel']['R293']:.4f}",
        f"转折点相消使 3–7 的 R 降至 {d['static']['cu']['scores']['middle']['293']['turn']:.4f}，7–9 升至 {d['static']['cu']['scores']['high']['293']['turn']:.4f}。",
    )
    q = Chart(
        p,
        3,
        "Si 光学   ·   ε₂ 对光子能量 / eV",
        [("实验", INK), ("atomx + ABACUS", AX), ("exciting", REF)],
    )
    q.axes([1.5, 2.5, 3.5, 4.5, 5.5, 6], [0, 15, 30, 45, 50], domain=(1.49, 6.01))
    si = loss["si"]["imag"]
    q.spectra(si["series"], REF)
    q.caption(
        f"46 点 R 为 {si['atomx']['R']:.4f}，exciting 为 {si['exciting']['R']:.4f}",
        f"另测 186 点 R 为 {d['pairs']['si']['runs']['12']['atomx']['imag']['R']:.4f} 对 {d['pairs']['si']['runs']['12']['exciting']['imag']['R']:.4f}。12³ 网格未收敛。",
    )
    q = Chart(p, 4, "EELS 与 ELNES   ·   谱形 r", [("主模型", AX), ("模型对照", CTRL)])
    q.axes(
        [1, 2],
        [0, 0.5, 1],
        ["Cu L₂,₃ · 930–970 eV", "hBN B K · 188–210 eV"],
        (0.5, 2.5),
    )
    q.bars(
        [
            ([loss["eels"][k][m]["r"] for k in ("cu", "hbn")], col)
            for m, col in [("primary", AX), ("control", CTRL)]
        ]
    )
    q.caption(
        "Cu 含实测低损，比较高斯与洛伦兹展宽",
        "hBN 5×5×2 纵向，首峰对齐。exciting 单重态与独立粒子。",
    )


def positions(p, d):
    for i, key, title, label, yt in [
        (
            5,
            "xps14",
            "XPS 原 14 线   ·   ΔE / eV",
            "evGW₀",
            [-0.6, -0.3, 0, 0.3, 0.6],
        ),
        (
            6,
            "xps16",
            "XPS 新增 16 线   ·   ΔE / eV",
            "SCAN ΔSCF · 全解收缩 TZVP",
            [-0.7, -0.35, 0, 0.35, 0.7],
        ),
        (7, "ka", "Kα 双线   ·   ΔE / eV", "NIST Theory", [-5, -3, -1, 0, 1]),
    ]:
        row = d["lines"][key]
        n = row["n"]
        legend = [("atomx C+B" if key == "ka" else "atomx + PySCF", AX), (label, REF)]
        trials = [(row["atomx"]["signed"], AX), (row["reference"]["signed"], REF)]
        if key == "ka":
            ka = d["pairs"]["ka"]
            legend = [
                ("atomx 磁响应", AX),
                ("跨靶出射场", CTRL),
                ("NIST Theory", REF),
                ("FAC 单组态", VIOLET),
            ]
            trials = [
                (ka["paired"], AX),
                (
                    [
                        v[b]
                        for v in d["static"]["ka"]["errors_eV"]["cross"].values()
                        for b in ("KL2", "KL3")
                    ],
                    CTRL,
                ),
                (row["reference"]["signed"], REF),
                (ka["fac"], VIOLET),
            ]
        elif key == "xps14":
            legend.append(("SCAN ΔSCF", VIOLET))
            trials.append((d["pairs"]["xps"]["scan14"]["signed"], VIOLET))
        elif key == "xps16":
            legend.append(("evGW₀", VIOLET))
            trials.append((row["evGW0"]["signed"], VIOLET))
        q = Chart(p, i, title, legend)
        if key == "ka":
            labels = [v.split("-")[1].capitalize() for v in row["ids"][::2]]
            q.axes(
                [1.5 + 2 * k for k in range(len(labels))], yt, labels, (0.5, n + 0.5)
            )
        else:
            q.axes(list(range(1, n + 1)), yt, domain=(0.5, n + 0.5))
        q.points(trials)
        main = row["atomx"]
        lead = f"RMSE {main['rmse']:.3f} eV，最大绝对偏差 {main['max_abs']:.3f} eV"
        if key == "ka":
            lead = f"左 KL₂，右 KL₃。磁响应 {ka['wins']}/{n} 线比 NIST 理论更接近实测"
            note = f"跨靶场 MAE {d['static']['ka']['summary']['cross']['mae_eV']:.4f} eV，{d['static']['ka']['wins']['theory']}/24 优于 NIST，最坏线仍落后。"
        elif key == "xps16":
            note = f"优于 SCAN {row['wins']}/{n}，优于 evGW₀ {row['evGW0']['wins']}/{n}。两项均为文献值。"
        else:
            note = f"较 evGW₀ 有 {row['wins']}/{n} 线更近。SCAN 的 MAE 为 {d['pairs']['xps']['scan14']['mae']:.3f} eV。"
        q.caption(lead, note)
    q = Chart(
        p,
        8,
        "Ce 气相与晶体   ·   相对偏差 / %",
        [("气相或垂直线", AX), ("解析 Y · 振电峰", CTRL)],
    )
    names = ["0→2", "0→3", "1→3", "膜Ⅰ", "膜Ⅱ", "EFGⅠ", "EFGⅡ"]
    q.axes(range(1, 8), [-4, -3, -2, -1, 0, 1], names, (0.5, 7.5))
    ce = d["cover"]["ce"]
    for j, mode in enumerate(("vertical", "count")):
        values = [] if j else list(ce["gas"]["relative"])
        for sample in ("film", "paterek"):
            band = (
                d["static"]["ce"]["samples"][sample]["independent"]["scores"][
                    "screened"
                ]
                if j
                else ce["bands"][sample][mode]
            )
            values.extend(band["relative"])
        for idx, v in enumerate(values, 4 if j else 1):
            x, y = q.position(idx, 100 * v)
            x += 5 if j else -5
            col = CTRL if j else AX
            p.rule(x, q.fy(0), x, y, col, 1.2)
            p.marker(x, y, col, 3)
    q.caption(
        f"Ce IV 三线最大偏差 {ce['gas']['max_relative']:.3%}，EFG 第一带仍偏低",
        f"振电第一带相差 {d['static']['ce']['first_shift_cm1']:.2f} cm⁻¹，实测 {d['static']['ce']['observed_shift_cm1']:.2f}。两样品第一带均超出 1%。",
    )


def profiles(p, d):
    loss = d["losses"]
    la = loss["la"]
    q = Chart(
        p,
        9,
        "La N₄,₅ RIXS   ·   LCO 能损 / eV",
        [("实验", INK), ("atomx 保留方案", AX), ("紧 4f 试验", CTRL)],
    )
    q.axes([17.7, 18.4, 19.1, 19.8, 20.5], [0, 0.5, 1, 1.5], domain=(17.6, 20.55))
    q.spectra(la["films"]["lco"]["series"][:4], CTRL)
    means = la["means"]
    q.caption(
        f"四膜平均 R 从 {means['previous']['R']:.4f} 增至 {means['dynamic']['R']:.4f}",
        "每膜 214 点，面积归一。投影重心误差减小，谱形退化。",
    )
    n = loss["n2"]
    q = Chart(
        p,
        10,
        "N₂ 振电 RIXS   ·   能损 / eV",
        [("实验", INK), ("atomx 相干", AX), ("两步模型", CTRL)],
    )
    q.axes([0, 0.5, 1, 1.5, 2, 2.5, 3], [-0.1, 0.25, 0.6, 1], domain=(-0.25, 3.01))
    q.spectra(n["series"], CTRL)
    q.caption(
        f"六谱平均 r 为 {n['mean_coherent_r']:.3f}，两步模型 {n['mean_two_step_r']:.3f}",
        f"薄样 401.75 eV，峰高归一。21 峰 MAE {n['peak_mae_meV']['coherent_eV']:.1f} 对 {n['peak_mae_meV']['two_step_eV']:.1f} meV。",
    )
    film = d["cover"]["ce"]["film"]
    new = d["coupled"]["ce"]["dynamic"]
    q = Chart(
        p,
        11,
        "Ce:YAG 薄膜   ·   吸光度对波长 / nm",
        [("实验", INK), ("atomx 动态偶极", AX)],
    )
    q.axes([300, 350, 400, 450, 500, 550], [-0.1, 0.25, 0.6, 1])
    q.spectra([*film["series"][:2], new["profile"]])
    e, a = film["areas"][0], new["area"]
    q.caption(
        f"窗内 r {new['r']:.3f}，全谱面积比 {a:.4f}，实验 {e:.4f}",
        "10 μm 情景，各自峰高归一。全谱 56 点，窗内 36 点。",
    )
    t = d["cover"]["ce"]["thermal"]
    q = Chart(
        p, 12, "Ce:YAG 陶瓷   ·   吸收比", [("实验", INK), ("atomx 动态偶极", AX)]
    )
    q.axes(
        range(1, 5),
        [0, 1.2, 2.4, 3.6],
        ["冷 340/460", "热 340/460", "340 热/冷", "460 热/冷"],
        (0.5, 4.5),
    )
    q.bars([(t["measured"], INK), (new["ratios"], AX)])
    q.caption(
        f"123 K 吸收比 {new['ratios'][0]:.4f}，实验 {t['measured'][0]:.4f}",
        f"340 nm 从固定偶极 {d['coupled']['ce']['condon']['cold'][0]:.3f} 增至 {new['cold'][0]:.3f} cm⁻¹。",
    )


def additional(p, d):
    z = d["cover"]
    f = z["fe17"]
    e = z["external"]
    ne = z["neon"]
    low = ne["experiment"]
    si = d["losses"]["si"]["real"]
    n = z["nio"]

    def interval(pair):
        return f"{pair[0]:.3f}–{pair[1]:.3f}"

    def neon_row(j):
        return f"实测 {low[j]:.4f}   模型 {ne['atomx'][j]:.4f}   FAC {ne['FAC'][j]:.4f}   XATOM {ne['XATOM'][j]:.4f}"

    def column(index, title, rows, code=False):
        x = PAD + STEP * index
        col = GREY if code else INK
        p.rect(x, 965, WIDTH, 27, col)
        p.text(x + 8, 984, title, 13, WHITE, True)
        for j, (label, desc) in enumerate(rows):
            y = 992 + 23 * j
            if j % 2 == 0:
                p.rect(x, y, WIDTH, 23, PALE)
            p.text(x + 7, y + 16, label, 11.5, col, True, limit=107)
            p.text(x + 119, y + 16, desc, 11.3, INK, limit=WIDTH - 125)

    p.text(PAD, 950, "补充观测与外码核验", 17, INK, True)
    p.text(
        PAD + 206,
        949,
        "有实验时，正负号表示理论减实验。仅有外码时，比值为 atomx 除以参照。核验精度不能替代实验精度。",
        12,
        GREY,
    )
    p.text(
        W - PAD,
        949,
        "历史清单 39 项   /   含重复窗口与模型对照，不能当作独立样本数",
        11.5,
        GREY,
        align="right",
    )
    column(
        0,
        "吸收、散射与发射   /   实验偏差",
        [
            ("L 边外部 4 谱", "r  0.895    OCEAN 0.824    FEFF10 0.540"),
            ("LiCoO₂  ·  Co L", "两谱 r  0.915、0.893，无同窗外码"),
            ("CeO₂  ·  L 与 M", "L₃ 跨站 r 降至 0.442，M 间距最差 0.981 eV"),
            ("NiO  ·  K XANES", "3 条实测均未分辨电四极前峰"),
            (
                "NiO  ·  EXAFS",
                f"300 K 变号匹配 {n['dynamic_full']['matched']}/8，FEFF10 {n['feff10']['matched']}/8",
            ),
            ("Cu  ·  独立 10 K", "两种能零下 R  0.138 / 0.086，同核各胜一次"),
            ("NiO  ·  L₃ RIXS", "三条 d–d 峰偏差约 −90、+15、−10 meV"),
            (
                "Si  ·  ε₁",
                f"R  {si['atomx']['R']:.4f}，exciting {si['exciting']['R']:.4f}。MAE 仍较大",
            ),
            ("Ca  ·  Kβ", "逐母态方案比 NIST Direct 高 1.516 eV"),
            ("Ne  ·  K 电离", "869.324 eV，低于实验外推值 1.006 eV"),
            ("Sn  ·  EUV", "单离子峰 13.110 nm，较等离子体至少蓝移 0.29 nm"),
        ],
    )
    column(
        1,
        "原子谱与寿命   /   实验或同表理论",
        [
            (
                "Fe XVII  ·  3C/3D",
                f"实测 {f['measured']:.2f}   双激发 {d['propagate']['fe']['d4']['ratio']:.3f}   零占据 {d['static']['virtual']['d4']['ratio']:.3f}   理论 {f['paper']:.2f}",
            ),
            ("Ne⁷⁺  ·  Kα", "q/r 偏低 8.90/13.88 meV，理论低 1.9/8.6"),
            ("类氦  ·  Ti、Fe", "4 线 MAE 0.1984 eV，Artemyev 0.1903"),
            ("类氦  ·  5 元素", "7 线 MAE 0.3583 eV，Artemyev 0.3449"),
            ("He I  ·  振子强度", "0.2761 / 0.0734，实测 0.273 / 0.0740（3p 定标）"),
            ("Yb⁺  ·  6s→5d", "偏高 951 / 822 cm⁻¹，Sahoo 约高 69 / 3"),
            ("Yb⁺  ·  寿命", "6p 与 5d 的寿命分别低约 23% 与 49%"),
            ("Sn¹³⁺  ·  分裂", "13143.8 cm⁻¹，实测 13179，FSCC 13144"),
            ("O VII  ·  M1", "历史按能量选线 3.72×10⁵ s⁻¹，实测 1046，FAC 870"),
            ("Ne⁺  ·  K 宽 / eV", neon_row(0)),
            ("同一空穴产额", neon_row(1)),
        ],
    )
    column(
        2,
        "代码间对照   /   无同测精度排名",
        [
            ("Ni²⁺  ·  RIXS", "4 图相对 L₂ 差 ≤ 2.61×10⁻¹¹，EDRIXS 同参"),
            ("LiF  ·  带 RIXS", "强度差约 10⁻¹⁵，与 BRIXS 共享 BSE 输入"),
            ("Si  ·  IPA", "对 exciting 介电函数实 / 虚部 r  0.995 / 0.993"),
            ("E1 强度与能量", "20 线对 FAC 最大偏差 3.785% / 0.124%"),
            ("光电离", "Ne、Ar 十点原生 HF 比 FAC 低 8.19%–20.38%"),
            ("荧光宽度", "K 壳 / FAC  0.985–1.001，含 L 壳最低 0.270"),
            ("Auger 速率", "对 XATOM 总差 2.50% / 1.42%，共用动能"),
            ("双电子复合", "Fe、Pb 四温总速率 / FAC  0.985–0.997"),
            ("辐射复合", f"Fe²⁵⁺ 六点对 sfac 最大相对差 {e['rr_max']:.2%}"),
            ("电子碰撞激发", f"九点碰撞强度对 FAC 相对 RMS {e['ce_rms']:.2%}"),
            ("电子碰撞电离", "He⁺ 在 5 倍阈值处比 FAC 高 0.078%，未收敛"),
        ],
        True,
    )
    column(
        3,
        "散射、强场与缺口   /   尚缺同条件实验",
        [
            ("瑞利散射", f"9 点积分截面 / XATOM  {interval(e['rayleigh'])}"),
            ("康普顿散射", f"WH / XATOM  {interval(e['compton_wh'])}，未验能谱"),
            ("XFEL 电荷态", "Ne 平均电荷 4.829，XATOM 5.932"),
            ("强场与振电 RIXS", "有强场模型和数值检验，缺实测时序"),
            ("Kα、Kβ、L、VtC", "零散线位不代表发射线形验证"),
            ("XMCD / XNLD", "已有求和规则测试，缺同几何二色实谱"),
            ("EMCD", "缺同几何的能损磁二色实谱"),
            ("CD / CPL", "合成镜像与规范自检，缺实测手性谱"),
            ("瞬态吸收与 RIXS", "缺材料分辨的泵浦探测时间序列"),
            ("XEOL", "尚无可复核的 X 射线激发发光全谱"),
            ("碰撞辐射等离子体", "缺相同等离子体条件及仪器响应"),
        ],
        True,
    )


def draw(canvas, d, runs):
    canvas.setPageSize((W, H))
    canvas.bookmarkPage("1")
    canvas.addOutlineEntry("全谱实验偏差与领域代码对照", "1")
    p = Plate(canvas, runs)
    headline(p, d["cover"], d["lines"], d["pairs"], d["coupled"], d["propagate"])
    spectra(p, d)
    positions(p, d)
    profiles(p, d)
    additional(p, d)
    p.rule(PAD, 1269, W - PAD, 1269, INK)
    p.text(PAD, 1295, "读图", 13, INK, True)
    p.text(
        PAD + 52,
        1295,
        "ΔE = 理论 − 实验。MAE 为平均绝对误差，RMSE 为均方根误差，R 为残差平方和 / 实验值平方和。残差图的零线表示理论与实验一致。不同观测量分别统计。",
        12,
        GREY,
    )
    p.text(PAD, 1320, "口径", 13, INK, True)
    p.text(
        PAD + 52,
        1320,
        "回顾性验证。黑色为实验，青色为 atomx 或联合计算，橙色与紫色为外码或文献理论。分图中的蓝色为内部方案。XPS 使用 PySCF，新增组解收缩重原子 s 轨道。第 48–53 页给出本轮对照和未过项。",
        12,
        GREY,
    )
    p.text(PAD, 1342, "曲线", 12, INK, True)
    p.text(
        PAD + 52,
        1342,
        "03  Aspnes & Studna · PRB 27, 985     CC BY 4.0 重绘及归一处理    02  Kuzmin · Zenodo 15127434    09  Siewierska 等 · Zenodo 17701942    10  Kjellsson 等 · PRA 103, 022812 图 3    11  Gorbenko 等 · Materials 16, 1869 图 3",
        11.5,
        GREY,
        limit=1560,
    )
    x = PAD
    for name, path in [
        ("全部来源", "spectra_atlas/README.md"),
        ("同测设计", "spectra_atlas/protocol.md"),
        ("分图数值与样本顺序", "spectra_atlas/evidence.json"),
        ("39 项清单", "spectra_atlas/overview.json"),
        ("实验数据库", "experimental_spectra/README.md"),
        ("Kα 跨靶", "nist_causal/ka_cross.md"),
        ("Fe XVII", "spectra_atlas/fe_virtual.md"),
        ("Cu 归因", "spectra_atlas/cu_coherent.md"),
        ("独立 Si", "spectra_atlas/si_pair.md"),
        ("Ce 双带", "branch_physics/ce_modes2.md"),
        ("EFG 位移", "branch_physics/ce_ygrid.md"),
        ("全程计时", "spectra_atlas/fe_blocks.md"),
        ("散射与跃迁", "systematic_xray_2026_10_02/README.md"),
    ]:
        x = p.link(x, 1365, name, path)
    p.text(
        W - PAD,
        1365,
        "ATOMX     /     EXPERIMENT   +   THEORY     ·     01 / 53",
        11,
        GREY,
        True,
        "right",
    )
    canvas.showPage()
