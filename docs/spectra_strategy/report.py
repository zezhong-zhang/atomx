"""Render the single-source strategy guide and the frozen coverage matrix."""

import json
import os
import re
import sys
from pathlib import Path

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from docs.spectra_atlas import report as g
from docs.spectra_strategy.inventory import HERE, ROOT, SNAPSHOT, build

WIDTHS = [
    (88, 54, 54, 60, 50, 209),
    (98, 163, 254),
    (85, 119, 101, 210),
    (127, 193, 195),
    (122, 141, 133, 119),
    (109, 90, 148, 168),
    (98, 188, 229),
    (119, 183, 213),
    (142, 170, 203),
    (125, 76, 93, 221),
    (93, 174, 248),
]
BASE = "https://github.com/zezhong-zhang/atomx/blob/"
SECTIONS = [
    "证据",
    "电荷态",
    "元素",
    "方法",
    "原子",
    "材料",
    "样品",
    "动力学",
    "扩展",
    "计算成本",
    "执行",
]


def start(n, section, title, subtitle):
    g.c.bookmarkPage(str(n))
    g.c.addOutlineEntry(title, str(n))
    g.box(40, 31, 5, 15, g.TEAL)
    g.txt(53, 44, "atomx", 14, g.INK, True)
    g.txt(113, 43, "光谱物理战略   /   2027.01.02", 9, g.GREY)
    g.txt(555, 43, section, 10, g.TEAL, True, "right")
    g.rule(40, 58, 555)
    g.txt(40, 97, title, 23, g.INK, True, width=515)
    g.txt(40, 124, subtitle, 10.2, g.GREY, width=515)


def finish(n, links):
    g.rule(40, 774, 555)
    x = 74
    g.txt(40, 793, "来源", 8.5, g.GREY)
    for title, path in links:
        if path.startswith("https://"):
            url = path
        else:
            file = (HERE / path).resolve()
            if not file.is_file():
                raise ValueError(file)
            ref = "main" if file.parent == HERE else SNAPSHOT
            url = BASE + ref + "/" + file.relative_to(ROOT).as_posix()
        w = g.txt(x, 793, title, 8.6, g.TEAL)
        g.c.linkURL(url, (x, 44, x + w, 61), thickness=0)
        g.rule(x, 796, x + w, col="#87BBB6")
        x += w + 16
    if x > 571:
        raise ValueError("source links overflow")
    g.txt(
        40,
        817,
        "ATOMX    /    SPECTROSCOPY     •     3dcf1515     /     存档复核与研究提案",
        8,
        g.GREY,
    )
    g.txt(555, 817, f"{n:02}     /     12", 8.5, g.INK, True, "right")
    g.c.showPage()


def cover(data):
    start(
        1,
        "全周期表     /     决策摘要",
        "全谱学、全元素物理路线图",
        "建议从能同时区分两种物理解释的实验入手，再沿等电子序列与材料环境分别扩展。",
    )
    for i, (value, label) in enumerate(
        [
            ("118", "元素任务分母"),
            ("35", "有单元素记录"),
            ("15", "有实验曲线"),
            ("11", "至少两种标签"),
        ]
    ):
        x = 40 + 130 * i
        g.box(x, 148, 125, 61, g.LIGHT if i else g.DARK)
        g.txt(x + 11, 177, value, 22, g.TEAL if i else g.WHITE, True)
        g.txt(x + 11, 197, label, 9.3, g.GREY if i else g.WHITE)
    g.sub(240, "实验记录在周期表上的分布", "按原单元素标签计数，排除代理")
    for e in data["elements"]:
        x = 40 + (e["col"] - 1) * 28.7
        y = 256 + (e["row"] - 1) * 27 + (6 if e["row"] > 7 else 0)
        cls = (
            0
            if not e["records"]
            else 1
            if not e["curves"]
            else 2
            if len(e["counts"]) == 1
            else 3
        )
        g.box(x, y, 27, 25, ("#ECF0F3", "#C2DEEA", "#80D8C4", g.TEAL)[cls])
        col = g.WHITE if cls == 3 else g.INK if cls else "#617685"
        g.txt(x + 13.5, y + 12, e["symbol"], 9, col, True, "center")
        g.txt(x + 13.5, y + 21, str(e["Z"]), 6.9, col, False, "center")
    g.txt(126, 287, "329 条可归属记录", 13, g.TEAL, True)
    g.txt(126, 306, "245 条曲线与 84 个位置，不能据此推算达标率。", 9.4, g.GREY)
    g.txt(126, 321, "实验目录以外的专题另有对照。", 9.4, g.GREY)
    for i, (color, label) in enumerate(
        [
            ("#ECF0F3", "目录无记录"),
            ("#C2DEEA", "仅位置"),
            ("#80D8C4", "有曲线 · 单标签"),
            (g.TEAL, "有曲线 · 多标签"),
        ]
    ):
        x = 40 + 130 * i
        g.box(x, 517, 10, 10, color)
        g.txt(x + 16, 526, label, 9, g.GREY)
    g.sub(565, "如果只启动两项计算和一项实验", "验收顺序见第 6–8 页")
    for i, (k, desc) in enumerate(
        [
            (
                "Fe XVII",
                "同旋量重建两码矩阵。八条线、劈裂、3C/3D 和绝对振子强度分开检验。",
            ),
            ("NiO", "用同一组杂化和屏蔽计算 L 边与 RIXS，检查自旋翻转和三条能损。"),
            (
                "首批实测",
                "同一块 NiO 采集有偏振和同步能标的双谱。Ce 优先补局域结构与变温透射。",
            ),
        ]
    ):
        g.rule(40, 582 + 32 * i, 555)
        g.txt(40, 602 + 32 * i, k, 10, g.TEAL, True)
        g.txt(116, 602 + 32 * i, desc, 10, g.INK, width=439)
    g.takeaway(
        697,
        "当前没有全面领先或端到端十倍加速的证据",
        "Fe 大空间已快 2.69 倍。只消除剩余 CI 耗时，最多再快 1.48 倍。本次未重算波函数或计时。",
    )
    finish(
        1,
        [
            ("逐元素任务", "elements.csv"),
            ("计数与来源", "inventory.json"),
            ("53 页实验对照", "../spectra_atlas/atomx_spectra_zh.pdf"),
            ("战略全文", "README.md"),
        ],
    )


def wrap(s, size):
    """Break CJK prose without splitting numbers or a unit's superscript."""
    line = ""
    width = 0
    for word in re.findall(r"[a-zA-Z0-9₀-₉⁺⁻¹²³Å+.%–−_/±]+|.", s):
        length = sum(pdfmetrics.stringWidth(v, f, size) for f, v in g.runs(word, False))
        if width + length > 500 and word not in "。，、）】":
            yield line.strip()
            line = ""
            width = 0
        width += length
        line += word
    if line.strip():
        yield line.strip()


def layout(blocks, size, h):
    out = []
    y = 148
    for block in blocks:
        if block.startswith("|"):
            cells = [line.strip("|").split("|") for line in block.splitlines()]
            out.append(("table", y, [cells[0], cells[2:]]))
            y += h * (len(cells) - 1) + 12
        elif block.startswith("### "):
            out.append(("title", y + 14, block[4:]))
            y += 25
        else:
            for s in wrap(block, size):
                out.append(("text", y + size, s))
                y += size * 1.55
            y += 5
    return out, y


def visual(i, data):
    """Additional cross-checks. No common scale across physical observables."""
    if i == 2:
        g.sub(612, "E1 已登记的电荷态占各序列的比例", "同元素多个波长只计一次")
        for j, row in enumerate(data["E1_sequences"]):
            x = 40 + 176 * j
            n, total = row["species"], row["candidates"]
            g.txt(x, 641, "N = " + str(row["electrons"]), 10, g.GREY)
            g.txt(x + 158, 641, f"{n} / {total}", 11, g.INK, True, "right")
            g.box(x, 651, 158, 8, g.GRID)
            g.box(x, 651, 158 * n / total, 8, g.TEAL)
    if i == 6:
        g.sub(
            612,
            "Cu 静态相消的两面",
            "293 K   ·   R 越低越好   ·   灰为原值，彩色为转折点",
        )
        for j, (label, a, b) in enumerate(
            [("3–7 Å⁻¹", 0.10343, 0.06897), ("7–9 Å⁻¹", 0.03966, 0.05857)]
        ):
            y = 634 + 25 * j
            g.txt(40, y + 5, label, 10, g.INK)
            g.box(100, y - 5, 2700 * a, 5, "#A9BCCA")
            color = g.TEAL if b < a else g.RUST
            g.box(100, y + 2, 2700 * b, 5, color)
            g.txt(555, y + 6, f"{a:.5f}  →  {b:.5f}", 10, color, True, "right")
    if i == 7:
        g.sub(604, "Ce 的两项实验检验", "共曲率模型占观测值的比例，右端为 100%")
        for j, (label, a, b) in enumerate(
            [("第一带样品差", 6.85, 411.97), ("陶瓷低温点吸收比", 0.09695, 0.33933)]
        ):
            y = 628 + 26 * j
            g.txt(40, y + 6, label, 10, g.INK)
            g.box(152, y - 2, 339, 10, g.GRID)
            g.box(152, y - 2, 339 * a / b, 10, g.RUST)
            g.txt(555, y + 6, f"{100 * a / b:.1f}%", 10, g.RUST, True, "right")
    if i == 10:
        t = data["fe860"]
        g.sub(576, "当前成本分布与目标总预算", "各阶段占同次端到端时间的比例")
        x = 40
        for key, tag, col in zip(
            ("ci_s", "df_s", "after_structure_s", "rest_s"),
            ("CI", "DF", "光学与核验", "其余"),
            (g.DARK, "#36648A", g.TEAL, "#496C73"),
            strict=True,
        ):
            w = 515 * t[key] / t["pair_s"]
            g.box(x, 594, w, 27, col)
            g.txt(x + w / 2, 611, tag + "  %.2f s" % t[key], 9, g.WHITE, True, "center")
            x += w
        x = 40 + 515 * t["goal_s"] / t["pair_s"]
        g.rule(40, 638, x, col=g.RUST, thick=3)
        g.rule(x, 628, x, 645, col=g.RUST, thick=2)
        g.txt(40, 662, "十倍目标总预算 4.092 s", 10, g.RUST, True)
        g.txt(
            555,
            662,
            "相对现有全程仍须快 %.2f 倍" % (t["pair_s"] / t["goal_s"]),
            10,
            g.GREY,
            False,
            "right",
        )
    if i == 11:
        g.sub(601, "用四项检查决定是否扩大计算", "每一项均须独立记录")
        for j, (tag, control) in enumerate(
            [
                ("01  先核身份", "态、样品和能零"),
                ("02  再验算符", "守恒和独立实现"),
                ("03  对照实测", "留出来源与最差项"),
                ("04  复核成本", "同题端到端计时"),
            ]
        ):
            x = 40 + 130 * j
            g.box(x, 620, 125, 48, "#EEF3F6")
            g.txt(x + 9, 638, tag, 10, g.INK, True)
            g.txt(x + 9, 657, control, 9.4, g.GREY)


def chapter(i, title, content, data):
    blocks = content.strip().split("\n\n")
    links = re.findall(r"\[(.+?)\]\((.+?)\)", blocks.pop())
    note = blocks.pop()
    if not links or not note.startswith("> "):
        raise ValueError(title)
    start(i + 1, SECTIONS[i - 1], title, blocks.pop(0))
    for size, h in (
        (11.35, 28),
        (11.1, 27),
        (10.7, 26),
        (10.4, 25),
        (10.1, 24),
        (9.8, 23),
        (9.5, 22),
        (9.2, 21),
    ):
        items, end = layout(blocks, size, h)
        if end <= {2: 592, 6: 594, 7: 586, 10: 559, 11: 584}.get(i, 685):
            break
    else:
        raise ValueError((title, end))
    for kind, y, v in items:
        if kind == "title":
            g.sub(y, v)
        elif kind == "table":
            widths = WIDTHS[i - 1]
            g.table(
                y, widths, v[0], v[1], h=h, size=9.4, left=tuple(range(len(widths)))
            )
        else:
            g.txt(40, y, v, size, g.INK, width=515)
    visual(i, data)
    headline, desc = note[2:].split("　", 1)
    g.takeaway(697, headline, desc)
    finish(i + 1, links)


def main(path):
    data = build()
    if data != json.loads((HERE / "inventory.json").read_bytes()):
        raise ValueError("Recheck coverage and strategy before rendering")
    for k, file in [
        ("DV", "dejavu/DejaVuSans.ttf"),
        ("DB", "dejavu/DejaVuSans-Bold.ttf"),
        ("CN", "droid/DroidSansFallbackFull.ttf"),
    ]:
        pdfmetrics.registerFont(TTFont(k, "/usr/share/fonts/truetype/" + file))
    os.environ.setdefault("SOURCE_DATE_EPOCH", "1798761600")
    g.c = Canvas(str(path), pagesize=(g.W, g.H), invariant=1, pageCompression=1)
    g.c.setTitle("atomx | 全谱学、全元素物理战略与路线图")
    g.c.setAuthor("atomx")
    g.c.setCreator("docs/spectra_strategy/report.py")
    cover(data)
    text = (HERE / "README.md").read_text(encoding="utf-8").split("\n## 重建与审计")[0]
    sections = text.split("\n## ")[1:]
    if len(sections) != len(WIDTHS):
        raise ValueError("review chapter list")
    for i, part in enumerate(sections, 1):
        head, body = part.split("\n", 1)
        num, title = head.split("　", 1)
        if int(num) != i:
            raise ValueError(head)
        chapter(i, title, body, data)
    g.c.save()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
