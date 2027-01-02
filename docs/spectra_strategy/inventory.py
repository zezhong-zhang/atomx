"""Recount the frozen public evidence. No spectrum values or private payloads."""

import argparse
import ast
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SNAPSHOT = "3dcf1515750267c2df5c4c23d3f30bcfb829f4d6"
ATLAS = "docs/atomic_nist_atlas_2026_10_11/export003/"
INPUT = {
    "catalog": "data/experimental_spectra/catalog.json",
    "elements": "src/atomx/constants.py",
    "nist": ATLAS + "export.json",
    "check": ATLAS + "validation.json",
    "panels": "docs/spectra_atlas/overview.json",
    "timing": "docs/spectra_atlas/fe_blocks.json",
}
# Mutually exclusive project queues, not claimed electron configurations.
QUEUES = [
    ("少电子", "H He", "离子能级与跃迁率，逐核对比反冲、尺寸与辐射项"),
    (
        "轻主族",
        "Li Be B C N O F Ne",
        "气相能标、1s 电离与振电耦合，交叉检查同位素和自旋",
    ),
    (
        "第三周期",
        "Na Mg Al Si P S Cl Ar",
        "类氦跨 Z 对照，再按样品区分浅芯、K 孔与价响应",
    ),
    ("重 s 区", "K Ca Rb Sr Cs Ba Fr Ra", "价态寿命、芯孔多通道衰变与核参数依赖"),
    (
        "3d 区",
        "Sc Ti V Cr Mn Fe Co Ni Cu Zn",
        "自由离子多重态与晶体局域杂化，联合检验 K、L 边及能损",
    ),
    (
        "中重 p 区",
        "Ga Ge As Se Br Kr In Sn Sb Te I Xe",
        "内壳双线和多电荷态复合，检查阈值与强度分支",
    ),
    (
        "4d 区",
        "Y Zr Nb Mo Tc Ru Rh Pd Ag Cd",
        "4d 开闭壳对照，联验自旋轨道劈裂和电离截面",
    ),
    (
        "镧系",
        "La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu",
        "4f、5d 和配体态竞争，联验气相、价态、温度与偏振",
    ),
    (
        "5d 区",
        "Hf Ta W Re Os Ir Pt Au Hg",
        "相对论孔态与磁相互作用，双线重心和劈裂分别验收",
    ),
    ("重 p 区", "Tl Pb Bi Po At Rn", "给定核种的 p 自旋轨道伴侣与内壳线，先核对核模型"),
    (
        "锕系",
        "Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr",
        "同位素明确后检验 5f、6d 竞争与配位，未测项单列",
    ),
    (
        "超重区",
        "Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og",
        "多核模型与相对论基组交叉，缺实验时只报预测区间",
    ),
]
SPECIAL = {
    "Fe": "Fe XVII 同旋量核对纯 DC，再联验八条线与 3C/3D。此处的 Fe 记录为 XAS。",
    "Sn": "Sn¹³⁺ 显式比较 4d 和 5s 根，先验双态，后验多电荷态 EUV。",
    "Hg": "同源 L₂、L₃ 孔态差与 Kα 劈裂联合检验，逐项排除磁响应重复计数。",
    "Cu": "固定 293 K 及变温箔全窗，在两次 APS 扫描复核路径相关损失。",
    "Ce": "Ce IV 三线约束气相，YAG 分样品检验双带、间距、123 K 强度与缺陷。",
    "Ni": "同一 NiO 轨道与屏蔽预测 L₂ 双峰、RIXS 三损失和自旋翻转。",
    "La": "四种薄膜重算局域终态和寿命，保留窗内强度及气相反序。",
    "Si": "两组椭偏原坐标与有限动量能损联验，冻结光学速度算符。",
    "Ar": "类氦 2p、3p 同验，分列两种 3p 标尺与径向截断。",
    "Yb": "Yb⁺ 五态同根跟踪，检验芯关联与虚空间交叉差，另测中性 Kα。",
    "Ne": "用 Ne⁺ K 孔宽度校验 Auger 分支，随后比较 XFEL 末态布居。",
    "N": "N₂ 六个入射点同验全窗与去弹性窗，单列退化点。hBN 另列。",
}
OTHER = {"Survey": "XPS", "B,N": "EELS"}


def elements():
    tree = ast.parse((ROOT / INPUT["elements"]).read_bytes())
    (names,) = [
        ast.literal_eval(a.value)
        for a in tree.body
        if isinstance(a, ast.Assign)
        and any(
            isinstance(t, ast.Name) and t.id == "chemical_symbols" for t in a.targets
        )
    ]
    if names[0] != "X" or len(names) != 119 or len(set(names)) != 119:
        raise ValueError("expected 118 unique element symbols")
    return names[1:]


def positions(z):
    """Row and column in the detached-f layout. No group assignment for f."""
    if z == 1:
        return 1, 1
    if z == 2:
        return 1, 18
    for row, first in enumerate([3, 11, 19, 37, 55, 87], 2):
        col = z - first + 1
        if row < 4 and col > 2:
            col += 10
        if row >= 6 and col >= 3:
            if col <= 17:
                return row + 2, col
            col -= 14
        if col <= 18 and z < [0, 0, 11, 19, 37, 55, 87, 119][row]:
            return row, col
    raise ValueError(z)


def summarize(rows):
    return dict(
        records=len(rows),
        scans=len({r["scan_id"] for r in rows}),
        curves=sum(r["kind"] == "curve" for r in rows),
        positions=sum(r["kind"] == "line" for r in rows),
        digitized=sum(bool(r.get("conditions", {}).get("digitized")) for r in rows),
        local=sum(r["access"] == "local" for r in rows),
    )


def inventory(rows, names):
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("repeated record")
    selected = []
    ions = Counter()
    techniques = sorted({r["technique"] for r in rows})
    for r in rows:
        s = r["element"]
        if s not in names and OTHER.get(s) != r["technique"]:
            raise ValueError(f"review target {s}")
        if r["kind"] not in ("line", "curve", "proxy") or r["access"] not in (
            "local",
            "bundled",
        ):
            raise ValueError(r["id"])
        if r["kind"] == "proxy":
            continue
        if r["technique"] == "Atomic E1":
            z, q = r["conditions"]["Z"], r["conditions"]["charge"]
            if r["channel"] != "observed" or not 0 <= q < z or names[z - 1] != s:
                raise ValueError("check observed species")
            ions[z, q] += 1
        if s in names:
            selected.append(r)
    queues = {s: (label, task) for label, group, task in QUEUES for s in group.split()}
    if set(names) != queues.keys() or sum(len(g.split()) for _, g, _ in QUEUES) != len(
        names
    ):
        raise ValueError("invalid queue partition")
    table = []
    for z, s in enumerate(names, 1):
        target = [r for r in selected if r["element"] == s]
        queue, task = queues[s]
        row, col = positions(z)
        table.append(
            dict(
                Z=z,
                symbol=s,
                queue=queue,
                row=row,
                col=col,
                **summarize(target),
                counts=dict(Counter(r["technique"] for r in target)),
                curve_counts=dict(
                    Counter(r["technique"] for r in target if r["kind"] == "curve")
                ),
                E1_q=[q for a, q in sorted(ions) if a == z],
                proposal=SPECIAL.get(s, task),
                ids=sorted(r["id"] for r in target),
            )
        )
    by_technique = {}
    for t in techniques:
        part = [r for r in selected if r["technique"] == t]
        others = [
            r
            for r in rows
            if r["technique"] == t and r["element"] in OTHER and r["kind"] != "proxy"
        ]
        by_technique[t] = dict(
            **summarize(part),
            elements=len({r["element"] for r in part}),
            unassigned=len(others),
            proxies=sum(r["technique"] == t and r["kind"] == "proxy" for r in rows),
        )
    levels = Counter(len(t["counts"]) for t in table)
    curves = Counter(r["element"] for r in selected if r["kind"] == "curve")
    return dict(
        elements=table,
        techniques=by_technique,
        assigned=summarize(selected),
        directory=summarize(rows),
        labels={r["id"]: r["technique"] for r in selected},
        breadth={str(n): v for n, v in sorted(levels.items())},
        curve_elements=len(curves),
        top_curves=dict(curves.most_common(6)),
        unassigned={
            k: sorted(
                r["id"] for r in rows if r["element"] == k and r["kind"] != "proxy"
            )
            for k in OTHER
        },
        proxy_ids=sorted(r["id"] for r in rows if r["kind"] == "proxy"),
        E1_sequences=[
            dict(
                electrons=n,
                candidates=len(names) + 1 - n,
                species=sum(z - q == n for z, q in ions),
                lines=sum(v for (z, q), v in ions.items() if z - q == n),
            )
            for n in sorted({z - q for z, q in ions})
        ],
    )


def timing(rows):
    """Serial, non-overlapping components of the archived 860-CSF ABBA only."""
    if [r["engine"] for r in rows] != ["orbital", "pair", "pair", "orbital"] or any(
        r["result"]["n_csf"] != 860 or max(r["load"]) >= 16 for r in rows
    ):
        raise ValueError("wrong timing cohort or load")
    a, b, c, d = rows
    base, current = mean([a["wall"], d["wall"]]), mean([b["wall"], c["wall"]])
    ci, df = [mean(sum(r["stages"][k]) for r in (b, c)) for k in ("ci", "df")]
    response = mean(
        r["result"]["clock"]["wall"] - r["result"]["clock"]["structure"] for r in (b, c)
    )
    rest = current - ci - df - response
    if min(rest, ci, df, response) <= 0:
        raise ValueError("review stage decomposition")
    return dict(
        original_s=base,
        pair_s=current,
        ci_s=ci,
        df_s=df,
        after_structure_s=response,
        rest_s=rest,
        goal_s=base / 10,
        relative_to_pair_if_free={
            "ci": current / (current - ci),
            "ci_df": current / (current - ci - df),
            "ci_df_after_structure": current / rest,
        },
    )


def build():
    def read(name):
        return json.loads((ROOT / INPUT[name]).read_bytes())

    data = inventory(read("catalog")["records"], elements())
    nist, check = read("nist"), read("check")
    if not check["passed"] or check["all_species"] != sum(
        t["Z"] for t in data["elements"]
    ):
        raise ValueError("species denominator changed")
    return dict(
        snapshot=SNAPSHOT,
        sha256={
            p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
            for p in INPUT.values()
        },
        **data,
        historic_panels=dict(
            Counter(r["kind"] for r in read("panels")["catalog"]["records"])
        ),
        historical_nist=dict(
            species=check["all_species"],
            with_assets=check["spectra_with_assets"],
            **nist["counts"],
            statuses=nist["history_statuses"],
        ),
        fe860=timing(read("timing")["sd"]["runs"]),
    )


PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>atomx · 全元素实验谱地图</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f7f8;color:#132e44;font:16px/1.6 system-ui,sans-serif}
main{width:min(1180px,96%);margin:2em auto}header,.bar,nav,.legend{display:flex;align-items:center;flex-wrap:wrap;gap:12px}
header,.bar{justify-content:space-between}a,label,b{color:#006b66}h1,h2,p{margin:.25em 0}h1{font-size:clamp(22px,4vw,36px)}
summary,button,select{cursor:pointer}select,input,section{background:white;border:1px solid #cedde2;border-radius:6px;padding:8px;font:inherit}
section{margin-top:14px;padding:16px}small,.note{color:#445e71}.note{font-size:14px}
#grid{display:grid;grid-template:repeat(9,55px)/repeat(18,1fr);min-width:835px;gap:4px;padding:6px}
.scroll{overflow:auto}button{border:none;border-radius:5px;background:#eaf0f3;color:#476175;font-size:17px;font-weight:bold}
button span{display:block;font-weight:400;font-size:12px}button[aria-pressed=true],button:hover,button:focus-visible{outline:3px solid #b23f16}
.k1{background:#c4dfe9;color:#143957}.k2{background:#80d8c4;color:#073f42}.k3{background:#006a66;color:white}
i{font-style:normal;font-size:14px;border-radius:3px;padding:1px 8px}.legend{margin:8px 6px}#stats{font-size:19px}
#meta{grid-area:1/4/4/13;align-self:center;text-align:center}#detail{border-left:5px solid #006a66}#ids{overflow-wrap:anywhere;font-size:13px}
@media(max-width:600px){main{margin-top:.8em}section{padding:10px}.scroll{margin:0 -8px}}
</style>
<main>
<header><b>ATOMX　/　光谱战略　 ·　3dcf1515</b><nav><a href="strategy_zh.pdf">路线图 PDF</a>
<a href="elements.csv">逐元素 CSV</a><a href="../spectra_atlas/index.html">实验对照</a></nav></header>
<h1>哪些元素已有实验记录？</h1>
<p>按目录中的单一元素标签统计。数字表示记录数，颜色表示证据类型。空白项仍可查看建议任务。</p>
<section><div class="bar"><label>谱种 <select id="family"><option value="">全部谱种</option></select></label>
<label>查找 <input id="find" size="10" placeholder="Ce 或 58"></label>
<b id="stats" aria-live="polite"></b></div>
<div class="scroll"><div id="grid"><div id="meta">
<strong>118 元素　·　9 种目录标签</strong>
<p class="note">全部非代理单元素记录中，245 条为曲线，84 条为位置。<br>同扫通道共享扫描键，数量不能衡量实验独立性或理论精度。</p></div></div></div>
<div class="legend"><i style="background:#eaf0f3">无该类记录</i><i class="k1">仅线位或带位</i>
<i class="k2">有曲线 · 单一谱种</i><i class="k3">有曲线 · 多种标签</i><span class="note">每格下方为 Z 和记录数</span></div>
</section>
<section id="detail"><div aria-live="polite"><h2 id="title"></h2><p id="counts"></p><p id="task"></p></div>
<details><summary>查看选中谱种的记录编号</summary><p id="ids"></p></details></section>
<section><div class="bar"><b>等电子序列　/　仅 Atomic E1 实测波长</b>
<label>电子数 N <input type="number" min="1" max="118" id="electrons" value="2"></label></div>
<p id="seq" aria-live="polite"></p>
<p class="note">按 N = Z − q 统计，q 为气相离子电荷。排除裸核与负离子，晶体价态另验。没有登记的序列并不表示无文献。</p></section>
<p class="note">目录共 353 条。8 个代理、14 个 XPS 总览与 2 个 hBN 联合标签独立保留，不分摊。含 6 条数字化曲线。
<a href="inventory.json">统计与指纹</a> · <a href="../../data/experimental_spectra/catalog.json">原始目录</a></p>
<noscript>查看元素详情需要 JavaScript，也可下载上方 CSV 或 PDF。</noscript>
</main>
<script>
const data = PAYLOAD;
const $ = id => document.getElementById(id);
let active = 58;
for (const key of Object.keys(data.techniques)) $('family').add(new Option(key,key));
const grid = $('grid');
for(const e of data.elements){
 const btn=document.createElement('button');
 btn.style.gridArea=e.row+' / '+e.col;
 btn.id='Z'+e.Z;
 btn.append(e.symbol,document.createElement('span'));
 btn.onclick=()=>{active=e.Z;$('find').value='';render()};
 grid.append(btn);
}
function render(){
 const key=$('family').value, query=$('find').value.trim().toLowerCase();
 const hit=data.elements.find(e=>e.symbol.toLowerCase()===query || String(e.Z)===query);
 if(hit)active=hit.Z;
 let el=0, total=0;
 for(const e of data.elements){
  const n=key?(e.counts[key]||0):e.records;
  if(n)el++;
  total+=n;
  const btn=$('Z'+e.Z), curves=key?e.curve_counts[key]:e.curves;
  btn.className=!n?'':!curves?'k1':!key && Object.keys(e.counts).length>1?'k3':'k2';
  btn.lastChild.textContent=e.Z+' · '+(n||'—');
  btn.title=e.symbol+'　'+n+' 条';
  btn.setAttribute('aria-pressed',String(active===e.Z));
  if(active!==e.Z)continue;
  if(hit)btn.scrollIntoView({block:'nearest',inline:'center'});
  const fields=Object.entries(e.counts).map(([k,v])=>k+' '+v).join('　')||'目录无单元素记录';
  $('title').textContent=e.symbol+'　/　Z = '+e.Z+'　·　'+e.queue+'　·　'+(key||'全部')+' '+n+' 条';
  $('counts').textContent='全部标签　'+fields+'　｜　'+e.scans+' 个扫描键，'+e.local+' 条需本地数据';
  $('task').textContent='建议检验　'+e.proposal;
  $('ids').textContent=e.ids.filter(id=>!key||data.labels[id]===key).join('　·　')||'无记录';
 }
 $('stats').textContent=query&&!hit?'请用元素符号或原子序数':el+' 个元素　/　'+total+' 条记录';
}
function sequence(){
 const n=Number($('electrons').value);
 if(!Number.isInteger(n)||n<1||n>118){$('seq').textContent='请输入 1 到 118 的整数';return}
 const ions=data.elements.filter(e=>e.E1_q.includes(e.Z-n));
 $('seq').textContent=ions.length+' / '+(119-n)+' 个原子或离子有登记　'+ions.map(e=>e.symbol+' (q='+ (e.Z-n)+')').join('　');
}
$('family').onchange=render;$('find').oninput=render;$('electrons').oninput=sequence;
render();sequence();
</script></html>
"""


def write(directory):
    data = build()
    directory.mkdir(exist_ok=True, parents=True)
    (directory / "inventory.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    columns = [
        "Z",
        "symbol",
        "queue",
        "records",
        "scans",
        "curves",
        "positions",
        "digitized",
        "local",
    ]
    with (directory / "elements.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow([*columns, *data["techniques"], "E1_q", "proposal"])
        for e in data["elements"]:
            w.writerow(
                [
                    *(e[k] for k in columns),
                    *(e["counts"].get(t, 0) for t in data["techniques"]),
                    " ".join(map(str, e["E1_q"])),
                    e["proposal"],
                ]
            )
    page = PAGE.replace(
        "PAYLOAD", json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    )
    (directory / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    write(parser.parse_args().directory)
