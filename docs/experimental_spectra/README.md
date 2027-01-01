# atomx 实验谱库

[逐条目录](../../data/experimental_spectra/catalog.json) · [公开数值包](../../data/experimental_spectra/points.npz) · [Python 接口](../../src/atomx/reference_data/spectra.py) · [命令行](../../scripts/experimental_spectra.py) · [全谱评测](../spectra_atlas/README.md)

实验谱库保留测量值、物理量和来源。要判断计算精度，请另看全谱评测。库内一条记录表示一条通道曲线、代理谱或单个实验线位。同一探测条件下的多通道可能共享扫描，研究中衍生的多个窗口和多个能量零点不重复入库。

![公开副本中的 293 K 铜箔及其论文和数据记录](preview.png)

## 现有覆盖

v1 共有 353 条记录，指向 86 个不同的数据或附件链接。其中 261 条实验曲线（含 6 条从论文图中数字化的相对强度）、8 条代理谱、30 个结合能、25 个发射能、25 个真空波长及 4 个近似吸收带位置，共 135,044 个采样点或线位。扫描键有 313 个，12 组锶多通道、15 组铬样品/参考箔、四组 PEY/TEY 和一组 Si 光学常数各共享一条扫描。两个 Ce:YAG 样品的两条带分别共享本样品的扫描键。离散线位各有独立的记录键，不推断其采集次数。上游已归一化、已扣背景或由透射强度转换的曲线保留处理说明。数量不能解释为独立实验数，也不表示已经完成 atomx 验证。

|谱种|实测曲线|其他记录|原始出处与处理边界|
|---|---:|---:|---|
|XAS|93|8 个代理|[XASLIB](https://www.xaslib.xrayabsorption.org/spectrum/91/) 的 Cu、CeO₂、9 条 APS 硫 K 边荧光扫描、15 对 SSRL 铬 K 边样品与参考箔及 34 条锶 K 边曲线；NIMS 的 CeO₂ 与 L 边。Fe 的 [f₂](https://doi.org/10.5281/zenodo.10823180) 和 [Cu 参考谱](https://doi.org/10.5281/zenodo.18142209) 为代理，限谱形对照|
|XANES|22|—|[Wibowo 等实验集](https://doi.org/10.5281/zenodo.7837362)和[对应论文](https://doi.org/10.1021/acs.jpcc.3c04704)。九种固体各含 P K 与 L₂,₃ 边，另有四条水溶液 K 边。沿用发布的归一化|
|EXAFS|21|—|[Kuzmin 铜箔十温](https://doi.org/10.5281/zenodo.15127434)为 k²χ。[Kuzmin 与 Žguns 的 NiO 十一温](https://doi.org/10.5281/zenodo.19785544)仅保留第 1 列 k 和第 3 列 chi_exp。k 权重未说明，禁止据此作绝对振幅比较|
|EELS|4|—|EELS DB 的 [Cu](https://eelsdb.eu/spectra/copper-2/) 与 [hBN](https://eelsdb.eu/spectra/hexagonal-boron-nitride-2/) 各有芯损和低损。保留原始 EMSA 横轴、带符号信号和配对编号。hBN 芯损一条覆盖 B 与 N|
|XPS|109|30 个线位|[Píš 的 Li 掺杂 MoS₂](https://doi.org/10.5281/zenodo.7709466)和[论文](https://doi.org/10.1021/acs.chemmater.3c00669)。采用三个 ZIP 中各自配对的 DAT、元数据，未重复导入 VAMAS。另有 [CORE65 表 S1](https://doi.org/10.1021/acs.jpclett.9b03423.s001) 中 18 分子 30 个绝对结合能，表内参考编号逐项记录。甲酸、臭氧及乙腈的不等价位点分别保存|
|XES|0|25 个线位|[NIST X 射线跃迁能数据库](https://physics.nist.gov/PhysRefData/XrayTrans/)的 Direct 列。Mg、Ar、Ca、Zn、Kr、[Sr、Pd、Cd、Xe、Ba](../nist_next/nist.json)、[Yb、Hg](../nist_poles/independent.md) 各有 KL₂ 和 KL₃ 两条，Ne 两行指向同一条未分辨的 KL₂,₃ 线，合计一次。保留原不确定度和参考编号|
|Atomic E1|0|25 个线位|[NIST ASD](https://physics.nist.gov/PhysRefData/ASD/lines_form.html) 十个类氦体系的 2p、3p 亮线及中性 Ne 两条 3s 线，另加三条 Ce IV 线。只保留实测真空波长 nm，附源表散列、可用能级 ID、文献代码及可用不确定度。推荐 f 留在[独立对照](../nist_causal/gw.md)，没有将 Ritz 或强度当作实验观测|
|Optics|2|4 个近似带位|[Aspnes 与 Studna](https://doi.org/10.1103/PhysRevB.27.985) 的 Si(111)，室温，n 型 2.3×10¹⁴ cm⁻³。取 [refractiveindex.info 数据表](https://raw.githubusercontent.com/polyanskiy/refractiveindex.info-database/master/database/data/main/Si/nk/Aspnes.yml)全部 46 个波长，保留 0.2066–0.8266 μm 原坐标及无量纲折射率 n、消光系数 k。另有两组 Ce:YAG 单晶吸收带|
|RIXS|10|—|[Siewierska 等数据集](https://doi.org/10.5281/zenodo.17701942)与[Kusch 等图 1B](https://www.nature.com/articles/s41598-026-74863-z#Fig1)。四种薄膜各取 214 点 La N₄,₅ 能损切片，入射能 101.8 ± 0.1 eV，排除拟合列。另有六个入射能量下的气相氮能损曲线。尚未收录二维图|

**数据边界**　仓库含 327 条数值记录，合计 121,716 点，包括 243 条公开曲线及 84 个已逐项核对的实验位置。其余 26 条只分发目录、摘要与指纹，配齐本地数据后可全部载入。原始文件和含本机数据的 SQLite、HTML 不进入 Git。此版本尚无 XES 整条谱形、XMCD 和时间分辨实测谱。

- 公开曲线中 164 条标有 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，包括 NIMS 的 [Ce L₃](https://doi.org/10.48505/nims.1685) 和 [Ce L₂](https://doi.org/10.48505/nims.1658)。另有 77 条 [XASLIB CC0](https://docs.xrayabsorption.org/xaslib/license.html) 和 2 条 [refractiveindex.info CC0](https://github.com/polyanskiy/refractiveindex.info-database)。再使用时保留作者、原始链接、许可与改动说明。具体归属与处理见每条记录的 `citation`、`url`、`paper_url`、`license`、`processing`。
- 本机载入 22 条旧看板 L 边记录，包括 [BL-11](https://doi.org/10.48505/nims.3338) 四次扫描的 PEY 和 TEY、[SAGA-LS](https://doi.org/10.48505/nims.4191) 六条未校准 TEY 以及八条代理。两组 NIMS 条目分别标有 CC BY 4.0 和 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)，沿用原 L 边评测本机读取的做法。`atlas_label` 和材料名对应[评测档](../spectra_atlas/matched.json)，22 条与评分输入的数值指纹完全相同。
- 四份 EELS 的再分发许可未确认，保留本机。CORE65、NIST 和徐等的吸收带只引用已核对的实验线位事实，不附论文或原始表格。打包时逐项比对元数据和数值摘要。`unverified` 表示未确认原作品的分发许可。`access` 表示本项目的打包选择，不能代替原条款。

## 入库与验收

1. 先查目录和原始论文或数据库，冻结样品、仪器、坐标、单位、通道和选取条件。至少记录可定位的 DOI 或原链接、作者、图表或列号、许可、处理方式、来源字节和数值的两种 SHA-256。注明散列覆盖原件还是转录件。未知量留空。受限资料仅在本机使用，公开包的事实例外须逐项核对。
2. 先分来源和采集批次，再划分开发集与独立复核集。共享采集的通道或带峰共用 `scan_id`。同图多扫描仍属同一来源。不得把同一曲线的切窗、重采样、不同能量零点或数据库副本当作新增实测。保留负值和原始坐标，区分原始计数、图上数字化、代理、推断归属和理论。理论结果和参考算法另存。
3. 在 [来源导入器](../../scripts/experimental_sources/) 选取实验列。先写入新目录，在新 SQLite 文件中执行下文的 build 和 verify，逐点重放来源，抽查错误列、来源漂移、重复、缺权限和负值。保留旧版本的数值和元数据指纹。数据变更同时更新导入器、离线包、计数、测试和使用方。
4. 评分前固定匹配、窗口、能量零点、归一和失效判据，预测只读物理输入。逐样品、逐谱报告结果和失败，分离实验不确定度与网格误差。性能验收覆盖输入、求解、合成与评分。记录硬件、线程、冷暖、墙钟、CPU、内存及未包含的阶段。改变物理任务时只并列总耗时。

### YAG 的 Ce、Mg 共掺补充记录

[Zapadlík 等图 2 附近的正文](https://doi.org/10.1016/j.omx.2022.100165)给出 Ce³⁺ 约 458、340 nm 两个吸收极大和 Ce⁴⁺ 约 330 nm 的吸收起始。[本地转录](../branch_physics/ce_mg.json)只保存位置事实、样品和来源信息。三个位置合为一个论文系列，归入开发集。不同浓度、峰位和吸收起始不构成三次盲测。退火温度的文本提取有歧义，未填值。转录文件和每条数值分别校验指纹，不分发论文图或曲线。

[增量导入器](../../scripts/experimental_sources/ce_mg.py)以冻结 v1 为底，在新路径执行 `python -m scripts.experimental_sources.ce_mg yag.sqlite`，然后 `python -m scripts.experimental_spectra --db yag.sqlite verify`。公开数据合计 356 条目录、330 条有数值、121,719 点，v1 包与普通 build 输出不变。详见[电荷扇区和对照条件](../branch_physics/ce_ct.md)。

### 无共掺 EFG 单晶补充

[Páterek 等 2019 年论文](https://www.sciencedirect.com/science/article/pii/S0022231318323597)第 2 节及图 2 附近的正文给出未共掺对照的样品信息与两条带位。[本地转录](../branch_physics/ce_efg.json)只含位置事实、来源和样品元数据。450、340 nm 来自同一块 Ho 系列 x=0 的 Ce:YAG 晶体，按一组外部回顾性观测处理，未收录曲线或推定其不确定度。

[导入器](../../scripts/experimental_sources/ce_efg.py)在新路径执行 `python -m scripts.experimental_sources.ce_efg efg.sqlite`，再用 `python -m scripts.experimental_spectra --db efg.sqlite verify` 核对。冻结 v1 加上上述 Mg 系列三条和 EFG 两条，共 358 条目录、332 条有数值、121,721 点。默认 v1 构建保持不变。参见[逐样品复核](../branch_physics/ce_mg.md)。

### Ce 单掺液相外延膜补充

[Gorbenko 等 2023 年论文](https://www.mdpi.com/1996-1944/16/5/1869)表 1 的样品 1 为 YAG 衬底上的液相外延单晶膜。4.1 节图 3 曲线 1 的两个室温吸收极大值是 458.5 和 340 nm。[转录](../branch_physics/ce_film.json)保留同一试样标识、成分、出处和许可。两条位置合计一组外部回顾性迁移检查。未录入 Mg/Si 共掺曲线的紫外宽峰，未推定其起始点。

[导入器](../../scripts/experimental_sources/ce_film.py)在新路径执行 `python -m scripts.experimental_sources.ce_film film.sqlite`，再以 `python -m scripts.experimental_spectra --db film.sqlite verify` 复核。冻结 v1 加上 Mg、EFG 和薄膜三组补充共 360 条，334 条有数值，121,723 点。默认构建未变。[逐样品检验](../branch_physics/ce_screen.md)保留共用结构假设及各样品误差。

#### 同一薄膜的吸收曲线

[参考膜图 3 的原图](https://mdpi-res.com/materials/materials-16-01869/article_deploy/html/images/materials-16-01869-g003.png)署名 V. Gorbenko 等，Materials 16 (2023) 1869，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。[提取器](../../scripts/experimental_sources/ce_absorbance.py)对橙色虚线的每一段取像素质心，按横轴线性和纵轴对数标尺转回 nm 与相对吸光度。[数据表](../branch_physics/ce_absorbance.csv)保留像素坐标和 56 个换算点。图像和表格各有独立 SHA-256。点间距不等，不作原始仪器采样或逐像素不确定度解释。数据库内不减背景、不平滑。曲线与上述峰位共享 `yag-gorbenko-2023-fig3-1`，任何训练与验证划分应整组移动。

新路径执行 `python -m scripts.experimental_sources.ce_absorbance observations.sqlite` 和 `python -m scripts.experimental_spectra --db observations.sqlite verify`，含粉末系列共 363 条，337 条有数值，121,781 点。若持有原图，可运行 `python -m scripts.experimental_sources.ce_absorbance verify-png path/to/g003.png` 核验像素提取。默认库保持冻结。[验收报告](../branch_physics/ce_lowdin.md)列出波数轴积分窗与背景敏感性。

### Ce IV、Ce:YAG 和 N₂

[来源导入器](../../scripts/experimental_sources/ce_n2.py) 增加 13 条、871 个点或位置。旧 340 条目录与数值指纹保持原样。

- [Ce IV](../branch_physics/ce_lines.json) 三条为 NIST ASD L7359 实测真空波长。按 L3974 能级差在 1 cm⁻¹ 内唯一匹配，归属为项目推断，未使用 Ritz 波长。另存两份 NIST 表的散列。有官方 TSV 时可运行 `python -m scripts.experimental_sources.ce_n2 output/nist_spectra`。
- [Xu 等图 1](https://doi.org/10.1016/j.optmat.2006.11.043) 约 460、340 nm，另以 [Assylbayev 等图 1 与 §3.1](https://doi.org/10.3390/cryst15080683) 约 2.7、3.65 eV 作独立样品复核。均为辐照前的单晶。后者为室温、0.5 at.% Ce，保留[转录件](../branch_physics/yag_transfer.json)及原单位。两组散列分别针对库中转录文件，不能当成出版物散列。没有逐点曲线或误差条。相近的名义峰位不能验证 1% 实验精度。
- N₂ 的 [Kjellsson 等图 3 右板](https://doi.org/10.1103/PhysRevA.103.022812) 含 6 条各 144 点的气相无泵曲线，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 取实验标记，逐条扣除负能损背景。保留 PDF 与[数字化 CSV](../branch_physics/rixs_n2.csv) 各自的散列。完整数字化步骤及评分窗口见[振电说明](../branch_physics/rixs.md)。6 条曲线不构成跨论文盲测。

### Ce 粉末吸收与同系列衍射

[Nakamura 等](https://pmc.ncbi.nlm.nih.gov/articles/PMC9051217/)图 9 正文从漫反射报告约 460、355 nm 的吸收位置。两条记录共享一个扫描标识。表 1 提供 x = 0.006、0.17、0.21 的三个结构，未给出三个独立的精确峰对。[转录](../branch_physics/ce_series.json)还记录了 [George 等](https://doi.org/10.1021/cm401598n)表 1 的结构迁移输入。这些晶格信息不计为光谱点，图 8 的激发极大值不计为吸收。

在新路径运行 `python -m scripts.experimental_sources.ce_series series.sqlite` 和 `python -m scripts.experimental_spectra --db series.sqlite verify`。[可选导入器](../../scripts/experimental_sources/ce_series.py)含 Mg、EFG、薄膜及本系列，合计 362 条、336 条有数值、121,725 点。保留 v1 默认构建与所有旧子集的指纹。[逐样品验收](../branch_physics/ce_outer.md)区分平均衍射、局域结构和约值观测。

## 从仓库离线建库

从仓库根目录执行。命令使用已有环境，无隐式下载。建库及页面生成要求新文件名，保护已存在的本机补充数据。打开生成的 HTML 可按材料、元素、谱种、文章 DOI 或数据库记录检索，查看原始单位、点值、来源，下载 CSV 与 JSON。页面为生成时的快照。

```bash
export PYTHONPATH=src:.
out=$(mktemp -d)
db="$out/measurements.sqlite"
.venv/bin/python -m scripts.experimental_spectra --db "$db" build
.venv/bin/python -m scripts.experimental_spectra --db "$db" verify
.venv/bin/python -m scripts.experimental_spectra --db "$db" browse "$out/index.html"
.venv/bin/python -m scripts.experimental_spectra --db "$db" list --technique EXAFS --material Cu
.venv/bin/python -m scripts.experimental_spectra --db "$db" export zenodo-15127434-293k > "$out/cu.csv"
.venv/bin/python -m scripts.experimental_spectra --db "$db" list --technique XES --material Ne
.venv/bin/python -m scripts.experimental_spectra --db "$db" export si-aspnes-studna-1983-k > "$out/si-k.csv"
```

默认路径为 `output/experimental_spectra/spectra.sqlite`。目录与坐标通过主键关联，SQLite 可直接查询。

```sql
SELECT id, temperature_K, signal, n, url, paper_url, locator
FROM spectra WHERE material='Cu' AND technique='EXAFS' AND available=1
ORDER BY temperature_K;

SELECT x,y FROM points WHERE spectrum_id='zenodo-15127434-293k' ORDER BY i;
```

```python
from atomx.reference_data import spectra

with spectra.connect("output/experimental_spectra/spectra.sqlite") as con:
    for row in spectra.find(con, technique="RIXS", available=1):
        meta, energy_loss_eV, intensity = spectra.read(con, row["id"])
        print(meta["material"], meta["url"], len(energy_loss_eV))
```

`available=0` 只有目录，取数会明确报缺原件。线位返回一个横坐标与 `y=None`。不生成虚构的峰形、强度或误差条。图形、CLI 和数值接口不会自行拟合能移、变权、裁剪负数或归一化。

## 本机补充与溯源

`--xas-root` 接收已有的 hyper-xas 数据目录，包含 `nims_raw_data/<UUID>/` 内的谱文件及其 `metadata.json`，以及 `zenodo/` 下两份 L 边归档。逐条路径在目录的 `locator` 内。[EELS 重放说明](../spectra_tier2/eels/README.md)列出四个下载地址，可用原 MSA 文件名或 `21611.txt`、`21614.txt`、`21634.txt`、`21635.txt`。两组选项可独立使用。HTML 内嵌所读取的点列，含本机数据时勿公开。

```bash
.venv/bin/python -m scripts.experimental_spectra --db "$out/full.sqlite" build \
  --xas-root "$XAS_ROOT" --eels-dir "$EELS_DIR"
.venv/bin/python -m scripts.experimental_spectra --db "$out/full.sqlite" browse "$out/full.html"
```

如需从所有原件重新生成发布包，另将 [Fig_1_B.csv](https://zenodo.org/records/17701942/files/Fig_1_B.csv) 放入 `$RIXS_DIR`。XAS 根目录还需 XASLIB 的 #89、#271、下列 9 份硫、15 份铬和 16 份锶 K 边 XDI、NIMS 的两份 CeO₂、Zenodo 的两份 EXAFS 压缩包、7837362 的 22 个 TXT、7709466 的三个 XPS ZIP。Zenodo 文件名遵循本机库的 `<记录号>_<原文件名>`。重建到空目录后核对，不直接覆盖发布包。

```bash
.venv/bin/python -m scripts.experimental_sources.freeze "$XAS_ROOT" "$EELS_DIR" "$RIXS_DIR" "$out/review"
diff -u data/experimental_spectra/catalog.json "$out/review/catalog.json"
cmp data/experimental_spectra/points.npz "$out/review/points.npz"
ATOMX_XAS_ROOT="$XAS_ROOT" .venv/bin/python -m pytest -q tests/test_experimental_*.py tests/test_spectra_atlas.py
```

`sha256` 指向 `locator` 所列文件或压缩包内成员。原 202 条记录保持原有来源、访问权限及数值指纹。CORE65 原 14 条来自 [core65.json](../spectra_tier2/xps/core65.json)，原附件的哈希存于 `conditions.table_sha256`。MoS₂ 的 DAT 和对应元数据分别核验。

[新增导入器](../../scripts/experimental_sources/non_xas.py)的 43 条记录均以实验原件为准。`sha256` 与 `conditions.table_sha256` 指向原附件、NIST 元素表或 Aspnes.yml，`locator` 给出相应行列。

- [xps.json](../non_xas/xps.json) 中仅取 16 个实验值。核对 CORE65 附件和坐标文件的摘要，再按 CAS、位点、`experiment_eV`、`reference` 四元组排序，用无多余空白的 UTF-8 JSON 计算 SHA-256。计算软件版本和理论线位不参与实验身份。
- [初始组](../non_xas/nist.json)、[Sr 至 Ba 组](../nist_next/nist.json)、[Yb 和 Hg 组](../nist_poles/independent.json) 中仅取 `direct_eV`，Ne 两行的能量、不确定度及出处均须一致。NIST 的 `conditions.direct_unc_eV`、`conditions.ref` 与 `conditions.blend` 保留原表含义。
- [si.npz](../non_xas/si.npz) 只使用 `nk` 三列和 Aspnes.yml 的摘要，未打包计算得到的介电函数。

`data_sha256` 为小端 float64，按全 x 后全 y 计算，线位仅 x，数值零统一为 +0。保留输入的离散网格，例如 NiO 300 K 的 k 与理想步长网格相差最多约 4×10⁻¹² Å⁻¹。L₂ 的 CeO₂ 文件只删除了完全重复的 237 个末行。更新 BL-11 读取器的许可说明后重放原评测，只有读取器源码指纹改变。

从 318 条到 340 条时新增 22 条 Atomic E1，原 318 条目录和数值指纹保持不变。[源表提取器](../../scripts/experimental_sources/atomic.py)通过 `python -m scripts.experimental_sources.atomic output/nist_spectra/official_line_details` 重建[逐线核对文件](../nist_causal/gw_lines.json)。Ar 2p 的文献独立精密能量用于评分，未覆盖 ASD 观测。

前次新增 14 条 XES，保持原 304 条记录不变。在 NumPy 2.2.6 上全量复建，318 条原件与来源元数据匹配，292 条打包数值中 284 条逐位一致，另 8 条旧 Cr 谱（#48、49、75、76、76-ref、77、82、82-ref）对数运算相差至多 1 ULP，最大绝对差 4.44×10⁻¹⁶。保留原数值与哈希，不能将跨环境的重建包当作发布包的逐字节副本。

## APS 硫 K 边荧光

Matt Newville 在 XASLIB 发布的 [CaS #154–157](https://www.xaslib.xrayabsorption.org/spectrum/154/)、[MgS #162–165](https://www.xaslib.xrayabsorption.org/spectrum/162/) 和 [NiSO₄ #167](https://www.xaslib.xrayabsorption.org/spectrum/167/) 共 9 次扫描，2,664 个点，均为 APS 13-ID-E 室温测量。重复扫描分别保留，不代表 9 个独立样品。每次取原始 XDI 第 1 列能量（eV）和第 2、3 列之比 `ifluor/i0`，不是网站绘图用的归一化曲线或绝对 μ。未校正自吸收，未推断厚度或仪器展宽。

原件保存为 `$XAS_ROOT/xaslib/<编号>_<原文件名>`（见各条 `locator`），不要将绘图数据另存作原件。[导入器](../../scripts/experimental_sources/xafs.py) 校验文件摘要、列名及入射监视器。用 `ATOMX_XAS_ROOT="$XAS_ROOT" .venv/bin/python -m pytest -q tests/test_experimental_xafs.py -k sulfur` 独立重放本批，无需其余来源。

## SSRL 铬 K 边透射与同步参考

XASLIB 收录的 Matt Newville 在 SSRL 2-3 的数据：[Cr₂O₃ #43–49](https://www.xaslib.xrayabsorption.org/spectrum/43/)、[K₂CrO₄ #72–77](https://www.xaslib.xrayabsorption.org/spectrum/72/) 和 [Na₂CrO₄ #81–82](https://www.xaslib.xrayabsorption.org/spectrum/81/)。15 份 XDI，每份 396 个能点，两通道合计 11,880 点。按原文件保存为 `$XAS_ROOT/xaslib/<编号>_<原文件名>`，单独重放时将上文的 `-k sulfur` 换为 `-k chromium`。

每个 `xaslib-<编号>` 样品与 `xaslib-<编号>-ref` 下游铬箔共享 `scan_id` 和原始 eV 网格。按 XDI 的列定义，样品为 `ln(i0/itrans)`，参考为 `ln(itrans/irefer)`。两者共用透射信号，不能算作两次独立测量。保留文件给出的强度比例，不推断原始计数噪声、绝对 μ 或能标修正。

样品温度为 15 K、100 K 或室温，室温不换算为指定数值。样品制备及温度不适用于参考箔。部分文件的起始时间相同，但强度列不同；按来源编号保留，不由时间推断独立样品数。

## SSRL 锶 K 边多通道测量

Matt Newville 在 XASLIB 发布的 16 份 XDI 包含 34 条实测曲线，共 11,259 点。每份文件对应一个 `scan_id`，不同通道共用其原始 eV 网格。保留上游给出的带符号吸收信号，纵轴单位未注明。不再除以 I₀、取对数、移动能轴或归一化。文件含 I₀，但没有重建各通道原始计数所需的全部强度。

|样品与原件编号|透射 `mutrans`|同步 SrCO₃ 参考 `murefer`|荧光 `mufluor`|
|---|---:|---:|---:|
|[SrCO₃ #203–206](https://www.xaslib.xrayabsorption.org/spectrum/203/)，12 K 和室温|4|—|—|
|[SrO #207–212](https://www.xaslib.xrayabsorption.org/spectrum/207/)，10 K 和室温|6|6|3（室温）|
|[SrTiO₃ #219–224](https://www.xaslib.xrayabsorption.org/spectrum/219/)，10 K 和室温|6|6|3（室温）|

例如 `xaslib-222`、`xaslib-222-ref`、`xaslib-222-fluor` 属于同一次扫描。低温样品的参考列在第 3 列，室温样品有荧光时改为第 4 列。参考不继承样品温度和制备条件。单独测量的 SrCO₃ 不是同步参考，其站名按文件保留为 `SSRL 4-3 (?)`。不由相同起始时间推断重复采集或样品独立性。按上述 XASLIB 文件命名。

```bash
ATOMX_XAS_ROOT="$XAS_ROOT" .venv/bin/python -m pytest -q tests/test_experimental_xafs.py -k strontium
```

锶的重放测试经过统一导入入口，除这 16 份原件外，还需铜 #89、上文 9 份硫和 15 份铬的 XDI。省略 `-k strontium` 可用同一批文件重放全部 XDI 测试，无需 Zenodo 压缩包。

## 新增本地实测

每次导入一条通道或一个实验线位。准备 UTF-8 的 `measurement.csv` 和 `source.json`。CSV 首行为 `x,y`，每行一个数值对，要求横轴递增。线位首行为 `x`，仅一行数值。若原始文件降序，同时翻转两列并写入处理说明。原始归档另存，CSV 哈希由工具计算。有既知 CSV 哈希时可填写 `sha256` 进行比对。

|JSON 字段|内容|
|---|---|
|`id`、`scan_id`|稳定的小写记录号，字符限 a–z、0–9、连字符。不同通道用不同 id，共用 scan_id。缺省 scan_id 取 id|
|`technique`、`material`、`element`、`edge`、`channel`|谱种、样品、元素、边或芯态及测量通道|
|`kind`、`axis`、`x_unit`|curve、proxy 或 line。光子能量 photon_energy、结合能 binding_energy、损失 energy_loss、发射能 emission_energy 用 eV，k 用 Å⁻¹，wavelength 用 nm 或 μm。读取时检查单位，接口不自动换算|
|`signal`、`y_unit`|实际物理量与单位。离散位置用 position 与 none|
|`source`、`url`、`citation`、`locator`|数据库或论文、具体记录的 HTTPS 链接、作者与出处、原文件及列或图表位置|
|`license`、`processing`|原件许可及所有预处理说明。许可待核用 unverified|
|可选|paper_url、temperature_K、conditions 对象等|

```bash
.venv/bin/python -m scripts.experimental_spectra --db "$db" add source.json measurement.csv
.venv/bin/python -m scripts.experimental_spectra --db "$db" browse "$out/updated.html"
```

新增记录固定为 local，重复 id、非法坐标、来源缺失或哈希变化均停止写入。库只校验文件和字段，不能代替人工核对原论文、样品与许可。若要加入公开版本，应在[来源导入器](../../scripts/experimental_sources/)中显式选择实验列和归属，保留原分发条件，更新重放测试、数量及来源说明。

### Ce:YAG 陶瓷的变温吸收补充

[本越伸二，Laser Cross 第 269 期第 1 页图 1](https://dl.ndl.go.jp/view/prepareDownload?contentNo=1&itemId=info%3Andljp%2Fpid%2F8308933#page=1)为同一块 0.1 mol% 陶瓷在 340 和 460 nm 下的相对吸收系数。采用[本地导入器](../../scripts/experimental_sources/ce_temperature.py)，给每个温度保留两点稀疏波长记录，八条记录共用一个采集组。不得跨两个波长插值重建谱形。端点 123、473 K 取自正文，内部温度按图上标记推断，不作为温控精度声明。[指纹和出处](../branch_physics/ce_temperature.json)公开，原图与数字化曲线仅供本地重放。没有改动 v1 包。

有权使用原文时运行 `python -m scripts.experimental_sources.ce_temperature "$PDF" thermal.sqlite`，需要 Poppler 的 `pdfimages`。在包含参考膜吸光度的增量库上新增一个采集组，合计 371 条目录、345 条有数值、121,797 点或线位、318 个扫描键。[验证协议](../branch_physics/ce_thermal.md)用独立陶瓷检验变温趋势。[双模比较](../branch_physics/ce_force_chain.md)重用原采集组，仅发布模型曲线与实验摘要。温度归一和同温两波长比共用观测，不增加独立记录。室温参考膜、陶瓷和另一篇单晶文章的拟合曲线分开处理。
