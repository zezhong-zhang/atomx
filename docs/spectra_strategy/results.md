# 从全元素候选到同一试样的吸收与散射

[全谱战略](README.md) · [实施台账](IMPLEMENTATION.md) · [完整结果](thermal_result.json) · [观测与程序版本](provenance.json)

2027-01-02。基线为 `3fd7850b`。本阶段重算了 NiO、六组 Fe XVII 场、四组离子候选及 He 和 Ar XVII 的有限空间响应，另核对了 7,021 组历史占据。最直接的实验结论是 **NiO 的 d 壳模型能给出三个 d–d 峰位，但 L₂ 双峰强弱顺序相反**。校正热布居能损没有解决双峰。实验沿用已知来源，均属回顾性验证。完整同样品偏振 XAS 和二维 RIXS 尚缺。

![NiO 吸收与两种外码的同窗对照、d–d 实验峰位及热能损修正](nio_comparison.png)

## NiO 的两个独立约束

固定 [Wannier 和离子输入](nio_inputs.json) 中的 d⁸ 单中心 FP-Aci+Jex，去掉 d 轨道平均能，沿用 κ 为 0.8228 的 CI 约化和 6J₂ 交换场。该模型把同一约化用于 d–d 和 p–d 多极项，没有显式配体空穴。实验仅用于评分。模型温度 300 K，未据测量反推温度。45 个初末态和 60 个中间态，两根热初态相差 106.125 meV，布居为 98.378% 与 1.622%。所有计算均从同一电子模型出发。

**吸收。** 207 点实测取自 Masashi Ishii 与 Ritsumeikan SR Center 的 [BL11_Ni-L_001，NIMS MDR，2021](https://doi.org/10.48505/nims.3341)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。入射角 60°，用校准后的 Real eV 与 PEY。图中作基线、边跳与 2:1 连续阶跃处理，再插值、归一化。保留负值，正值部分的面积决定归一化。原谱和各程序输入的路径、文件及数值哈希、选窗见[逐项重放](thermal_result.json)。本次重新运行 atomx，另外两列读取旧的外码预测，三者共用[同一评分程序](../../scripts/fp_xas_score.py)。没有重跑 FEFF10、OCEAN 或上游 DFT。

|848–880 eV 同窗|Pearson r|归一化 RMS|L₃ 分支|坐标平移 / eV|
|---|---:|---:|---:|---:|
|BL-11 PEY|—|—|0.8176|—|
|atomx|0.9491|0.0581|0.7601|+883.900|
|OCEAN|0.8327|0.0999|0.4659|+7.180|
|FEFF10|0.6133|0.1439|0.2985|−2.598|

理论加 0.20 eV 高斯仪器全宽，以各自 10% 起始点的差为基准，在 −5 到 +5 eV 的左闭右开区间用 0.02 eV 步长选最大相关。atomx 横轴为簇的相对能量，883.900 eV 包含缺失的芯能零。该表只能评判对齐后的形状。**不能据此宣称无平移预测了绝对吸收能或普遍优于外码。**

**局部特征。** 沿用[原双峰与能损判据](../FP_XAS_L23_zh.md)和[冻结匹配](../../scripts/fp_rixs_nio.py)。下列容许带是项目验收范围。d–d 采用文献近似峰位，来源沿用 Ghiringhelli 等及 Chiuzbăian 等 2005 年的测量。图 C 色带不是连续实测，也不代表误差条。入射能取自身 L₃ 最大值，芯孔及能损的全宽分别为 0.30、0.10 eV。自旋项取 0.03–0.5 eV 间各占总强度超过 1% 的谱线的加权重心。

|观测|实验参考与项目门限|atomx|判定|
|---|---|---|---|
|L₂ 峰距|1.02 ± 0.10 eV|1.26 eV|失败|
|L₂ 高能支 / 低能支|0.82 ± 0.06|1.2603|失败|
|三个 d–d 峰|1.1、1.8、3.0 eV，各 ±0.15 eV|1.010、1.815、2.990 eV|三项通过|
|低能自旋翻转重心|125 ± 20 meV|132.53 meV|通过|

[旧缓存](absorption.md)给出 1.24 eV。按本次输入从修改前的求解器重算也得到 1.26 eV。旧文件不能证实生成条件，故不把 0.02 eV 变化归给本次物理改动。FP-A 已改按输入身份存储，FP-B 旧缓存和独立脚本仍需逐项迁移。路线图中 0.98 eV、0.80 的结果属于另一套电荷转移模型，其 d–d 峰位失败，不能拼接两个模型的最好数字。

**热态和数值验证。** [逐初态能损](thermal.md)从 E_f − E₀ 改为 E_f − E_g。以独立行列式装配、另一套偶极提升和直接复线性求解重建基线，在 1,300 点上与旧 RIXS 存档最大差小于 5×10⁻¹³。修正后负能损占总棒谱强度 0.1433%，重心从 132.86 变到 132.53 meV，最大谱形变化为峰高的 0.763%。对照完整中间态求和，吸收最大绝对差 3.98×10⁻¹⁴。两种散射求法对直接参考的最大差均小于 6.52×10⁻¹³，总强度差小于 5×10⁻¹⁴。角系数、相互作用和热截断沿用同一物理假设。

下一步固定 d–p 投影，比较显式高能带与下折叠的杂化、交换和两端光学算符，要求同一套输入同时通过表中全部观测。绝对线位及样品特异屏蔽另需标尺。

## 从元素到带电候选

[逐元素统计](ion_coverage.csv)和[来源摘要](ion_summary.json)来自两份本地只读历史库。核电荷 1–118，每个 Z 包括 q 从 0 到 Z−1 的正电子数体系。这里的“候选”只描述壳层占据。NIST 的[组态字段说明](https://physics.nist.gov/PhysRefData/ASD/Html/iehelp.html)指出，混合能级的标注通常取近似计算中的主分量。不能把数据库行数当作独立实测基态数。

|全格分类|项数|调用约束|
|---|---:|---|
|历史所选占据与 ASD 全壳层一致|6,017|显式选用历史起点|
|全壳层与历史所选不一致|2|两种候选都保留|
|无直接记录，有较低 Z 同序列离子|937|须明确接受外推，另有不同的中性或离子候选时一并保留|
|无直接记录且无上述离子|65|须明确接受中性类比，不能标为实证|

直接按电子数取中性组态，会与 6,019 个有全壳层记录的体系中的 3,228 项不同，涉及 90 个元素。对应电离能字段的来源分类包含 311 个评估值、4,617 个理论值、919 个半经验值及 172 个缺项。这里没有计算电离能误差。[历史计算](../archive/2026-09/THEORY_NIST_CAMPAIGN_HISTORY_2026-09-29.md)已有独立选态逻辑。Mt⁶⁺ 和 Ds⁷⁺ 的缩写及所选组态为 6d²7s，全壳层给出 6d³。二者电离能均缺失。跨序列只在相同电子数上比较，所有外推均保留来源类别。历史模型含旧的标量 Breit，不作当前理论成绩。

[压缩表](../../src/atomx/config/ion_seeds.csv)在相同电子数下合并相邻相同条目为 471 段，逐电荷态复核逻辑哈希。共 713 项含第二种候选。普通 `Atom` 的默认行为未改变。按 n、l 排序后的组态只用于生成起点。需要指定耦合次序时使用[显式空间](ions.md)或自备完整组态。下例在固定共同轨道模型中检验 Ce³⁺ 的 4f、5d、6s。

```python
from atomx.config.ion_catalog import IonSeed

seed = IonSeed(58, 3)
space = seed.candidates(include_reference=True)
spectrum = space.solve()
print(seed.status, spectrum.lowest_configuration, spectrum.orbital_residual)
```

[四例重算](ions.md)中，Ce³⁺ 和 Sn¹³⁺ 最低态为 4f₅/₂ 与 4d₃/₂，Ne 与 Fe¹⁶⁺ 均为闭壳 J=0。四次轨道残差均小于 10⁻⁶。该小空间检验不证明全局最低根。裸核、负离子、材料价态、非正交跨解态追踪不在表内。

## 观测态与重复计数

- [实 CI 观测态](../ATOMIC_STATE_DESIGN.md)绑定已解全谱、原哈密顿量、径向空间和布居。即使是很小的单根权重，也不能在未分辨的同对称性简并空间中任意指定方向。尚不覆盖非正交跨几何跃迁。
- [Fe XVII 六次实算](fe_field.md)改用逐实例构造初始场。相对各自旧结果，跃迁能量差在 1.87×10⁻¹¹ eV 以内。860 CSF 严格闭壳使 3C/3D 比值改善到 3.55468，八线 MAE 由 0.82572 升至 1.05949 eV，两个项目门限仍有缺口。没有换用该模型作为默认值。
- [He 与 Ar XVII 响应](fold.md)将光学源在 P、Q 两空间内的传播完整相加。245 维有限空间中与全谱求和核对到 10⁻¹² 原子单位以内。保留辅助极点附近相消病态的拒绝路径。此次不证明真实 GW 顶角和速度规范精度。
- [旧图谱](../spectra_atlas/README.md)的 201 项输入中更新了 5 个重放源或说明文件的指纹。[前后摘要](provenance.json)对应的定量数据完全相同。旧测速两侧各自锁定原始摘要，切换求解器不会改写历史线位和成本。

## 电子浴的后续分解

[电子浴验证](ed.md)使用局域占据和实际矩阵连通性。4,845 维扇区分为 24 块，最大 513 维。1,140 维扇区与完整谱的有符号投影和全部本征值复核通过。另修正简并末态被按分量筛掉的问题。此处仍是固定浴模型，未替换上述 NiO 数据。

## 端到端耗时的边界

对每种实现，A 分别构造三次吸收和一次 RIXS，B 共用一次电子态准备、热权重、偶极与 Krylov 系数。两侧用相同修正公式，输出能轴、全谱、棒谱、热态及提取特征的哈希相同。每个任务含模型文件读取、簇哈密顿量及基态、三次吸收扫描、RIXS、特征提取和内存序列化。新进程还计入 Python 启动、导入和进程退出。均不含 DFT、Wannier、自由离子或实验评分，不能外推至材料从头算全程。

AMD Ryzen 9 9950X3D 的逻辑核 12，单线程。每组按 ABBA，独立新进程两组，已预热进程四组。表中为各臂的平均秒数。CPU 只计进程内任务部分。进程磁盘缓存未清空。准入条件为开始和每次采样的一分钟平均负载均小于 16。

|构表与运行方式|A 墙钟|B 墙钟|A / B 任务 CPU 秒|结论|
|---|---:|---:|---|---|
|[全列过渡版](thermal_before.json)，新进程|2.540|2.586|1.081 / 1.000|0.982 倍，未提速|
|全列过渡版，预热|0.1621|0.0537|0.162 / 0.054|3.02 倍|
|[按需构列](thermal_result.json)，新进程|4.885|4.528|1.407 / 1.142|负载超限|
|按需构列，预热|0.598|0.304|0.566 / 0.219|负载超限|

峰值 RSS 约 256 MiB。全列版负载最高 11.59，按需版最高 32.83。保留高负载的原始观测，不能直接比较两次运行。按需版的 d 壳输入列由两次各 1,024 项变为 45 项和 10 项。它与全列版的谱和特征、测试中的每个有符号矩阵元一致。**目前没有通过含基态的十倍验收。**

### 负载恢复后的同机复验

等待一分钟平均负载回落到 16 以下，在同一逻辑核按原顺序[复测一次](clock_replay.json)。仍计入簇基态。测得最大负载 15.42 以内，进程内最小 CPU / 墙钟为 0.9989 以上，峰值 RSS 222,584 KiB。谱和特征的哈希与上表完全相同。配对比值按两臂各自墙钟总和相除。

|按需版|分别准备 A|共用电子态 B|A / B 任务 CPU 秒|A / B 墙钟|
|---|---:|---:|---:|---:|
|新进程含启动|1.6223 s|1.5246 s|0.5360 / 0.4530|1.064 倍|
|预热后每项|0.1469 s|0.0513 s|0.1469 / 0.0513|2.864 倍|

独立新进程中 B 的平均任务部分为 0.4530 s，其余约 1.072 s 包含启动、导入和退出。仅优化该任务内部，即使计算耗时能降至零，按本轮 A 作基准且外围成本不变，上限也仅约 1.51 倍。下一步先复用进程、批量处理请求并单独量首个结果延迟。[电子浴](ed.md)在同次复验取得的 97.8 倍属于一个本征分解，不能与本表相乘。

## 重放

在仓库根目录使用项目虚拟环境。第一组只需要已提交的模型文件，不依赖外部实验或本地历史库。第二组按[数据库规则](../experimental_spectra/README.md)读取本地存档，保留受限数据。命令将生成物放入独立临时目录，计时不能按字节复现。

```bash
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
out=$(mktemp -d)
.venv/bin/python -m docs.spectra_strategy.check_thermal > "$out/cluster.json"
.venv/bin/python -m pytest -q tests/test_spectra_joint.py tests/test_interaction_columns.py \
  tests/test_spectrum_ion_audit.py tests/test_ion_catalog.py tests/test_fp_xas_cache.py
```

```bash
.venv/bin/python -m docs.spectra_strategy.ion_audit output/nist_spectra "$out/audit"
cmp "$out/audit/ion_seeds.csv" src/atomx/config/ion_seeds.csv
cmp "$out/audit/ion_coverage.csv" docs/spectra_strategy/ion_coverage.csv
cmp "$out/audit/ion_summary.json" docs/spectra_strategy/ion_summary.json
taskset -c 12 .venv/bin/python -m docs.spectra_strategy.check_thermal \
  --archive output/fp_xas --figure "$out/nio.png" --time > "$out/paired.json"
```

实验读取器默认从用户目录下 `code/hyper-xas/xas-database/nims_raw_data` 取数，环境变量 `XAS_DB` 可指定同名目录。复验命令仅取固定模型，使用 `taskset -c 12 .venv/bin/python -m docs.spectra_strategy.check_thermal --time` 以及电子浴页的独立命令。需要原始 DAT、同目录元数据、四份计算输入以及结果中列出的四份 NPZ。替换逻辑核时同步记录亲和性。先在临时目录还原[电子浴变化之前](ed_revision.patch)的按需版，再用[逆向差异](full_columns.patch)还原全列过渡版，两个文件指纹应与[版本记录](provenance.json)的 `full_columns_baseline` 一致。

```bash
mkdir -p "$out/full/src"
cp -r src/atomx "$out/full/src/"
patch --fuzz=0 -d "$out/full" -p1 < docs/spectra_strategy/ed_revision.patch
PYTHONPATH="$out/full/src:." taskset -c 12 .venv/bin/python -m docs.spectra_strategy.check_thermal \
  --archive output/fp_xas --time > "$out/selected_columns.json"
patch --fuzz=0 -d "$out/full" -p1 < docs/spectra_strategy/full_columns.patch
sha256sum "$out/full/src/atomx/embedding/"{charge_transfer_multiplet,ed_dmft}.py
PYTHONPATH="$out/full/src:." taskset -c 12 .venv/bin/python -m docs.spectra_strategy.check_thermal \
  --archive output/fp_xas --time > "$out/all_columns.json"
```
