# 一个基态派生五种谱

[实施台账 A7](IMPLEMENTATION.md) · [公共工作流](../../src/atomx/workflows/l23.py) · [NiO 全流程](shared.py) · [五谱摘要与耗时](shared.json) · [四组态径向复算](nio_radial.py) · [径向数值与出处](nio_radial.json)

**一个热基态可同时约束 XAS、RIXS、芯损 EELS、XPS 和非共振 XES。** 在 NiO 局域 d⁸ 模型上，五次独立计算共需 11 次簇哈密顿量对角化。共享后保留 4 次，分别对应 4 个物理空间。五谱的观测轴、谱权、复数响应与独立运行的数值摘要完全一致。这个结论检验计算复用。独立实验仍显示 L₃ 主峰偏高 1.90 eV。

![NiO 一个热基态派生五种谱和局域屏蔽，只有吸收面板叠加实测](shared.png)

图中 XAS 和芯损曲线分别按自身峰值归一。RIXS 为单入射能切片。XPS 和 XES 各用 240 个等宽箱显示全部线强，统计使用原始谱线。实验为 Masashi Ishii 和 Ritsumeikan SR Center 的 [NIMS BL11_Ni-L_001](https://doi.org/10.48505/nims.3341)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，沿用[原扫描与归一化定义](nio_bands.md)，复用已有回顾性观测。

## 依赖、电子数与能量零点

```text
NiO 局域基态 N，2p⁶ 3d⁸，45 个行列式，按热初态混合
 ├─ N，2p⁵ 3d⁹，60 维中间态和同一组本征矢
 │   ├─ E1 激发矩阵 ── XAS
 │   ├─ E1 入射与出射的相干振幅 ── RIXS，回到 N 电子空间
 │   └─ 有限 q 密度矩阵元 ── 芯损 EELS、χ 和投影 W
 └─ 湮灭 2p 电子，N−1，2p⁵ 3d⁸，270 维离子态
     ├─ 突然移除的谱函数 ── XPS
     └─ 3d 填补 2p 空穴，N−1，2p⁶ 3d⁷，120 维末态 ── XES
```

中性芯激发与带电芯孔的 d 电子数不同。XPS 的移除能为 Eₕ(N−1) − Eᵍ(N)，发射光子能为 Eₕ(N−1) − Eᶠ(N−1)。RIXS 能损逐热初态取 Eᶠ(N) − Eᵍ(N)。基态和末态可以共用本征矢，仍需按初态分别计算能损。下表对角化数由[测试](../../tests/test_l23_workflow.py)在实际 NiO 尺寸核验，独立路径以相同求解器按探针分别准备。

|空间|单谱各自准备|共享|消费者|
|---|---:|---:|---|
|N 的 2p⁶|5|1|五种谱|
|N 的 2p⁵|3|1|XAS、RIXS、EELS|
|N−1 的 2p⁵|2|1|XPS、XES|
|N−1 的 2p⁶|1|1|XES|

## Python 调用

仓库内可重放的最小实例使用四个组态中心和同一组局域积分。生产调用可直接传已有 `PreparedL23`。中性光学使用全部末态和中间态精确极点，要求稠密基态解。大簇仍可通过原有[吸收与 Krylov 散射入口](thermal.md)使用同一制备。

```python
from atomx.embedding.charge_transfer_multiplet import prepare_l23
from atomx.workflows.l23 import L23Workflow
from docs.spectra_strategy import check_thermal as ni, nio_radial, shared

initial, core, _ = ni.blocks()
d = nio_radial.load()
offset = d["core_offset_eV"]
state = prepare_l23(8, initial, core, temperature_K=300)
flow = L23Workflow(parent=state, core_offset_eV=offset)
xas = flow.xas(shared.AXIS + offset, gamma_l3_eV=0.30, gamma_l2_eV=0.60,
               l3_l2_split_eV=shared.SPLIT + offset)
rixs = flow.rixs([shared.INCIDENT + offset], ni.LOSS,
                 gamma_core_eV=0.30, loss_fwhm_eV=0.10)
p = d["points"][1]
density = flow.density(q_bohr_inv=(0, 0, p["q_bohr_inv"]),
                       radial_l1=p["radial_l1"], radial_l3=p["radial_l3"])
eels = density.eels_sticks()
ion = flow.ionize(8, hole=core)
binding, xps = ion.xps_sticks()
photon, xes = ion.xes_sticks(initial)
binding += d["xps_offset_eV"]
photon += d["xes_offset_eV"]
```

保留 `flow`、`density` 和 `ion` 以复用同一制备。改变热布居、基、结构、相互作用或行列式空间时重新制备。改变 q 或径向矩阵元时重建密度顶角。改变带电芯孔模型时从同一父态重新投影。光学和密度分支分别估算每次调用的内存，超限显式失败，不删态。预算不含已制备对象、并发调用与带电分支。当前带电分支仅接受孤立 d 壳层和完整电荷扇区。空穴参数须显式给出。没有跨进程全局态缓存。

## 屏蔽和跃迁算符

- **中性光学。** 保留[原输入](nio_inputs.json)的 FP-Aci+Jex 投影、κ = 0.8228、6J₂ 交换场和 300 K。原阈值在前 24 根中保留两根，归一化权重 0.983779 和 0.016221，间隔 0.106125 eV。共用三个极化的有符号偶极矩阵。热布居只乘一次，RIXS 先相干求和、再叠加强度。极化求和采用单位径向偶极。芯孔和能损宽度的工作流参数均为全宽。
- **有限动量。** [密度响应](../../src/atomx/embedding/l23_loss.py)将 exp(+i q·r) 展开为 L = 1 和 3，保留方向、相位及交叉项。采用同一 2p⁵3d⁹ DF 解中 PₚP𝒹 + QₚQ𝒹 的带符号径向积分。四对自旋轨道按简并度乘积 (8,12,16,24)/60 作 LS 径向平均，角选择另算。长波极限同时核验 3j₁/q 和 105j₃/q³ 对应的径向矩，偶极矩 0.13906076 a₀。三正交方向的 q² 归一化极限复现 XAS 总权重。输出为局域芯损结构因子，不含电子运动学、孔径和多重散射。
- **投影屏蔽。** 令 z = ω + iη，η 为半宽。对每条正能激发 d 及热权 s，χ 累加 s[1/(z−d) − 1/(z+d)]。两个奇数阶使反向动量的强度相同。调用 `density.response(axis, eta_eV=0.15, bare_eV=v)` 得到 χ 和 W = v + vχv。χ 已是相互作用后可约响应，不再重求同一 RPA 级数。示例用岩盐 NiO 原胞 Ω = 7.884³/4 a₀³ 归一化，取 v = 4π/(Ωq²) Ha 并换为 eV。结构输入摘要在归档内。这里的 W 仅是单通道诊断，未覆盖周期介电矩阵、价电子屏蔽或反馈到芯孔势与自能。禁止将它直接叠加在已含屏蔽的积分上。
- **带电分支。** [电离与发射](../../src/atomx/embedding/l23_ionization.py)对六个 2p 自旋轨道的突然移除作非相干求和，离子密度矩阵按每次电离归一化。发射在不同能量间退相干，保留同能空间内的全部干涉。[旋转反例](../../tests/test_l23_ionization.py)检验简并空间。XES 输出约化强度，未含光子频率三次方、径向率和探测器。XPS 未含连续光电子矩阵元与额外震激。

## 可检验的结果

四组态分别采用点核、统计 jj 平均 Dirac–Fock，120 个 9 阶 B 样条、60 a₀ 盒，配置中心不含 Breit 或 QED。以中性初态为零，DF 给出中性芯激发、芯电离与价电离中心 860.524221、897.181233、34.493728 eV。每扇区仅用 DF 中心替换一次簇矩阵迹均值，再作能差。中性芯激发、XPS 和 XES 的加数依次为 885.942324、915.961151、885.092333 eV。参见[解析配对均值与四组态检查](../../tests/test_nio_radial.py)。

Ni³⁺ DF 只提供带电组态的能量中心。本例显式沿用 Ni²⁺ 的初态和中性芯激发参数近似描述带电价孔和带电芯孔的内部多重态。未独立重算这两套带电作用张量。孤立离子的电离能也不等同于固体相对费米能级的结合能。

|观测|共享模型|实验或项目参照|判断|
|---|---|---|---|
|Ni L₃ 主峰|855.942 eV|BL-11 归一化后 854.040 eV|偏高 1.902 eV|
|XAS 全窗 Pearson r|原始能轴 0.1117|沿用旧协议允许刚性移动后 0.9491|绝对线位失败，单列对齐谱形|
|L₂ 双峰间隔、峰高比|1.260 eV、1.2603|1.02 ± 0.10 eV、0.82 ± 0.06|两项失败|
|RIXS 三个 d–d 窗|1.010、1.815、2.990 eV|1.1、1.8、3.0 eV，各 ±0.15|峰窗通过|
|低能重心|132.534 meV|125 ± 20 meV|数值通过，归属仍需逐态核验|
|[001] 芯损，q = 1、3 a₀⁻¹|总权 0.004720、0.022872|[角积分与显式逆](../../tests/test_l23_loss.py)|无同条件实验验收|
|XPS|540 条，重心 897.089 eV，权重 6|逐芯轨道及逐母态完备性|无同条件实验验收|
|XES|32,400 条，重心 863.725 eV，约化总强度 0.323501|同能空间旋转不变性|无同条件实验验收|

XAS 使用 0.20 eV 仪器高斯全宽。原始能轴相关系数在既有实验窗口计算，超出模型采样区置零。图与求解均未使用回顾性形状评分选取的能移。RIXS 入射能 855.922 eV 由原模型 L₃ 最大点指定。三个 d–d 窗和低能线沿用[既定定义](check_thermal.py)，没有同片二维散射实测。合成复数 d⁸ 反例上，原 60 步连分式与直接逆的最大差约 2.56×10⁻⁸，新工作流的稠密求解保留全部极点。未更改旧入口及其截断。


## 时间与重放

2027-01-02，基线 `751ff304` 加本次提交。Python 3.10、单逻辑核 10、单线程数学库，3 GiB 进程地址空间上限。独立与共享分别从相同的四组态 DF 归档及晶场参数开始，均重新组装并求解簇基态。按独立、共享、共享、独立的顺序重复两轮，每个样本启动单独 Python 进程。额外的全程样本从四次 DF 计算开始。每次都核验七组数值摘要，含三个 q 下的强度、χ 与 W 复数组。重算 DF 后仍逐项匹配。独立路径用于复用核验，外部实验和直接逆用于独立检查。

|样本|进程墙钟 / s|簇计算与摘要 / s|工作段 CPU / s|峰值 RSS / KiB|
|---|---:|---:|---:|---:|
|逐谱独立，4 次中位|6.365|2.438|1.900|262,996|
|共享，4 次中位|7.002|2.037|1.483|262,996|
|共享加四个组态 DF，单次|195.919|0.359|129.811|549,932|

进程墙钟包含启动、导入与数值摘要写出，工作段 CPU 从导入后算起。簇计算段开始于读入径向结果之后，含基态与全部五谱。全程样本在同一进程执行 DF 后已有编译和数据缓存。以上均未执行上游周期 DFT、Wannier 投影或重新推断局域相互作用参数，未计外部绘图与实验处理。机器负载 43.84–51.72，超过事先设定的 16。**本轮仅确认对角化次数减少。共享路径进程中位墙钟更长，没有通过加速验收。** 单次全程主要花在四个原子组态的求解上。下一步应先测原子场公共径向数据和组态间的复用，再做低负载配对计时。

从仓库根目录激活项目环境后，默认重放已归档的径向输入。实测分支另需[实验读取器](ligand.py)指定的本地 BL-11 原文件。重现完整表格时选择本机允许的一个逻辑核。

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python -m docs.spectra_strategy.shared
taskset -c 10 python -m docs.spectra_strategy.shared --experiment --plot /tmp/nio_shared.png --timing --live > /tmp/nio_shared.json
python -m pytest -q tests/test_l23_workflow.py tests/test_l23_loss.py tests/test_l23_ionization.py tests/test_nio_radial.py
```

[工作流检查](../../tests/test_l23_workflow.py)包含跨块复振幅、能量零点、反斯托克斯项、完整窗口、分配预算与非法输入。[径向检查](../../tests/test_nio_radial.py)的慢测另行重算四个组态。本轮从 `--live` 执行同一求解，普通测试不重复此段。旧离共振 KH 对照 `test_xes_offresonance` 在旧的平均场减项中有复数转实数警告，核查该例 60 项中的最大虚部为 4.15×10⁻¹⁸。本例带电 XES 使用独立离子空间，未调用该减项。
