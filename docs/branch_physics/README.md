# Ce IV、Ce:YAG 和气相 N₂ 的实验验收

**Ce IV 三条绝对线位达到 1% 目标。Ce:YAG 双带和 N₂ 逐扫描谱形仍有偏差。**

[全谱 PDF 第 30–34 页与位移场复用](ce_reuse.md)比较[静态含交换](ce_wstar.md)与[动态直接环](ce_dring.md)，另列[轴向 Al 解析导数](ce_nucresp.md)与[声子和无序实验检验](ce_dephase.md)。光学计时与谱形试验分别验收。

[全谱 PDF 第 26–29 页与从头复算](ce_overlap.md)保留四次全程时间和 45 组独立方程检验。另见[双端自能极点](ce_localpole.md)、[分块矩阵收缩](ce_fastpole.md)、[两轴附着态曲率](ce_khess.md)和[低温自然线宽](ce_cold.md)。

[五几何 GPU 自洽、解析本征态响应与实验验收](ce_pack.md)见全谱 PDF 第 23–25 页。[完整收缩壳](ce_grad_probe.md)解决闭壳长键残差。[多径向二阶关联](ce_dcorr.md)损害绝对线位，[显式双模边带](ce_sideband.md)未提供足够的低温窗内权重。

[CeO₁₆ 密度拟合、GPU 光学与解析梯度](ce_df.md)给出共享中心、三偏振多频求解、PySCF 独立核验和含基态计时。参考膜与 EFG 的垂直第一带只相差约 7 cm⁻¹。另有[闭壳梯度与边界项](ce_df_gradient.md)，未用梯度调整谱峰。见全谱 PDF 第 21–22 页。

[Ce 双模变温与缺陷力](ce_force_chain.md)分别测试自洽电荷、两方向的激发态力与动态偶极导数。参考膜原图采样面积比升至 0.1640，实验为 0.1834。EFG 的第一带及陶瓷的低温两波长比仍未通过。见全谱 PDF 第 16–20 页。

[前期单模、联合光学与变温验证](ce_thermal.md)重算 CeO₁₆ 基态到有限频率顶角、振电与透射。参考膜两峰位置可以接近实验，但原图采样暴露第二带过窄。独立陶瓷在 123–473 K 的 340 nm 增幅仍未得到解释。见[全谱 PDF](../spectra_atlas/atomx_spectra_zh.pdf)。

[样品应变、联合变分与光学顶角](ce_samples.md)在完全相干极限给出 47.86 cm⁻¹ 的第一带样品差，实验约 412 cm⁻¹。186 电子联合变分仍有外氧基组敏感性。参考膜动态第二带窗口比从最低双重态 0.0723 增至 295 K 的 0.2525。两种背景下实验面积比分别为 0.1834 和 0.3456。含基态的六核交替计时 23.98 → 22.66 s。另见[全谱对照 PDF](../spectra_atlas/atomx_spectra_zh.pdf)。

[联合外氧与薄膜强度](ce_lowdin.md)保留气相三线 MAE 119.87 cm⁻¹。预定基组下两份单晶和参考膜双带进入 1%，但内外层加密会改变判定，EFG 第一带仍偏低。薄膜第二带相对强度不足。另列完整反对称传播、自洽振电位移与实测计时。

前一轮[外层交换、逐样品结构与振电谱](ce_outer.md)把气相三线 MAE 降至 119.87 cm⁻¹。在成分迁移几何和四中心外层交换下，Xu、Assylbayev 两份单晶通过双带 1%，EFG、外延膜和新粉末系列仍越界。氧弥散基组尚未收敛。独立跟踪八个 O 1s 轨道消除了大部分伪曲率。受控高精度全程 36.97 → 25.66 s，1.44 倍，十倍未通过。

[交换顶角、氧极化与含基态计时](ce_screen.md)把气相三线 MAE 降至 120.04 cm⁻¹。完整 cc-pV5Z 氧空间预测 21589 和 28960 cm⁻¹，三组单晶两带偏差都减小，逐带 1% 尚未通过。六核 TZVP 六次附着交叉计时 10.38 倍，并发负载下 7.36 倍。释放主轨道后出现不同的 Ce⁴⁺ 亮态，尚不能等同吸收起始。

上轮的[活动轨道与多径向联合验收](ce_variational.md)把气相三线 MAE 降到 120.26 cm⁻¹，QZVP 两带为 21321 和 28679 cm⁻¹，对三组单晶偏低 1.92%–4.05%。周期六配位 Mg 的受限三对解为 5.481 eV，加键价约束为 5.770 eV，尚未解释吸收起始。

此前的[周期 Mg 缺陷、多轨道对和共享基态](ce_mg.md)将 Ce IV 三线 MAE 降至 120.94 cm⁻¹。匹配氧基组后，QZVP 对三份单晶的两带偏低 5.90%–7.95%。周期六配位 Mg 的双对相干态为 5.559 eV。结构来自固定晶胞势能模型，仍缺同样品局域坐标。含基态的 SVP 三态附着全程中位数从逐态 47.56 s、批量 13.26 s 降到 4.29 s。

更早的[电荷补偿、联合收敛与三态计时](ce_ct.md)分别检验 Ce⁴⁺ 中性激发和 Ce³⁺ 附着。六配位 Mg 构型的首个 TDHF 电荷转移亮态为 6.95 eV。固定主跃迁轨道对、弛豫其余电子后为 3.25 eV。实测约 3.76 eV 为吸收起始。
**晶体带位更正**　[原方向对照](ce_vertex.md)的 1.67%–1.85% 含交换积分误差抵消。相同 SVP 氧基与气相径向空间下，四指标结果偏低 6.76%–8.27%，配位方向改善间距的效应仍成立。当时三态弛豫等价加速 19.25 倍，含基态与评分的用时中位数比为 3.58 倍。

下表及[显式 CeO₈ 与外层极化](ce_host.md)、[顶角对照](ce_vertex.md)保留各自物理空间的历史结果。
未按实验选择能量平移、展宽、光程或响应强度。

| 物理问题 | 实验对照 | 实际墙钟 |
|---|---|---|
| [Ce IV 闭芯动态屏蔽](ce_ion.md) | NIST ASD 三条波数 MAE 从 6479.65 降至 362.13 cm⁻¹。扩大空间后为 125.41 cm⁻¹。4f 和 5d 劈裂仍偏大 | 单核从闭芯 SCF 到三线评分，默认 5.780 s，最大空间单次 24.283 s |
| [Ce:YAG 周期场和极化](ce_yag.md) | 分态 DF 第一、二带偏差从 +53.05%、+26.61% 到 −3.30%、−5.63%。[第二个样品与同轨道迁移](transfer.md)显示气相和晶体仍不能同时达到目标 | 单核从四态 SCF 起，原 O₈ 4.470 s，含周期场、极化和各项对照 4.865 s |
| [N₂ 振电 RIXS](rixs.md#弹性零点与出射自吸收) | 半无限厚、自身弹性峰定零后，21 窗峰位 MAE 从 31.07 降至 25.15 meV。六条全窗平均 r 从 0.90714 降至 0.88514。保留为诊断 | 同一名义轴相干模型从读表到评分 3.097 → 1.305 ms，2.37 倍。另计完整响应对照 93.810 ms |

![Ce IV 实测线位、第二个 Ce:YAG 样品的两带误差及两个入射能量下的 N₂ 实验谱形](comparison.png)

[作图脚本](comparison.py)左上给出相对于实测波数的有符号误差。GW (50) 和 GW (100) 对应默认与最大计算空间。
右上用[独立 Ce:YAG 单晶](https://doi.org/10.3390/cryst15080683)的两个近似带中心。
下方为 [Kjellsson 等图 3](https://doi.org/10.1103/PhysRevA.103.022812)的实验标记以及两套相干模型，
各条曲线按窗内峰高归一仅供显示。两篇图表数据按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 标注来源和变换。
左下 401.35 eV 有所改善，右下 401.75 eV 退化。全部六条及两步法对照见下文。

## 原分支集成的基线和适用范围

下列各行是以 `c4dfc66a` 为起点的历史记录。该组计时与上面的新计时分开。

| 计算 | 实验或独立参照 | 实际墙钟范围 |
|---|---|---|
| [奇数阶晶场与手性跃迁](chiroptical.md) · [Ce 实算](ce.md) | Ce IV 三条实测线的波数低 12.5%–13.2%。Ce:YAG 首两带在 O₈ 含球项模型中高 53.1%、26.6%。合成镜像和局域氢两规通过 | 24 态合成 Ce 模型，从四次 SCF 到发射谱，单进程逐配体 4.426 s，四进程批量 2.071 s |
| [振电与 Floquet RIXS](rixs.md) | 无泵 N₂ 六条扫描平均 r 从 0.771 到 0.907，21 个实验峰窗的 MAE 从 28.12 到 31.07 meV。联合泵浦路径缺同条件实验 | N₂ 六条从读表到相干谱评分 3.724 ms。另一个合成强场算例 129 点从 32.636 到 1.516 ms |
| [连续谱库仑尾](tail.md) | DOP853、Stobbe/Milne 和 sfac 数值及理论对照，辐射复合截面改变低于 2.66×10⁻¹⁰。未建立独立实测精度 | 含基态 H 343.07 → 313.24 ms，Fe 103.65 → 105.83 ms。Fe 未加速 |

![气相氮六个入射能量的实验点、相干 KH 和非相干两步对照](n2.png)

黑点来自 [Kjellsson 等，Phys. Rev. A 103, 022812，图 3 右板](https://doi.org/10.1103/PhysRevA.103.022812)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 数字化并扣除各行背景。
[作图程序](plot.py)对各条曲线除以自身窗内最大值仅供显示，未移动能量轴。
右上角 r 由橙色虚线的两步近似到绿色实线的相干计算。保留了 401.35 eV 的退化。
401.75 eV 的弹性峰改善明显，但损失 0.3–1 eV 仍有多余强度。
[另取能损 0.15–3.0 eV](rixs.md#去掉零能损附近后优势还有多大)后，平均 r 仅从 0.867 增至 0.882，
401.75 和 401.35 eV 两条均退化。原全窗增益对弹性区敏感。
这组数据取自同一论文的六次扫描，仪器与分子常数取自论文，没有使用谱形拟合参数。

## 取舍与适用范围

- [Ryan Zhao 的 PR #105](https://github.com/zezhong-zhang/atomx/pull/105) 取自 `7c021c44`。
  保留奇数阶、复数晶场、E1/M1 及测试，修改配体外径向积分、逐线光子频率和初态准备。
  稀疏实数 CI 支持跨 κ 的实奇阶，遇到虚部显式拒绝。复数手性计算使用单电子矩阵。
- 从 `perf/continuum-coulomb-tail` 提取恒定 rV 尾区复用幂级数的思路，重写末步拒绝重试。
  保留主线的双分量匹配、势与参考数据。吸收 `docs/frozen-ci-negative-result` 的
  [Fe XVII 负结果](../HPC_NUMERICS_RESEARCH_2026-09-27.md)，未重新启用变慢的冻结 CI。
- 已在主线历史或现行实现中的组态、壳层容量、CI 求解器和谱学改动保留主线实现。
  本地未跟踪的 `driven.py` 和 `vibronic.py` 纳入审查并修正相位、坐标变换、截断和出射能边界。
  联合接口限单色泵浦和流形内共享振动基。未发布本地其他脉冲、电离和 Volkov 草稿。
- [回归](../../tests/test_branch_validation.py)实时计算 Ce IV 线位。Ce:YAG 两种电子参考各对两个样品单列严格预期失败。
  N₂ 原始名义轴仍保留逐条和峰位两项严格预期失败。不同传播和能标的[补充检验](../../tests/test_n2_rixs.py)不改变主评分。
  [实验谱库](../experimental_spectra/README.md#入库与验收)纳入三条 Ce IV 线、四个 Ce:YAG 带位和六条 N₂ 曲线。
  同一观测重新入库不增加独立实验数。

## 离线复现

各分项记录输入、线程、收敛和逐次耗时。下列命令在仓库根目录运行。

```sh
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
.venv/bin/python -m pytest -q tests/test_crystal_field.py tests/test_point_charge_matrix.py \
  tests/test_chiroptical.py tests/test_branch_validation.py tests/test_branch_rixs.py \
  tests/test_ce_ion.py tests/test_ce_yag.py tests/test_ce_transfer.py tests/test_n2_rixs.py \
  tests/test_floquet_cluster.py tests/test_coulomb_tail_transport.py
MPLBACKEND=Agg .venv/bin/python docs/branch_physics/plot.py
MPLBACKEND=Agg .venv/bin/python -m docs.branch_physics.comparison
```

## 后续优先级

1. 检查气相 4f、5d 劈裂的交换顶角和 Breit 增量，沿用同一闭芯和配套跃迁流。
2. 用实测掺杂几何、显式氧电子密度和配体杂化复算 Ce:YAG，另用具可靠绝对构型的单一手性材料测 CD/CPL。
3. 取得 N₂ 有效气室光程、绝对吸收和仪器响应，区分传播、弹性零点和分子模型误差。用有泵及关泵配对数据验收侧带。
4. Fe 先量化精确外向函数的开销和误差上界，保留高精度回退与相移约束。
