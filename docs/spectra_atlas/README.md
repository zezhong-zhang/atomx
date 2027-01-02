# atomx 全谱实验与领域基准对照

[全谱学与 118 元素物理路线图](../spectra_strategy/README.md) · [逐元素实验覆盖地图](../spectra_strategy/index.html) · [战略 PDF](../spectra_strategy/strategy_zh.pdf)。以 2027-01-02 的目录和归档计算为据，区分电荷态、样品、实测与同条件对照。

**[全谱总图，高清 PNG](overview_zh.png)** · [矢量版首页](atomx_spectra_zh.pdf#page=1) · [原始指标与逐线编号](evidence.json) · [统计口径和来源](protocol.md#全谱总图与首页统计)

[![实验、atomx 与外部代码或文献理论，12 个分图和补充核验](overview_zh.png)](overview_zh.png)

**[实验与理论对照 PDF，53 页](atomx_spectra_zh.pdf)**。首页用六组误差和 12 个分图对照不同观测量。本轮固定 `41169789` 的观测口径。第 48–53 页同时展示有改善和有退化的结果。[逐项重放](static_suite.py)单独核对同一来源的线位、强度和完整窗口。没有用新试验替换原有的主检验。

- **第 48 页**　[Kα 跨靶出射场](../nist_causal/ka_cross.md)使 Hg 劈裂改变 −0.688 meV，余差仍为 +0.878 eV。24 线 MAE 0.30459 eV，低于 NIST 理论的 0.35792 eV，最大偏差仍较大。
- **第 49 页**　[Fe XVII 深芯关联](fe_balance.md)对八线 MAE 的改变量不足 0.00004 eV。与 FAC 的线位差在纯 Dirac–Coulomb 层已有 0.51 至 0.76 eV。
- **第 50 页**　[Cu 静态相消](cu_coherent.md)的转折点模型把 293 K 中段 R 从 0.10343 降至 0.06897。高段和跨光源检验有退化，保留原点孔核。
- **第 51 页**　[Ce:YAG 解析 Y 积分与两模振电谱](../branch_physics/ce_ygrid.md)将 EFG 的 Hessian 步长差降至 0.00229%。第一带样品差仍只有 6.85 cm⁻¹，实验为 411.97 cm⁻¹。低温吸收偏低。
- **第 52 页**　[Fe XVII 的严格零占据虚轨道](fe_virtual.md)使 3C/3D 从 3.7684 降至 3.5547，实测为 3.51，与实验中心的差仍高于 0.04 门槛。八线 MAE 反由 0.8257 升至 1.0595 eV。
- **第 53 页**　[电子对分解与含基态实测](fe_blocks.md)将主要区块的 165.9 万条单、双移除连接合并为 92,715 种角系数组合。860 个 CSF 的含基态实测由平均 40.92 降至 15.20 秒，提速 2.69 倍。89 态三轮合计比为 0.985。


第 43–47 页以 `79160958` 为基线，按同组样本重放，保留未达标的结果。没有按实验改变能量、权重或样品。各方法分别计分，跨单位不合并排名。[归档与复核入口](propagate.py)。

- **第 43 页**　[Kα 非对角双孔耦合](../nist_causal/ka_mix.md)使 Hg 劈裂偏差从 +0.891 降至 +0.879 eV。24 线 MAE 从 0.321 降到 0.305 eV，仍高于逐孔磁响应主表的 0.262 eV。
- **第 44 页**　[Fe XVII 双激发](fe_double.md)使同一 n≤4 空间八线 MAE 从 1.934 降至 0.826 eV，同组态冻结 FAC 为 0.522 eV。3C/3D 为 3.768，实验 3.51。
- **第 45 页**　[Cu 的动量与返回路径](cu_path.md)显示 293 K 中段和 APS 高段对低动量损失的局部响应方向相反。保持原传播，未按差异改动损失参数。
- **第 46 页**　[Ce:YAG 的 17 个 EFG 构型](../branch_physics/ce_efg.md)给出 6.85 cm⁻¹ 的第一带样品差，实验为 411.97 cm⁻¹。冻结反位使 EFG 第一带上移约 48 cm⁻¹。混合曲率未收敛，低温吸收偏低。
- **第 47 页**　[含基态交替计时](fe_fast.md)在 89 和 860 个 CSF 上分别为 1.67 和 1.49 倍。共同冻结场、静态 Breit 和标量算符收缩保留原哈密顿量。未达十倍。

第 39–42 页在 `d15edf8d` 上增加[受控检验](coupled.py)和 Fe XVII 八条实测线。

- **第 39 页**　[Kα 双孔场](../nist_causal/ka_response.md)改善 Ca 重心和全组最大偏差，24 线 MAE 却由 0.262 升至 0.321 eV。Hg 劈裂仍偏高 0.891 eV。主结果保留逐孔磁响应。[占据对并行](../nist_causal/ka_fast.md)使原方案 Hg 单元素含基态用时从平均 29.17 降至 20.52 秒，合计 1.42 倍。
- **第 40 页**　[Cu 的 17 项约束](cu_bound.md)表明，统一放大或统一减弱热阻尼无法同时追平同核 FEFF10 的中段并保住已有的高波数精度。未据此改动传播或调节幅值。293 K 全窗 R 仍为 0.08240。
- **第 41 页**　[Ce:YAG 两个显式声子模与动态屏蔽偶极](../branch_physics/ce_modes2.md)使 123 K 的 340/460 nm 吸收比从固定偶极 0.09639 升至 0.09683，实测 0.33933。膜和 EFG 第一带误差分别为 −1.50% 与 −3.30%。约 101 倍加速仅覆盖已求解电子态后的 473 K 光学响应。
- **第 42 页**　[Fe XVII 线位及强度比](reference_set.md)同时对照同组态范围的 FAC、文献 FAC-MBPT 及独立实测。n≤5 单激发模型八线 MAE 1.867 eV，仍落后于弛豫 FAC 的 1.187 和文献 FAC-MBPT 的 0.057 eV。n≤4 的[基态吸收](../TRANSITION_OPERATORS.md#ground-state-absorption-with-resolved-csfs)从平均 31.77 降至 7.74 秒，含基态全程加速 4.10 倍。两项全程计时均未达到十倍。

第 35–38 页保留基于 `439d169a` 的逐组对照和独立硅光学实验。

- **第 35 页**　[逐孔磁场响应](../nist_causal/hg_pair.md)与[FAC 实算](fac_pair.md)。对 NIST Direct 的 Kα 24 条线，逐线 MAE 从 0.517 降到 0.262 eV，同表 Theory 0.358 eV，FAC 单组态 2.091 eV。16 条线比 Theory 更接近实验中心值。最大误差与实验不确定度检验尚未通过，Hg 的劈裂偏差升至 +0.892 eV。
- **第 36 页**　[铜箔同核窗口](cu_pair.md)与[第二份硅椭偏实验](si_pair.md)。Cu 全窗 R 为 0.08240，FEFF10 原生 0.15278、加同核 0.06420。5–7 Å⁻¹ 振幅仍不足。硅在新增 186 点上的虚部 R 落后于 exciting，换用共同 38 点会改变排序。
- **第 37 页**　[Ce:YAG 态依赖声子耦合](../branch_physics/ce_pair.md)。参考膜双带面积比为 0.18269，实验 0.18340。低温 340 nm 的模型绝对值升高，340/460 仍只及实测约 28%。两片样品间距误差都扩大。局域热迹的 73–88 倍仅适用于这一计算步骤。
- **第 38 页**　[两组分子 XPS](xps_pair.md)。原 14 线与新增 16 线 PBE0 的 MAE 为 0.116 和 0.147 eV，对应文献全解收缩 SCAN 为 0.144 和 0.118 eV。新增组的同基组 SCAN 重算为 0.123 eV，未通过网格与自旋检查。

第 30–34 页给出[含交换的静态屏蔽](../branch_physics/ce_wstar.md)、[动态直接环](../branch_physics/ce_dring.md)、[轴向 Al 的解析响应](../branch_physics/ce_nucresp.md)、[声子与无序的逐样品检验](../branch_physics/ce_dephase.md)和[同一原始谱的位移场计时](../branch_physics/ce_reuse.md)。谱形改进与全程计时使用不同的光学模型，不能合并计分。

第 26–29 页对照[两份样品的极点和逐带误差](../branch_physics/ce_localpole.md)、[33 个几何的曲率](../branch_physics/ce_khess.md)、[低温点吸收与展宽下界](../branch_physics/ce_cold.md)和[含基态的交替计时](../branch_physics/ce_overlap.md)。

第 23–25 页给出[五几何 GPU 自洽、闭壳和激发态梯度、独立复核及计时](../branch_physics/ce_pack.md)、[多径向关联](../branch_physics/ce_dcorr.md)与[低温显式边带](../branch_physics/ce_sideband.md)。第 21–22 页给出[逐样品双带、GPU 常驻交换与 PySCF 独立核验](../branch_physics/ce_df.md)、[闭壳梯度](../branch_physics/ce_df_gradient.md)和含基态的实际耗时。第 16–20 页对照[周期电子力、双模变温、积分收敛和中心复用](../branch_physics/ce_force_chain.md)。第 5–8 页保留前期[周期缺陷、CeO₁₆ 响应、振电透射与独立变温核验](../branch_physics/ce_thermal.md)，第 15 页单列含基态的并发和全链实测。报告同时汇总 [Ce:YAG 样品结构和温度](../branch_physics/ce_samples.md)、[12 元素 Kα 和 La 薄膜](../nist_causal/README.md)、[类氦和硅动态响应](../gw_feedback/README.md)以及下方历史分项。PDF 与交互看板首页采用同一总图。下方可筛选表和分项页保留历史模型。报告不合并不同实验量的分数。

[计算图表数据](evidence.py)重放铜箔带符号振荡、分子振电干涉与原跨谱比较，逐点核对硅和四个 La 膜的能轴与强度，再按原有记录组合 L 边结果。[固定输入](evidence.json)包含原协议下的有限精度观测与模型输出。文字结论和其他历史数字的来源见各页页脚。原始实验授权见[数据库](../experimental_spectra/README.md)。本轮总图重放已归档的实验和参考计算。先前 Ce 专题另有大规模求解与独立计时。

在仓库根目录重建报告，第一步使用项目环境，第二步使用带 ReportLab 4.4.10 的 Python，系统字体为 DejaVu Sans 与 Droid Sans Fallback Full。实现见[生成程序](report.py)。先比较指纹和数值，跨平台排版差异单独复核。测试数据复算不依赖 ReportLab。

```bash
out=$(mktemp -d)
PYTHONPATH=src:. .venv/bin/python -m docs.spectra_atlas.overview "$out/overview.json"
cmp "$out/overview.json" docs/spectra_atlas/overview.json
PYTHONPATH=src:. .venv/bin/python -m docs.spectra_atlas.evidence "$out/evidence.json"
cmp "$out/evidence.json" docs/spectra_atlas/evidence.json
python docs/spectra_atlas/report.py "$out/atomx_spectra_zh.pdf"
pdftoppm -f 1 -l 1 -scale-to 4300 -singlefile -png "$out/atomx_spectra_zh.pdf" "$out/overview_zh"
pdftoppm -scale-to 850 -png "$out/atomx_spectra_zh.pdf" "$out/page"
```

[打开交互看板](index.html) · [实验谱库与数据来源](../experimental_spectra/README.md) · [选样与判据](protocol.md) · [L 边与 XPS 配对数据](matched.json) · [激发态谱学路线](../EXCITED_STATE_SPECTRA_SOTA_AND_AGENT_PATH_zh.md)

[2026-12-31 非吸收谱更新](../non_xas/README.md)新增了六个方向的实验与外码复验。全谱证据表已更新，原 14 线 XPS 与新增的 16 线分组保留。下图为旧版概览。

**最有把握的优势是特定材料的 L 边相对谱形、Cu 箔高 k 振荡和小分子 1s 线位。** 换成 Cu 全窗、NiO K 边或高精度原子线，并没有一致优势。以下是以 `d84ce140` 为起点的回顾，比较对象为表列论文或代码在特定设置下的结果。没有跨量纲总分，也没有将任一实现称为全球精度上限。

![实验与领域参照对照图](summary.png)

## 如何读数字

- **同测**表示 atomx 和外部方法都能对照同一实测量。**实验**表示有实验数据或峰位，尚缺可按相同定义评分的外部结果。**外码**仅核对实现或共用输入。**待验**包含内部检验、模型预言及尚缺数据的方向。
- r 为 Pearson 相关，越高越好。R 为平方残差和除以实验平方范数，越低越好。MAE 为平均绝对误差。F1 衡量同方向变号位置的匹配，越高越好。不同材料、峰窗及归一化不能直接比数值大小。
- 同一批实验可用于多种诊断。独立样品数、处理次数、线条数和谱种数分别计数。外部贡献如 PySCF、exciting、实测低损以及已知能量的信息均保留标记。

## 吸收、能损与电子谱

|证据|谱种与样品|实验或观测量|atomx 对实验或计算结果|领域参照|判断与限制|
|---|---|---|---|---|---|
|同测|[3d L₂,₃ 谱形](../FP_XAS_L23_zh.md)|19 条配对记录，9 种材料，逐条对齐|平均 r 0.875，分支比 MAE 0.070|[OCEAN](https://github.com/times-software/OCEAN) 0.798 / 0.269，[FEFF10](https://times-software.github.io/feff10/) 0.403 / 0.392|r 分别领先 18、19 条。含开发扫描、未校准 f₂ 和铜谱代理。金属 Cu 的 r 为 0.650，落后于 OCEAN 0.836|
|同测|[L 边外部复核](matched.json)|Kyushu TEY，NiO 与 TiO₂ 各两条|平均 r 0.895，分支比 MAE 0.052|OCEAN 0.824 / 0.194，FEFF10 0.540 / 0.341|谱形四条均领先。分支比只在两条优于 OCEAN。依赖能量对齐，不能外推绝对边位|
|实验|[LiCoO₂ Co L₂,₃](../FP_XAS_L23_zh.md)|Kyushu TEY 两条|r 0.915、0.893|这两条没有对应 FEFF10 和 OCEAN 值|未纳入 19 条胜负数|
|实验|[CeO₂ L₃/L₂ 与 M₄,₅](../spectra_tier2/xas/README.md)|SPring-8 两边、APS L₃，M 边三间距|r 0.894 / 0.876 → APS 0.442；M 间距最大误差 0.981 eV|[Kotani 电荷转移模型](https://doi.org/10.7567/JJAPS.32S2.3)提供参数|L₃ 平移 +18.78 eV 后沿用到其他谱。跨束线迁移失败，M 边只验间距|
|实验|[NiO K 边 XANES 前峰](../FP_XAS_L23_zh.md)|三条 NIMS 实测|E2 前峰未被数据分辨|尚无同窗 E2 对照|对齐到偶极边的 r 0.77–0.83 不能验证四极前峰。Cu EXAFS 成绩也不能代替 XANES|
|同测|[Cu K EXAFS 全窗](../spectra_tier2/satellites/feff_control.md)|3–9 Å⁻¹，293 K 带符号 k²χ|R 0.08240，r 0.98217|FEFF10 原生 R 0.15278，附加同核 0.06420|17 项对原生均较低，对同核仅 8 项较低。室温同核落后|
|同测|[Cu K EXAFS 高 k](../spectra_tier2/kgrid/README.md)|7–9 Å⁻¹，293 K|R 0.03966，r 0.98450|FEFF10 原生 R 0.25717，附加同核 0.04680|对两种比较均 17/17 项 R 较低。温度、差谱和双能零并不独立|
|同测|[Cu K 独立扫描](../spectra_tier2/heldout/README.md)|NSLS 10 K，全窗，导数峰 / 文件头邻点|R 0.13781 / 0.08591|FEFF10 同核 0.17777 / 0.07931|全窗各胜一次，高 k 两次均领先。文件头邻点下 5–7 Å⁻¹ 振幅不足|
|同测|[NiO Ni K EXAFS](../spectra_tier2/exafs/nio/loss/README.md)|300 K，115 点，实测变号 8 次|弹性匹配 6 次，寿命加虚部 2 次，完整单极点 0 次|静态 FEFF10 匹配 8 次，F1 0.889|完整模型同号 64/115，FEFF10 为 105/115。固定静态谱对照十一温，主窗联合通过 0/11 与 2/11|
|实验|[Cu L₂,₃ EELS](../non_xas/eels.md)|100 kV，3/3 mrad，930–970 eV|单芯损 r 0.315，加入实测低损后 0.901，R 0.0174|[EELS DB 实测](https://eelsdb.eu/spectra/copper-2/)，无外码同窗排名|932.7 eV 锚定，零损镜像解释约 80% 的 R 降幅，依赖实测响应。Lorentz 后 r 升到 0.907，R 恶化到 0.01825|
|实验|[hBN B K ELNES](../non_xas/eels.md)|实测双峰距 7.0 eV|5×5×2 纵向粉末 singlet 卷积后 7.0 eV，r 0.826，R 0.1268|exciting 张量，IP 10.0 eV，r 0.890，R 0.0880|整窗仍落后 IP。首峰平移约 23 eV，仅验相对谱形|
|同测|[XPS 新增多位点 1s](../non_xas/scan.md)|另 9 分子、16 条 CORE65|atomx + PySCF 的 PBE0 逐线 MAE 0.14746 eV，最大 0.6384|同组 evGW₀ 0.285，解收缩 SCAN 0.1175 eV|旧三列均值优势未推广到更强参照。臭氧中心氧与乙腈峰序未通过。[UKS 自旋](../nist_spin/spin.md)超门 8/23|
|同测|[分子 1s XPS](../spectra_tier2/xps/README.md)|CORE65 中 9 分子 14 线，真空能零|sf-X2C PBE0 ΔSCF 的 MAE 0.116 eV，去收缩 0.088|[同 14 线表 S1](https://doi.org/10.1021/acs.jpclett.9b03423.s001) 的 ΔSCF 0.247、evGW₀ 0.241、G₀W₀ 0.334 eV|本子集平均误差较低。使用 PySCF，主算最大 0.371 eV，仍超 0.22 eV 挑战值。未覆盖固体、卫星或完整 65 线|
|实验|[Ne 原子 K 电离](../spectra_tier2/xps/README.md)|系列外推 870.33 eV|DF、Breit、模型 QED 共 869.324 eV|[中性 Ne 实验](https://doi.org/10.3847/1538-4357/836/2/166)|低 1.006 eV。径向收敛仍缺相关与连续态耦合|

## 发射、散射、磁性与光学

|证据|谱种与样品|实验或观测量|atomx 对实验或计算结果|领域参照|判断与限制|
|---|---|---|---|---|---|
|实验|[NiO L₃ RIXS](../FP_XAS_L23_zh.md)|文献 d–d 损失约 1.1、1.8、3.0 eV|FP-Aci 加交换场 1.010、1.815、2.990 eV|同模型 XAS L₂ 双峰间距和强度比 1.24 eV / 1.27，实验 1.02 eV / 0.82|按三个锚各 ±0.5 eV 找峰，MAE 约 0.038 eV。浴模型可改善 XAS 却恶化 RIXS，尚无二维实验图排名|
|外码|[Ni²⁺ RIXS 多偏振](../spectra_tier2/rixs/batched.md)|无实验，4 张 201×171 图|相对 L₂ 差最大 2.604×10⁻¹¹|[EDRIXS](https://arxiv.org/abs/1812.05735) 同参 d⁸|同一哈密顿量实现一致。未运行原生 Quanty|
|外码|[LiF 带 RIXS](../EXCITING_REPRODUCTION_PLAN_zh.md)|20 个入射能的振子强度|与 BRIXS 差约 10⁻¹⁵|BRIXS / exciting 冻结 BSE 输入|检验转移与收缩，未证明独立屏蔽精度|
|实验|[La N₄,₅ RIXS](../nist_spin/la.md)|101.8 eV 入射，4 膜各 214 点|n=4,5 孔 TDA 平均 r 0.900，R 0.442|LaAlO₃ 跨样品迁移参照 0.661、0.794|四膜整窗均改善，绝对峰位仍高 52–91 meV。表列标签与迁移参照共用拟合假设|
|同测|[Kα 双线线位](../nist_spin/README.md)|NIST Direct 5 对，Ne 合并峰另存|非局域自能、WK、频率增量与反冲的绝对 MAE 0.866 eV，分裂 0.1366|同表理论 0.400 和 0.1278 eV|逐线 2/10 较准。未检验卫星强度|
|待验|[Kα 线形、Kβ、L 发射及 VtC](../EXCITED_STATE_SPECTRA_SOTA_AND_AGENT_PATH_zh.md)|缺同一实测发射谱|单孔 Kα 总强 1、分支 2∶1。d² Kβ′ 卫星 17.2%，NiO L 高损卫星 4.1%|Kβ 单极模型 0，NiO 关浴 0.1%|选择定则和消融有效，不能据此判断实验卫星或价带到芯态发射精度|
|待验|[XMCD、XNLD 与 EMCD](../FP_XAS_L23_zh.md)|缺同几何二色实测谱|NiO 模型 2S_z 绝对值 1.98、L_z 绝对值 0.41|轨道求和规则通过，自旋规则未通过|磁矩量级不等于谱形验证。电子磁二色还需复混合响应与衍射几何|
|外码|[Si 光学与价激发](../EXCITING_REPRODUCTION_PLAN_zh.md)|Si IPA 介电函数|ε₂ / Re ε 的 r 为 0.9928 / 0.9949|exciting 冻结参考，起峰差 0.0015 Ha|ABACUS 波函数，裸动量 f-sum 6.07/8。本行仅查外码。独立光学实验见下行，分子 QUEST 未排名|
|同测|[Si 光学实验](../non_xas/optics.md)|室温 46 点 n、k|12³ 上 Re / Im R 为 0.2135 / 0.2079|exciting 同格 0.2321 / 0.2115|两项 MAE 落后，两码均未过 k 网格稳定门|
|待验|[超快 tr-XAS / tr-RIXS](../RIXS_BEYOND_DIPOLE_STRONG_FIELD_zh.md)|缺材料分辨实测时间序列|二聚体长脉冲极限磁振子质心差 0.19 meV|同模型 Floquet 极限|模型内比较，未验收材料瞬态谱|
|待验|[XEOL](../EXCITED_STATE_SPECTRA_SOTA_AND_AGENT_PATH_zh.md)|X 射线激发光发射|未找到可复核的端到端谱|无配对基准|研究缺口|

## 原子线、连续谱与强场

|证据|谱种与样品|实验或观测量|atomx 对实验或计算结果|领域参照|判断与限制|
|---|---|---|---|---|---|
|同测|[Fe XVII 3C/3D](fe17.json)|吸收振子强度比 3.51 ±0.02 统计 ±0.07 系统|本次 37 CSF 实算 3.81343，高 8.64%|[Kühn 等 2022](https://doi.org/10.1103/PhysRevLett.129.245001) 理论 3.55(2)，高 1.14%|旧回归区间涵盖结果，未达到精密理论精度。不能换成等离子体发射线比|
|同测|[Ne⁷⁺ Kα q/r](../XFEL_GAP_ANALYSIS.md)|908.2019(55) / 908.0796(57) eV|历史 3200 Ha 模型低 8.90 / 13.88 meV|[Togawa 等 2024 表 I](https://arxiv.org/pdf/2408.12219#page=5) 理论低 1.9 / 8.6 meV|两条绝对线位均落后。尾部未收敛到 1 meV，未验证复极点|
|同测|[Yb⁺ 6s→5d](../atomic_external_benchmark_2026_10_11/experimental_precision.csv)|[NIST](https://physics.nist.gov/PhysRefData/Handbook/Tables/ytterbiumtable6.htm) 22960.8 / 24332.69 cm⁻¹|历史 SD 偏高 951 / 822 cm⁻¹|[Sahoo 等表 I](https://arxiv.org/pdf/2504.01438) Final 附着能相减，偏高约 69 / 3 cm⁻¹|两条名义误差较大。不同哈密顿量，未推断误差协方差|
|实验|[Yb⁺ 辐射寿命](../rare_earth_yb_spectrum_2026_10_08/README.md)|6p₁/₂ 8.12 ns，5d₃/₂ 54.83 ms|冻结五能级模型 6.230 ns、28.020 ms|[6p 实验](https://doi.org/10.1103/PhysRevA.80.022502) 和 [5d 实验](https://doi.org/10.1103/PhysRevResearch.5.023193)|偏低 23% 和 49%。同位素未匹配；不能拼接另一模型的相关能量|
|同测|[Sn¹³⁺ 4d 精细分裂](../EUV_SOURCE_MODEL.md)|13179(8) cm⁻¹|CCSD 加模型 QED 得 13143.815|[Windberger 等表 III](https://arxiv.org/pdf/1605.04236) 的 FSCC 为 13144|接近论文理论，均低约 35 cm⁻¹，超出标称 8 cm⁻¹。仅一条分裂|
|实验|[Sn 等离子体 EUV](../EUV_SOURCE_MODEL.md)|论文图读峰约 13.40–13.65 nm|Sn¹²⁺ 单离子裸 CI 峰 13.1096 nm|[Torretti 等图 4a](https://www.nature.com/articles/s41467-020-15678-y) 对照 ATOMIC 多电荷态|至少偏蓝 0.29 nm。离子混合和仪器未配平，不能判断源效率|
|外码|[E1 线强与激发能](../atomic_external_benchmark_2026_10_11/fac/README.md)|四离子独立优化，20 条物理 E1 线、两种光子模式|最大能量相对差 0.1243%，Einstein A 最大差 3.785%|FAC 受限组态计算|无同实验排名，不能将 NIST 收录谱线数当验证覆盖率|
|外码|[光电离截面](../comparison_xraypac_fac_rerun_2026_10_02_113532/README.md)|Ne、Ar 共 10 点，1–12 keV|原生 HF 总截面相对 FAC 低 8.19–20.38%|Gu 冻结场加 FAC 阈值后最大差 0.0182%|独立模型与共享阈值对照要分开|
|外码|[荧光宽度](../atomic_consistency_2026_10_02/README.md)|六元素 K/L 空穴|Gu 场 K 宽度与 FAC 比 0.985–1.001|同场 FAC|含 L 的非零项比值最低 0.270，K 壳结论不外推到 L 壳|
|外码|[Auger 速率](../comparison_xraypac_fac_rerun_2026_10_02_113532/README.md)|Ne⁺、Ar⁺ K 孔|总速率 4.102 / 9.009 ×10¹⁴ s⁻¹|XATOM 4.002 / 8.883 ×10¹⁴ s⁻¹|共用电子动能，总量差 2.50% / 1.42%，单通道最大差 48.39%|
|外码|[双电子复合共振](../VERIFICATION.md)|类 Ne 的 Fe、Pb，各 237 共振、4 温|热平均速率比 0.9849–0.9870 / 0.9968–0.9973|FAC 独立局域轨道|总速率接近，逐能级宽度仍可能偏离|
|实验|[Ne⁺ K 洞宽度](../non_xas/xfel.md)|总宽 0.261(5) eV，荧光产额 0.0138(21)|0.28123 eV、0.01453|实验分宽 0.257(6) 和 0.0036(5) eV|Auger 和总宽偏高，辐射宽及产额在实验误差内|
|外码|[XFEL 电荷态](../XFEL_GAP_ANALYSIS.md)|Ne，1 keV，1000 photons/a₀²|ΔSCF 蒙特卡洛平均电荷 4.8285|XATOM 5.9322|偏低 18.6%。[另验七档分布](../non_xas/xfel.md)，原生平均 TV 0.1355，匹配五组 K 阈值 0.0758。缺相同脉冲实验|
|待验|[碰撞辐射与等离子体合成谱](../test_audit/S6_plasma_kinetics.md)|未建立统一实验谱窗|有布居、速率和合成线形检查|部分回归由输入生成|缺同仪器、同等离子体条件的盲测，不能以回归通过数衡量实验精度|

## 复核细节

- [L 边](../FP_XAS_L23_zh.md)以注册表而非旧表头为准。22 条输入共 62 个可用方法组合，从实验扫描和计算谱重新提取的 r、能量平移、实验和理论分支比均与原档一致。配对的 19 条包含 BL-11 的 PEY 及同期 TEY 共 8 条。剔除这 8 条后，11 条 r 均值为 0.8454、0.7743、0.3457，atomx 分别领先 OCEAN 10 条、FEFF10 11 条。仅 Kyushu 的 4 条不含 CGS f₂ 和 Zenodo 铜谱。原评分先按起始能估测位移，再以 0.02 eV 步长在附近 ±5 eV 内最大化相关，含 0.2 eV 高斯。该窗口不限制总位移为 5 eV。未使用原档里以实验 L₃ 为基准的理论 L₂ 位置来代表独立劈裂。
- [XPS](../spectra_tier2/xps/README.md)由初末态总能量重建绝对结合能，按分子与 1s 位点匹配 [Golze、Keller 和 Rinke 的附件表 S1](https://acs.figshare.com/articles/journal_contribution/Accurate_Absolute_and_Relative_Core-Level_Binding_Energies_from_i_GW_i_/11884080)。主算与去收缩按分子等权的 MAE 为 0.1024 和 0.0793 eV，表列 PBE0 ΔSCF、evGW₀@PBE、G₀W₀@PBEh(0.45) 分别为 0.2550、0.2628、0.3089 eV。用论文另印的误差列复查逐线 MAE，最大差 0.00072 eV，来自表内舍入。不同方法的相对论处理、基组及电子相关不相同。该子集不提供 ΔCCSD(T) 排名，不能排除误差抵消。
- [Cu](../spectra_tier2/heldout/README.md)对照 10 个温度、1 个冷却差谱、3 条独立来源扫描各 2 个能零。FEFF10 原生与附加同核需分开看。总图和 PDF 第 9 页的 293 K 曲线来自 [Kuzmin 铜箔十温数据](https://doi.org/10.5281/zenodo.15127434)，按 CC BY 4.0 在统一波数网格取值。独立的 10 K 扫描来自 [Matt Newville 上传的 XASLIB #91](https://www.xaslib.xrayabsorption.org/spectrum/91/)，CC0。[NiO](../spectra_tier2/exafs/nio/README.md)基于 [Alexei Kuzmin 和 Pjotrs Žguns 实验](https://doi.org/10.5281/zenodo.19785544)的截窗派生统计，采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。主窗的通过条件是同号率和变号 F1 都至少为 0.80。
- 本次重算 Fe XVII 并检查两条线的 J、宇称、方向、组态和规范。核对 Sn、Ne 和 Yb 时保留原报告的模型和有限精度，未重算这些上游波函数。表内其他结论来自链接所指项目记录。对没有同条件数据的方向，未将文献最佳值或参考程序的自检结果混入实验列。

## 如何复算

下载或本地打开 [index.html](index.html) 即可离线交互。本页链接均相对仓库，单独复制 HTML 时本地证据链接需完整目录。下列命令从仓库根目录执行，使用现有环境。常规生成读取已提交的汇总，不需要 NIMS 原谱。Fe XVII 复核沿用旧测试的实际输入和规范。

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
D=docs/spectra_atlas
.venv/bin/python "$D/build.py"
.venv/bin/python "$D/fe17.py"
PYTHONPATH=src:. .venv/bin/python -m pytest -q tests/test_spectra_{atlas,report}.py tests/test_atlas_{lines,loss,overview}.py
```

[页面模板](view.html.in)由 [build.py](build.py) 注入数据。历史截图 `summary.png` 保留旧排版。当前首屏引用 PDF 第一页生成的 `overview_zh.png`。核对当前首屏可运行

```bash
out=$(mktemp -d)
google-chrome --headless --hide-scrollbars --disable-gpu --user-data-dir="$out/browser" \
  --window-size=1260,758 --screenshot="$out/summary.png" "file://$PWD/$D/index.html"
```

[重新提取配对数字](collect.py)需要完整本地实验库、`output/fp_xas` 的理论数组和原始 `crosscheck_all.json`、Poppler 的 `pdftotext` 及原始 CORE65 附件 PDF。输入摘要与各曲线指纹保存在 matched.json。未打包受限的原始扫描、几何或论文附件。输出文件与原档比较，避免覆盖参考。

```bash
out=$(mktemp -d)
.venv/bin/python "$D/collect.py" "$CORE65_S1_PDF" "$out/matched.json"
cmp "$out/matched.json" "$D/matched.json"
```
