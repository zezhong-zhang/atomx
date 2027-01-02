# Atomx documentation

Choose a guide by task. Current guides describe supported code; dated reports
bind claims to their original source and inputs.

## Current guides

- [数值加速与架构选型](PERFORMANCE_PLAN.md)比较非局域交换、时域 RIXS 和 XFEL 的同任务耗时、内存、冷启动与精度。
- [人与 agent 协作](../CONTRIBUTING.md)说明任务拆分、领域责任、交接格式、代码与物理验收，以及同一计算任务的性能对照。
- [Architecture](ARCHITECTURE_DESIGN.md): ownership, dependency direction and remaining work.
- [Capabilities and limits](ARCHITECTURE_CAPABILITIES.md): implemented physics and supported interfaces.
- [Atomic states and optimization](ATOMIC_STATE_DESIGN.md): current selectors, common-orbital objectives, explicit basis tracking and remaining proposals.
- [XFEL design and evidence](XFEL_GAP_ANALYSIS.md): rate/coherent workflows, model boundaries and dated measurements.
- [XFEL core modalities, SOTA, challenges and agent path](XFEL_CORE_MODALITIES_SOTA_AND_AGENT_PATH.md): 核心模态 / SOTA 代码全景 / 前沿挑战分级 / agentic-science 工作流与实验一致化路线.
- [CeO₁₆ 屏蔽自能、解析核响应、声子与无序及位移场复用](branch_physics/ce_reuse.md)汇总全谱 PDF 第 30–34 页。逐样品对照区分垂直激发、连续边带峰和薄膜透射。
- [CeO₁₆ 逐样品双带、温变吸收与含基态计时](branch_physics/ce_overlap.md)汇总全谱 PDF 第 26–29 页的独立复核。另见[极点阶段 GPU 计时](branch_physics/ce_fastpole.md)和[两轴曲率检验](branch_physics/ce_khess.md)。
- [CeO₁₆ 五几何自洽与独立复算](branch_physics/ce_pack.md)给出含基态的交替耗时、长键误差来源、双重态响应、EFG 双带和低温振电边带。全谱 PDF 第 23–25 页列出各自通过和失败的条件。
- [全谱实验与理论对照 PDF](spectra_atlas/atomx_spectra_zh.pdf)汇总逐谱误差、外码对照与计时。[CeO₁₆ 密度拟合与 GPU 响应](branch_physics/ce_df.md)核对 PySCF 的 45 组全空间方程、两方向解析梯度和含基态计时。[Ce 双模与周期缺陷力](branch_physics/ce_force_chain.md)比较同位替换、有限频率偶极导数、两波长吸收与共享中心耗时。[Ce:YAG 变温与透射检验](branch_physics/ce_thermal.md)核对有限频率顶角、谱宽、样品间带位差和含基态计时。[逐样品基线](branch_physics/ce_samples.md)给出应变与反位、显式外氧联合弛豫、光学顶角和降温预测。
- [Ce 外氧联合正交化与实测薄膜权重](branch_physics/ce_lowdin.md)对比同样品的内外层弥散基组、完整反对称传播、振电自洽和气相与晶体联合计时。
- [Ce 外层交换与逐样品实验验收](branch_physics/ce_outer.md)给出四中心交换、氧弥散收敛、三组粉末结构、非正交电荷转移振电谱及含基态的配对计时。
- [Ce 的氧极化、动态交换与并行验收](branch_physics/ce_screen.md)对照单晶和外延膜，区分电荷转移驻点、吸收起始与含基态十倍加速的适用模型。
- [Ce 的活动轨道、价态约束与多径向收敛](branch_physics/ce_variational.md)核对三条气相线、三组单晶双带、共掺起始及高精度全程计时。
- [Ce:YAG 周期 Mg 缺陷、多轨道对与基态交换复用](branch_physics/ce_mg.md)给出气相三线、三份单晶双带、共掺吸收起始及含基态的三路计时。
- [奇数阶晶场、手性光谱、连续谱库仑尾与强场振电 RIXS](branch_physics/README.md)汇总 [Ce IV 闭芯 GW](branch_physics/ce_ion.md)、[Ce:YAG 两组单晶](branch_physics/transfer.md)、[显式配体、非局域响应](branch_physics/ce_host.md)、[氧配位方向与动态交换顶角](branch_physics/ce_vertex.md)、[Mg 补偿下的亮态、交换积分更正与三态加速](branch_physics/ce_ct.md)及六条 N₂ 扫描的误差及端到端耗时。
- [类氦屏蔽 QED、径向收敛与硅动态响应](gw_feedback/README.md)汇总独立线位、振子强度、谱权重与含基态计时。保留[静态 BSE 与激发态修正基线](gw_p0/README.md)。
- [矩阵 Dyson、光学顶角与周期有限动量屏蔽](gw_dyson/README.md)对照类氦线位、氦实验强度与硅损失谱。
- [相对论 GW–BSE 与 P0 实验复核](nist_causal/README.md)覆盖类氦、Ne、多壳磁关联、Ca、强场两电子自能与 La 薄膜。
- [前轮非吸收谱 P0 实验复核](nist_poles/README.md)按可观测量对照 NIST、独立实验和全流程耗时，保留物理覆盖与未通过项目。
- [实验谱库](experimental_spectra/README.md)提供按谱种、材料与来源查询的 SQLite 数据库、离线浏览器、逐点实验数据及文献记录。
- [全谱实验与领域基准对照](spectra_atlas/README.md)和[交互看板](spectra_atlas/index.html)按同一实测量比较 atomx 和指定方法，分开列出实验、代码对照及缺测方向。
- [Excited-state spectra SOTA and atomx surpassing path](EXCITED_STATE_SPECTRA_SOTA_AND_AGENT_PATH_zh.md): 激发态谱学权威代码全景（XAS/EELS/EXAFS/RIXS/XES/XMCD/XPS/价激发/超快）/ physics-first 空白 / 逐谱系超越设计与证据门路线图.
- [Second-tier comparisons](spectra_tier2/README.md) covers Cu and NiO EXAFS, paired EELS spectra, molecular and atomic XPS, independent RIXS solvers and CeO₂ XAS. The [Cu K prediction guide](spectra_tier2/production/README.md) includes frozen electronic inputs and optional bending. See [Cu foil tests with finite-momentum dispersion](spectra_tier2/dispersion/README.md) and [paired timings at fixed physics](spectra_tier2/reciprocal/README.md). The [intrinsic loss study](spectra_tier2/satellites/README.md) includes a reference-free prediction command, a matched FEFF10 control and a separate [phonon test](spectra_tier2/lattice_full/README.md).
- [Cu K-edge EXAFS](cu_k_solid/README.md) covers screened LAPW fields, optical self-energy, correlated disorder, matched FEFF10 paths, and Cu foil measurements at ten temperatures. See the [accelerated 91-point prediction](spectra_tier2/kgrid/README.md), [independent 10 K scan](spectra_tier2/heldout/README.md), [dipole background](spectra_tier2/background/README.md) and [NiO loss controls](spectra_tier2/exafs/nio/loss/README.md).
- [Nonlocal exchange and multiple scattering](excited_chain/README.md) covers the Cu K EXAFS controls, NiO absorption and RIXS maps, and Cu core loss with a detector aperture and independent low losses.
- [Migration notes](MIGRATION.md): breaking imports, public API changes and saved-data compatibility.
- [Verification](VERIFICATION.md): scientific claims, reference sources and test gates.
- [Testing](TESTING.md): test organization and commands.
- [NIST reference data and periodic atlas](NIST_SPECTRUM_ATLAS.md): read-only export, state matching, remote snapshot and historical coverage limits.
- [ABACUS × atomx L2,3 XAS/RIXS](reports/atomx_abacus_xas_rixs_2026_12_22/report.pdf): 中文 PDF，联动流程、2026-12-22 精度快照与实验对齐建议；持续更新的详细记录见 [FP_XAS_L23_zh.md](FP_XAS_L23_zh.md).
- [Theory–NIST comparison](THEORY_NIST_COMPARISON.md): state matching, uncertainty and interpretation.
- [Laser/EUV source and experimental alignment](EUV_SOURCE_MODEL.md): explicit multi-charge EOS/continua, finite resonance/kinetic energy closure, native adjacent-CI PI/RR/Auger/direct EII, independently qualified bound model-QED composition, balanced Sn thresholds, layered radiation, Drude waves, smooth-flow dynamics and failed optical/EUV/CE experimental gates.
- [Native MCDHF→RCI and Yb⁺](yb_mcdhf_rci_2026_10_11/README.md): current atomic-structure direction, five-target stationarity, balanced core–valence physics and exact radial action reuse.
- [Native atomic roadmap](atomic_native_roadmap_2026_10_11/README.md): preserved Ne/Eu precision and earlier independent fixed-space controls.

## Atomic solvers and operators

| Task | Guide |
|---|---|
| DF solver controls, convergence and engine selection | [DF solver controls](DF_SOLVER_CONTROLS.md) |
| E1 and higher multipoles, gauge and frequency coverage | [Transition operators](TRANSITION_OPERATORS.md) |
| Static Breit and finite-frequency transverse interactions | [Transverse interaction](TRANSVERSE_INTERACTION.md) |
| Atomic integral-driven CCSD / FS-CCSDT | [Atomic FSCC](ATOMIC_FSCC.md) |
| Recoil operators and mass conventions | [Recoil operators](RECOIL_OPERATORS.md) |
| Crystal fields and radial scaling | [Crystal fields](CRYSTAL_FIELD_SPEC.md), [Slater scaling](SLATER_SCALING_SPEC.md) |
| Inner-region scattering | [R-matrix specification](RMATRIX_INNER_REGION_SPEC.md) |

## Design records and evidence

[Research and evidence](RESEARCH.md) separates dated campaigns, method surveys,
validation history and retained failures from current usage instructions.
[Hourly task and spectrum report](atomx_hourly_progress_2026_10_10/README.md)
records Feishu cards, the timer and evidence-guided selection after each receipt,
including admitted independent parallel probes, bounded scientific actions and explicit implementation frontiers.
[Historical reports](archive/README.md) preserve older investigations.

## Development references

- [Development and documentation maintenance](DEVELOPMENT.md): code-to-guide routing, hooks and change review.
- [Testing and GitHub Actions](TESTING.md): installation, commands and automated gates.
- [Zenodo deposit](ZENODO_RELEASE.md): source packaging, citation metadata and prepared upload page.
- [Project index](../PROJECT_INDEX.md): query code symbols and static test candidates.
- [Agent reference index](AGENT_REFERENCE.md) and [insight register](AGENT_INSIGHTS.md): task-specific contracts and evidence.

## Code-to-documentation entry points

The [code-to-documentation table](DEVELOPMENT.md#code-to-documentation-entry-points)
is maintained in the development guide. Update the owning guide and its incoming
links with each contract change; preserve unique archived scientific evidence.
