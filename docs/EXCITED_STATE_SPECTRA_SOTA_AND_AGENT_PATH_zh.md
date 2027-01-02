# 激发态谱学 SOTA 全景与 atomx 全面超越路径

[全谱学与 118 元素物理路线图](spectra_strategy/README.md) · [逐元素实验覆盖地图](spectra_strategy/index.html) · [战略 PDF](spectra_strategy/strategy_zh.pdf)。以 2027-01-02 的目录和归档计算为据，区分电荷态、样品、实测与同条件对照。

本轮[晶场与手性谱、连续谱库仑尾、强场和振电 RIXS](branch_physics/README.md)补充 Ce IV 实测线位、Ce:YAG 吸收带与六条 N₂ 无泵实验。保留单条退化、峰位和绝对能标负结果。合成泵浦和自由离子镜像的数值验证不替代实验。

相对论 GW–BSE 专项见[类氦径向与屏蔽 QED、硅动态变分和全链计时](gw_feedback/README.md)。在[类氦能级修正与硅 GW–BSE](gw_p0/README.md)基础上，已分离两电子辐射项，核对两套 Ar 3p 测量，并在硅自洽的光学联络上计算投影动态屏蔽变分。强场屏蔽自能、独立线位与激子谱网格仍有缺口。[动态矩阵 Dyson](gw_dyson/README.md)、[相对论 GW–BSE 与非吸收谱实算](nist_causal/README.md)和[前轮逐线实验验收](nist_poles/README.md)保留原始协议。[实验谱库](experimental_spectra/README.md)保留数据来源、单位、版本指纹与可用范围。

状态：2026-12-29 立项，2026-12-30 增补[非局域与多次散射实算](excited_chain/README.md)、[Cu K 边晶体与损失验证](cu_k_solid/README.md)及[第二梯队实验对照](spectra_tier2/README.md)。
2026-12-31 更新见[非吸收谱实验复核](non_xas/README.md)。新增分子 XPS、原子 Kα 发射、薄膜 RIXS、硅光学、Ne 强场及宽度的实测或外码对照，复验 Cu 和 hBN 的 EELS。各自保留未过门的物理量。后文立项时的缺测判断以这些分项新证据为准。
上位目标：在**所有涉及激发态的谱学**上超过领域权威方法。本文 = 深度调研（权威代码全景）
+ 物理优先超越设计 + 证据门路线图。与《RIXS 全链路路线图》
（仪器/闭环线，`RIXS_ROADMAP_hyperx_atomx_zh.md` 未随本仓库发布）
和 [FP_XAS_L23_zh.md](FP_XAS_L23_zh.md) §7（L2,3 XAS 证据阶梯）互补：
RIXS 路线图管"光→谱闭环"，本文管"谱→权威方法对标与超越"。

## 当前可重放的谱学链路

各谱种目前达到的精度、未通过的实验及同样本外部对照见[全谱证据表](spectra_atlas/README.md)
和[可筛选看板](spectra_atlas/index.html)。L 边谱形按对齐后的相对量评价。分子 XPS 只在原定 14 条线与论文配对。
下文的项目目标和调研判断不构成精度排名。

|输入与算符|传播和观测量|已验证的范围|尚未通过|
|---|---|---|---|
|固定 16 位点 1s 孔与有限动量自能 → 177 位点全阶及相关短路径|[芯孔内禀卫星](spectra_tier2/satellites/README.md) → 十温、冷却差谱与两条 APS 扫描|293 K 全窗 r/R 为 0.98217/0.08240，高 k R 为 0.03966。FEFF10 同核高 k 为 0.04680|同核 FEFF10 全窗为 0.06420。冷却振幅偏低，忽略内外禀干涉|
|Cu PBE 原胞与中性 1s 芯孔超胞 → 光学多极点自能、路径相关 Debye|[K 边全阶与同窗路径](cu_k_solid/README.md) → 11–293 K 箔|79 原子 293 K r/R=0.9543/0.1471，自洽 FEFF10 为 0.9460/0.1550，十个温度双指标领先|55→79 原子未收敛，高 k 残差仍大，未证实体相优势|
|中性 Cu 原子 DF → 局域球势、Dirac 相移|[实空间曲面波单次 / 全阶回程](excited_chain/cu_exchange.md) → K 边 χ(k)|双中心解析解、独立入射平面波积分、立方约化与角动量对照通过|[293 K 箔实验](excited_chain/cu_score.md)全阶 r=0.469，FEFF10 为 0.703|
|同一 Cu 占据、几何与能零 → 标量 R 矩阵|局域 / 球内非局域 Fock 交换 × 单次 / 全阶|四组计算可分辨交叉项，见 §3.3|Fock 全阶 r=−0.049，缺少晶体屏蔽与损失等物理|
|NiO 两套约束 SCF → 41 通道有效差势|[中间态 Dyson → 同源吸收与 KH 图](excited_chain/nio_map.md)|9 个入射能、原点重放、范数与分箱守恒通过|周期 3p 孔代理，局域 2p 多重态参数，尚无实验能标|
|Cu LAPW 分波 → S(q,ω)|[角窗积分 → 独立低损复合 Poisson 卷积](excited_chain/cu_transport.md)|有限 q、偶极、零厚度、无回卷与质心对照通过|模型低损，尚缺匹配样品的低损和厚度|

三类传播作用于不同自由度。NiO 的跨站点差势和 Cu 球内 Fock 交换是不同的非局域算符。
前两种相干传播保留复振幅，独立的外部低损事件作用于已形成的强度。
已有芯孔或自能贡献的宿主须先检查重复计数。§2 的调研判断沿用原登记，当前能力以实算边界为准。

验收哲学（从 FP-XAS 线继承，对所有谱系一视同仁）：
1. **冻结打分**：公开实验数据库（zenodo/kyushu）+ 预注册窗口/展宽/刚性平移协议，
   Pearson-r 为主要指标；**禁止调参后报分**（无调参验收，r ≥ 0.80，停止 < 0.75 升级表示）。
2. **证据阶梯**：每一代模型（v0 均匀 → v1 因子化 → v2 k 网格 → v3 真偶极 → …）在同一
   冻结协议下打分，负结果同样入档（v1 原子截面定性错误即为一例）。
3. **同一哈密顿量多谱输出**：XAS/EMCD/DR/RIXS/XES/XPS 从同一多重度/嵌入模型出谱，
   杜绝"各家代码拼接"的不一致（权威方法的系统性弱点之一，见 §2/§3）。

---

## 1. atomx 物理资产盘点（护城河）

以下全部为本仓已验证能力（非提案），是超越设计的支点：

| 资产 | 位置 | 验证锚 |
|---|---|---|
| AE Dirac–Fock SCF（点核/有限核）+ 核模型 QED（Shabaev 全算符移植，半局域+非局域投影） | `methods/dirac_fock.py`（`qed=True`） | 流形校准恒等式 1e-12 Ha；Ni Z=28 边位置 +8 meV、ζ2p +33 meV |
| 全阶 Slater 积分 + Cowan/MCDHF 双链 + AMBiT 编译（64/64 单测） | `embedding/native_params.py`、`scripts/rixs_p3_cowan.py`、`~/code/AMBiT` | Pr IV 12 NIST 能级 rms 260 cm⁻¹（5 参联合）；Cowan ×0.734 ↔ 经验缩减 0.735 定量一致 |
| ED-DMFT 收敛浴场（20 自旋轨道 = 5d + 5bath，无手调两能级 CT 模型） | `embedding/ed_dmft.py`、`multibath_ed.py` | NiO 团簇收敛链路；ZRS V² 律精确（w9 ∝ V² ×4/倍频） |
| L2,3 KH-RIXS（含多浴场 CT、热布居、振动 FC+Duschinsky、Floquet 装扮、强场/Volkov/SFA、TDSE 泵浦-探测、XFEL SASE 系综） | `embedding/core_spectra.py`（`rixs`/`rixs_thermal`/`build_core_sector_mb`）、`vibronic.py`、`driven.py`、`volkov.py`、`sfa_pump.py`、`td_driven.py`、`volkov_dressed.py` | P0–P5 + SF1–SF6 全部门通过（精确恒等式锚 1e-13 级）；合成测量反演 s 复原 0.9945 |
| 团簇-CI L2,3 XAS（DF 原子积分 + 配体场，嵌入 NEVPT2/QD-NEVPT2 升级链） | `embedding/charge_transfer_multiplet.py`、`embedded_cluster.py` | 冻结记分板 10 化合物 9 项领先 FEFF10/OCEAN |
| XMCD 求和规则（模型内精确：轨道规则 2 n_h r；自旋规则拒绝理由复核）+ n_h/⟨T_z⟩ 输出 + 积分窗口扫描与解析误差传播 | `embedding/xmcd.py`、`charge_transfer_multiplet.tz_d_cubic` | 18140c52 + T_z 本征值锚（(2−m²)/14，|2,2,↑⟩→−1/7）+ 窗口扫描/传播门 |
| K 前边缘（1s→3d E2）团簇-CI 全光子算符 | `embedding/kedge.py`、`core_multipole_cluster.py`、MP2 | 49c36d4a 提交记录 |
| L2,3 脱共振 KH 发射谱（XES 极限：闭壳 sudden limit + 热脱阻 KH，发射侧含 DMFT 浴场卫星自由度） | `embedding/core_spectra.py`（`xes_sticks_blocked`；`rixs` 已补 `ns` 形参） | blocked==joint rixs 精确门 + closure≈far-detuned O(spread/ω) 标度门 |
| 全单光子算符 e^{ik·r}(ε·p) 及其 Taylor 截断（MP1） | `embedding/retarded_photon.py` | EELS/q 依赖的现成支点 |
| 动态屏蔽 2p-3d（shake-up 边带，κ(iω)） | `embedding/dynamic_screening.py` | — |
| **ABACUS PW 波函数 dump + AE/PS 偶极重建管线** | `/data/runs/abacus_cu_ch/p6_v3_*.py`（运行目录） | G 空间部分波路线对解析检验 0.99998；二进制/文本解析互验；实空间路线已实测取消资格 |
| 冻结打分 harness（22 扫描：zenodo + kyushu，7 化合物 + 子窗 L3/L2） | `scripts/fp_xas_crosscheck_all.py` | 本 harness 即其它谱系的验收模板 |
| 反问题/主动学习雏形（2D 后验网格 + Laplace UQ；简并方向定量） | `scripts/rixs_p4_bayes.py` | 90% CI 含真值；10Dq–F² 近简并 cos=0.954 |

**独有性结论**：以上资产中，"收敛 DMFT 浴场直接进 KH-RIXS"、"DF+QED 芯能级"、"全光子算符
EELS"、"同一团簇哈密顿量出 XAS+RIXS+XMCD+XES"四件事**没有任何一个权威代码同时具备**
（详见 §2 全景表的"无"列）。

---

## 2. 权威代码全景（2024–2026 深度调研）

### 2.1 XAS/XANES/EELS/EXAFS 家族

调研结论（2026-12-29，网络核实；标注【未核实】者依领域常识）：

**总体格局**：没有任何单一代码能在同一物理框架下同时给出 (a) K 边带结构+BSE 精度、
(b) L/M 边原子多重态+CT 精度、(c) EELS 动量转移分辨、(d) EXAFS 实空间路径求和——
四者分别由 OCEAN/exciting/XSpectra、CTM4XAS/Quanty/ROCIS、TELNES3/CASTEP、FEFF/Demeter
占据，且理论框架（格林函数/BSE/多重态/超胞芯孔）互不兼容。

**核心 XAS 代码表**：

| 代码 | 物理 | 芯孔 | 相对论/SOC | 精度标尺 | 许可 |
|---|---|---|---|---|---|
| FEFF10 (2020/21) | 实空间多重散射 GF + muffin-tin + Hedin–Lundqvist 自能 | 终态规则 | 标量相对论势 + 部分末态 SOC | K 边定性~半定量；EXAFS 定量 | 学术注册非开源 |
| OCEAN 3.2.x | BSE（Lanczos，无需空带）+ 可选 GW | BSE e–h 对（无显式芯孔超胞） | 芯态 SOC（L 边） | 与 exciting 互相关 0.998（Ti-O-10） | 开源 |
| exciting | 全电子 LAPW+LO + BSE/TDDFT/GW，DFT-1/2 | BSE e–h 对 | 全相对论选项 | 同 OCEAN | GPL |
| FDMNES | 全势有限差分 / 多重散射双模式，自洽 | 芯孔超胞 | 全相对论+SOC+XMCD；LSDA+U；内建 TD-DFT 补 3d L 边多重度 | K 边优于 muffin-tin；L 边半经验 | 免费源码（许可未标注） |
| XSpectra (QE) | GIPAW 芯孔赝势 + Lanczos | 超胞全芯孔 | 芯态 SOC | 与 BSE 0.990（差异源于屏蔽芯势强度） | GPL |
| GPAW | PAW 实空间/LCAO，芯孔 CHN/MND | 冻结芯+显式芯孔 | ZORA 类 | K 边好，L 边单粒子 | GPLv3 |
| CASTEP/WIEN2k | 平面波/FP-LAPW + 芯孔赝势/超胞 | 全/半芯孔 | 标量+SOC 选项 | K 边半定量 | 商业/学术 |
| CTM4XAS v5.5/6 | CT 多重度（Cowan+Butler+Thole） | 终态多重度 | 原子 2p SOC 全含 | 3d/4d L 边、RE M 边形状/分支比黄金标准 | 免费非开源 |
| Quanty | 二次量子化多体脚本（晶场/Anderson 杂质） | 终态多重度 | 全原子 SOC | 同上+可扩展 | [注册下载，许可见官方](https://www.quanty.org/download) |
| ORCA ROCIS/DFT-ROCIS | DFT + 限制开壳层 CI singles（3 参数标定） | ROCIS 单激发 | 平均场 Breit–Pauli SOC | 3d L 边"好到优秀"；无卫星、无 CK 寿命 | 免费学术闭源 |
| StoBe-deMon | 分子 TP-DFT/ΔSCF（半芯孔） | 过渡势 | 标量相对论 | C/N/O K 边经典 | 学术注册，活跃度降 |
| QUESTAAL | FP-LMTO + QSGW/DMFT | 无专用芯激发模块 | 至全相对论 | 谱函数级 | GPLv3 |

**已知失效模式（XAS 部分，调研核实）**：
1. K 边绝对能量普遍偏 1–10 eV，需 ΔSCF/实验对齐；
2. 3d L 边多重态：单粒子代码系统性丢失 2p–3d 多体重排 → 分支比/白线形状错
   （arXiv:2504.08458 明确显式芯孔法"除多重态外可用"）；
3. L3/L2 分支比之谜（动态屏蔽+多通道耦合 cond-mat/0203097 + CT；RE M 边
   2025 仍有新反常 arXiv:2504.19630）；
4. Ce L3 混合价：单组态从头算仍不能复现（Chem. Eur. J. 2024；arXiv:2609.32968）；
5. 芯孔屏蔽与超胞假象：金属屏蔽处理不一致（Cu 金属 L 边著名困难案例——即本仓 P6）；
6. 寿命展宽全经验 Lorentzian，Coster–Kronig 通道无第一性原理寿命；
7. 振动展宽基本被忽略（FEFF10 有 MD；OCEAN/exciting/XSpectra 无）。

**EELS**：ELNES 与 XAS 偶极极限同算符，失效模式全部继承；q>0 非偶极仅 TELNES3/CASTEP
较完整；TELNES3 对 V2O5/VO2 O K 边仅定性复现（Nanoscale Adv. 2024）；**无代码把
BSE 芯激子 + 动量分辨 DDSCS + 多重态合一**——L 边 EELS 数据无法用多重态代码（无 q）。
abTEM（2023–2026 快速成长的开源 TEM 模拟包）是新变量。

**EXAFS**：FEFF 路径 + Demeter/Athena/Larch 拟合生态是事实标准；失效模式 = 高 Z
多重散射收敛、无序处理（静态 Debye-Waller 非谐失效）、拟合病态（CN/σ²/ΔE0 强相关）、
非弹性损失唯象；2024–2026 新动向 = 逆 EXAFS 定结构（arXiv:2409.09693）、RL 自动拟合
（PMC12092777）、贝叶斯精调 XANES 输入（IUCr 2026）。**空白：MD 快照→EXAFS 的误差带
量化、非弹性损失第一性处理、近边/扩展边无缝统一产品化。**

**2023–2026 新动向（ML/数据库）**：OmniXAS（PRM 2025）、XANE(3) E(3)-等变
（5941 条 FDMNES 谱训练，arXiv:2604.12140）、family bucket（Chem. Sci. 2025）、
XASdb（Materials Project FEFF 高通量）+ L 边库（Sci. Data 8, 153 (2021)，14 万条
FEFF9 谱）+ AiiDA XSpectra WorkChain；ML 标签几乎全来自 FEFF——差异化必须转向
ML 不能覆盖的绝对精度/新物理。

**Physics-first 空白（本家族，调研核实）**：无 QED（重元素 K 边 eV 级）；无统一
相对论框架（分子 ZORA/2c vs 固体标量+SOC 拼贴，周期 4 分量 Dirac 芯激发缺失）；
无 GW+DMFT+BSE 统一自能（关联体系"屏蔽 U 多重度 ⊗ 带连续谱"无人从头做，Ce/U 是战场）；
无振动分辨芯激发（K 边 pre-edge FC 精细结构只有 MD 采样近似）；无 RIXS 统一带+多体重建。

### 2.2 RIXS/XES/磁二色/XPS 家族

调研结论（2026-12-29，网络核实；标【未完全核实】者为领域知识补充）：

**总览表**：

| 代码 | 谱 | 技术 | 相对论 | 许可 | 状态 |
|---|---|---|---|---|---|
| EDRIXS | RIXS | 团簇多重度 ED + KH（Krylov） | 全原子多重度含 SOC | GPLv3 | 活跃；XFEL 实验标准对照 |
| Quanty / Quanty4RIXS | RIXS/XAS/XPS/XES | 多重度 ED，Lanczos + KH | 全多重度含 SOC | [Quanty 注册下载](https://www.quanty.org/download)，扩展另核 | 活跃；1s2p RIXS 标准工具 |
| CTM4XAS / CTM4RIXS | XAS/XMCD/RIXS/XPS | 电荷转移多重度 | 含 2p SOC | 免费非开源 | 维护为主；RIXS 后端 Windows-only |
| CINCINNATI | XAS/XES/XPS | Tanaka 团簇多重度 | 多重度 | 学术免费【未完全核实】 | Butorin 组使用 |
| OCEAN 3.x | XAS/XES/RIXS/NRIXS | DFT+BSE（屏蔽芯孔），GW 修正 | 标量相对论 + 边依赖 SOC | 开源 | 活跃；RIXS 内建 |
| FEFF9/10 | XAS/XES/XMCD/EXAFS | 实空间多重散射 Green 函数 + Hedin–Lundqvist | Dirac 相位移动（标量为主） | 注册许可非开源 | 主力；FEFF10+Corvus 工作流 |
| StoBE-deMon / ADF(AMS) | XES/XAS | 分子 TP-DFT / TDDFT (ZORA) | 标量/ZORA | 学术免费/商业 | 低活跃；分子 XES 被 ORCA 取代 |
| ORCA | XES/XAS/XPS (ΔSCF/ROCIS) | 单电子 DFT/TDDFT/ROCIS | ZORA 标量+SOC | 学术免费 | 分子 XES 事实标准；VtC-XES 需 eV–20 eV 经验平移 |
| LDA+DMFT RIXS（Hariki–Kuneš；eDMFTF/TRIQS） | RIXS/XPS/XAS | AIM + DMFT 自治 bath + KH | 原子多重度+SOC | 开源依赖包 | 活跃（镍酸盐/铱酸盐系列） |
| GW 芯能级（CP2K 系等） | XPS | G₀W₀/evGW/scGW + ΔSCF | 标量 + 解析相对论修正 | 开源 | CORE65 基准 MAE ~0.3 eV (JCTC 2022) |

**RIXS 三条技术路线与失败模式**：
1. 多重度路线（EDRIXS/Quanty/CTM4RIXS）：参数手调（dd 激发对 10Dq/Slater 极敏感，
   系统偏高是通病，需 60–80% HF 折减）；团簇 1–2 位点无动量色散；分支比/强度对
   终态寿命处理粗。
2. 能带 BSE 路线（OCEAN/FDMNES）：无局域多重度/自旋激发，强关联体系 dd/CT 激发
   失效；FDMNES RIXS 2024 后基准文献空白。
3. DMFT 路线（Hariki–Kuneš LDA+DMFT+KH）：可同给多重度+CT+连续 e–h 激发
   （LuNiO₃、无限层镍酸盐、Sr₂RuO₄ 自旋/轨道动力学 Nat. Commun. 2023），但多重度
   参数仍源自原子结构/HF，bath 离散化有数值噪声；非平衡/泵浦 RIXS（arXiv:2012.10067、
   arXiv:2606.09440）是 2025–2026 新方向。
4. **空白**：无"第一性原理 KH-RIXS + 收敛 DMFT bath + 零经验参数"的公认成品代码。

**分支比异常**（L3/L2 ≠ 2/3）：共识成因 = 芯-价多重度 + 初态组态混合（3d 系）/
4d SOC（4d 系）+ 金属 Coster–Kronig 混合（CoS vs CoF₂ 发射分支比 0.55–1.71，
JPCC 2017 PMC5694969）。单电子 DFT 恒 2:1 必败；CTM/Quanty/EDRIXS 与 LDA+DMFT
多重度杂化可复现；de Groot 综述明确指出多数 DFT 代码处理不了局域自旋与 3d–3d 多极。

**XES/XEOL**：OCEAN XES 与 XAS 同框架（Fe Kβ VtC 已验证）；FEFF9 全谱；ORCA 分子
事实标准但绝对能量需经验平移（ferricyanide 平移 23 eV，Nat. Commun. 2023）；
Kβ RXES 缺系统基准；**XEOL 无主流第一性原理代码**（明显缺口）。

**XMCD 求和规则实践误差源**（已核实文献）：⟨T_z⟩ 低对称不可忽略（Commun. Phys. 2026）；
L3/L2 多重度混合限自旋规则精度（Piamonteze–de Groot PRB 80, 184410）；混合价 n_h 不确定
（arXiv:2511.11260）；FY 产额自吸收畸变；无非立方偏振误差。惯例：m_L/m_S 比值最稳健。
**无主流代码系统化"求和规则积分量的误差传播"**。

**XPS**：ΔSCF（周期全电子相对位移 <0.2 eV）；GW 芯能级 CORE65 MAE ~0.3 eV、
裸 G₀W₀ 可丢 1s 准粒子峰（Golze JPCL 2020）；卫星结构需 AIM+DMFT（SrTiO₃/TiO₂ 复现，
2024）或 Multiplet-C 累积量（arXiv:2107.10409）；CTM4XAS 基本多重度不算 shake/CT 终态
（2025 XPS Insight Note doi:10.1002/sia.7383 明确警告）；U_pd/Δ"最佳实践"无统一标准。

**atomx 可利用缺口（本节）**：(1) 无手调参数链（cRPA U、Δ、10Dq 的 Wannier 恒等式传递）；
(2) 求和规则误差传播 + 模型内自洽 n_h/⟨T_z⟩ 输出；(3) Kβ/RXES 统一寿命+多重度基准；
(4) trRIXS 泵浦-探测 KH 扩展直接对接 2025–2026 XFEL 实验；(5) 同一哈密顿量多谱输出。

### 2.3 价激发（GW-BSE/TDDFT/多参考）家族

调研结论（2026-12-29，~20 轮定向检索核实；⚠ 为未完全核实项）：

**GW-BSE 总览**：

| 代码 | GW 变体 | BSE 核 | 相对论 | 谱覆盖 | 许可 |
|---|---|---|---|---|---|
| BerkeleyGW 4.0 | G0W0/evGW/qsGW | 全 BSE/TDA，q≠0 exciton | 全自旋轨道（2022 全 spinor） | 光学、EELS | 修改 BSD |
| Yambo 5.3 | G0W0/evGW/qp-scGW | 分块核 + Haydock/SLEPc | 标量+SOC 可选 | 光学 BSE、EELS、QP | GPL |
| VASP 6.x | G0W0/scGW(EV) | PAW+GW BSE，**芯激发 BSE 官方支持** | 标量 ZORA 级（PAW） | 光学 BSE、XAS、XPS | 商业 |
| exciting "nickel" | G0W0 全相对论模式 | BSE/多体 TDDFT 核 | **全势 LAPW+LO 全相对论（SOC/ZORA）** | 光学/XAS/EELS/RIXS/Raman/pump-probe | GPL |
| WEST (QE) | 全频率 G0W0（无空态） | GPU BSE、TDDFT、QDET | 标量 PAW | QP、光学 BSE | GPL |
| MOLGW | G0W0/evGW/qsGW/scGW/GW+SOSEX，CD 积分 | 全电子 BSE（光学 + K-edge XAS） | **X2C 相对论平均场** | 分子光学 BSE、K-edge XAS、芯结合能 | GPL |

**基准结论**：GW100 仍是主基准（2024：G0W0@PBE 在 O3/BeO/MgO/BN/CuCN 多极困难；
evGW MAE 12 meV）；scGW ~0.3 eV、qsGW ~0.2 eV（对 CCSD(T)）；**芯态 G0W0 不可靠是
2024–2026 文献公认痛点**（常用经验剪刀差对齐）——BSE 芯谱的绝对定位是原子级代码的
切入点。[ΔCCSD(T) 最大误差 0.22 eV](https://doi.org/10.1021/acs.jctc.9b00568)来自该文的分子集，不能外推到 CORE65 全集。CORE65 的 GW 侧 G0W0@PBEh(α≈0.45)/evGW0@PBE
0.2–0.3 eV MAE。BSE 缺三重激发 → shake-up 卫星缺失。

**固体 BSE-XAS 三强格局**（Ti-O-10 头对头基准 PRM 8, 013801 (2024)）：
**OCEAN（GW/BSE 赝势）vs exciting（全势全电子 BSE）vs XSpectra（PAW core-hole ΔSCF）**——
OCEAN 与 exciting 相关系数 0.998（35 eV 区间）；XSpectra 0.990（差异源于屏蔽芯势强度）；
相对边位标准差 ~0.2–0.3 eV。**Ti K-edge 续篇（arXiv:2609.33776）：预峰需四极 + 热无序，
主峰 shake-up 需多体，半局域 DFT 在关联主导体系不足。**

**TDDFT/多参考**：价激发失效模式已确立（长程 CT 低估、双激发失败、凝聚相三重态需
SRH+PCM、振子强度文献间差一个量级）；ADC(2.5) 统计误差 ~0.06 eV（2024 CC3 基准，
优于 CCSD(T)(a)*）；NEVPT2 双激发 63 态 MAE 0.13–0.15 eV；XMS-CASPT2 无 IPEA 时
RMSE 可达 0.5 eV。超快：SHARC 4.1 / Newton-X（CP2K 界面 2025）/ Hefei-NAMD（E(3)
等变加速 Nat. Commun. 2025）；**XFEL 光源模拟（GENESIS/WPG/XTANT）与电子结构谱学
之间没有统一代码**。

**统一代码覆盖矩阵**（谁覆盖哪些谱）：

| 代码 | 光学 | XAS | XES | XPS | RIXS | EELS | 超快 |
|---|---|---|---|---|---|---|---|
| exciting | ✅ | ✅ | ⚠ | ✅ | ✅ | ✅ | ✅ |
| ADF/AMS | ✅ | ✅ | ⚠ | ✅ | ❌ | ❌ | ❌ |
| ORCA 6 | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ | ⚠ |
| MOLGW | ✅ | ✅(K-edge) | ❌ | ✅ | ❌ | ❌ | ❌ |
| OCEAN-3 | ❌ | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ |
| EDRIXS/Quanty | ❌ | ✅ | ✅ | ❌ | ✅ | ❌ | ❌ |

**待验证的方向**（下列市场覆盖判断仅代表立项时的抽样）

1. **相对论 GW–BSE 与芯谱辐射修正**。已有[周期自旋量 GW–BSE](https://arxiv.org/abs/2206.00808)。本仓独立验证[闭壳层原子链](nist_causal/gw.md)与[点核屏蔽自能](nist_causal/irr.md)，尚未完成同一物理空间中的合并。撤回此前未充分支持的首创判断。
2. **RIXS 无头对头代码基准**——固体 XAS 有 Ti-O-10，RIXS 没有；先做基准即立标准。
3. **XFEL SASE 统计 + 缀饰态 + 芯谱统一框架无竞争者**。
4. **ML 谱学标签全部来自 FEFF**（CuXASNet/MEM-XANES/XAStruct/XANE(3)）——无 GW-BSE
   标签、无 RIXS 代理、无多谱头统一模型。
5. 没有一个代码同时给出「分子+固体 × 光学+XAS+XES+RIXS × GW-BSE+TDDFT+多参考 ×
   相对论」——统一代码机会窗口。

---

## 3. 逐谱系超越设计

格式：权威现状 → 其失败模式（调研证据）→ atomx 设计 → 证据门（冻结协议，无调参）。

### 3.1 XAS L2,3（3d/4d/5d 过渡金属）

- 权威：FEFF10（实空间多重散射）、OCEAN（BSE+屏蔽芯孔）、FDMNES、CTM4XAS/Quanty（多重度）。
- 失败模式：单电子/多重散射给不出 L3/L2 分支比异常与局域多重度权重（de Groot 综述明确
  DFT 代码处理不了局域自旋与 3d–3d 多极）；BSE 强关联 dd/CT 激发失效；多重代码参数手调。
- atomx 设计：**已完成**——团簇-CI（DF 原子积分 + 配体场 + 嵌入 NEVPT2/QD-NEVPT2 升级链）
  冻结记分板 10 化合物 9 项领先；**进行中**——P6 Cu metal 能带+芯孔线（[LAPW 2p 孔自洽和有限 q 顶点通过，XAS 谱形未通过](exciting_2026_12_30/phase2/cu_nio.md)）。后续可比较赝势导带重建与直接 LAPW 分波，
  再把 ED-DMFT 自能接入能带 XAS（权威没有"多重度+DMFT"的能带 XAS）。
- 证据门：P6 冻结 r ≥ 0.80（停止 < 0.75 升级表示，已注册）；4d/5d 体系扩展冻结集。

### 3.2 K 边 / K 前边缘

- 权威：XSpectra（PAW core-hole ΔSCF）、OCEAN（GW/BSE）、exciting（全势 BSE）、FEFF。
- 失败模式（Ti-O-10 基准 + 2026 续篇）：预峰需四极 + 热无序；主峰 shake-up 需多体；
  半局域 DFT 关联主导体系不足；芯态 G0W0 不可靠（经验剪刀差）。
- atomx 设计：**已完成首增量**——K 前边缘（1s→3d E2）团簇-CI 全光子算符模块
  （`kedge.py`，49c36d4a）；独有支点：E2/E3 高多极用 MP1 全算符 e^{ik·r}(ε·p) 严格展开
  （权威 FEFF/OCEAN 的多极是原子相位移动近似）；QED 修正可直接进芯能级定位。
- 证据门：把 Ti-O-10 协议（PRM 8, 013801）复刻为冻结集，atomx vs OCEAN/exciting/XSpectra
  头对头；加入 rutile TiO2 已有扫描。

### 3.3 EXAFS

- 权威：FEFF（+IFEFFIT/Demeter/Athena/Larch 拟合生态）。
- 失败模式：muffin-tin 势 + Hedin–Lundqvist 自能的经验性；S₀²/σ² 经验参数；
  近边多重散射与边外单散射在同一框架内精度不均；相对论只到原子散射相位移动。
- 已实现 [real_space.k_edge_chi](../src/atomx/scattering/real_space.py)，由球形势相移和几何
  计算相对孤立原子的 K 偶极调制。固定 13 个 Cu 原子，ℓ≤12→14 最大 |Δχ| 为 3.59×10⁻⁵。
  单次→全阶的实验 r 从 0.460 到 0.469，平方残差比 R 从 10.33 增至 11.05，
  同几何 FEFF10 的 R 为 3.12。首轮未过，S₀² 固定为 1 只定义对照条件。
- [同一非相对论 R 矩阵的四组对照](excited_chain/cu_exchange.md)显示，
  更换交换算符会改变多次散射增量。两种交换下的「全阶减单次」之差的绝对值总和
  占 Fock 全阶 ∑|χ| 的 30.51%。不能把两种效应当作独立修正相加。
- [交换归因](cu_k_solid/exchange.md)中中心与近邻的相位变化在 61 个 k 点同向，
  近邻相位项比模长项大。d 分波改变幅度大，净贡献却减小了部分实验残差。
  球内冻结原子 Fock 与晶体动量依赖的自能有不同物理覆盖。
- [晶体对照](cu_k_solid/README.md)固定 Cu 箔原 k²χ、能零和 S₀²=1。以全电子原胞势和
  16 原子 1s 孔超胞、实频光学损失与相关 Debye 求曲面波全阶。与自洽 FEFF10
  相比，293 K 改善主要在 k<6 Å⁻¹。另一条 [APS 室温透射](cu_k_solid/aps.md)
  导数边能下 r=0.8393 对 0.8089，改用扫描头能零时两者均低于 0.8。
  [扩壳与热协方差](spectra_tier2/exafs/README.md)补齐 8 Å 内全部 2–6 段。177 位点
  全阶 r=0.95862、R=0.13509，FEFF10 为 0.95110、0.15278。7–9 Å⁻¹ 仍失分。
  末两档全阶差 0.00473，有限路径未收敛。绝对吸收率和 S₀² 的微观计算仍未完成。
  [高 k 分解与计时](spectra_tier2/diagnostics/README.md)显示十温度下振幅过大抵消了方向优势。
  [正向求解与效率](spectra_tier2/production/README.md)保留完整六段窗口，可选
  [最短共线族弯折](spectra_tier2/bending/README.md)把 293 K 全窗 R 降至 0.12750，
  此时高 k 仍逊于 FEFF10。
  进一步采用[Thomas–Fermi 有限动量色散](spectra_tier2/dispersion/README.md)，293 K 两窗 R 为
  0.10776、0.24484，均低于 FEFF10 的 0.15278、0.25717。十温度与 APS 复核方向一致，高 k 振幅仍偏强。
  [互易求解](spectra_tier2/reciprocal/README.md)保留全阶与六段空间，3/5 与 1/3 色散的两温正向分别加速 2.00 和 2.20 倍。
  [独立热模型检验](spectra_tier2/lattice_full/README.md)发现两套中子力常数均改善十条单温曲线，但冷却残差升高。
  [点孔内禀卫星卷积](spectra_tier2/satellites/README.md)对十温、冷却与两条 APS 扫描两种能零均改善两窗 R。
  同核对照中高 k 15 项全领先，全窗 7 项领先。改用[能量归一的单中心偶极背景](spectra_tier2/background/README.md)后，全窗 R 均上升。
  新增 [NSLS 10 K 铜箔](spectra_tier2/heldout/README.md)，两种能零下高 k 的 R 均领先同核 FEFF10，全窗各胜一次。
  [91 点并行和残差修正](spectra_tier2/kgrid/README.md)复算全部 17 项，六项指标最大变化低于 3.54×10⁻¹⁴。
  5–7 Å⁻¹ 振幅和冷却响应仍偏弱，不能把残差变化归给裸交换或用振幅重标度消除。
  [点孔与轨迹干涉](spectra_tier2/loss/README.md)及[扩展共线弯折](spectra_tier2/focus/README.md)未过联合检验。
  后续检验量子干涉和完整振动模型。固定球势直接采样热位移会引入球重叠。
  [NiO](spectra_tier2/exafs/nio/atomx/README.md)冻结 11 温和 3.3–9 Å⁻¹，权重不明，
  非磁弹性全阶在 300 K 的变号 F1 为 0.48。[加入寿命和单极点自能](spectra_tier2/exafs/nio/loss/README.md)后
  匹配从 6 次降至 0 次。色散进一步使变号向高 k 偏移，采用相同有限路径窗口后退化仍存在。

### 3.4 XES（Kα/Kβ/VtC 发射）

- 权威：OCEAN XES（同 BSE 框架）、FEFF9、ORCA（分子事实标准，VtC 需 eV–20 eV 经验平移）。
- 失败模式：过渡势/单电子法丢发射末态多重度与芯孔屏蔽弛豫；Kβ 主线对 3p–3d 交换
  敏感而 3p 芯孔多重度被简化；RXES 带宽/寿命处理各家不一；**XEOL 无主流第一性原理代码**。
- atomx 设计：**近水楼台**——KH-RIXS 的脱共振极限即 XES，`core_spectra.rixs()` 已在
  同一 DMFT 浴场哈密顿量上算中间态衰减；XES = KH 中间态远离共振 + 发射侧末态求和。
  独有：DMFT 浴场的 Kα 卫星结构（屏蔽响应进发射线形——无任何权威代码做过）；
  3p 芯孔多重度用团簇-CI 严格处理（FEFF/OCEAN 无此自由度）。
- **实现状态（2026-12-29）**：`core_spectra.xes_sticks_blocked` 已落地——热脱阻 KH 与
  strict sudden 闭壳极限两模式，发射侧末态 = p⁶d^N*（dd/CT/浴场 shake-up）。证据门：
  blocked 路径与 joint-sector `rixs` 完全一致（任意 detuning）；closure 与远脱阻 KH 在
  O(spread/ω) 标度内一致（亮线逐 stick 实测 ~4×spread/ω）；γ 无关性通过。诚实边界：
  当前团簇为 L 边（2p 芯），给出 3d→2p 发射；K 边 Kα/Kβ（1s 芯）需新建 1s 芯模块（T2）。
  `rixs` 同步补 `ns` 形参（multi-bath 部门此前只能用默认值，joint-sector 参考实现会
  在 mb 部门上选错基态）。
- **首个生产数（2026-12-30，`scripts/xes_nio_demo.py`，NiO eddmft_U8J1 浴场）**：
  脱阻 3 keV（中间态多重态宽 36 eV）下，弹性线占 95.7%、高损失（≥3 eV，CT/浴场
  shake-up）卫星占 4.1%；**关浴（Vb→0）对照：高损失卫星 0.1%（40× 压制）**——
  DMFT 浴场对发射侧卫星结构的贡献首次定量落地（FEFF/OCEAN 无此自由度）。
  closure/detuned 总量比 0.953 = O(spread/ω) 脱阻残差（已声明）。
- **K 边模块实施设计（待做，T2 第 1 项）**：现有 `core_multipole_cluster.KEdgeCluster`
  是 1s/3d/4p 团簇（无 2p 半芯层），不能直接出 Kα。新模块 `kedge_xes.py`：
  位布局 3d(10b) + bath + 1s(2b) + 2p(6b)（1s 无 SOC，2p 带 ζ2p）；相互作用 =
  2p-3d 全 Slater（复用 `pd_coulomb`，p 指 2p）+ 1s-3d/1s-2p 单极 F0 + 1s 芯势
  平均场减除（复用 `subtract_core_mf` 模式）；吸收算符 1s→3d E2（复用 `kedge.e2_cubic`）
  或 1s→2p？否——K 边吸收是 1s→4p E1（4p 不在团簇则走 E2）；发射算符 2p→1s E1
  （新：t[(p_bit, s_bit, q)] = <2p m|C^1_q|1s>，仅 q=0,±1 的 1s→2p 偶极）；
  KH/XES 走 `xes_sticks_blocked` 同构的块分解（芯窗 (0,1) 1s 孔 + (5,6) 2p 孔）。
  门：(i) 闭壳极限 Kα 强度 = 2（每 1s 自旋轨道）；(ii) Kα1/Kα2 分支比 = 2:1（2p
  SOC 双态统计）；(iii) 与 `charge_transfer_multiplet` 的 d 多重度一致（同 d-d 表）。
- **实现状态（✅ 模块落地，T2 第 1 项完成）**：`embedding/kedge_xes.py` 已按上述设计
  实现并通过 5 门（`tests/test_kedge_xes.py`）。门 (i) 实施时修正为物理正确的陈述：
  单 1s 自旋孔 ⇒ 仅 3 个同自旋 2p SO 可发射（偶极自旋对角、填孔），每通道
  Racah 权重 |gaunt(0,0,1,1,m)|² = 1/3 ⇒ 总强度 = 1（非 2），对 n_d 配置精确守恒
  （D†D 纯芯算符）；原子极限单 1s 自旋孔出 3+2 棍（j=3/2 + j=1/2 末态孔），积分
  分支比仍 2:1。其余门：行列式基闭合和独立验证（rel 1e-10）、d² 卫星 >2 棍。
  **Kβ（3p→1s）已扩展**：24-SO 位布局（2p⁶ 闭壳旁观），3p-3d 全 Slater 驱动
  Kβ′ 卫星（d² 全多重下 8 eV 外卫星强度 17.2%，单极近似下严格为 0 —— ON/OFF
  因果门）。**修复一个已提交的真 bug**：`_two_body` 占用预检写反（l 已占时跳过，
  恰为湮灭合法情形），导致 np-3d Slater 全程空转、原 Kα 卫星门空泛通过；
  改用共享 `core_spectra._apply4`，Kα/Kβ 各加 ON/OFF 因果门防回归。
- 证据门：3d TM Kβ 主线 + Kβ′ 卫星冻结集（实验文献数字化）；分支比与卫星强度比为
  主要指标（对 3p–3d 交换最敏感）。

### 3.5 RIXS

[NiO 入射能扫描](excited_chain/nio_map.md)已在同一套中间态给出吸收和 KH 能损谱。
以全阶、完整势为基准，一次 Born 相对 L1 差 1.74%–12.71%，
只保留同原子势块为 0.94%–4.17%。九点中四点后者更大。
这是中间态传播的模型敏感性，未验证转移动量色散或实验精度。

- 权威：EDRIXS/Quanty（多重度 KH 标准）、OCEAN（能带 KH）、Hariki–Kuneš LDA+DMFT RIXS。
- 失败模式：参数手调 + 团簇尺寸小（EDRIXS/Quanty）；无局域多重度（OCEAN）；
  多重度参数仍源自 HF（LDA+DMFT）；**无头对头代码基准**。
- atomx 现状：P0–P5 + SF1–SF6 全部 PASS（KH + 收敛 DMFT 浴场 + 热/振动/多浴场/
  Floquet/强场/TDSE 全链）；文献对比确认偏差在输入标定不在引擎（P4 反演吸收）。
- 设计增量：(1) **RIXS 头对头基准平台**——第一个公开可复现的多方法 RIXS 基准
  （先做基准即立标准，agent 3 核实空白）；(2) 动量色散：团簇 DMFT / 能带-KH 混合
  补 k 分辨；(3) 真实材料 trRIXS 对接 2025–2026 XFEL 实验（实验在等代码）。
- 证据门：RIXS 基准平台发布（EDRIXS/Quanty/atomx 同参数同谱）；NiO dd 能量对实验
  1.05 eV 的偏差经 P4 反演闭环回收（文献对比文档已给出 s≈0.77 预期）。

### 3.6 XMCD/XNLD 与求和规则

- 权威：CTM4XAS（XMCD 标准）、FEFF XMCD 卡、FDMNES。
- 失败模式：多重散射 XMCD 给不出分支比与自旋求和规则所需局域多重度权重；
  求和规则实践误差源（⟨T_z⟩、L3/L2 混合、n_h 不确定、FY 自吸收）无系统化误差传播工具。
- atomx 设计：**已完成**——XMCD 模型内精确（轨道规则 2 n_h r 精确；自旋规则拒绝
  理由复核，18140c52）。独有增量：模型内直接输出 n_h、⟨T_z⟩ 与积分区间敏感性
  （误差传播系统化的真空地带，agent 2 缺口 #2）+ FY 产额自吸收畸变修正模块。
- **实现状态（2026-12-29）**：`tz_d_cubic`（d 壳投影 T_z = (4σ_z−{σ·L,L_z})/28，
  由 P r̂_αr̂_βP = (11δ−{L_α,L_β})/21 严格导出，本征值锚 (2−m²)/14）+ `XMCDResult`
  直出 t_z；`window_scan`（L3/L2 边界 ±3 eV 扫描，d3/d2 窗口积分敏感性）+
  `propagate`（n_h 与 r 独立不确定度解析传播）。已声明未覆盖：FY 自吸收（待几何
  模块）、T_z 的 l 混合部分（模型外）、实验噪声（无噪声模型，由调用方注入 σ_r）。
- 证据门：Fe/Co/Ni 金属 XMCD 冻结集（求和规则矩 vs 实验磁化强度）；m_L/m_S 比值
  为主指标（最稳健惯例）。

### 3.7 XPS / 芯结合能 + 卫星

- 权威：ΔSCF（相对位移 <0.2 eV）、GW 芯能级（CORE65 MAE ~0.3 eV）、
  AIM+DMFT 卫星（SrTiO₃ 复现）、Multiplet-C 累积量。
- 失败模式：单粒子 GW 丢多体卫星；ΔSCF 只给主峰；CTM 基本多重度不算 shake/CT 终态；
  **无任何 GW 流程含 QED**；U_pd/Δ 最佳实践无统一标准。
- atomx 设计：**独有支点 = DF + 核模型 QED 绝对结合能**（Shabaev 全算符已移植，
  流形校准 1e-12 Ha）——对 4f/5d/锕系可达定量级（0.1–1 eV）优势；卫星结构走
  已有团簇/DMFT 浴场（`cluster_auger.py` + dynamic_screening 的 κ(iω)）。
- [气相绝对值](spectra_tier2/xps/README.md)已分开检验 Ne 原子 DF+Breit+QED 和
  CORE65 子集的分子 sf-X2C ΔSCF。14 条线两套基组的最大误差为 0.371、0.319 eV，
  均未过借用的 0.22 eV 目标。固体位移待冻，原子 QED 不直接移植到分子或固体。

### 3.8 EELS / ELNES（含 q 分辨与磁 EELS）

[Cu L₂,₃ 有限 q](exciting_2026_12_30/phase2/cu_nio.md)已有独立粒子 S(q,ω) 与偶极极限检验。
现已接上[平行束角窗与多次非弹性损失](excited_chain/cu_transport.md)。
在 200 keV、0–20 mrad 下，偶极近似相对有限 q 单芯损的 L1 差为 5.10%。
若每次附加损失 20 eV、平均 0.5 次，则 L1 差为 34.11%。这是条件计算。
[实测几何与配对低损](spectra_tier2/eels/README.md)下 Cu L 的 r 从 0.3155 升至 0.9010。
hBN B K 已有光学极限芯激子对照，整谱未稳定改善。仍缺 Cu 芯激子、角度再分配及有限 q 验收。

- 权威：exciting/OCEAN（BSE EELS）、WIEN2k TELNES3、CASTEP、QUESTAAL。
- 失败模式：主流实现限偶极近似；q 依赖/磁偶极 EELS 文献稀疏；芯势处理各家不一。
- 算符边界：芯损取纵向密度顶点 exp(−iq·r)，光子吸收用横向光子算符。
  偶极极限可交叉检验。EMCD 还需要不同动量间的复混合响应和衍射几何。
- 证据门：BN/石墨 π*/σ* 双碰函数（Bethe 面）冻结集——q 依赖是最强区分度观测量。

### 3.9 光学/价激发（UV-Vis，第三梯队）

- 权威：GW-BSE（BerkeleyGW/Yambo/exciting/WEST）、TDDFT（Octopus/GPAW）、
  EOM-CC/ADC/NEVPT2（ORCA/Q-Chem/OpenMolcas/BAGEL）。
- 失败模式：起点依赖与多极困难（GW）、CT/双激发失败（TDDFT）、IPEA 敏感性（CASPT2）。
- atomx 设计：**短平快**——嵌入 NEVPT2/QD 团簇已在本仓，直接出分子/团簇光学谱
  （与 XAS 共享状态）。已实现的原子 GW–BSE 仍需独立检验谱权重和顶角，随后扩展到周期介电矩阵与芯谱。
- 证据门：QUEST 基准子集（多参考部分）；固体侧先用已有化合物光学数据。

### 3.10 超快/时间分辨（tr-XAS/tr-RIXS/泵浦-探测）

- 权威：实验领先（SwissFEL Ir L₃、NiO trRIXS arXiv:2504.16653、Heisenberg-RIXS
  仪器 2025），代码端 EDRIXS 无时间分辨、OCEAN 无泵浦。
- atomx 现状：SF1–SF6 全链 PASS（Floquet/TDSE/XFEL SASE 系综/SFA 符合/Volkov 装扮），
  已测出"产额非平均场泛函 + Rabi 饱和压缩 SASE 涨落"等新物理。
- 设计：真实材料 trRIXS（td_cluster_rixs 已起头）+ hyperx SASE 数字孪生对接束线
  （RIXS 路线图 H4 线）。
- 证据门：与 XFEL 实验组合作对拍（文献已确认实验等代码的供需）。

### 3.11 XEOL（探索性缺口）

无主流第一性原理代码；载流子级联 Monte Carlo 定性。列为观察项，不投主线。

---

## 4. 统一超越主题

1. **参数第一性原理化**：权威 KH-RIXS 代码（EDRIXS/Quanty）的手调 10Dq/Slater/Δ 是最大
   系统误差源（本仓 RIXS 文献对比已实测：10Dq 高估 30%、F^k 低 20%）。atomx 路径：
   ABACUS DFT/cRPA/Wannier 恒等式链 → 无手调浴场与多重度参数（P6 的 FP-B 阻塞教训：
   O-2p 满壳使 DFPT-U 病态，需 cRPA 替代路线）。
2. **相对论 + QED**：FEFF 的 Dirac 相位移动止步于原子散射；OCEAN/FDMNES 标量相对论；
   ORCA ZORA 无 QED；**没有任何 XAS/RIXS 权威代码带核模型 QED/Breit 全阶**——对
   4f/5d/锕系 M/N 边与 XPS 结合能，这是定量级（0.1–1 eV）而非微调级优势。
3. **同一哈密顿量多谱输出**：XAS+XMCD+RIXS+XES+XPS 从同一团簇/嵌入模型出谱，
   保证分支比、求和规则、卫星结构的内部自洽（权威做法是 4 个代码 4 套参数）。
4. **冻结打分 harness 泛化**：把 `fp_xas_crosscheck_all` 的协议推广为每新增一个谱系
   先建公开数据扫描集（zenodo 已有 XAS/RIXS 库；XMCD/XES 需自建），无调参验收。
5. **超快线已领先**：trRIXS/泵浦-探测/Floquet/SFA 链（SF1–SF6）在权威代码里是空白
   （EDRIXS 无时间分辨；OCEAN RIXS 无泵浦），2025–2026 XFEL 实验在等代码——直接对接。

---

## 5. 路线图与证据门

原则：每谱系先建**冻结数据集**（公开实验数字化 + 预注册协议），再进模型；每个增量
带证据门（通过/阴性/升级表示三态）。梯队按"复用现有资产的程度"排序。

### 第一梯队（0–1 个月，资产已就位，增量小）

| 谱系 | 动作 | 证据门 |
|---|---|---|
| XAS L2,3（P6 收口） | Cu 周期分数孔与 LAPW 分波已接通，实验未过。后续分离稀释芯孔和激子响应 | 冻结 r ≥ 0.80（注册判据，< 0.75 升级表示） |
| XES | L 边 `xes_sticks_blocked` 与 K 边 `kedge_xes` 已有团簇级检验，见 §3.4 | 3d TM Kβ 主线+卫星冻结集；卫星强度比指标 |
| XMCD 误差传播 | ✅ 模型内 n_h/⟨T_z⟩（`tz_d_cubic`）+ 窗口扫描 + 解析传播 + FY 自吸收修正（`fy_correction`，exact slab 反演；残差一阶 ∝ μ_ch·\|∂ln att/∂μ_tot\| 已声明，浓磁厚样需逐通道迭代）；✅ 冻结参考矩已注册（`data/xmcd_reference_moments.json` + `reference_data/xmcd_moments.py`：Fe 2.10/0.09、Co 1.58/0.14、Ni 0.61/0.05 μB，n_h 3.39/2.49/1.45，Chen 1995 PRL / Stöhr 1999 溯源， spread 显式登记不静默平均） | Fe/Co/Ni 求和规则矩 vs 实验磁矩 |
| 冻结 harness 泛化 | ✅ 谱系无关核心 `src/atomx/frozen_score.py` 已落地（Window + frozen_score + 指标注册表），与 kyushu harness 数值对齐门通过；XAS 适配层保留在原脚本不动 | 新谱系接入 < 1 天 |

### 第二梯队（1–3 个月，需要新建模块/数据集）

| 谱系 | 动作 | 证据门 |
|---|---|---|
| EXAFS | [Cu 177 位点六段、十温度](spectra_tier2/exafs/README.md)，[NiO 11 温](spectra_tier2/exafs/nio/atomx/README.md) | [Cu 同核比较](spectra_tier2/satellites/feff_control.md)高 k 领先，全窗有反例，NiO 未过 |
| EELS q 分辨 | [Cu 实测角窗及低损、hBN B K 芯激子](spectra_tier2/eels/README.md) | 需有限 q Bethe 面与配对方向实验 |
| XPS 绝对结合能 | [分子 14 线和 Ne 原子](spectra_tier2/xps/README.md) | 0.22 eV 最大误差未过，固体位移未验 |
| RIXS 头对头基准平台 | [Ni²⁺ 四偏振同参](spectra_tier2/rixs/README.md)，[批量求和](spectra_tier2/rixs/batched.md)与 EDRIXS 通过 | 待原生 Quanty，尚未公开发布 |
| XAS 多体重建线 | [CeO₂ 电荷转移与 L/M 检验](spectra_tier2/xas/README.md) | SPring-8 通过，APS 迁移失败，M₄,₅ 整谱待验 |

### 第三梯队（3–12 个月，系统工程）

| 谱系 | 动作 | 证据门 |
|---|---|---|
| 带-KH RIXS（动量色散） | 能带-KH 混合 / 团簇 DMFT，补 EDRIXS 无 k 的空白 | 色散曲线 vs 实验（如 Sr₂RuO₄ 文献 Nat. Commun. 2023） |
| 超快真实材料 | td_cluster_rixs 接真实多重度 + hyperx SASE 束线 | XFEL 实验组对拍（文献确认供需） |
| 光学/价激发 | 嵌入 NEVPT2 出分子光学谱（共享状态）；固体 GW-BSE 长程立项 | QUEST 多参考子集 |
| 相对论+QED 芯 GW | [Dirac 起点的电子关联自能](nist_causal/gw.md)与两电子辐射自能分别验证 | 芯结合能基准领先 ΔCCSD(T) 之外的重元素区 |
| ML 代理（差异化） | 以本仓多体输出（非 FEFF）为标签训练结构→谱代理 | 标签偏差审计：GW-BSE/多重度 vs FEFF 标签对比 |

### 风险缓解对应
- 浴场维度墙 → Lanczos/Krylov 已在 `build_core_sector_mb` 起头（§6.1）；
- EXAFS 与光学分别复用 `scattering/` 径向相移、[能带光学与 BSE](EXCITING_REPRODUCTION_PLAN_zh.md)，
  保留各自的能零与响应定义；
- 冻结数据集缺失 → 先用文献数字化（RIXS 文献对比文档的工作流已跑通），
  逐步换正式数据库条目。

---

## 6. 风险与开放问题

1. 浴场/团簇维度墙（ED 指数涨）→ Lanczos/Krylov 替代全对角化已在 build_core_sector_mb 起头；
2. k 空间色散：团簇-CI 无动量分辨，能带+芯孔线（P6 管线）补连续谱与色散——两线互补而非互替；
3. 公开 XMCD/XES/EELS 冻结数据集尚不存在，需要自建（对标 FEFF/OCEAN 输出 + 实验文献数字化）；
4. 原子相对论 GW–BSE 已进入 P0。晶体有限动量屏蔽、动态顶角和一致的 QED 耦合仍属后续工作。
