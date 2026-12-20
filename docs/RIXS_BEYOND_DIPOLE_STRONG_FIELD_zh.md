# RIXS 光–物质耦合的两条展开：超偶极（k·r）与强场（A），及强关联结合

状态：调研 + 第一增量（MP1、SFC1）完成，2026-12-20。
物理依据：`~/code/shine/光与物质相互作用：从推导到前沿.md` §1.3（多极展开）、§6–8（Volkov/强场、开放问题）。
上游：`docs/RIXS_ROADMAP_hyperx_atomx_zh.md`（P0–P5、SF1–SF6）。

## 1. 问题的统一表述

最小耦合 `H_int = A·p/c + A²/2c²`（原子单位，电子电荷 −1）里有两个被泰勒展开的小量：

| 展开 | 小参数 | 截断后得到 | 全阶对象 |
|---|---|---|---|
| 空间：`e^{ik·r} = Σ (ik·r)ⁿ/n!` | `k⟨r⟩_core` | 第 n 阶 = E_{n+1} + M_n + 低阶推迟修正 | 部分波 + 矢量球谐，逐 E_λ/M_λ 全阶（本文 MP1） |
| 场强：`e^{iφ(t)}`, φ = a sin Ωt（Peierls） | `a = eE₀d/ħΩ` | 线性响应 O(a)、二阶 O(a²)… | Jacobi–Anger `Σ J_m(a) e^{imΩt}` + Floquet 精确对角化（本文 SFC1） |

书中 §1.3 只到 E2/M1，§8.3 列出的开放问题 1（Volkov/强场与多体本征态结合）和 2（芯穴中间态的非微扰演化）正是 SFC 线的目标。

## 2. 调研

### 2.1 文献锚点

- 超偶极：截断到 k² 的振子强度可能**依赖原点**、违反 TRK 求和规则；按 k 阶一致截断强度（Bernadotte 方案）原点无关但可能**为负**（Lestrange, Egidi, Li, JCP 143, 234103 (2015)）。TiCl₄ 配体 K 边的 E1 允许跃迁在二阶截断下变负，加入更高阶后图像改变；作者建议直接用全光–物质相互作用（List, Melin, van Horn, Saue, JCP 152, 184110 (2020), arXiv:2001.10738）。
- K 前边 1s→3d 主要是四极（E2）强度；单晶线偏振角分布可分离 E1/E2（Glatzel、de Groot 等 Mn/Fe K 前边 RIXS）；La₂CuO₄ Cu K 前边 RIXS 峰来自格点内 1s→3d 四极跃迁，O 2p 介导的偶极为次要（cond-mat/0506650）。粉末平均中 E1–E2 干涉项消失（arXiv:2603.12355，预印本）。
- 强场×强关联：周期驱动可逆调控 Mott 绝缘体交换，二格点 Floquet 给出 `J_eff = Σ_m J_m(a)² 4t²/(U+mΩ)`（Mentink, Balzer, Eckstein, Nat. Commun. 6, 6708 (2015)）；trRIXS 的 Hubbard ED 理论发现掺杂体系 paramagnon 符合 Floquet，半满 magnon 偏离（Wang, Chen, Devereaux, Moritz, Mitrano, Commun. Phys. 2021）；时间分辨 Raman 中非共振高频泵浦下 Floquet 能很好描述 bimagnon 软化（Wang, Devereaux, Chen 2018）。综述指出强关联 trRIXS 仍限于小 Hubbard 簇和极短时间（arXiv:2410.13062）。

### 2.2 既有资产（已核实）

| 资产 | 位置 | 与本任务关系 |
|---|---|---|
| 相对论有限频率多极核（保留 jᴸ(kr)，E1–E4 对 FAC 验证） | `properties/transitions/multipole.py` | 单电子 Dirac 侧"全阶"参照；尚未接入 RIXS 多体流程 |
| `multipole_tensor(L)` / `merge_multipoles` | `embedding/core_spectra.py` | 标量 `e^{iq·r}`（EELS 式），**不是**光子算符 `e^{ik·r} ε·p`；L 边 2p→3d 只有 L=1,3 |
| SF1–SF6 强场 RIXS | `embedding/driven.py`, `td_driven.py`, `volkov*.py`, `sfa_pump.py` | 少能级模型；`floquet_hamiltonian` 只支持单光子（±1）谐波；未与多体簇本征态结合 |
| hyperx 侧 | `physics/interaction/matter/rixs.py`（EDRIXS 适配 + 分辨卷积）、`atomx_provider.py` | 多体对角化外置给 atomx/EDRIXS；入射几何 (k, ε) 与泵浦场 → a 的换算应由 hyperx 提供 |

缺口：① 光子算符的全阶 e^{ik·r} 与逐阶截断尚无定量对比；② 强场只到少能级模型，没有"Peierls 全阶 + 强关联簇 + 芯穴中间态装扮"的 Floquet-KH。

## 3. MP1：全阶单光子算符 vs 逐阶截断

实现：`src/atomx/embedding/retarded_photon.py`。算符 `T = e^{ik·r}(ε·p)`（ε·k=0 时两因子对易）。精确值由梯度公式（矢量球谐）× 平面波部分波展开得到；第 n 阶取 `jᴸ` 级数中 `L+2s=n` 的项，与 `Σ(ik·r)ⁿ/n!` 的第 n 项严格相等。轨道是同一局域中心势（Thomas–Fermi + Latter 离子尾）的本征态，因此 E1 长度规=速度规精确成立。

锚（`tests/test_retarded_photon.py`，14/14）：类氢能级；精确振幅 vs **暴力三维求积**（sympy 求梯度，不用 CG/Gaunt/Bessel）2e-7；截断本身 vs 截断多项式的暴力求积；E1 长度=速度；E2 长度式 `M₁ = −(ω/2)⟨(k·r)(ε·r)⟩`；M1 `M₁ = (i/2)(k×ε)·⟨L⟩`；线强度转动不变。

结果（`scripts/rixs_mp1_beyond_dipole.py` → `output/rixs_mp1/`，5/5 门）。线强度对 m 与两个横偏振求和；"领头阶误差" = 只保留领头多极时的相对误差：

| 吸收边 | k⟨r⟩_core | 领头 | 领头阶误差 | +2 阶（振幅截断） | +2 阶（强度一致截断） |
|---|---|---|---|---|---|
| O K 1s→2p (530 eV) | 0.030 | E1 | +9.3e-4 | −3.7e-7 | −5.8e-7 |
| Ni²⁺ L₃ 2p→3d (853 eV) | 0.051 | E1 | +2.2e-3 | −1.6e-6 | −3.1e-6 |
| Cu²⁺ L₃ 2p→3d (931 eV) | 0.053 | E1 | +2.3e-3 | −1.8e-6 | −3.5e-6 |
| Fe³⁺ K 前边 1s→3d (7112 eV) | 0.114 | E2 | +2.4e-2 | −2.1e-4 | −3.5e-4 |
| Cu²⁺ K 前边 1s→3d (8979 eV) | 0.129 | E2 | +3.0e-2 | −3.1e-4 | −5.4e-4 |
| Cu²⁺ K 1s→4p (8990 eV) | 0.129 | E1 | +1.1e-2 | −2.9e-5 | −5.9e-5 |
| Gd³⁺ L₃ 2p→4f (7243 eV) | 0.168 | E2 | +3.2e-2 | −3.1e-4 | −5.9e-4 |
| Gd³⁺ L₃ 2p→5d | 0.168 | E1 | +1.3e-2 | −1.8e-5 | −7.7e-5 |
| Ir⁴⁺ L₃ 2p→5d (11215 eV) | 0.213 | E1 | +2.0e-2 | −1.3e-5 | −1.4e-4 |
| U⁴⁺ L₃ 2p→5f (17166 eV) | 0.269 | E2 | +7.2e-2 | −1.4e-3 | −2.9e-3 |
| U⁴⁺ L₃ 2p→6d | 0.269 | E1 | +2.9e-2 | +2.8e-5 | −2.4e-4 |

**按电/磁多极 E_λ、M_λ 分解（全阶 kr，每个通道独立）**：把 ε e^{ik·r} 用矢量球谐 Y^μ_{j,L} 重新耦合，总角动量 j=λ 中 L=λ 为 M_λ（宇称 (−1)^{λ+1}，领头 k^λ），L=λ∓1 合起来为 E_λ（宇称 (−1)^λ，领头 k^{λ−1}；L=λ+1 那部分即 E_λ 自身的推迟修正）。因此 Taylor 第 n 阶 = E_{n+1} + M_n（+ 更低多极的推迟项）。对 m 与偏振求和后各通道互不干涉，Σ 通道 = 精确值（门 `G_mp1_channels_sum_to_exact`，1e-10）。实现：`multipole_amplitudes` / `multipole_line_strengths`；锚：通道之和=精确振幅（1e-13）、宇称+三角选择定则、M1=(i/2)(k×ε)·⟨L⟩、纵向单极 E0=0、通道不干涉。

| 吸收边 | 允许通道 | 强度占比（全阶） | 各通道自身推迟修正 |
|---|---|---|---|
| O K 1s→2p | E1 | 1 | +9.3e-4 |
| Ni L₃ 2p→3d | E1, M2, E3 | 1 : 1.8e-7 : 1.6e-7 | +2.2e-3 / +2.0e-3 / +2.1e-3 |
| Cu L₃ 2p→3d | E1, M2, E3 | 1 : 2.1e-7 : 1.8e-7 | +2.3e-3 / +2.1e-3 / +2.2e-3 |
| Fe、Cu K 前边 1s→3d | **纯 E2**（全阶） | 1 | +2.4e-2、+3.0e-2 |
| Cu K 1s→4p | 纯 E1 | 1 | +1.1e-2 |
| Gd L₃ 2p→4f | E2, M3, E4 | 1 : 7.1e-6 : 2.0e-5 | +3.2e-2 / +3.0e-2 / +3.1e-2 |
| Gd L₃ 2p→5d | E1, M2, E3 | 1 : 1.1e-5 : 2.1e-6 | +1.3e-2 / +7.3e-3 / −8.4e-3 |
| Ir L₃ 2p→5d | E1, M2, E3 | 1 : 2.6e-5 : 3.3e-6 | +2.0e-2 / +9.0e-3 / −2.8e-2 |
| U L₃ 2p→5f | E2, M3, E4 | 1 : 3.9e-5 : 9.1e-5 | +7.2e-2 / +6.5e-2 / +6.4e-2 |
| U L₃ 2p→6d | E1, M2, E3 | 1 : 6.2e-5 : 4.8e-6 | +2.9e-2 / +1.1e-2 / −7.3e-2 |

由此可分清两种"超偶极"效应：（a）新多极通道（M2、E3、M3、E4）在孤立原子线强度里只占 1e-7（软 X 射线 L 边）到 1e-4（U L₃）；（b）领头通道自身的推迟修正（jᴸ(kr) 相对其领头幂）为 1e-3–7e-2，是表中"领头阶误差"的几乎全部来源。也就是说对单个原子跃迁，主要修正是 **E1/E2 的有限波长修正**，而不是更高阶多极；更高阶 E/M 通道要靠干涉（非中心对称、取向、二色性）或领头通道被禁戒时才显现——这是 MP2 的目标。

结论：

1. 只保留领头多极的误差 ≈ (0.4–1.9)·(k⟨r⟩_core)²：软 X 射线 L 边（SHINE RIXS 的主战场）≤ 0.25 %，远低于 RIXS 强度定标误差，**偶极近似足够**；硬 X 射线 K 前边、稀土/锕系 L₃ 边为 1–7 %，在定量强度/角分布拟合里不可忽略。
2. 孤立原子的单条跃迁中，奇偶阶不混合（宇称），所以"+1 阶"不改变强度；第一次有效修正在 +2 阶，之后误差降 2–3 个量级。
3. 修正量由紧凑的芯轨道决定：换成中性原子势（靶轨道完全不同）领头误差变化 < 2 %（门 `G_mp1_correction_set_by_core`）。
4. 对 m 求和的孤立原子线强度在这些边上**未出现**负值；文献中的负强度出现在取向分子/非中心对称体系——这是 MP2 的检验对象。
5. 数值陷阱（已修）：高阶 Taylor 项 (kr)ⁿ/n! 在远网格（kr≈276）会把本征求解器 1e-19 级尾部噪声放大成假的"高阶物理"；精确算符不受影响。修法：精确与截断共用加窗后的被积函数（|g| < 1e-15 max 置零）。
6. 限制：非相对论；TF 势无法让 4f/5f 塌缩（靶 ⟨r⟩ 3–4 bohr，偏大），所以绝对 E2/E1 比（Cu K 8.5e-3、Gd L₃ 5e-4）只是量级参考；相对修正由芯轨道决定，较稳健。

## 4. SFC1：强场 × 强关联 —— Floquet 重整化交换的 L₃ RIXS

实现：`src/atomx/embedding/floquet_cluster.py`。
- `floquet_matrix`：任意谐波 `H(t)=Σ H_m e^{-imΩt}` 的 Floquet 矩阵（推广 `driven.floquet_hamiltonian`，后者是 m=±1 特例，逐位相等）。
- `peierls_factor_harmonics`：Peierls 因子的精确 Bessel 谐波，或在 a 上截断到 N 阶的 Taylor 版本（FFT 精确分解）。
- `floquet_kh_sticks`：Floquet-KH，`A_ν = ⟨⟨ν|D_out† G_I(ω_in+ε_g) D_in|g⟩⟩`，泵浦**同时**装扮基态、芯穴中间态和末态。
- `HubbardDimerL3`：二格点 Hubbard（t, U）+ 每格点 Cu 2p 芯壳层（空穴 SOC、芯穴–d 空穴库仑 U_c），探针带格点相位 e^{ik·R}。

锚（`tests/test_floquet_cluster.py`，8/8）：退化到 `driven.floquet_hamiltonian`（0.0）；Jacobi–Anger；无驱动 E_T−E_S = (√(U²+16t²)−U)/2；Floquet 准能量 vs 一周期传播子本征相位（与 Fourier 截断无关）2e-6；a=0 时 Floquet-KH = 静态 KH 且副本全暗；大 U 时精确 J → Bessel 公式，误差 ∝ (t/U)²；q·d=0 时单磁振子禁戒。

结果（`scripts/rixs_sfc1_floquet_exchange.py` → `output/rixs_sfc1/`，7/7 门），t=0.4、U=4、U_c=3、Γ=0.6 eV，d=3.9 Å：

| a（E₀, Ω=1.5 eV） | J 精确 (eV) | Bessel 公式 | O(a²) | Taylor-1 | Taylor-2 | Taylor-4 |
|---|---|---|---|---|---|---|
| 0.5 (0.19 V/Å) | 0.1570 | 0.1634 | 0.1633 | 0.1752 | 0.1580 | 0.1569 |
| 1.0 (0.38 V/Å) | 0.1659 | 0.1750 | 0.1731 | 0.2364 | 0.1836 | 0.1651 |
| 1.5 (0.58 V/Å) | 0.1736 | 0.1927 | 0.1895 | 0.3494 | 0.2635 | 0.1645 |
| 2.4 (0.92 V/Å) | 0.1170 | 0.1882 | 0.2354 | 0.5831 | 0.6888 | 0.0223 |
| 3.0 (1.15 V/Å) | 0.0436 | 0.1067 | 0.2778 | 0.7815 | 1.1199 | −0.2020 |

结论：

1. **A 的泰勒截断**：线性耦合（Taylor-1）在 a=0.5 已偏 12 %、a=1.5 偏 100 %；四阶在 a≤1 内 < 1 %，a≥2 失效；12 阶在 a≤3 内 < 1e-3。强场 RIXS 必须用全阶 Peierls（Bessel 谐波）。
2. **微扰 Floquet 交换公式**（Mentink 型）在 t/U=0.1 时 a=0 就偏 4 %（O(t²/U²)）；归一化后 a≤0.5 吻合到 0.3 %（门 G_s7），a=1.5 偏 7 %，a=2.4 偏 60 %。近三光子共振（Ω=1.3 eV，U−3Ω=0.1 eV）时 a=2 偏 45 %、a=3 偏 160 %。现实铜氧化物参数下需要精确 Floquet ED。
3. **动量选择定则（新）**：广义宇称（格点交换 + 半周期平移，Fourier 指标带 (−1)ⁿ）使单磁振子只在 q·d=π 出现，泵浦边带（损失 J±Ω）只在 q·d=0 出现，两者都严格为零（< 1e-25）；q=0 边带权重 ∝ a²（a: 0.05→0.1 比值 4.03）。可用作实验上分离 Floquet 边带与磁振子的判据。
4. **芯穴中间态装扮不可忽略**（回答书 §8.3 开放问题 2）：q=0 边带在 a=0.8 时比"只装扮末态"强 11 倍，a=1.6 时强 39 倍；a=2.4 时只装扮末态把磁振子强度高估 45 %。
5. 场强换算：a=1 对应 E₀≈0.38 V/Å、I≈2e12 W/cm²（Ω=1.5 eV），在中红外/近红外强泵浦可达范围。
6. 限制：CW 泵浦（Floquet 稳态），无加热/耗散；二格点；近似模型（Taylor-1/2）的"连通态"在避免交叉处会跳变（图中 a≈1.45 的折点），这是截断模型本身的歧义，不影响精确曲线。

## 5. MP2：Td Ni²⁺ K 前边 —— 多体 E1–E2 干涉

`embedding/core_multipole_cluster.py`（1s/3d/4p 多体簇，d 壳 Slater F²/F⁴、SOC、晶场、Td p–d 杂化 v；核空穴态 n_4p ≤ 1）+
MP1 全阶单电子算符（TF Ni²⁺ 轨道，k 取 8333 eV）。1s 核：1s→3d 全阶纯 E2、1s→4p 全阶纯 E1，通道划分严格。
脚本 `scripts/rixs_mp2_kedge_interference.py`，锚 `tests/test_core_multipole_cluster.py`（K1–K5，7 项）。

| v_pd (eV) | 0 | 0.25 | 0.5 | 0.75 | 1.0 |
|---|---|---|---|---|---|
| 前边 E1 占比（粉末平均 XAS） | 0 | 0.36 | 0.68 | 0.82 | 0.88 |
| XAS 中 E1–E2 交叉项/总 | 0 | 1e-15 | 1e-15 | 1e-15 | 1e-15 |

- **XAS 无干涉**（对每个简并中间组严格为 0，时间反演），E1 借强随 v² 单调增长；Oh 下前边 E1 = 0。
- **RIXS 有干涉**：单晶、v = 0.5、ω_in 位于前边主峰，E1–E2 混合宇称干涉项可达单个末态峰值的 **51%**，并随样品转角变号；
  SO(3) 粉末平均（6³ Euler 求积）后干涉项 ≤ 3e-16 × 峰值，与宇称/转动论证一致。
- **只保留领头阶算符（E1 k⁰ + E2 k¹）**：dd 末态总强度偏 **+3.8%**，逐末态最大偏差为峰值的 3.6%，和 MP1 中 Ni K 前边 (k⟨r⟩)² 量级一致。
- **强度一致截断**（|M|² 按 kᴺ 截断）：k⁰ = k¹ 的前边误差 −32%（前边的 E2 强度属 k² 阶），k² 误差 +0.9%。
  k¹ 截断下有 16 个**单个简并分量**取负值，但**每条可观测线（简并组之和）都不为负**。

## 6. MP3：相对论（Dirac–Fock）对照

atomx `Atom(Z, charge=q)` 求 DF 轨道（U⁴⁺ 用显式 [Rn]5f² 组态），按 κ 道调用 `properties/transitions/multipole.py`
的有限频率核 `radial_eL / radial_mL`（含 j_L(kr)），并与长波（静态）核对比；各阶用 Einstein 前因子
α^{2L+1}ω^{2L+1}(L+1)(2L+1)/(L((2L+1)!!)²) 加权，按速率比较（同一核能级、同一 ω）。脚本 `scripts/rixs_mp3_relativistic.py`。

| 边 | ⟨r⟩_target DF (a₀) | 次通道占比（相对论 DF） | MP1 非相对论 TF | 领头通道自身推迟修正 DF / TF |
|---|---|---|---|---|
| Ni L₃ 2p₃/₂→3d | 0.84 | M2 6.1e-7，E3 1.2e-7 | M2 1.8e-7，E3 1.6e-7 | 2.4e-3 / 2.2e-3 |
| Cu L₃ | 0.81 | M2 7.3e-7，E3 1.4e-7 | 2.1e-7，1.8e-7 | 2.6e-3 / 2.3e-3 |
| Fe K 1s→3d | 0.87 | **M1 1.1e-6**，M3 2.6e-5 | 无 M1 | 8.4e-3 / 2.4e-2 |
| Cu K 1s→3d | 0.81 | **M1 1.8e-6**，M3 4.1e-5 | 无 M1 | 1.3e-2 / 3.0e-2 |
| Gd L₃ 2p₃/₂→4f | **0.74**（塌缩） | M1 2.7e-6，M3 3.7e-5，E4 1.5e-5 | M3 7.1e-6，E4 2.0e-5 | 3.1e-2 / 3.2e-2 |
| Ir L₃ 2p₃/₂→5d | 1.41 | M2 1.0e-4，E3 2.2e-6 | M2 2.7e-5，E3 3.3e-6 | 2.4e-2 / 2.0e-2 |
| U L₃ 2p₃/₂→5f | **1.29**（塌缩） | M1 1.8e-5，M3 2.1e-4，E4 7.2e-5 | M3 3.9e-5，E4 9.1e-5 | 6.4e-2 / 7.2e-2 |

- **相对论打开了 1s→3d 的 M1**（j–j 道 1s₁/₂→3d₃/₂；非相对论下 Δl=2 禁戒），但份额只有 1e-6 量级，K 前边可以忽略。
- **4f/5f 塌缩**：DF 下 Gd 4f 的 ⟨r⟩ = 0.74、U 5f 为 1.29（TF 做不到），磁八极 M3 份额比 TF 高 5×。重元素 L₃ 的 M2（Ir）
  高 4×，来自小分量 Q ~ αZ P。领头阶推迟修正（≈(k⟨r⟩_core)²）在 DF 和 TF 之间差 ≤ 25%（轻元素 E1 门 < 30%）；
  K 前边差约 2.5×，源于 1s 在 TF 中偏大。U 的 E4 推迟修正 −0.64：该通道本身靠近一个径向节点，相对值不稳定，但份额仍 < 1e-4。
- 结论不变：**对量级起决定作用的是领头通道自身的推迟修正（1e-3 至 7e-2）；高阶 E/M 通道 ≤ 2e-4。**

## 7. SFC2：有限脉冲时域 trRIXS

`embedding/td_cluster_rixs.py`：泵浦 φ(t) = a(t) sin Ωt 作用于键；用指数中点法传播基态、带源的非厄米中间态
χ' = −i(H_I − iΓ/2)χ + D_in ψ_g e(t)e^{−iω_in t}，末态右矢逆向传播，发射振幅取傅里叶积分。
锚 `tests/test_td_cluster_rixs.py`：T1 无泵浦时，复振幅与解析恒等式 A_f = e^{−iE_fT}·i·KH_f(ω')·ẽ(ω'−ω_in) 一致（Richardson 外推后相对误差 < 2e-5）；
T2 二阶收敛（误差比约 4）；T3 常数 Peierls 相位是规范变换，谱不变。

脚本 `scripts/rixs_sfc2_trrixs.py`（a₀ = 1.6，Ω = 1.5 eV，Γ = 0.6 eV，q·d = π）：
- **平顶泵浦 → Floquet 极限**：探测脉宽 σ = 9.9 / 19.7 / 29.6 fs 时，磁振子质心与 Floquet J_F = 172.69 meV 的差为
  +0.97 / +0.32 / +0.19 meV，单调收敛；dt 减半时质心只变 0.008 meV。
- **高斯泵浦（σ_p = 26 fs）延迟扫描**：J(τ) 由 154 升到 173.8 meV。相对绝热 Floquet 预测
  ∫|e|²J_F(a(t))/∫|e|² 的偏离是**反对称的**：泵浦上升沿为 +1.7 meV，下降沿为 −2.0 meV，即 1–2 meV 的非绝热滞后；
  远延迟回到 J(0)（偏差 0.25 meV，来自有限探测带宽）。泵浦重叠时磁振子权重降 19%（光学修饰把权重转移到边带）。

## 8. H-side：hyperx 接口（`/data/code/hyperx`）

`src/physics/interaction/matter/rixs_light_coupling.py`：
- `scattering_geometry(E_in, E_out, 2θ, pol_in, pol_out, sample_rotation)` 给出 k_in、k_out、q（rad/m 与 1/a₀）以及 σ/π 偏振，
  并可转到样品坐标系；k 由 `probe.kinematics.photon_wavenumber_rad_m` 给出，a₀ 取自 `hyperx.physics.constants`。
- `peierls_drive_amplitude(E0, ħΩ, bond, ε)`：a = E₀(ε̂·d)/ħΩ[eV]；`pump_intensity_W_m2 / pump_field_V_m`：I = cε₀E₀²/2。
- `AtomxDrivenDimerRixsProvider`（按导入门控）：把几何换算成格点相位 e^{ik·R}、把泵浦换算成 (a, Ω)，调用 atomx Floquet KH，
  输出 `rixs-response@1`，可直接交给 `RixsInstrumentModel` 做卷积。
- 测试 `tests/unit/test_rixs_light_coupling.py`：偏振横向性；|q| 与 synchrotron `momentum_transfer_eV` 一致；a 和 I 的换算；
  payload schema；未驱动时磁振子在 154 meV；a = 1.6 时 J 硬化 +18.6 meV，与 SFC1/SFC2 一致。
  没有 atomx 时跳过这两项，用 `PYTHONPATH=/data/code/atomx/src` 跑跨仓端到端，8/8 通过；hyperx 架构测试 19/19 通过。

### 8.1 有限脉冲、频谱展宽与 SHINE 工作台

- hyperx `AtomxDrivenDimerRixsProvider.provide_pulsed`：泵浦取高斯包络 a(t)（强度 FWHM τ_p），X 射线探测取变换极限高斯（带宽 ΔE，Δt = 4 ln2 ħ/ΔE），
  延迟 τ；调用 atomx `td_cluster_rixs`，输出 `rixs-response@1`，provenance 标注 `includes_incident_bandwidth`。
  锚：无泵浦时谱线宽度等于入射带宽（5% 内），磁振子位置 154.07 meV；短探测加长泵浦时与 Floquet provider 的结果差 < 3 meV；
  探测早于泵浦 400 fs 时与无泵浦一致（权重 1e-3，位置 0.2 meV）。
- hyperx-shine `pumped_rixs.run_pulsed_rixs`：探测带宽直接取 SHINE 链路在单色器后测得的弹性线 FWHM（931 eV 时 16.4 meV，对应 111 fs）。
  `run_end_to_end(response_includes_incident_bandwidth=True)` 只再卷谱仪部分 √(total² − incident²)，避免入射带宽重复计算。
- 结果（6 GV/m、800 nm、30 fs 泵浦）：Floquet 平顶极限位移 +26.6 meV，而 111 fs 探测只测到 **+6.7 meV**（时间平均）。延迟扫描峰位在 0 fs，FWHM 约 110 fs，由探测脉宽决定。
  带宽权衡（分析器 50 meV）：带宽 15/30/60/100/200 meV 时，位移分别为 +6/+12/+17/+21/+25 meV，位移/线宽在 **约 60 meV（30 fs）处最大，为 0.23**，即探测脉宽与泵浦匹配时最优。
- 工作台（`examples/shine-rixs`）：新增材料"Cu²⁺ 3d⁹ dimer · optical pump"、泵浦参数输入，以及"泵浦–探测"结果页。结果页画出 E(t) 与 |e(t)|²、两种脉冲的谱、
  谱仪记录的磁振子线（泵浦开/关）和延迟扫描。激光入射腔与时间诊断站点的"站点信号"按钮会跳转到这一页。
- 顺带修正 hyperx `rixs._convolve_gaussian` 的已有缺陷：卷积核不经过 0 且长度为偶数，使所有谱线平移 1.2–2.4 meV。修正后 SHINE dd 色散的 argmax 估计暴露出 18.75 meV 的量化误差，
  改用三点抛物线亚网格峰位后，回读斜率为 0.05003（真值 0.05）。

## 9. 后续增量

| 编号 | 内容 | 验收锚 |
|---|---|---|
| SFC3 | 更大簇（4 格点方块 / 一维链，Lanczos），bimagnon、ZRS；与 `core_spectra` 多浴场 NiO 簇结合 | 二格点归约；Wang 等 trRIXS 定性特征 |
| MP2+ | MP2 换 DF 径向积分（MP3 的核）；四极 + 偶极前边与实验 Ni/Fe Td 前边比较 | Westre 1997 Fe K 前边 E1/E2 份额 |
| H2 | 把 `td_cluster_rixs` 的延迟扫描也做成 hyperx provider（延迟轴 → payload 扩展字段） | 平顶极限 = Floquet provider |

## 10. 复现

```bash
cd /data/code/atomx
OPENBLAS_NUM_THREADS=4 .venv/bin/python -m pytest -q tests/test_retarded_photon.py tests/test_floquet_cluster.py
OPENBLAS_NUM_THREADS=4 .venv/bin/python scripts/rixs_mp1_beyond_dipole.py      # ~12 s
OPENBLAS_NUM_THREADS=4 .venv/bin/python scripts/rixs_sfc1_floquet_exchange.py  # ~8 s
OPENBLAS_NUM_THREADS=4 .venv/bin/python -m pytest -q tests/test_core_multipole_cluster.py tests/test_td_cluster_rixs.py
OPENBLAS_NUM_THREADS=4 .venv/bin/python scripts/rixs_mp2_kedge_interference.py  # ~1 min
OPENBLAS_NUM_THREADS=8 .venv/bin/python scripts/rixs_mp3_relativistic.py        # DF 求解，~10 min
OPENBLAS_NUM_THREADS=4 .venv/bin/python scripts/rixs_sfc2_trrixs.py              # ~3 min
cd /data/code/hyperx && PYTHONPATH=/data/code/atomx/src .venv/bin/python -m pytest -q tests/unit/test_rixs_light_coupling.py
```
