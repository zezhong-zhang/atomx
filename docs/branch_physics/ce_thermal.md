# Ce:YAG 从局域结构到变温吸收

[全谱 PDF，第 5–8、15 页](../spectra_atlas/atomx_spectra_zh.pdf) · [先前样品对照](ce_samples.md) · [实验库](../experimental_spectra/README.md) · [变温计算](ce_thermal.py) · [数值归档](ce_thermal.json)

[GPU 计算与完整 AO 复核](ce_df.md)为单模全链新增可选的 `--resident`，原两种 CPU 入口和归档仍保留。[后续双模检验](ce_force_chain.md)增加反相氧振动、动态屏蔽偶极导数、周期自洽电荷与中心复用。本文保留单模基准。下文的独立中心计时归档对应 `f603b40e`，后续 `ce_live` 增加可选的 `--share` 与新来源标记。

**联合变分使参考膜的室温双峰接近实验，谱形仍有明显偏差。** 即使闭壳宿主响应、离散强度与振电矩都通过数值检查，第二带在实测波长处依然太弱。原生模型不能解释独立陶瓷 340 nm 随温度上升的增幅。EFG 与膜的第一带差也没有解决。

本轮从 `804cc0e5` 扩展 Python 研究算例。没有使用实验能移、谱峰拟合、振子重标度、线宽拟合或缺陷占比拟合。已有材料常数、经验势、键价参数、结构迁移以及外部计算分别标明。这是已知实验的回顾性检验。不同物理空间分别计算，禁止把缺陷、基组、顶角和振电结果作加性拼接。生产默认方法和 v1 实验包保持原样。

## 验收合同

- 以 [Páterek 等未共掺 EFG](https://doi.org/10.1016/j.jlumin.2019.05.056) 的约 450、340 nm 和 [Gorbenko 等参考膜 1](https://doi.org/10.3390/ma16051869) 的 458.5、340 nm 为两个独立样品。取 10⁷/λ 得到 cm⁻¹。每个样品每带的相对误差绝对值均须 ≤1%。第一带 EFG 减膜是约 412 cm⁻¹，原文取整限制了差值精度。垂直跃迁、位点重心与透射峰顶分别报告。
- 室温膜保留[图 3 的 56 个虚线质心](ce_absorbance.csv)。沿用 400–550 和 300–400 nm 两窗，按波数积分，弦线扣底保留负号，面积比 0.18340。改用低端平背景为 0.34555。两者来自同一张图，不能作置信区间。逐点相关只用 300–550 nm 内的原始位置。
- 陶瓷按 123 K 各自归一，两波长各自检查升温方向和其余七点的平均绝对误差，须同时优于恒定基线。另报告同温两波长比和吸收分解，防止归一掩盖量级差异。不能将积分 f 代替固定波长吸收。
- 性能要求保留相同空间、基态、全部极点、实验匹配和数值阈值。按 A、B、B、A 配对，两对都须达到十倍且负载合格。新增物理全链单独实测。

## 周期缺陷与非均匀应变

[周期弛豫](ce_defect_relax.py)使用与前期相同的 CHGNet 0.3.0 权重，在固定的 160 原子晶胞中显式替换一个 Ce，比较 EFG、自由膜、相干膜三种不等价位向与两种近邻 Y/Al 反位。逐原子优化，保留实际位移。晶胞浓度和缺陷周期性来自有限模型。样品 1 的宏观相干条件沿用 (110) 衬底与零法向牵引的极限，三类位点按 1∶1∶4 合并带强度与一阶矩。[电子计算](ce_defect_relax_optics.py)保留 CeO₈、32 个联合正交化冻结外氧及非对称全空间。这里未把畸变结构假设为 D₂，也未将其带移加到下节的 CeO₁₆。

首轮七个驻点的最大力 0.00993 eV/Å。势未限制 Ce 价态，EFG 和自由膜的 Ce–O 短长均距约 2.33 / 2.44 Å。另从这些结构按 [Gagné 与 Hawthorne 表 4](https://journals.iucr.org/b/issues/2015/05/00/yb5007/) 的 Ce³⁺ 参数实施[几何键价约束](ce_defect_relax_valence.py)。七个约束点的允许方向最大力 0.00914 eV/Å，全力仍有 1.13–1.47 eV/Å。这个几何约束不能保证真实电子价态。

有一个独立的不相容性检查。若八键满足 Σ exp[(2.114−rᵢ)/0.389] = 3，由凸性可得平均距离至少 2.114 + 0.389 ln(8/3) = 2.49554 Å。[不同浓度的 EXAFS](https://doi.org/10.1021/cm401598n) 给出的 4 × 2.40 和 4 × 2.50 Å 均长为 2.45 Å，代入同一经验式得 3.4005。改变键角不能消除这一矛盾。不能用这个约束为实测样品指认结构。

|模型与样品|第一带 cm⁻¹|第二带 cm⁻¹|误差 1|误差 2|f₂/f₁|
|---|---:|---:|---:|---:|---:|
|无约束 EFG|21083|28141|−5.12%|−4.32%|0.0985|
|无约束自由膜|21100|28155|−3.26%|−4.27%|0.0979|
|约束 EFG|22570|28402|+1.57%|−3.43%|0.0934|
|约束自由膜|22579|28414|+3.53%|−3.39%|0.0928|
|约束相干膜|22557|28382|+3.42%|−3.50%|0.0945|
|约束 EFG 反位 A|23386|28756|+5.23%|−2.23%|0.3738|
|约束 EFG 反位 B|23601|28172|+6.20%|−4.21%|0.4909|

[结构、力和光谱](ce_defect_relax.json)显示 EFG 减相干膜第一带仅 +13.24 cm⁻¹，低于前期仿射模型的 +47.86 cm⁻¹。扣除最优局域线性变换后，三种相干位向的氧位移 RMS ≤0.00186 Å。反位 A 和 B 相对无反位 EFG 的最大主应变幅度达 5.62% 和 6.10%，剩余位移 RMS 为 0.170 和 0.150 Å。反位显著重分配强度，不能据此把单一畸变构型当作样品主体。

[非负混合检验](ce_limits.py)把每带重心的上下界乘以其正的总强度，转成共享位点占比的四个线性不等式。[排除证书](ce_limits.json)可用加权和独立复核。约束 EFG、反位 A 和 B 的任何非负混合，第一带重心均 ≥22570，第二带均 ≤28756 cm⁻¹，两带均在允许范围外。此结论不涉及未算的缺陷、相干耦合或振电峰顶。

## CeO₁₆ 联合变分与有限频率顶角

在相同 186 电子 DF-RHF 空间中固定、再释放外氧 40 个占据轨道，保留 152 个环境偶极。电子基态、幽灵基组、附着投影、诱导场与[独立静态结果](ce_mutual.json)逐项匹配。[重建程序](ce_joint_light_frame.py)在本征度量中审计轨道、正交性、活性空间和静态诱导势。内氧 aug-cc-pVTZ，外氧 cc-pVDZ 或 aug-cc-pVDZ，辅助基 cc-pV5Z-JKFIT。外氧从冻结环境移入显式量子空间后移除对应点源、偶极和罚项。

[响应求解](ce_joint_light.py)保留正、反向跃迁和交换交叉项。令偶极坐标 q = p/2，消去时间反演奇分量，得到 K − ω²T 的对称方程。电子块为 H₊ 和 H₋⁻¹，耦合块为 −2F，环境块包含偶极刚度和质量。以最大 ω 的正定分解预条件化，在共享 Krylov 空间内解静态及 14 个跃迁频率。三个方向各需 11 维，随后以未分块 DF 作用逐个核对两手方程和笛卡尔环境残差。主空间 93 × 448 对，增广 93 × 520 对，三份档案最大残差小于 2.8 × 10⁻¹²。

|完整模型|第一带 cm⁻¹|第二带 cm⁻¹|误差 1|误差 2|295 K 窗比|77 K 窗比|
|---|---:|---:|---:|---:|---:|---:|
|[参考膜](ce_joint_light_film.json)|21645.11|29649.05|−0.757%|+0.807%|0.21941|0.07525|
|[增广外氧膜](ce_joint_light_film_aug.json)|21497.70|29722.68|−1.433%|+1.057%|0.19418|0.07069|
|[EFG](ce_joint_light_paterek.json)|21652.00|29649.18|−2.566%|+0.807%|0.22006|0.07543|

主基组样品差只有 6.89 cm⁻¹。增广外氧使参考膜积分比更接近弦背景结果，却使两条垂直跃迁都越界。EFG 的强度只作预测。响应包含闭壳宿主与偶极在各跃迁频率上的响应，固定气相 GW 和投影，没有对 GW 自能、附着态或离子求变分，不能据此宣称获得守恒的 GW 顶角。

与前期 CeO₈ 对照，第二个初态到第二带的 f 从 0.006587 增至 0.007335，初态间距由 390.4 增至 452.0 cm⁻¹，295 K 布居从 12.82% 降至 9.83%。对应贡献由 0.000844 降至 0.000721，仍占第二窗 64.5%。两套完整模型的冷态与室温之比分别为 0.289 和 0.343。没有同片低温膜数据。

## 振电与透射

[位移](ce_transmit_sample.py)保持同一基组、场和气相坐标，对内层八氧的同步呼吸坐标做 0、±0.005、±0.010 bohr 五次独立基态求解。[双重态运输](ce_transmit_mode.py)使用跨几何重叠矩阵和成对极分解，保留符号与干涉。[两套结果](ce_transmit_modes.json)给出 623.65 和 608.95 cm⁻¹。CeO₁₆ 双步长的力常数相对变化 8.59 × 10⁻⁶，斜率向量 5.44 × 10⁻⁵。这是固定参考附近的局部曲率。几何整体不保证处于总能极小。

[光学传播](ce_transmit.py)以共同谐振频率和不同势面斜率生成 Franck–Condon 跃迁。初态自由能包含位移能。主结果固定中心动态顶角，另加裸偶极线性导数作敏感性检验，未求屏蔽顶角的核坐标导数。逐支保留偶极强度的零、一、二阶矩，以因果高斯包络的正负频率项构造复极化率。离散边带不能自行给出真实寿命宽度。96 与 128 阶的中心和标准差差异均小于 10⁻⁷ cm⁻¹。

以 [Franta 和 Mureșan](https://doi.org/10.1364/OME.441088) 的[室温无掺杂 YAG 复折射率模型](ce_transmit_yag.json)作宿主。法向入射，膜内相干，基底多次反射作相位平均，同时保留吸收和空白透射。参考膜 1 的实际膜厚和衬底厚度未给出。预设 1、10、100 μm 三种膜厚和 2 mm 基底。77、473 K 的膜曲线是相对于同一室温样品的条件预测，不增加实验次数。

|295 K、10 μm、扣空白基底|双峰 cm⁻¹|稠密积分比|原波长积分比|原点 r|
|---|---:|---:|---:|---:|
|CeO₈ 单模|21626 / 28830|0.24729|0.00958|0.5161|
|CeO₁₆ 单模|21646 / 29197|0.21468|0.0000202|0.4990|
|CeO₁₆ 加裸偶极导数|21645 / 29197|0.21543|0.12339|0.4987|
|CeO₁₆ 仅第一带替换外部多模|21704 / 29197|0.19648|有符号面积非正|0.8574|

[全部场景](ce_transmit.json)中 CeO₁₆ 单模透射峰误差 −0.751% 和 −0.730%，最低初态两支对应的室温标准差却只有 156.44 与 6.05 cm⁻¹。原图波长采样错过窄峰，因此理论线位接近不能推出谱形可靠。虚线质心不是仪器原始采样。主计算与其他膜厚的稠密比只相差约 0.002。裸偶极导数改善采样比，未改善整体相关。

[外部理论敏感性](ce_transmit_multi.py)取 C. Linderälv、D. Åberg、P. Erhart 的[论文 §3.2、图 3b](https://doi.org/10.1021/acs.chemmater.0c02449)与[作者稿](https://research.chalmers.se/publication/522272/file/522272_Fulltext.pdf)（CC BY）。[数字化记录](ce_transmit_phonons.json)保留印刷路径，433 根有正权重。使用作者总 Huang–Rhys 因子 5.5 与分模贡献，替换第一带的呼吸模方差，未重复加宽，也未读取平移后的实验对齐谱。将体相理论转移到七个膜初态是一项假设。第二带缺少独立多模计算，仍用原生模型。相关的提高不能算作原生全谱通过。

## 变温吸收对热布居机制的检验

[本越伸二的报告，Laser Cross 269，2010 年 8 月第 1 页图 1](https://dl.ndl.go.jp/view/prepareDownload?contentNo=1&itemId=info%3Andljp%2Fpid%2F8308933#page=1)给出一块 0.1 mol% 陶瓷的变温吸收。正文标明 123、473 K，内部六个温度按图中位置推断为 173、223、298、323、373、423 K。[本地提取](../../scripts/experimental_sources/ce_temperature.py)读取原嵌入图，不经过截图缩放。以四连通色块质心、像素横轴 58–375 对应 0–600 K、纵轴 324.5–53 对应 0–50 任意单位。每波长每温度只保留一个标记，不推断未给出的误差棒。两个波长共享一套温度。按[数值指纹](ce_temperature.json)复核，两次从原文独立构建的 SQLite 逐字节相同。目录和图上点数见[数据库说明](../experimental_spectra/README.md)。

模型取独立的膜电子结构和振电导数，假设陶瓷标称含量按 Y 位比例换算为每式量 0.003 Ce，室温宿主光学常数固定。用介电函数 ε = n₀² + χ、n = √ε，取被动支。总吸收系数为 4πν̃ Im n，Ce 耗散为 2πν̃ Im χ / Re n，宿主项为 2πν̃ Im n₀² / Re n，单位 cm⁻¹。两部分之和须回到总吸收。扣未掺杂空白后仍有色散引起的宿主项。没有给陶瓷加拟合的散射背景。

|总吸收系数或对照|340 nm 高温/低温|460 nm 高温/低温|340 nm MAE|460 nm MAE|
|---|---:|---:|---:|---:|
|陶瓷数字化|1.501942|0.616018|—|—|
|恒定基线|1|1|0.306368|0.250789|
|CeO₈|1.000005|0.678081|0.306364|0.069179|
|CeO₁₆|1.000020|0.687357|0.306356|0.083089|
|CeO₁₆ 冻结电子布居|1.000000|0.901738|0.306368|0.204809|
|CeO₁₆ 冻结振动分布|1.000020|0.762122|0.306356|0.120709|
|CeO₁₆ 仅第一带替换外部多模|1.000040|0.635027|0.306352|0.044079|

- 两个温度变量分别固定在 123 K，保留另一变量的真实计算值。460 nm 的下降在冻结电子布居后明显变弱，冻结声子也使误差增加。对该波长，热布居参与解释，单凭电子布居不能恢复全幅。
- 按预定的总吸收方向与恒定基线判据，两个原生模型在两波长都通过。340 nm 的 MAE 优势仅约 0.000012 或更小，低于图上读数的有效分辨率。CeO₁₆ 的第二窗 f 增至 3.97 倍，而 473 K 两波长之比 α₃₄₀/α₄₆₀ 只有 0.000481，实验约 0.827。模型 340 nm 吸收主要来自固定宿主，扣空白的低温增量还出现负号，程序保留该失败且不计算无效归一。纯 Ce 的高斯远尾不适合解释实验。**第二带的变温机制没有获得定量验证。**
- [裸偶极导数的跨样品复核](ce_hot_dipole.py)沿用同样两条波长。在 10 μm 情景下，导数项让 CeO₁₆ 膜采样比由 0.0000202 提至 0.12339，但[陶瓷结果](ce_hot_dipole.json)的 340 nm 高低温比仍仅 1.000021。其 473 K 耗散中 Ce 只占约 2.63 × 10⁻⁷。不能把稀疏点积分的改善外推到热响应。
- [Arjoca 等单晶研究，图 4 和式 (2)](https://doi.org/10.1088/2053-1591/2/5/055503)独立观察到两带升温趋势相反。作者的双能级拟合给出 52 meV、C₃₄₀ = 4.2、C₄₆₀ = 0.23。按该式求 77 K 与 295 K 两带相对强度比之比约 0.668。CeO₁₆ 初态能隙 56.0 meV 接近该值，但第二初态与最低态的第二带 f 比约 17.33，第一带约 0.081。强度对比提示态混合及展宽仍需检验。文献拟合与离散 f 的定义有别，未用作计算输入或新实验点。

下一项判别力较强的测量是同片薄膜的厚度、局部配位、空白基底及变温透射原始网格。理论侧应在相同结构上补齐非呼吸模式的激发态力、动态偶极导数和局域价态响应。不能用热布居或经验展宽补偿缺失的跃迁。

## 性能与数值等价

[并发调度](ce_dispatch.py)复用原有快速核，A 组按原调度共享核，B 组把原计算 CPU 成本约三分之一的气相 GW 分到独立 CPU 集合。只对启动线程和其新建线程或进程设置亲和性，结束后恢复。宿主、外氧、幽灵场与气相分工执行，外场就绪后才开始受它影响的宿主自洽。每个进程重新求解 132 样条 Ce V 点核基态、全极点 GW、共同参考笼 CeO₈ 的 429 AO 基态、联合外氧场、幽灵场、五支光学投影和数据库评分。AMD Ryzen 9 9950X3D，单线程数学库，编译缓存已热。六核取 26–31，十二核取 16–19 和 24–31。

[新全链入口](ce_live.py)以固定参考膜结构为输入。初始三个核做气相，八个核运行联合变分。气相完成后，四个核分为两组，对五个结构分别求解。中心结构在位移支独立重建，以核对能量、增量矩阵、径向空间和偶极规范。主路径在内存中保留变换因子，完成三方向的 45 个响应核验。所有分支汇合后重建振电、透射、八温度总吸收和独立实验评分。未计外部原件提取、训练势、固定几何搜索、解释器启动、事后张量对照与 PDF 排版。完整任务和较小的并发基准不能换算速度比。

首次运行未通过资源检查，不能作性能样本。五个位移文件指纹都正确，最后一个进程记录峰值 25.38 GiB，高于单点 11 GiB 上限。最小对照中，父进程增加 96 MiB 常驻数组，同一空子程序的最高驻留记录由 13.65 升至 109.65 MiB。经小型中间进程再启动则为 12.88 MiB。本机由携带大矩阵的父进程直接启动子程序会影响峰值记录。现在每组位移由独立轻量进程启动，保持原资源上限与全部物理空间，重新计时。失败版本脚本 SHA-256 为 `dad13558680f4dbef8f5e12084fa6f48fe84379e3c16c3974cbdb9f825d9b941`。

分项档案使用同一气相快照，多作业交叠，负载峰值超过 30，仅报告各自墙钟。七组无约束和七组约束弛豫各 371.37、267.91 s，七组主光学和两组对照分别合计 612.90、106.50 s。CeO₁₆ 膜、增广膜、EFG 的重建与响应分别是 99.18 + 172.56、245.27 + 327.84、142.65 + 160.22 s。CeO₈ 与 CeO₁₆ 的五点位移合计 313.90、721.55 s。不能把这些分项相加作为并行总耗时。

[成功重算](ce_live.json)使用 12 个逻辑核，墙钟 **250.843 s**，进程树 CPU 1538.04 s。启动后 16.63 s 完成气相，50.22 s 完成中心基态，88.39 s 完成变换，218.88 s 完成光学，两组位移分别在 250.29 和 178.93 s 完成。主进程与最大子进程峰值各 25.70 和 9.09 GiB，非相加总峰值。所有位移 9.05–9.10 GiB。三个负载观测在 7.08–10.67 之间，期间另有内存等待。对照归档的五项有符号光学张量最大绝对差须低于 10⁻⁹，增量和对角项阈值 10⁻¹⁰。完整驱动方程残差上限实测 1.60 × 10⁻¹²。没有同物理的旧全链配对运行，这个数字只给出成本。下一步可直接让中心计算返回位移所需的中心帧，另外保留独立中心审计作为验证任务。该改变尚未计入本轮速度。

|CeO₈ 并发实验|A₁ / s|B₁ / s|B₂ / s|A₂ / s|总时间之比 A/B|20 个负载读数范围|最大带位差 / cm⁻¹|
|---|---:|---:|---:|---:|---:|---:|---:|
|[六核](ce_dispatch6.json)|23.246|21.960|22.525|21.464|1.005|7.01–8.14|6.88 × 10⁻⁹ 以内|
|[十二核](ce_dispatch12.json)|14.803|13.732|13.651|14.200|1.059|6.41–7.39|5.13 × 10⁻⁹ 以内|

各次负载均低于 16，带位差低于 10⁻⁶ cm⁻¹，振子强度、能量、矩阵等逐项差值低于 10⁻¹⁰。十二核两对分别为 1.078 和 1.040 倍，GW、宿主与幽灵场 SCF 合计、外氧各阶段的 A/B 为 1.356、1.344、1.000。六核两对分别为 1.059 和 0.953 倍，外氧减速到 0.831 倍，不能确认稳定获益。两种布局均未达到全程十倍。阶段重叠且受资源竞争影响，分项倍数不能相乘。保留研究入口，不调整生产默认调度。

## 重放方法

需要项目 Python 环境、PySCF、Poppler 和 Linux CPU 亲和性。使用空目录。整数 CPU 编号为这台机器的布局，换机需保持核数和线程合同。复用的基态快照用 `ce_outer prepare` 新算并与存档核验。完整计时另起一个空目录。下文的 `PDF` 指上文原始报告。无原始资料可运行除本地变温点提取和重评分外的公开测试及 PDF 重建。

```bash
source .venv/bin/activate
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
out=$(mktemp -d)
mkdir "$out"/{gas,joint,mode,live}
db="$out/thermal.sqlite"
python -m scripts.experimental_sources.ce_temperature "$PDF" "$db"
python -m scripts.experimental_spectra --db "$db" verify
python -m docs.branch_physics.ce_thermal "$db" "$out/thermal.json"
cmp "$out/thermal.json" docs/branch_physics/ce_thermal.json
python -m docs.branch_physics.ce_hot_dipole "$db" "$out/hot.json"
python -m docs.branch_physics.ce_limits "$out/limits.json"
taskset -c 16-19,24-31 python -m docs.branch_physics.ce_live "$db" "$out/live" "$out/live.json"
for cores in 26-31 16-19,24-31; do
  arm="$out/arms-$cores"
  mkdir "$arm"
  for i in 0 1 2 3; do
    taskset -c "$cores" python -m docs.branch_physics.ce_dispatch "$i" "$db" "$arm"
  done
  taskset -c "$cores" python -m docs.branch_physics.ce_dispatch combine "$arm.json" "$arm"
done
```

重建分项时可用 `python -m scripts.experimental_sources.ce_absorbance "$db"` 单独生成室温膜库，保留独立本地库另一个路径。三组联合光学重建会重新生成大矩阵。一次只跑一个，增广内存预算约 46 GiB，留出至少 20 GiB 临时磁盘和额外系统余量。结构分支提供两种重放选择。第一种从已留存的力和坐标恢复，第二种在独立环境从头求力。

```bash
taskset -c 28-30 python -m docs.branch_physics.ce_outer prepare "$db" "$out/gas"
for k in film film_aug paterek; do
  taskset -c 20-27 python -m docs.branch_physics.ce_joint_light_frame "$k" "$out/gas" "$out/joint"
  taskset -c 20-27 python -m docs.branch_physics.ce_joint_light_run "$k" "$db" "$out/joint"
done
for size in 8 16; do
  for i in 0 1 2 3 4; do
    taskset -c 28-29 python -m docs.branch_physics.ce_transmit_sample "$size" "$i" "$out/gas" "$out/mode"
  done
done
taskset -c 28-29 python -m docs.branch_physics.ce_transmit_mode "$out/mode" "$out/modes.json" 8 16
taskset -c 28-29 python -m docs.branch_physics.ce_transmit_run "$db" "$out/film.json"
run="$out/geometry"
taskset -c 16-19 python -m docs.branch_physics.ce_defect_relax_report unpack "$run"
for k in efg free; do
  taskset -c 16-19 python -m docs.branch_physics.ce_defect_relax_optics "$out/gas" "$run" "$k"
done
for k in efg free y z mixed antisite_a antisite_b; do
  taskset -c 16-19 python -m docs.branch_physics.ce_defect_relax_optics "$out/gas" "$run/ce3" "$k"
done
taskset -c 16-19 python -m docs.branch_physics.ce_defect_relax_report "$out/gas" "$db" "$run" "$out/geometry.json"
python -m pytest -q tests/test_ce_{defect_relax,joint_light,transmit,thermal}.py tests/test_spectra_report.py
```

独立重建力时，以以下命令替换上面的 `unpack`。用 [CHGNet 环境记录](ce_structure.json)指定的 Python 3.12 和权重。计时、负载、文件指纹等字段可能随环境不同。每次比较之前核对哈密顿量、几何、坐标与数值残差。

```bash
mkdir -p "$run/cells" "$run/ce3/cells"
taskset -c 16-19 python -m docs.branch_physics.ce_defect_relax prepare "$run/input.json"
taskset -c 16-19 "$FORCE_PYTHON" -m docs.branch_physics.ce_defect_relax relax "$run/input.json" "$run/cells"
taskset -c 16-19 "$FORCE_PYTHON" -m docs.branch_physics.ce_defect_relax_valence "$run"
```

独立外部光学输入由对应 JSON 的 `url` 与原文件指纹定位。`python -m docs.branch_physics.ce_transmit Franta.yml "$out/yag.json"` 抽取复折射率。用 MuPDF 1.27.0 执行 `mutool draw -F svg -o "$out/lind-%d.svg" lind.pdf 5`，再用 `python -m docs.branch_physics.ce_transmit_multi lind.pdf "$out/lind-5.svg" "$out/phonons.json"` 取图 3b。公开重放使用已归档的[中心光学](ce_joint_light_run.py)与[模式](ce_transmit_modes.json)。独立位移重建的 `modes.json` 用于核对这些模式的数值，`ce_transmit_run` 命令行固定读仓库归档，`ce_live` 则直接使用刚求得的中心和位移结果。[全谱报告重建](../spectra_atlas/README.md)沿用历史非 Ce 体系的原基准条件。

文档同步更新了能力表、测试入口、分项导航、实验库与 PDF。保留[历史样品基线](ce_samples.md)及未通过项，避免将不同模型的数字覆盖。跨模型迁移应重新核验初态、几何、径向指纹、空白和采样网格。只看到总吸收归一比变化时，应先拆分耗散与色散贡献再判断机制。
