# 同一电荷转移簇的吸收与有限温度 RIXS

[战略任务](README.md) · [求解入口](../../src/atomx/embedding/charge_transfer_multiplet.py) · [独立收缩测试](../../tests/test_thermal_rixs.py) · [NiO 既有对照](../FP_XAS_L23_zh.md)

## 逐个初态确定能损

对每个热初态 \(g\) 和出射末态 \(f\)，入射能、能损都以这个初态为参考。芯孔宽度 \(\Gamma\) 是洛伦兹全宽，\(G_\sigma\) 为单位面积高斯，全部能量用 eV。

\[
 I(\omega,\ell)=\sum_g w_g \sum_{q,q',f}
 \left|\langle f|T_{q'}^\dagger(\omega+E_g-H_{2p^5}+i\Gamma/2)^{-1}T_q|g\rangle\right|^2
 G_\sigma\big(\ell-(E_f-E_g)\big).
\]

中间态振幅相干相加。初态热混合和各向同性偏振求和在平方后进行。初态可释放能量，故允许负能损。基线 `3fd7850b` 的两种 RIXS 都在入射分母使用了各自 \(E_g\)，生成能损时却统一减去最低能。两种方法彼此一致，总谱权也守恒，仍会丢失反斯托克斯峰。旧的有限温度能损和基于单根强度阈值的筛选须在原模型下重算。

## 共享计算

```python
import numpy as np
from atomx.embedding import charge_transfer_multiplet as ct

h = np.diag([0.04, 0., -1., -1.1, -1.2]).astype(complex)
model = ct.BlockParameters(h, 0., 0., 0., 0.)
p = ct.prepare_l23(9, model, model, temperature_K=300., n_ground=4)
axis = np.arange(-100, 101) * 0.001
x = p.l23_spectrum(omega_eV=axis, gamma_l3_eV=0.3, gamma_l2_eV=0.3, l3_l2_split_eV=1.)
scan = dict(omega_in_eV=np.array([0.04, -0.01]), loss_eV=axis,
            gamma_core_eV=0.3, loss_fwhm_eV=0.005)
direct = p.rixs_map(**scan)
other = p.rixs_lanczos(**scan, workers=1)
print(p.dims, x.ground_weights, direct.map[0, 60], other.map[0, 60])
```

- `prepare_l23` 构造单中心配体空穴空间。`prepare_l23_blocks` 接收已排序、无重复、固定总电子数的两个行列式表。共用两块哈密顿量、初态本征对、归一化热权重、带相位的入射偶极向量。稠密芯孔块的标量宽度 RIXS 还共用其本征对。哈密顿量的 CSR 数组、本征对、热权重、偶极向量和缓存系数使用只读缓冲区。改变投影、积分、基、算符、初态截断或温度时重新准备。扫描能轴或展宽可继续使用同一对象。
- 对同一准备对象，吸收只缓存一组与请求步数 `n_lanczos` 完全对应的 Lanczos 系数，逐谱在新能轴和两段展宽上重新计算连分式。单表最多 4096 个初态与偏振组合，两个 FP64 系数数组合计上限为 8 MiB，未计 Python 对象、入射向量和哈密顿量。超限时按初态逐组计算，不删通道、不减步。更换缓存时新旧表可短暂并存。缓存仅存在于该对象内。
- `initial_solver="auto"` 在初态维数不超过 400 时全对角化，更大时用稀疏求解。稀疏路径多求一根检查边界，用 QR 和子空间再对角化恢复正交性。初态在已求谱内归一化，额外检查根不参与布居。保留前 `n_ground` 根中概率严格大于 `boltzmann_cut` 的态并再次归一化。零温等权混合距最低态小于 10⁻⁸ eV 的根。截断切开此尺度内的相邻简并根或删空初态时拒绝计算。稀疏谱仍需独立检查根数与收敛，单个检查根无法证明所有简并方向均已找到。
- `rixs_map` 需稠密初态解，明确限制前 `n_final` 个末态，默认 200。相同初始能量共用一组末态谱线，其他能量分别保留。输出 `final_energies_eV` 是有符号能损，`final_weights` 每行对应一个入射能，列数可大于 `n_final`。两者按能损同步排序。展宽时逐组计算，无需保存所有初态与能损网格的三维核。
- `rixs_lanczos` 的芯孔块为稠密矩阵，可传正标量或同基厄米半正定宽度矩阵。初态稠密时直接复用全本征对，初态稀疏时对每个出射向量作再正交化 Lanczos。仅第一个入射能返回谱线和一行权重，二维谱包括所有入射能。[Auger 宽度](../../src/atomx/embedding/cluster_auger.py)按各通道的振幅共轭转置乘以振幅求和。矩阵宽度入口检查厄米性和最小本征值，舍入容差为 8 倍双精度机器精度乘以矩阵维数和最大元素模，不裁剪本征值。允许暗通道，入射能正好命中实极点时报错。调用方仍须检查非厄米中间态分解与 Krylov 步数。大空间还须为每个并行通道预留复数 Krylov 基。
- 保留三个旧函数。独立 `l23_spectrum` 对不超过 400 维的块仍考虑所有根再按布居筛选。独立 `rixs_lanczos` 至 2000 维用稠密初态，默认请求 6 个热根。现在稠密解先按完整谱归一化再实施热根上限和布居筛选，避免将截断外的热权重提前分给保留根。双谱对照应直接消费同一准备对象。

快速构造 d 壳相互作用时，仅在当前行列式实际出现的 d 占据掩码上调用 [interaction_table](../../src/atomx/embedding/ed_dmft.py)。不限制输出掩码，每列原有的项序、符号与积分阈值不变。按有序掩码组与三个 Slater 积分区分缓存。逐行列式参考路径仍构造全部列。[列回归](../../tests/test_interaction_columns.py)用复四指标测试全部 1,024 列，含输出未被请求作输入的反例。NiO 两块分别需要 45 和 10 列。

## 数值反例与复核范围

2027-01-02 基于 `3fd7850b63850c88555f8d92c1ebc3d5dc3ff25f`。上述 d⁹ 模型有 10 个初末态、6 个中间态。保留两个二重态，热权重分别为每根 0.41225948 和 0.08774052。直接参考采用逐行列式组装、另一套位运算构造偶极矩阵、逐能点求解复线性方程。共享角系数和物理模型。以下给出 0.04 eV 入射时的数值，强度为任意单位。

|量|旧两入口|改后两入口|
|---|---:|---:|
|最小能损 / meV|0|−40|
|−40 meV 处的谱密度|5.54 × 10⁻⁷⁵|91.20522142|
|低于 −20 meV 的谱线总权重|0|0.48542475|
|全部谱线总权重|11.71377548|11.71377548|

独立参考在两个入射能和 201 个能损点上逐项比较，旧实现在 300 K 的最大绝对差为 116.7104。改后稠密两路径差均低于 3 × 10⁻¹³，强制四根稀疏解并实际迭代末态时为 6.66 × 10⁻¹⁰ 以内。1 K 和零温下负能损谱线权重消失。另验复非对角混合、自旋与轨道耦合、非对角芯孔宽度、10⁻¹⁸ 量级的弱起始向量、谱线回放、非法截断和重复使用时的对角化次数。这里核验热初态和能损约定，[NiO 复算](results.md)另验三条 d–d 峰和自旋翻转，同样品偏振双谱仍缺。

复相位 d⁹ 对照分别采用稠密和稀疏初态。在三组不同能轴、宽度和分界上，以 6 步求吸收。每次计算含 4 个初态与 3 个偏振，系数求解从 36 次降至 12 次，三条谱逐条与单独求解核对。按 6、1、6 步切换时每次重建，另验超出缓存限额的逐组结果。次数只描述该部分工作量。带非对角宽度的试验包括厄米不定、非厄米和半正定含零模三种情形，另验零宽精确共振。

在仓库根目录运行，固定单线程数学库。实现和测试的 SHA-256 可用末行命令核对。

```bash
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
.venv/bin/python -m pytest -q tests/test_thermal_rixs.py tests/test_rixs_lanczos.py \
  tests/test_charge_transfer_multiplet.py tests/test_dynamic_screening.py \
  tests/test_tier2_rixs_batch.py tests/test_two_site_multiplet.py \
  tests/test_cluster_auger.py::test_gamma_is_closure_of_amplitudes
sha256sum src/atomx/embedding/charge_transfer_multiplet.py tests/test_thermal_rixs.py
```

|本次复核文件|SHA-256|
|---|---|
|charge_transfer_multiplet.py 全列过渡版|`568d7a4d0cb6e19fc2a0e6100b0850588dac7bc7a93210cdaf6f63d6aa1f4b8f`|
|test_thermal_rixs.py|`e338f4576e3d2a1ee93a6b35ab1cf7cebd5805b5bbeaa9bddb6768c6f1f24ef3`|
|charge_transfer_multiplet.py 按列构造|`27643199cdc2879299f0ed26d99284c575773e53e64edbae9325edc6bf928b3a`|
