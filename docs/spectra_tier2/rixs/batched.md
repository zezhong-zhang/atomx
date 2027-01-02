# Ni²⁺ 同参 RIXS 批量求和与角积分复用

## 生产实现前的验收约定

[原始协议](README.md)的算例、独立 EDRIXS 输出、原始指纹和采样均不动。
目标是减少同一哈密顿量上的重复工作。假设批量求和与角表复用结合，可在
完整重建模型的热态下实现配对中位数超过 2 倍的加速。
仅批量求和的原型[初测](../diagnostics/preregC.md)为 1.68 倍，
[复测](../diagnostics/rixs_B.json)为 1.71 倍，均未达此门。
复测时旧版 1,610 次对角化耗时 0.256 秒，1,609 次构造稀疏算符耗时
0.530 秒，整次调用耗时 2.28 秒。两项合计仅约 35%。
因此同时测量角积分的首次构建和热态复用。

- 先归档未改动的源码并验证 SHA-256。旧、新两版均从冻结参数构造 105 维
  哈密顿量和偏振算符。态顺序、哈密顿量和偶极逐项一致。45/60 维全部本征值
  最大绝对差 ≤10⁻⁸ eV，完整基态三重态和全部 45 个末态，不截断谱线。
- 按原顺序回到行列式基底计算 KH 复振幅，在同一本征矢规范下比较 zz、zy、
  LL、LR 全部 201 入射能、3 初态、45 末态，最大绝对差 ≤10⁻¹¹。
  XAS 与每张 201×171 图逐一比较旧实现，相对二范数误差和最大点差除以
  参考峰值分别 ≤10⁻¹⁰。重跑原 EDRIXS 0.2.0，保留原 10⁻⁷ 判据。
  另测短尾分块、有限温度、错误输入和角表只读性。失败则先检查物理约定。
- 比较范围为全体 atomx() 调用，含每次重新建模、求解、XAS、RIXS 和展宽，
  不含解释器启动、模块导入、磁盘和其他引擎。固定逻辑核 16，BLAS、OpenMP
  和 Numba 单线程。依次 A旧 B新、BA、AB、BA，四对独立新进程分别记录首次
  调用和随后一次热态。各次 1 分钟负载 <16（32 核），CPU 时间/墙钟 ≥0.85。
  不合格的计时不用于性能结论，保留所有记录。只评价该算例。
- 初始负载 1.66，可用内存约 104 GiB，单进程估计 <1 GiB。每份角网格
  120×240，每张复球谐约 0.44 MiB，局部复用最多 25 张。四个跃迁矩阵
  60×45 复数共约 0.17 MiB。逐初态计算，入射和能损均以最多 64 点分块；
  不创建入射×初态×末态×中间态的高阶数组。最终四通道约 1.05 MiB。

**计时前执行环境修订**。原定 16 核上正在运行非计时的 7030 维核心谱回归测试，
因此在启动首个配对实例前改为固定逻辑核 27（1 秒采样利用率约 1%），避开
回归测试和逻辑核 8。负载、配对、精度及加速门均不变。

## 批量接口与适用范围

[驱动](../../../scripts/tier2_rixs.py)现在调用
[core_spectra.prepare_core_kh](../../../src/atomx/embedding/core_spectra.py)。
对固定的行列式基底、H、吸收算符和温度，p⁶ 和 p⁵ 各对角化一次。
初版在 RIXS 部分对每一块对角化 804 次。令
\(T^q=V_5^\dagger D^q V_6\)，每个入射能和初态的复振幅为

\[
 A^g_f(\omega)=\sum_n
 \frac{(T^{q_{out}}_{nf})^* T^{q_{in}}_{ng}}
 {\omega-(E^5_n-E^6_g)+i\Gamma}.
\]

`amplitudes` 按初态和入射能块给出未加权复振幅。先相干求和、再取模平方、
再对初态热平均。`rixs_map` 对能损 \(E^6_f-E^6_g\) 做一次单位面积 Lorentz
展宽，包含弹性峰。`xas_sticks` 返回能量和含布居权重的强度。接口用法如下。

```python
from scripts import tier2_rixs as t

states, H, dipole, _ = t.atomx_model()
kh = t.cs.prepare_core_kh(H, states, dipole, ns=10, temperature=0.0)
xas_energies, weights = kh.xas_sticks("z")
maps = {ch: kh.rixs_map(t.INC, t.LOSS, *ch, gamma=0.30, loss_hwhm=0.15,
                        block_size=64) for ch in t.CHANNELS}
```

从模型到快照的输入有变化时必须重新准备。只在进程内复用与 Slater 参数
无关的固定网格角积分。pd 表只读，dd 积分封装在
[私有函数](../../../src/atomx/embedding/ed_dmft.py)中，改变 F² 等参数会重新收缩。
对不同的温度和模型均不复用本征态。正温度布居没有人为截断。分块限制扫描
过程中的临时数组，不减少最终输出或稠密对角化所需的内存。较大浴场仍需
另选稀疏求解器。原来的逐能量接口保留独立调用方式。

## 实测

[配对明细和指纹](paired.json)中的八个进程具有相同的基底、H 与偶极指纹。
每个进程内两次输出逐位一致。新旧版本全部能级最大差 3.19×10⁻¹² eV 以内，
其中旧版另调用 `eigvalsh`，新版直接复用 `eigh` 的能量。
下表第二列逐能量回到行列式基底求和对比，复振幅采用相同本征矢规范。
第三列以[首次实算](report.json)的 atomx 谱为分母，第四列按[本次独立实算](batched_live.json)
以新版 atomx 谱为分母。所有相对差均取二范数。

|通道|复振幅最大绝对差|与旧版的相对差|与 EDRIXS 的相对差|
|---|---:|---:|---:|
|z-XAS|不适用|1.453×10⁻¹⁶|1.394×10⁻¹¹|
|zz|2.001×10⁻¹⁶|4.139×10⁻¹⁶|1.914×10⁻¹¹|
|zy|1.449×10⁻¹⁶|3.640×10⁻¹⁶|2.604×10⁻¹¹|
|LL|2.021×10⁻¹⁶|3.726×10⁻¹⁶|1.032×10⁻¹¹|
|LR|1.618×10⁻¹⁶|4.666×10⁻¹⁶|1.641×10⁻¹¹|

108,540 个复振幅全部通过。最大点差除以参考峰值，对旧版 ≤1.082×10⁻¹⁵，
对 EDRIXS ≤4.563×10⁻¹¹。独立引擎测的是能量和强度，最大能差 ≤5.912×10⁻¹² eV。
Quanty 未运行。texlua 只验证以 EDRIXS 跃迁矩阵为输入的 KH 求和。
这里验证孤立离子数值等价，不能推断实验精度、非局域多重散射或对其他体系的加速。

|同一进程内调用次序|旧版中位秒|批量版中位秒|四对比值的中位数|
|---|---:|---:|---:|
|首次，含角表构建|3.950|0.736|5.50×|
|第二次，允许复用角表|3.942|0.375|10.84×|

Ryzen 9 9950X3D，32 个逻辑核中的一个，负载最大 10.48，CPU/墙钟最小 0.99988。
新版进程最大 RSS 154.71 MiB，旧版进程 150.13 MiB，含计时外校验。全部负载门通过。
比值按每对独立计算后取中位数。两列时间涵盖完整 `atomx()`，不包含 EDRIXS、
Lua 及文件读写。这是批量求和与角积分复用的合并收益。

## 重放

此处重建历史源码。先用独立目录中的 `3fd7850b`，后来的[有限温度能损](../../spectra_strategy/thermal.md)已改变脚本依赖。环境和只读 wheel 的来源见[原始协议](README.md)。
[配对程序](paired.py)用系统 `patch` 命令在临时目录中应用
[逆向补丁](original.patch)，再按原报告逐项核对源码。旧版只在临时目录导入，
不会修改工作区。配对程序要求本目录保留原始 `spectra.npz`，其哈希在
[原报告](report.json)和[配对记录](paired.json)中。两份报告分别注明所用谱文件
的哈希，后一次的输出保存在独立目录。旧版源码指纹不匹配时停止。

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export MPLCONFIGDIR="$(mktemp -d)"
d="$(mktemp -d)"
python_abs="$PWD/.venv/bin/python"
git archive 3fd7850b src scripts docs/spectra_tier2/rixs tests/test_tier2_rixs.py tests/test_tier2_rixs_batch.py | tar -x -C "$d"
cp docs/spectra_tier2/rixs/spectra.npz "$d/docs/spectra_tier2/rixs/"
(
cd "$d" || exit 1
taskset -c 17 "$python_abs" scripts/tier2_rixs.py "$d/new" --edrixs-wheel "$EDRIXS_WHEEL" --lua "$(command -v texlua)"
taskset -c 27 "$python_abs" docs/spectra_tier2/rixs/paired.py "$d/paired.json"
taskset -c 27 "$python_abs" -m pytest -q tests/test_tier2_rixs{,_batch}.py
)
```

[原协议测试](../../../tests/test_tier2_rixs.py)和[批量测试](../../../tests/test_tier2_rixs_batch.py)
共 8 项通过，含 EDRIXS 实算、直接求解复线性方程、全部偏振复振幅、
7300 K 下全部 45 个初态、非连续和倒序坐标、分块 1/4/64、角表和快照防写。
EDRIXS 原有三个入口各发出一条弃用提示。

### 重建早期诊断的对照组

[旧原型](../diagnostics/rixs_probe.py)会直接导入工作区的驱动。
要复现当时的 A 组，请沿用上述单线程环境，先在空目录重建，再让原型从中导入。
B 和 C 分别单独运行，存档数值使用当时的核与负载，换核运行只验证重放链。

```bash
old="$(mktemp -d)"
PYTHONPATH=docs/spectra_tier2/rixs .venv/bin/python -c 'import sys; from paired import original, Path; original(Path(sys.argv[1]))' "$old"
cp docs/spectra_tier2/rixs/spectra.npz "$old/docs/spectra_tier2/rixs/"
PYTHONPATH="$old/src:$old" taskset -c 21 .venv/bin/python docs/spectra_tier2/diagnostics/rixs_probe.py B "$old/replayed_B.json"
```

将最后一行的 B 和输出文件名同时改为 C 即可重放另一组。

### 扩展回归与警告

同一单线程环境运行下列回归，69 项全部通过，含上述 8 项，未调整超时门。

```bash
taskset -c 16 .venv/bin/python -m pytest -q tests/test_{tier2_rixs,tier2_rixs_batch,core_spectra,core_spectra_fast,core_spectra_conventions,ed_dmft,charge_transfer_multiplet,rixs_lanczos}.py
```

除 3 条 EDRIXS 弃用提示，既有满芯平均场扣除路径还触发 11 条
`ComplexWarning`。该路径将对角直接项减交换项累加到实数组。
按厄米性应为实数，预设检查每对及求和后虚部绝对值 ≤10⁻¹² eV。
对三个实际触发的参数组逐一计算
\(W_{ptpt}-W_{pttp}\)，遍历 6 个芯自旋轨道 p 和 10 个 d 自旋轨道 t。

|F⁰、F²、G¹、G³（eV）|单对虚部最大绝对值（eV）|对 p 求和后的最大值（eV）|
|---|---:|---:|
|7.5、8.23、6.43、3.65|7.210×10⁻¹⁸|7.704×10⁻³⁴|
|0、5.8、4.3、2.4|4.148×10⁻¹⁸|7.704×10⁻³⁴|
|7.0、8.0、6.0、3.5|6.747×10⁻¹⁸|7.704×10⁻³⁴|

新旧实现所得最大值相同。保留原警告。冻结算例设置 `subtract_core_mf=False`，
不经过这条路径。此检查仅覆盖这些参数组。
