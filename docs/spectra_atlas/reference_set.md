# Fe XVII 绝对线位与振子强度的联合检验

[八线数据与原生 FAC 表](reference_set.json) · [计算和逐行复核](reference_set.py) · [测试](../../tests/test_reference_set.py) · [基态吸收接口](../TRANSITION_OPERATORS.md#ground-state-absorption-with-resolved-csfs)

在同一单激发空间加入静态 Breit 和模型 QED，八条吸收线的平均绝对误差下降，3C/3D 振子强度比却进一步偏高。扩到 n=5 仍然如此。未经拟合，未用实测能量替换光子频率，未按线选择结果。该组实测以独立文献附件复核，并未在历史清单重复计数。

## 同一实验的八条线

[Shah 等，High-precision Transition Energy Measurements of Neon-like Fe XVII Ions，ApJ 969, 52 (2024)](https://doi.org/10.3847/1538-4357/ad454b)，[作者 PDF 第 5 页表 1](https://ccheung93.github.io/publications/2024Fe16%2B.pdf#page=5)，This Work 下的 Experiment、Large CI、FAC-MBPT。© 2024 作者，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。将电子束离子阱中 Fe¹⁶⁺ 基态的光激发线位转成带符号误差，实验括号为原表的总不确定度。单位均为 eV。原文件 SHA-256 与能量列的数字指纹保存在 source，表值经 pdftotext 按标签和列验证。未重新拟合扫描，也未假定各线标定误差独立。

|线|实测|atomx n≤5|FAC 实算 n≤5|论文 FAC-MBPT|
|---|---:|---:|---:|---:|
|3G|727.073(15)|+1.272|−0.872|+0.011|
|3F|739.067(15)|+1.297|−1.006|−0.065|
|3D|812.417(13)|+1.508|−0.654|−0.054|
|3C|825.870(12)|+2.005|−0.127|−0.105|
|3B|892.496(10)|+2.831|+2.182|−0.050|
|3A|896.774(10)|+2.843|+2.254|−0.022|
|4D|1010.983(16)|+1.527|−1.204|−0.062|
|4C|1022.639(16)|+1.653|−1.198|−0.087|

误差由刊印能量列相减，和括注差值可能相差末位。Large CI 仅报 n=3 六线，六线 MAE 为 0.0125 eV。FAC-MBPT 是原文独立理论，和本地 FAC 1.1.5 单激发计算的空间不同。

## 联合检验

[Kühn 等 PRL 129, 245001 (2022)](https://doi.org/10.1103/PhysRevLett.129.245001) 给出基态吸收振子强度比 3.51 ±0.02（统计）±0.07（系统），同文理论 3.55(2)。它与线位表分别核验，不假定两篇论文的原始采集相互独立。

|配置|n=3 六线 MAE|全部八线 MAE|长度规范 3C/3D|速度规范 3C/3D|
|---|---:|---:|---:|---:|
|37 CSF，DC|3.0275|无 4d|3.8134|见原始记录|
|89 CSF，DC|2.9253|2.8874|3.8449|3.8461|
|89 CSF，DCB + 模型 QED|1.9932|1.9335|3.9495|3.9503|
|157 CSF，DCB + 模型 QED|1.9594|1.8671|3.9603|3.9616|
|FAC，长波，89 级|1.1775|1.1774|4.0401|未测|
|FAC，长波，157 级|1.1827|1.1873|4.0375|未测|
|FAC，有限波长，89 级|1.1775|1.1774|4.0431|未测|
|FAC，有限波长，157 级|1.1827|1.1873|4.0405|未测|
|FAC，有限波长冻结，89 级|2.0995|2.0474|3.9960|未测|
|FAC，有限波长冻结，157 级|2.0827|2.0257|3.9992|未测|
|文献 FAC-MBPT|0.0512|0.0570|另见上文|未测|

FAC 示例默认 MODE=1 是长波 E1，故在两个规模上均追加 GAUGE=2、MODE=0 的有限波长对照，另在同一有限波长下关闭组态弛豫。前两组有 ConfigEnergy(0/1) 的对角组态弛豫，冻结组用 SetConfigEnergyMode(-1)，见[既有算符核对](../VERIFICATION.md)。单独切换光子算符保持线位不变，按 FAC 原生有符号振幅另核对 gf。冻结时 atomx 的八线平均误差低于 FAC，放开 FAC 弛豫后顺序反转。FAC 的平均组态修正不能直接搬到 atomx 的轨道能量上。

两码均从 1s² 2s² 2p⁶ 出发，对 2s 或 2p 一个空穴遍历所有 3 至 n 壳层轨道。atomx 使用 fac_frozen、J 分辨的组态相互作用（CI）、有限波长 E1 和同一上态的双规范。DC 为狄拉克–库仑，DCB 另含静态横向交换。模型 QED 使用当前默认后端，表外高角动量轨道的自能取最低阶估计，警告随结果存档。FAC 按自带 Fe XVII 示例的分组均能协议，在基态优化势场并联合对角化。两码只对齐组态范围、观测量与实验，中心场、辐射与交换处理各自独立。

在每个奇宇称 J=1 的 ns、np 或 nd 子空间核对占据。atomx 按 CI 权重过半标识，FAC 用打印的主组态。ns 与 np 各两支，nd 三支中取振子强度最大的两条，再按能量区分。低能到高能依次标为 G/F、D/C、B/A，n=4 只取表中的 D/C。n=3 原模型另核对[旧比值](fe17.json)。初态 J=0，故 FAC 的 gf 等于 f。157 个 CSF 下 3D 与 3C 的速度规范对长度规范速率比分别为 0.93444 和 0.93474，公共偏差在比值中抵消。比值接近不能证明绝对强度收敛。尚缺双激发和更高阶的相关。

## 重建

以下在项目环境下用 bash 执行。sfac 取[已核验的同一构建](fac_pair.md)，pdf 指向上述原文件。核对脚本会拒绝其他文件指纹。

```bash
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
dir=$(mktemp -d)
for m in dc3 dc4 bq4 bq5 fac4 fac5 facfr4 facfr5 facfixed4 facfixed5; do
  taskset -c 10 .venv/bin/python -m docs.spectra_atlas.reference_set --run "$m" --sfac "$sfac" --folder "$dir"
done
taskset -c 10 .venv/bin/python -m docs.spectra_atlas.reference_set --time "$dir/timing.json"
.venv/bin/python -m docs.spectra_atlas.reference_set --source "$pdf" --folder "$dir" --clocks "$dir/timing.json" --out "$dir/result.json"
.venv/bin/python -m docs.spectra_atlas.reference_set
```

单核、BLAS 单线程，从构建 atomx 原子、基态、CI 到两规范吸收，四组分别为 12.98、26.08、27.41 和 51.18 秒。最大空间中跃迁 1.61 秒，进程 CPU 51.06 秒，峰值 739976 KiB。未计 Python 导入、写盘和实验评分。两次按列处理非零支撑前后，四组所有跃迁字段精确相同。FAC 以单核 8 另计 sfac 启动、计算和打印，长波两组 4.03 和 4.41 秒，有限波长两组 1.91 和 2.45 秒，关闭弛豫后 0.96 和 0.98 秒。机器负载超过 16，不作受控速度比较。

## 同一基态吸收任务的单核复测

固定 n≤4、89 个 CSF、DCB 与模型 QED。A 先算全部能级对再保留基态吸收。B 用 `ground_only=True` 直接生成基态吸收。两者保留相同的非零混合系数和有限波长 E1 算符，逐态能量、带符号振幅、振子强度、规范比和组态权重的 SHA-256 均与前述记录相同。四次均新起 Python 进程，重求基态和 CI，使用同一逻辑核 10、可复用的编译和文件系统缓存。一分钟负载每秒采样，最高 9.17，低于预设上限 16。

|顺序|进程墙钟 / s|跃迁 / s|求解 CPU / s|峰值 RSS / KiB|
|---|---:|---:|---:|---:|
|A|28.971|21.431|28.383|620652|
|B|7.817|0.274|7.314|606096|
|B|7.667|0.278|7.154|605964|
|A|34.571|25.370|34.027|620592|

进程墙钟含导入和写出完整基态吸收记录，至进程退出，实验评分另计。CPU 为构建原子到计算跃迁结束的进程时间。配对加速分别为 3.71 和 4.51 倍，两次总墙钟比为 **4.10 倍**。B 中跃迁计算已少于 0.28 秒，进一步加速需要降低轨道和 CI 的成本。该比较仅适用于基态吸收，不能外推至热布居或全能级辐射级联。
