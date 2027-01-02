# 同任务加速 Fe XVII 的公共冻结场与组态相互作用

[四次交替计时程序](fe_fast.py) · [进程及逐态记录](fe_fast.json) · [独立求积与输入约束](../../tests/test_fe_fast.py) · [双激发物理与 FAC 对照](fe_double.md)

固定 [89 个 CSF 的基态吸收](reference_set.md)与 860 个 CSF 的双激发任务，分别检验交换矩阵和 Gaunt 积分的重复计算开销。两组都含独立基态，均用 n≤4、Dirac–Coulomb、静态算符 Breit、同一模型 QED 和有限波长 E1。只对照各自原有的观测量。高角动量自能近似及警告保持不变。

## 计算路径

- A 使用 `79160958` 的求解器。B 在同一共享冻结场使用 `Correlation(j_resolved_csfs=True, radial_optimization="fac_frozen", exchange_contraction="orbital")`。该选项把已有轨道分解传入基态 DF。默认仍为 standard。单组态、分块独立轨道、局域交换、非 B 样条和显式方法入口不接受该选项。分解改变累加顺序，保留全部非零源。
- 静态 Gaunt 径向积分曾为不同四元组反复求同一分量与 Y 势。B 在[静态 Breit 分块求解](../../src/atomx/methods/csf/frozen.py)中逐块组装和对角化，继续使用原始角投影、轨道度量、核势和居中 EVD。[分量复用](../../src/atomx/physics/csf/static_blocks.py)只在这一路径生效。缓存限定在一次矩阵构造中，轨道、分量对密度、按秩的径向势和标量积分分别至多保留 128、512、512、8192 项。分量 P 和 Q 通过各自的样条表。交换两个电子时保留对称双向求积，射击网格保留原 SLAG6 源方向。动态 Breit 与推迟项路径不变。
- [标量批量收缩](../../src/atomx/physics/csf/scalar_batch.py)将 J、宇称、移除电子的 κ 与剩余占据作为索引，共享一组精确角系数。每个耦合树仍单独保留。对称实算符的上三角乘以相应的重数，分别计算 VP、WK 或 SE 的期望值。仅实对称输入可用。与原路径逐算符比对见[测试](../../tests/test_scalar_batch.py)。
- 在每个工作进程的连续调用上计时，不从两个独立运行推断单项贡献。DF 是两次 DF 求解之和，CI 是三次 CI 求解之和。其余包括空间构造、校正、光学矩阵元等。大空间还包含独立磁张量核验。未将不同模型的提速相乘。

## 同机交替复测

Ryzen 9 9950X3D，逻辑核 10，BLAS、OMP、Numba 单线程，按 A、B、B、A 开新 Python 进程。墙钟包括解释器启动、导入、基态、CI、吸收、写盘和退出。CPU 为工作进程到结果采集时的累计 CPU 时间，RSS 为该进程采样时的峰值。保留操作系统和编译缓存。起止及每秒采样一分钟负载，达到 16 仅保留诊断。首次小空间运行 63.40、12.17、10.82、15.08 秒，峰值负载 30.89 且缓存预热不对等，排除该轮。随后在相同计算上复测。

|CSF 数|A₁、B₁、B₂、A₂ 墙钟 / s|两次比值|总比值|DF / CI / CPU 总比值|A / B 最大 RSS / MiB|负载峰值|
|---|---|---|---:|---|---|---:|
|89|7.215、4.415、4.416、7.515|1.634、1.702|1.668|1.608 / 3.325 / 1.690|595 / 332|1.34|
|860|61.923、38.972、44.873、62.874|1.589、1.401|1.488|1.502 / 1.375 / 1.495|1120 / 851|3.54|

总比值为两次 A 总时长除以两次 B 总时长。每种规模只有两对数据，未达到十倍。860 个 CSF 中，B 的首次 CI 分别占 29.66 和 35.56 秒，第二次为 0.79 和 0.81 秒，后续优先检查首次角系数表的装配。

首版在通用矩阵中复用 Gaunt 径向积分，89 与 860 个 CSF 分别合计加速 1.47 和 1.14 倍。该实现改变了两组历史 NIST 计算的源码身份，已撤回。随后隔离静态路径并加入标量批量收缩，重新测量上表全部八个进程。两轮机器负载不同，只比较各轮内部的 A 和 B。

89 态同序角动量、宇称及驻定检查通过，最大本征能差 3.30×10⁻¹¹ Ha，最大线位差 7.55×10⁻¹⁰ eV。860 个 CSF 的基态差 9.10×10⁻¹³ Ha 以内，按原 14 个主导根复核两规范全部四块，最大有符号振幅差 6.09×10⁻¹²，最大线位差 8.85×10⁻¹⁰ eV。相同八条线被选中。He 的默认迭代阈值下两个独立轨道解的混合系数差达 2.77×10⁻⁹，高于 10⁻⁹ 要求。将两路 SCF 共同收紧到 10⁻⁶ 后，同一判据通过。同一轨道下两种静态组装的本征值与有符号系数分别核验至 10⁻¹³。Fe 的计时仍按原协议。等价性验收不能代替实验精度。

## 重放

在仓库根目录用项目环境执行。先验证存档和测试，再单独重算两组，预留 2 GiB 可用内存。旧源码需在本地 Git 对象库。历史求解器 B 固定为 `41169789`，对应七个文件的 SHA-256 存于 `sources.orbital`，计时仪表与物理流程相互独立。

~~~bash
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
.venv/bin/python -m docs.spectra_atlas.fe_fast
.venv/bin/python -m pytest -q tests/test_fe_fast.py
out=$(mktemp -d)
git archive 79160958 src | tar -x -C "$out"
mkdir "$out/b"
git archive 41169789 src | tar -x -C "$out/b"
taskset -c 10 .venv/bin/python -m docs.spectra_atlas.fe_fast --before "$out/src" --after "$out/b/src" "$out/s.json"
taskset -c 10 .venv/bin/python -m docs.spectra_atlas.fe_fast --before "$out/src" --after "$out/b/src" --doubles "$out/d.json"
.venv/bin/python -m docs.spectra_atlas.fe_fast --combine "$out/s.json" "$out/d.json" "$out/all.json"
~~~

后续同一交换路径下的角系数分解与配对计时见[静态组态相互作用](fe_blocks.md)。
