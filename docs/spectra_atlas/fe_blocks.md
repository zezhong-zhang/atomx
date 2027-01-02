# Fe XVII 静态 CI 的旁观电子分解

[实算与归档核验](fe_blocks.py) · [逐态结果与各阶段计时](fe_blocks.json) · [独立有符号测试](../../tests/test_fe_blocks.py) · [上一轮基态与 Gaunt 分解](fe_fast.md)

目标是在完全相同的共享冻结场、轨道清单、CSF 空间、哈密顿量和光学矩阵元下，减少首次构造角系数表的成本。只覆盖显式选择 `exchange_contraction="orbital"` 的共享 B 样条实静态 Breit 路线。保留默认实现、射击网格和频率相关 Breit。不外推到其他元素、热缓存或完整多组态轨道优化。

## 相位与存储

[装配程序](../../src/atomx/physics/csf/paired_angular.py)把每个占据行列式分别移去一个电子和一对电子。升序占据中位置从零起算，移去位置 i 的符号为 (−1)ⁱ，移去位置 i < j 的一对的符号为 (−1)^(i+j−1)。两个方向上余下的行列式必须逐位相同。单移除另要求 κ、m 相同。每个双移除通道取直接项减交换项，连接符号是两端移除符号的乘积。对角、自旋翻转和单替换中的旁观电子均按此规则计入。公共内壳也在占据列表中。

对标量相互作用绕 y 轴旋转 π，m 变为 −m，每条腿带相位 (−1)^(j−m)。同时翻转所有腿，保持键的顺序，不把异向径向积分视为相等。单体、库仑、Gaunt 和静态推迟项仍使用已有角算符。对完全相同的自旋轨道布局跨 J 和宇称共享角表，每一扇区独立做 CSF 检验、稀疏投影与列重排。沿用居中实对称本征求解，报告 Breit 能移时在同一组轨道上另算纯库仑矩阵。

|d4 区块|CSF|固定磁投影行列式|单、双移除连接|含旋转的独立角行|
|---|---:|---:|---:|---:|
|0⁺|238|2455|784999|68667|
|1⁻|554|2527|874379|85602|
|两块联合|792|4982|1659378|92715|

其余 68 个 CSF 仍求解，只是电偶极两端不涉及这些区块。联合库仑表含 11062 个径向键，静态 Breit 表含 76494 个。行数缩减不能当作计时加速。仅保留最近两组不可变行列式掩码及其完整自旋轨道标签对应的角计划。轨道更新后全部径向值重算。小于 64 行列式、单扇区移除超过 30 万、连接超过 300 万、单区块去重前向键超过 40 万或联合角行超过 20 万时用原精确路径。限制的是条目数，无法保证固定字节上限。

测试从非对称随机径向键开始，按调用顺序逆排 CSF，与原逐行列式算法比较完整非对角块、重复扇区、反号径向快照、超过 64 位的占据、上限拒绝和回退。另用 He 检查同一场上两种组装的能量及有符号系数。没有用能量相近替代振幅验收。

## 同任务的计时

A 是 `41169789`，B 是上述电子对分解。沿用[同一仪表与独立原谱](fe_fast.py)及 [d4 的双规范分量](fe_double.md)。Ryzen 9 9950X3D 逻辑核 10，数学库与 Numba 都单线程。每次新进程，保留操作系统与编译缓存。墙钟覆盖启动、导入、完整基态、三次 CI、E1、输出、退出。89 态计算全部基态吸收，860 个 CSF 另有磁张量核验。固定原有轨道收敛判据和高角动量自能表外警告。两批工作量不同。各阶段均在对应进程内计时。

第一轮在其他工作占用主机时运行。89 态墙钟 16.12、13.01、8.57、8.82 秒，860 个 CSF 为 179.04、34.43、35.38、83.25 秒，负载峰值 20.90 和 30.39。大空间首次 A 与其他测试短时共用逻辑核。起止和每秒的一分钟负载只要达到 16 即不报告受控提速。

负载下降后，按同一顺序复测。下表仅使用第二批。

|CSF 数|四次墙钟 / 秒|负载最高|端到端|三次 CI 合计|DF 合计|A 与 B 最大 RSS / MiB|
|---|---|---:|---:|---:|---:|---:|
|89|4.565、5.316、8.223、8.467|9.02|0.963 倍|0.922 倍|1.079 倍|332.1 / 332.4|
|860|39.470、16.777、13.619、42.376|13.61|2.693 倍|6.662 倍|0.637 倍|850.7 / 489.6|

大空间的端到端加速未达到十倍。小空间角表很小，不据其短时间波动估计算法收益。

89 态 A、B 最大本征能差 0.00e+00 Ha，相对原存档最大线位差 7.55e-10 eV。大空间对原 14 个主导上态复核，基态差 9.09e-13 Ha，线位差 8.85e-10 eV，组态权重差 8.72e-13，双规范有符号分量差 6.28e-12。这些上限含两条算法相对同一独立数值快照的差异，不能用来衡量绝对实验精度。

89 态第一组两对比值分居 1 的两侧，因此追加两次相同的四进程检验，完整保留首组。
第 2 组为 4.465、4.366、4.365、4.465 秒，负载峰值 8.87。第 3 组为 4.465、4.516、4.466、4.366 秒，负载峰值 6.77。三组十二个进程的旧新合计比为 0.985。

本轮 860 个 CSF 的主差异来自首次装配。两次基态 DF 的总时间比为 0.637，DF 算法没有改动，这一阶段在此次交替测量中较慢。大空间最大 RSS 由 850.7 降至 489.6 MiB。只测量两个配对，不估算跨硬件的提速范围。

## 重放

归档中两个历史求解器的源码摘要独立锁定，B 组还记录角分解源文件。旧命令曾默认取当前树为 B。自[径向场重构](../spectra_strategy/fe_field.md)起，两侧都须显式选用历史版本。每个工作进程都检查实际导入路径的源码。完整时间比取两次 A 的和除以两次 B 的和。只比较同轮内部，不与[原先调整基态算法的计时](fe_fast.md)相乘。

~~~bash
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
.venv/bin/python -m docs.spectra_atlas.fe_blocks
.venv/bin/python -m pytest -q tests/test_fe_blocks.py tests/test_fe_fast.py
out=$(mktemp -d)
git archive 41169789 src | tar -x -C "$out"
mkdir "$out/pair"
git archive 3fd7850b src | tar -x -C "$out/pair"
taskset -c 10 .venv/bin/python -m docs.spectra_atlas.fe_blocks --before "$out/src" --pair-root "$out/pair/src" --doubles "$out/d.json"
taskset -c 10 .venv/bin/python -m docs.spectra_atlas.fe_blocks --before "$out/src" --pair-root "$out/pair/src" "$out/s.json"
for i in 2 3; do
  taskset -c 10 .venv/bin/python -m docs.spectra_atlas.fe_blocks --before "$out/src" --pair-root "$out/pair/src" "$out/s$i.json"
done
.venv/bin/python -m docs.spectra_atlas.fe_blocks "$out/all.json" --combine "$out/s.json" "$out/d.json" --repeats "$out/s2.json" "$out/s3.json"
~~~

如需在高负载下复查数值，可加 `--diagnostic`，负载门槛仍按所有采样判定。若编译缓存只在一侧存在，先预热两侧再做正式配对。

以下命令在独立进程中复核上表的真实区块维数与稀疏存储数量。它会构造角表，不与基态计时共用进程。

~~~bash
PYTHONPATH=src:. .venv/bin/python - <<'PY'
from atomx.angular import csf_hamiltonian as a
from atomx.physics.csf import paired_angular
from docs.spectra_atlas import fe_double

sectors = []
csfs = fe_double.space("d4")
for j, parity in [(0, 1), (2, -1)]:
    sig = [a.csf_signature(c) for c in csfs if (c.total_J2, c.parity) == (j, parity)]
    patterns = tuple({s.pattern for s in sig})
    _, dets, _, layout = a._block_basis(patterns, j, 5000)
    if sectors:
        assert labels == layout
    labels = layout
    sectors.append(dets)
links, dc, breit = paired_angular._plan(tuple(sectors), labels)
for dets, (rows, _, _, group) in zip(sectors, links, strict=True):
    print(len(dets), len(rows), len(set(group)))
for _, block in (dc, breit):
    print(block.shape, block.nnz)
PY
~~~
