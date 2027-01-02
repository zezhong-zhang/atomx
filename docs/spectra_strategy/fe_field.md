# 同进程隔离 Fe XVII 的参考场

[实施方案 A4](IMPLEMENTATION.md) · [求解器](../../src/atomx/methods/csf/solver.py) · [当前研究入口](../spectra_atlas/fe_virtual.py) · [实算与异常路径测试](../../tests/test_fe_field_scope.py) · [原研究与历史重算](../spectra_atlas/fe_virtual.md)

2027-01-02。Fe XVII 对照只在当前任务的径向准备阶段选择参考场。普通求解器继续使用原占据乘积。重算 89、860 个 CSF 各三种场后，**最大跃迁能量差为 1.87 × 10⁻¹¹ eV 以内，双规范有符号振幅最大差为 2.31 × 10⁻¹³ 以内**，均相对各自历史结果。此处检验实现等价性。860 个 CSF 的闭壳场仍使八线 MAE 增大，3C/3D 距实测中心值 3.51 还有 0.04468，未通过 0.04 的项目判据。

## 实现边界

[VariationalCSFSolver](../../src/atomx/methods/csf/solver.py) 的 `_make_df_initializer(**options)` 在每次共用 B 样条轨道的迭代中构造原有 `DFSolver`。输入、物理网格、热启动和收敛条件保持原样。分块独立轨道和打靶法不经此入口。研究脚本 `run_live(name)` 的局部 `MCDHFSolver` 子类只覆盖这个构造步骤。每次调用分别持有占据场、热启动轨道和迭代记录。嵌套试验在一次闭壳求解内启动固定占据场，分别强制异常退出，并在两次求解内部核实普通求解器仍创建原生 DF 实例。

这项变更只隔离 DF 构造和研究数据。警告收集仍使用 Python 的 `warnings.catch_warnings`，进程 CPU 和峰值内存也统计整个进程。测量和归档仍用独立进程，本轮未证明所有依赖均支持多线程并发。

## 同条件比较

沿用[光谱与实验协议](../spectra_atlas/reference_set.md)，保留 n ≤ 4 的轨道、0⁺ 和 1⁻ 两端、算符级静态 Breit、逐态模型 QED 与有限波长 E1。每个场分别求两端，物理 CI 都为 10 个电子。普通场用 [fe_double.run](../spectra_atlas/fe_double.py) 的标准交换收缩，12 个虚旋量各占 0.001。固定场保留这次旧场的占据轨道，纯闭壳场只优化四个已占据旋量。后两者使用轨道交换收缩，在同 κ 的正交补内以零占据重算虚旋量。10.012 只描述旧场的径向生成过程。

|空间与场|基态 / Ha|八线 MAE / eV|3C−3D 劈裂误差 / eV|长度比|速度比|
|---|---:|---:|---:|---:|---:|
|89 普通|−1147.669313135|1.933547|+0.490891|3.949526|3.950306|
|89 固定|−1147.669311239|2.176163|+0.268581|3.725550|3.726181|
|89 闭壳|−1147.669308211|2.171492|+0.268081|3.725207|3.725839|
|860 普通|−1147.701666635|0.825719|+0.258067|3.768448|3.767296|
|860 固定|−1147.699632455|1.060533|+0.046360|3.554751|3.553661|
|860 闭壳|−1147.699629181|1.059493|+0.046245|3.554683|3.553595|

相对同空间普通场，860 闭壳基态上升 55.442 meV，3D、3C 上态分别上升 261.785、49.964 meV。两支光子能变化为 +206.343、−5.478 meV。只比较固定场与闭壳场，八线 MAE 相差约 1.041 meV。上述结果不分解虚轨道自作用与联合正交化各自的贡献。

复核使用[普通场存档](../spectra_atlas/fe_double.json)和[两种虚态场存档](../spectra_atlas/fe_virtual.json)，沿用 [Fe 有符号比较](../spectra_atlas/fe_fast.py) 的绝对容差。14 个候选根逐根核实上态、主壳与壳内次序。基态容差 10⁻⁹ Ha，跃迁能量及八线评分量容差 10⁻⁸，组态权重及长度、速度两种规范的每个 P/Q 振幅容差 10⁻⁹。保留符号，同一空间的闭壳减固定场差值另验。两次普通场和两次 89 个 CSF 研究场的能量、组态权重与振幅逐值相同。两种 860 个 CSF 研究场的基态最大绝对差 4.55 × 10⁻¹³ Ha 以内，组态权重最大差 3.89 × 10⁻¹⁵ 以内。

六次计算的 CSF 和径向哈希与相应历史结果一致，四个研究场的逐轮记录相同。闭壳与固定场最终内层残差分别为 2.061 × 10⁻¹⁰、1.080 × 10⁻⁹。虚态 Gram 最大误差小于 1.34 × 10⁻¹⁵，约束残差小于 9.72 × 10⁻¹¹ Ha。两次单激发研究场的 12 维附着矩阵通过 Slater–Condon 复核。闭壳与六个 0⁺ 单激发的最大耦合分别为 5.022 × 10⁻¹⁰、1.239 × 10⁻³ Ha。实验误差、QED 覆盖和跨场波函数重叠的限制见[原研究](../spectra_atlas/fe_virtual.md)。

## 运行和版本

当前实算使用基线 `3fd7850b` 上的原子求解代码加本次实例构造入口，以下为该次实算的 SHA-256。

|文件|SHA-256|
|---|---|
|src/atomx/methods/csf/solver.py|`b1f06ddd56bbfd22af53599eed2154c2db035bbea568dfe31f16648ad503aece`|
|docs/spectra_atlas/fe_virtual.py|`6d51fb444909502b376badf136ef97fc948d74b960fb0458389a68740e18b2f0`|
|docs/spectra_atlas/fe_double.py|`e8f9d16bcc6e15bfc525896f6a1cda7f724a803d5cecb39cf2d3a4cff2959a78`|
|docs/spectra_atlas/fe_balance.py|`31a3ef94eecc6c2cf2a26ceebd7044be6d9c5af2c219332f00da5b41440ded72`|

在仓库根目录执行。Linux 逻辑核 21 可换成可用核。先检验归档的原始计分，再用当前实现重算。每个 `--live` JSON 含 `live`、`sources` 和 `result`，禁止同时指定旧版输出目录或合并操作。

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
.venv/bin/python -m docs.spectra_atlas.fe_virtual
out=$(mktemp -d)
for model in s fixed_s d4 fixed_d4; do
  taskset -c 21 prlimit --as=5368709120 .venv/bin/python -m docs.spectra_atlas.fe_virtual \
    --live "$model" > "$out/$model.json"
done
for model in s d4; do
  taskset -c 21 prlimit --as=5368709120 .venv/bin/python -c \
    'import json,sys; from docs.spectra_atlas.fe_double import run; print(json.dumps(run(sys.argv[1]), allow_nan=False))' \
    "$model" > "$out/ordinary_$model.json"
done
.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_fe_field_scope.py \
  tests/test_fe_virtual.py tests/test_fe_double.py tests/test_fe_balance.py \
  tests/test_method_request_controls.py tests/test_ci_complete_trace.py \
  tests/test_ci_double_excitation_sign.py tests/test_ci_radial_snapshot.py
```

新进程逐项运行，Ryzen 9 9950X3D、单逻辑核、5 GiB 地址空间上限，允许复用编译缓存。下表为一次从创建组态到光学与磁张量核验结束的内部计时，两个 89 个 CSF 研究场还包括附着检验。未含启动、导入、文件验证、序列化及实验评分。物理与交换算法有差异，且未作配对计时，不计算加速比。

|模型|墙钟 / s|CPU / s|峰值 RSS / KiB|起止负载|
|---|---:|---:|---:|---|
|s|3.466|3.466|339692|3.41 → 3.30|
|fixed_s|4.046|4.044|348272|3.30 → 3.12|
|d4|8.974|8.974|491700|3.12 → 2.79|
|fixed_d4|10.268|10.267|510656|2.79 → 2.83|
|普通 d4|61.774|61.766|1136100|2.83 → 3.17|
|普通 s|6.697|6.696|604936|1.85 → 2.02|

历史 `--run` 和 `--combine` 保留[原求解器树校验](../spectra_atlas/fe_balance.py)。重算旧版本须按[原研究](../spectra_atlas/fe_virtual.md)同时提取 `41169789` 的求解器与 `3fd7850b` 的旧脚本。单独加载旧求解器无法提供本次新增的实例构造入口。此次只读取旧结果并用当前实现对照，未重新执行旧版脚本。
