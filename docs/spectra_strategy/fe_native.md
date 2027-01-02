# Fe XVII 原生 FAC 矩阵与积分表

[导出器](fe_native.py) · [测试](../../tests/test_fe_native.py) · [径向输入与此前试验](fe_radial.md) · [历史八线](../spectra_atlas/fe_balance.md)

**要重建实际 CI 矩阵，应在 FAC 写出能级时取积分。** 跃迁计算结束后再次调用同样的积分接口，即使核势和旋量逐字节相同，也会得到另一张表。

## 原生核验

以 AtomX `539992fd` 的 [DC 输入](../spectra_atlas/fe_balance.py) 为基线，Fe¹⁶⁺ 十电子，1s 保持双占据，L 壳至 n≤4 的单、双激发，仅按基态优化，不加组态能修正、质量、Breit 和 QED 项。原 `sfac` 与本机静态库探针在两个新进程中执行同一输入。原程序二进制 `lev.b` 读取全部 5627 个有序能级，按宇称、2J 取目标块，不使用文本截断值。默认设置另复现[历史摘录](../spectra_atlas/fe_balance.json)的 15 行能级和 14 行跃迁。

|FAC 设置|0⁺ 最低根 / Ha|1⁻ 最低根 / Ha|0⁺ 全 238 根最大差 / Ha|1⁻ 全 554 根最大差 / Ha|
|---|---:|---:|---:|---:|
|原设置|−1148.450432313121|−1121.721276567426|3.638×10⁻¹²|5.457×10⁻¹²|
|禁用 Yₖ 缓存|−1148.450432543745|−1121.721277143091|5.457×10⁻¹²|4.775×10⁻¹²|

每列差值为 NumPy 从导出矩阵重对角化后，逐根对同设置原程序的最大绝对差。使用含 1s 的总能，已扣静质量，不移零点，门限 10⁻¹⁰ Ha。两块各有 8786、42146 个非零上三角元（含对角）。本轮验证 FAC 自身导出的完整性。跨程序的矩阵比较还需独立核对 CSF 耦合树、行置换和行列相位。能谱不能检测同时对一行一列变号，近简并根也不能单凭次序指定态。本结果不能单独解释八线实验误差。

## 为什么两张积分表不同

另一设置沿用[已有控制](../../benchmarks/bench_reference_ci_operator.py)的 `LimitArray(0,0)`，只在 `OptimizeRadial` 后、`Structure` 前插入。FAC `faclib/radial.c:11329,9716` 据此绕过 Yₖ 势的浮点存储和远端近似，保留 Slater 缓存。两设置的 16 个双精度旋量、网格、雅可比、核势和 CSF 顺序完全相同。两设置间，0⁺、1⁻ 矩阵元最大变化 8.308×10⁻⁷、7.989×10⁻⁷ Ha，绝对根最大变化 8.086×10⁻⁷、7.881×10⁻⁷ Ha。

|积分读取时机对照|30 项一体 h 变化数|3881 项 Rᵏ 变化数|最大绝对差 / Ha|
|---|---:|---:|---:|
|原设置，CI 后与跃迁后|0|2017|3.30446×10⁻⁸|
|禁用 Yₖ 缓存，同两时点|0|1897|1.85208×10⁻⁹|

`sfac/sfac.c:3892` 的跃迁调用进入 `faclib/transition.c:1598`，末尾调用 `ReinitRadial(1)`。在 `faclib/radial.c:11628` 清除 Slater、残余势、Yₖ 等缓存。删除 `TRTable` 和对应打印两行后，两次取表逐字节相等。随后仅显式调用一次同样的重置，重新得到跃迁后的表。两种设置都复现该现象，矩阵和旋量哈希不变。由此可确定重置后重算会改变结果，尚未分离禁用 Yₖ 缓存后剩余的积分次序效应。

`lib/values` 在对角化后、写能级前，保留了 CI 已用的缓存，未用项按固定遍历补取。`lib/values_post` 在跃迁后，默认设置下恰为此前 [fe_radial.md](fe_radial.md) 的表。后者仍用于网格诊断。两张表各自绑定 SHA-256，不可互换。

## 本地复算

需要已有且获授权的 Linux 小端 FAC 1.1.5 构建、GCC、GNU ld 和 libgfortran.so.5。FAC 源码基线 `35f9846c1d93d5b6eb3b47ce66038388aeb6b70c`，复用已有静态库，未验证从头编译。脚本的 `_build_id` 核对二进制、三份库、相关 C 文件和头文件的组合摘要，`SNAPSHOTS` 固定输入、积分表和有序数组摘要。原生文件、波函数和矩阵仅留本地。示例从仓库根目录、激活项目虚拟环境后运行，要求输出目录尚不存在。

```bash
export ATOMX_FAC_ROOT=/data/code/fac
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
o=$(mktemp -d)
python -m docs.spectra_strategy.fe_native --fac "$ATOMX_FAC_ROOT" --out "$o/default" --check-reset
python -m docs.spectra_strategy.fe_native --fac "$ATOMX_FAC_ROOT" --out "$o/noyk" --disable-yk --check-reset
python -m pytest -q tests/test_fe_native.py
```

没有 `ATOMX_FAC_ROOT` 时，仅跳过两项外部实算。此处两项均运行，单核，地址空间上限 5 GiB。导出器只对临时进程用链接器拦截 `OpenFile`，不修改安装。FAC `faclib/structure.c:742,2547,4025,4121` 表明原矩阵按列存上三角，对角化读取副本，保存能级后释放。故在保存时以索引 0、5 取 0⁺、1⁻ 完整块。每块逐行通过 `basis → STATE → CONFIG → csfs[kstate]` 恢复耦合路径。

`load(path_to_ci_npz, disable_yk=False)` 检查总电子数、壳容量、角动量、宇称、标签唯一性、矩阵对称性、全谱及排序后八个键对应数组 C 序字节拼接的 SHA-256。键尾 0 或 1 指上表两块。

|键|内容|
|---|---|
|`H0,H1`|按 FAC 行序的实对称矩阵，float64，Ha|
|`roots0,roots1`|原程序绝对能量升序，float64，Ha|
|`ids0,ids1`|每行四个整数，原始 basis 索引、kgroup、kcfg、kstate。kstate 是壳态数组内的偏移|
|`shells0,shells1`|每行最多六壳，由外至内，尾补零。每壳依次为 n、κ、占据、该壳 2J、与全部内壳耦合后的 2J、seniority、Nr，均为 int32|
