# 离子竞争组态的共同轨道检验

[战略路线图](README.md) · [候选入口](../../src/atomx/config/ionic.py) · [测试](../../tests/test_ionic_candidates.py) · [态身份](../ATOMIC_STATE_DESIGN.md)

## P0-v1

2027-01-02。选定核电荷和离子电荷后，在同一套轨道上比较所有候选。Ce³⁺ 和 Sn¹³⁺ 的等电子中性原子分别以 6s 和 5s 为价壳。两组计算都保留这个起点，也显式纳入同一闭芯上的其他价壳。**在这两组有限空间中，6s 和 5s 都排在最后。** 这项检验判断候选能序，未对实验绝对能量或整个周期表作认定。

|对象|显式空间|磁子态数|按能量升序的壳层与 J|总能量 / Ha，顺序同左|
|---|---|---:|---|---|
|Ne|[Ne]|1|0⁺|−128.691926725|
|Sn¹³⁺|[Kr]4d¹、[Kr]5s¹|12|4d₃/₂⁺，4d₅/₂⁺，5s₁/₂⁺|−6119.452057651，−6119.390889131，−6116.428958085|
|Ce³⁺|[Xe]4f¹、[Xe]5d¹、[Xe]6s¹|26|4f₅/₂⁻，4f₇/₂⁻，5d₃/₂⁺，5d₅/₂⁺，6s₁/₂⁺|−8859.827121886，−8859.817341602，−8859.644875522，−8859.634178332，−8859.472940035|
|Fe¹⁶⁺|[Ne]|1|0⁺|−1148.426426082|

每个正负号表示宇称。四组内的每个能级都有唯一的 (J, 宇称) 和唯一的非相对论组态，投影权重均为 1。Ne、Fe¹⁶⁺ 只有一条候选，用于检查闭壳极限。实际运行的候选用 [中性表](../../src/atomx/config/__init__.py) 展开闭芯。原有 `Atom` 构造器和缺省选项保持原样。

### 提供候选

```python
from atomx.config.ionic import IonCandidates, reference_candidates

space = IonCandidates(3, 1, ("1s2", "1s 2s"), source="Li+ two-configuration example")
print(space.electrons, space.magnetic_states)  # 2, 5
spectrum = reference_candidates(58, 3).solve()
print(spectrum.lowest, spectrum.lowest_configuration)
print(spectrum.atom.calculation_spec.to_dict())
```

`reference_candidates` 只提供表中四例，其他离子须显式提供有序候选与来源。构造时要求整数 1 ≤ Z ≤ 118，0 ≤ q < Z，每个非空组态满足 N = Z − q。输入全展开的壳层，保留耦合顺序。复用[公共解析器](../../src/atomx/config/parsing.py)检查量子数和容量，拒绝零占据、重复壳层和换序或省略单占数的等价重复候选。对每个组态将各壳 `comb(4ℓ+2, n_occ)` 相乘，再对候选求和。调用 `solve()` 前可检查 `magnetic_states`，超过 `magnetic_state_cap`（缺省 512）时整组拒绝。磁子态数只约束角向空间，径向和内存成本仍需另估。

### 求解与判断

- Fermi 核，Dirac–Coulomb，扣除静质量能。采用 B 样条 MCDHF，ns=90、ks=9、半径 60 bohr，固定核 Dirac 正能投影。所有能级用 `CIStateAverage()` 等权共同优化，不乘 2J+1。无 Breit、QED 或额外芯关联。上限 100 步，要求收敛且原生轨道残差 ≤ 10⁻⁶。
- 由实际 CSF 的占据还原组态，核对每组 (组态, 2J, 宇称) 的多重度及总磁子态数。由 [ci_level_blocks](../../src/atomx/physics/csf/levels.py) 校验完整实正交谱和对称性。每个对称块中相邻能量差小于 10⁻¹⁰ Ha 的列合成完整簇。对维数 d 的簇，将每个组态对应的所有 CSF 行、簇内全部列的系数模方求和后除以 d。此量在簇内正交旋转下不变。
- `levels` 依能量排列，每簇保存 `selectors`、`energies_hartree` 及按候选顺序的 `configuration_weights`。`lowest` 包含最低能量处的所有并列对称块。仅在最低能级单独可辨且某组态权重 > 0.5 + 10⁻⁹ 时，`lowest_configuration` 才给出该组态，其他情况返回 `None`。10⁻⁹ 为正交校验量级的数值保护。两项判据均不表示模型误差。
- 选择器只在本次解中有效。用随结果保留的 `atom.result` 读取有符号混合系数和轨道，禁止用组态概率替代跃迁振幅。另一次求解请建立新对象。本检验未跟踪不同基组之间的子空间重叠，也未验证径向收敛、外空间贡献或激发轨道的光谱归属。

### 重放

在仓库根目录运行。以下计时命令要求 Linux 的 `taskset`、`prlimit`、GNU time 和可用的逻辑核 21。其他机器可替换核号。

```bash
/usr/bin/time -f 'elapsed=%e cpu=%U+%S rss=%MKiB' \
  taskset -c 21 prlimit --as=5368709120 \
  env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
  BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. \
  .venv/bin/python -u - <<'PY'
from time import perf_counter
from atomx.config.ionic import reference_candidates

for z, q in ((10, 0), (50, 13), (58, 3), (26, 16)):
    start = perf_counter()
    spectrum = reference_candidates(z, q).solve()
    print(z, q, spectrum.lowest_configuration, spectrum.orbital_residual,
          spectrum.atom.iterations, perf_counter() - start)
    for level in spectrum.levels:
        print(level)
PY
```

实算基线 `3fd7850b` 加本次 [ionic.py](../../src/atomx/config/ionic.py)，SHA-256 为 `892e4a0adeff107e202fa6829ee771ab9532f2c535a1469447b65207881092b7`。本次测量使用 Ryzen 9 9950X3D，单逻辑核，地址空间上限 5 GiB，单个新进程，已编译缓存可复用。启动前的 1、5、15 分钟平均负载为 1.46、3.89、6.48。单次顺序运行墙钟 30.96 s，用户态 30.76 s，内核态 0.19 s，峰值 RSS 540,484 KiB。各项从构造候选到返回解计时，首项含延迟导入。没有对照组或交替重复，时间仅用于估计复算成本。

|运行次序|轨道优化步数|原生轨道残差|墙钟 / s|
|---|---:|---:|---:|
|Ne|0|6.812 × 10⁻⁸|1.132|
|Sn¹³⁺|8|1.153 × 10⁻⁷|6.620|
|Ce³⁺|19|5.142 × 10⁻⁷|22.594|
|Fe¹⁶⁺|0|4.539 × 10⁻⁷|0.394|

步数为零表示初始化后的轨道已通过变分收敛检查。复核命令覆盖同对称性混合、列换序、简并旋转、错误宇称、未收敛与四组实算。

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_ionic_candidates.py \
  tests/test_atom_input_surface.py tests/test_architecture_boundaries.py \
  tests/test_ci_level_selection.py tests/test_ci_state_average.py --durations=8
```
