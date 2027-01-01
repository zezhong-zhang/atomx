# Ce:YAG 的周期 4f 力对照

[程序](ce_pw_pair.py) · [输入与合成日志测试](../../tests/test_ce_pw_pair.py) · [几何来源](ce_chargeforce_gfn2.json) · [两套半经验力的分歧](ce_chargeforce.md)

**八份输入均完成了真实 PWscf 初始化，尚未进入电子自洽。** 另有测试覆盖输入、模拟日志、异常和配对。没有 PBE 力、弛豫结构、局域占据、谱线或端到端耗时实测值。

## 物理假设与停止条件

GFN1 与 GFN2 对 Ce 替位引起的第一壳层位移方向预测相反，两者的 Ce 价空间均缺少显式 4f。在原始位置固定所有坐标，比较中性 Ce 替位与同位 Y 的力，检验有显式 f 价空间时的内收或外扩趋势。另取 GFN2 受限终点作相同的同位对照，检验其剩余力。两类结构独立记录。两种方法间的差异也涉及交换相关近似、芯处理和轨道空间，无法单独归因于 4f。

- EFG 和自由膜的立方边长分别为 12.0089285、12.0122468333 Å。保持 160 位点输入顺序，前 24 个 Y 位的第 5 个取 Ce 或 Y，再接 40 Al 和 96 O。晶格与笛卡尔坐标均按 Å 写入。每 24 个 Y 位一个 Ce 的周期近似未处理实验稀释极限、表面与补偿缺陷。
- PBE、标量相对论、单 Γ 点、自旋极化。总电荷取零。Ce 分支有 961 个价电子，↑481、↓480，总磁矩固定为 1 μB。Y 分支有 960 个，↑480、↓480，固定为 0 μB。固定整数占据，496 条带，冷起点，无 U、SOC 或谱线拟合。固定总磁矩时不另设初始磁矩。[QE 输入约定](https://www.quantum-espresso.org/Doc/INPUT_PW.html)与[7.5 分支实现](https://github.com/QEF/q-e/blob/qe-7.5/PW/src/input.f90#L771-L798)
- 初始波函数和电荷密度截断取 80/800 Ry。SCF 阈值 10⁻⁸ Ry，最多 200 步。超限、力校正过大警告、日志不完整或输入身份不符均停止配对。保留原日志。收敛后仍需测试更高截断、更密 k 点、超胞尺寸、固定填充的带隙与自旋分支，核对两种步长的能量导数。
- 必须另作自旋分辨投影和局域自旋密度分析，检查占据态的 Ce 4f 成分、O 配体混合与离域，并比较冷启动解。仅由全胞总磁矩与赝势占据无法认定 Ce³⁺。若局域性未证实、数值误差覆盖力差或力差符号未稳定，保留未判定。光谱验收仍须回到独立样品，不能按实验峰位选择结构。

对八个第一近邻氧逐个计算 (F_Ce − F_Y) · ê，ê 为中心向氧的单位向量。按来源的四短、四长顺序各自求和，正值为向外。保留两边全原子矢量力和最大模。不同化学组分的绝对总能量分别保存，未相减。每组受力平衡须另以全原子最大残余力小于 0.01 eV/Å 检验。QE 会处理平移方向的合力，输出合力接近零不表明已经弛豫。[QE 力计算和输出](https://github.com/QEF/q-e/blob/qe-7.5/PW/src/forces.f90#L307-L459)

## 输入来源和复核

本机 [QE 7.5](https://conda.anaconda.org/conda-forge/linux-64/qe-7.5-h19104ac_2.conda) 的 `pw.x` SHA-256 为 `1d66c7856f5d6b3cd9c66b8578e01512b16bbe907b4360e54234890712ccd6a1`。[SSSP 1.1.2 PBE precision 原包](https://archive.materialscloud.org/record/file?record_id=862&filename=SSSP_1.1.2_PBE_precision.tar.gz)在 [conda-forge 包](https://conda.anaconda.org/conda-forge/noarch/sssp-1.1.2-hd8ed1ab_0.tar.bz2)配方中登记的 SHA-256 为 `93296be647a6ecb3331b7a1763c7eed6fd5cf5c597ee27954da6e1fe13c05d95`。本轮逐个读取本机 UPF 并核验字节和头信息，未重新下载原包。上述软件包元数据分别标识 GPL-2.0-only、GPL-3.0-or-later。这里只记录身份，不分发二进制或赝势。

|元素|价电子|类型|文件|SHA-256 前 12 位|
|---|---:|---|---|---|
|Y|11|USPP|Y_pbe_v1.uspp.F.UPF|5be8c6f04a46|
|Ce|12|PAW|Ce.GGA-PBE-paw-v1.0.UPF|ca67d99231b0|
|Al|3|PAW|Al.pbe-n-kjpaw_psl.1.0.0.UPF|fd7b78921e6d|
|O|6|PAW|O.pbe-n-kjpaw_psl.0.1.UPF|7c4b6ed541f8|

Ce 的 ATOMPAW 输入含 `4 3 1`，UPF 的两个 l = 3 原子通道参考占据为 1 和 0。程序固定四个文件的完整 SHA-256 和结构记录字节。每个目录的 `manifest.json` 包含求解器、代码、结构、每组输入、赝势的哈希和原子顺序。每个 `title` 与物理输入及赝势哈希绑定。目录内含本机赝势路径，跨机器应重新生成。`verify` 校验当前文件与生成时记录，不能证明外部求解期间的运行环境始终不变。

在仓库根目录，先用新目录生成输入并检查。`WORK` 应设为可写的运行记录目录。

```bash
export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
qe="$HOME/miniconda3/envs/qe"
m=docs.branch_physics.ce_pw_pair
for structure in original gfn2
do
    d="$WORK/paired-$structure"
    .venv/bin/python -m "$m" prepare "$d" --qe-root "$qe" --geometry "$structure"
    .venv/bin/python -m "$m" verify "$d"
done
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_ce_pw_pair.py
```

## 初始化和计算边界

集成时在独立副本的 &CONTROL 中加一行 `nstep=0,`，沿用原始输入的 title。8 份初始化输出均通过了解析器在总能量行前的检查。即使输出含 `JOB DONE.`，解析器仍因缺少最终总能量拒收。4 份 Ce 输出均有金属提示。[QE 的初始化判断](https://github.com/QEF/q-e/blob/qe-7.5/PW/src/setup.f90#L347-L363)在确定上下自旋占据前检查总电子数能否被 2 整除，961 个电子触发此提示，此时尚无本征能量可用于判断实际带隙。

80 Ry 下约 14.1 万个平面波，Γ 点压缩存储两自旋各 496 条带的一份波函数约 1.04 GiB。还需 FFT 网格、投影子、对角化及 PAW 工作区。QE 报告单进程动态内存估计下限，EFG 和自由膜分别为 Ce 34.46、34.48 GB，Y 22.08、22.09 GB。实际峰值未测。以下为**待执行**的单组复核步骤，需先核验资源余量，避免并发启动四组。

```bash
set -e
d="$WORK/paired-original"
.venv/bin/python -m "$m" verify "$d"
for arm in efg_Ce efg_Y free_Ce free_Y
do
    (cd "$d/$arm" && set -C && "$qe/bin/pw.x" -in pw.in >pw.out 2>pw.err)
done
.venv/bin/python -m "$m" collect "$d" "$d/forces.json"
```

`collect` 只支持单次 QE 7.5 低详细度 SCF 标准输出，按[几何与自旋摘要](https://github.com/QEF/q-e/blob/qe-7.5/PW/src/summary.f90)、[电子收敛输出](https://github.com/QEF/q-e/blob/qe-7.5/PW/src/electrons.f90)及上述力输出核对。检查 Γ 点及权重、晶格、160 个坐标与元素、电子数、磁矩、精度、全部力行的序号与物种编号、合范数、结束标记。采用 Atomx 的常数换算，1 Ry/bohr 约为 25.7110 eV/Å，符号保持不变。日志格式与预期不符时，应先与原始输出核对，禁止放宽物理门槛。合成日志通过仍需真实求解日志复核。

### 仅核查初始化

在生成两组输入后按 [QE 的 nstep 约定](https://www.quantum-espresso.org/Doc/INPUT_PW.html)另建副本。本次单线程逐个执行，记录[初始化摘要和源指纹](ce_pw_init.json)。使用单进程，Open MPI 曾提示网络接口不可用。所有八次均完成初始化，未使用多进程通信。[审计](ce_pw_init.py)要求输入仅增加该行且正式求解解析器能核对日志头并在缺失能量处拒绝接收。初始化耗时包括进程启动。输出含时间戳，重放时按数值与输入身份对照，不能按整份日志字节比较。

```bash
set -eu
for geometry in original gfn2; do
  for name in efg_Ce efg_Y free_Ce free_Y; do
    path="$WORK/init/$geometry-$name"
    mkdir -p "$path/scratch"
    sed '1a\ nstep=0,' "$WORK/paired-$geometry/$name/pw.in" > "$path/dry.in"
    (cd "$path" && /usr/bin/time -f '%e %M' -o timing taskset -c 6 timeout 40 "$qe/bin/pw.x" -in dry.in >dry.out 2>dry.err)
  done
done
.venv/bin/python -m docs.branch_physics.ce_pw_init "$WORK" "$WORK/init" "$WORK/init.json"
```
