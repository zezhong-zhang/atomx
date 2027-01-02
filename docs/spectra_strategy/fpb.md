# FP-B 两个电荷转移块与吸收复用

[求解入口](../../scripts/fp_xas_atomx.py) · [独立组装对照](../../tests/test_fpb_inputs.py) · [热态与能损](thermal.md) · [FP-A 历史缓存](absorption.md)

## 同一输入生成吸收和散射

`mlft_blocks(name, model)` 返回 `(n_d, m, zeta_p, nsh, extra)`。其中 `m` 是 [MLFTSetup](../../src/atomx/embedding/charge_transfer_multiplet.py)，保存满芯层和单芯孔的参数、d 能级移位及组态权重。`zeta_p` 是芯层自旋轨道常数，单位 eV。`nsh` 沿用 `ras_states` 的约定，`True` 表示一层占据浴，多层时为层数。两个空间均保留至多两个配体空穴。

以下示例使用本地已归档的 NiO 投影和积分。输入目录由 `scripts.fp_xas_atomx.OUT` 指定，默认是 `output/fp_xas`。模型需要 `wannier/NiO.npz`、`atomic_integrals.json`、`kappa_ci_ions.json`、`kappa_pd_ci_ni2.json` 与 `nio_delta_from_J_ULR.json`。

```python
from scripts import fp_xas_atomx as fp

n_d, m, zeta_p, nsh, extra = fp.mlft_blocks("NiO", "FP-B-JU-ci")
si = fp.ai.ras_states(n_d, 6, 2, nsh)
sn = fp.ai.ras_states(n_d, 5, 2, nsh)
prepared = fp.ai.prepare_l23_blocks(
    si, sn, m.initial, m.final,
    n_ground=len(si) if len(si) <= 400 else 24,
    temperature_K=fp.TEMPERATURE_K, boltzmann_cut=fp.BOLTZMANN_CUT,
)
print(prepared.dims, extra["Delta_eV"], extra["n_d_cluster"])
```

对同一 `prepared` 调用 `l23_spectrum` 和 `rixs_map` 或 `rixs_lanczos` 即可共享电子态。只需要三遍标准吸收时，`mlft_spectrum(name, model)` 仍返回 `(res, cut)`，保留原有的 `res.extra`。空间、芯孔参考、双计数及能轴约定不变。J₂ 导出的输入仅用于 NiO，缺少物理输入时停止。

|字段|含义|
|---|---|
|`extra["Delta_eV"]`|由最终哈密顿量算出的组态平均电荷转移能|
|`extra["delta"]`|保留的文献参数。采用 J₂ 约束时该值与实际转移能可以不同|
|`extra["n_d_pbe"]` 与 `extra["n_d_cluster"]`|投影目标占据与当前簇给出的占据，分别记录|
|`run_model` 的 `kappa_dd`、`kappa_pd`|进入 d–d 和 p–d 多极相互作用的两个缩放系数。旧字段 `kappa` 在 FP-B 中保留兼容值 1，不能代表这两个系数|

## 复用边界

从 `d8e9348c` 之后本次修改起，`run_model` 为 FP-B 使用 `output/fp_xas/fp_b_cache/<spectrum_key>.npz`。与 FP-A 共用清单和内容校验，两个目录分开。清单覆盖模型、样品、离子、满芯层及单芯孔的全部块参数、浴层和配体空穴数、双计数、目标占据、移位、两类屏蔽、热截断、步数、展宽和源码依赖。矩阵摘要保留复相位、顺序、形状和类型。脚本本身参与哈希，故本次改动也会使旧版本 FP-A 键失效。

每次都会从物理输入重建 `MLFTSetup`。即使命中也要计算当前簇占据和组态权重。这两项是诊断输出，稀疏对角化的末位变化不会单独改变键。若反求占据导致 d 移位或最终矩阵发生任何变化，键随之改变。命中后仅复用未评分吸收曲线，继续用当前实测评分。发现清单、能轴或谱摘要损坏时重新计算并原子替换该键下的结果。源文件在准备期间变动会中止复用，在扫描期间变动会中止发布。修改程序后应重启 Python 进程。输入绑定从已解析投影和积分开始，上游电子结构仍需独立追溯。

历史 `atomx_FP-B*_*.npz` 继续保留。只有无键吸收文件时无法确认其计算条件。[交叉比较入口](../../scripts/fp_xas_crosscheck_all.py)、[变体比较](../../scripts/fp_xas_crosscheck_variants.py)和[九州样品对照](../../scripts/fp_xas_crosscheck_kyushu.py)仍按旧文件名读取，目前默认读取 FP-A 系列。[双位点入口](../../scripts/fp_xas_two_site.py)独立写入其模型文件。这些脚本没有自动迁移。

## 验证与限制

固定合成 d⁸ 的复非对角晶场和杂化，U_dd = 6.0 eV，U_pd = 7.8 eV，Δ = 4.5 eV，κ_dd = 0.82，κ_pd = 0.95。两块维数分别为 190 和 120。直接调用 `mlft_setup` 组装两块，与新入口的所有矩阵元逐一核对。基线和本次修改的同一合成样例均给出 L₃/L₂ 分界 −62.54 eV 和偶极强度和 0.72772628164169。该能轴只在簇的能量参考下有效。

|记录|SHA-256|
|---|---|
|基线与修改后能轴字节后接强度字节|`589003f56eac7f48706ebbeca551d6f4c147e9841aee46d895d0e3e33dfb60fd`|
|本次计算脚本|`a086489658cec32c9a9de05d4d01e02aa30d78451d4d95e6740218f2c179b869`|

测试还覆盖复杂化相位翻转、屏蔽与目标占据变化、第二浴层、过期清单、截断文件、源码变化、重评分及旧文件保留。该合成对照只检验输入与复用行为，未检验长浴链的收敛和实验精度。回归命令在仓库根目录运行。

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
.venv/bin/python -m pytest -q tests/test_fpb_inputs.py tests/test_fp_xas_cache.py \
  tests/test_thermal_rixs.py tests/test_rixs_lanczos.py
```
