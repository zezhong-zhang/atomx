# 分子 1s，完全解收缩后还差多少

[原 14 线](../spectra_tier2/xps/README.md)与[新增 16 线](../non_xas/xps.md)是两个固定组。用 [Golze 等表 S1](https://doi.org/10.1021/acs.jpclett.9b03423.s001) 的实测值与 [Jana 和 Herbert 表 S2](https://doi.org/10.1063/5.0134459) 逐行核对。补齐原 14 条的全解收缩 def2-TZVP SCAN ΔSCF 参照，文献 MAE 0.14357 eV，原 PBE0 0.11593 eV，各 7 条更近。已见实验和 N₂ 预试验，只作回顾性复核。无位移、经验修正、舍弃位点或再选基组。

## 同位点假设与结果

检验新增组 [UKS](../non_xas/uks.md) 的系统偏高能否由未释放的收缩解释。每个网格从原始坐标求 9 个中性基态、全部 23 个原子位点的独立 β 孔。初态 RKS，在中性 1s 占据空间以 S 度量投影定域，末态 UKS 最大重叠跟踪。按总能差合并等价位点。冻结有限高斯核、sf-X2C-1e、SCAN、原子坐标与总能和梯度门。只改为所有原子和角动量全解收缩，同网格 3 复核基组效应，网格 4 作主检验。文献 Q-Chem 采用不同网格、等价位点制备和相对论处理。相同的是分子、位点、实验、泛函、基组和绝对结合能口径。

|16 条线，单位 eV|逐线 MAE|分子等权 MAE|最大绝对差|四对线差 MAE|
|---|---:|---:|---:|---:|
|仅非氢 s 释放，UKS 3|0.32892|0.33248|0.82060|0.33528|
|全释放，UKS 3|0.12352|0.10004|0.38463|0.29865|
|全释放，UKS 4|0.12255|0.09872|0.39633|0.30416|
|文献全释放 SCAN，TZVP|0.11750|0.10167|0.51000|0.31250|

初态、各孔态和等价性均过原数值门，但两格间有 13/16 条变化超过 0.01 eV，二甲醚 C 1s 为 0.02348 eV。两档各 9/23 个 KS 行列式的 S² 偏离 0.75 超过 0.05。主档有 8/16 条优于上表文献。同一实现不能同时优于[四列 SCAN](../non_xas/scan.md)的全部四项。保留 PBE0 基线，新增计算只作研究对照。

## 时间和复核入口

Ryzen 9 9950X3D，PySCF 2.14.0。对每个几何与基组，校验 AO、核、坐标和库仑算符后只读共享基态的八重对称积分。孔态密度、XC 和自洽迭代各算各的。每次启动新进程池，计时包含坐标读取、基态、全部孔态、残差复核和进程池关闭，不含主解释器启动、计分与写盘。文件系统缓存保留。五核并行网格 3 与 4 分别 200.15、311.87 秒，子进程 CPU 合计分别 870.11、1212.72 秒，父峰值加五倍最大子进程峰值分别约 9.74、10.24 GiB。两格改变工作量，不能相除报提速。

N₂ 单核 5，网格 3，基态与两个孔态，逐孔重建 A 与共享 B 的 ABBA 墙钟为 12.252、11.712、11.516、11.768 秒，两对 1.046 和 1.022 倍，记录负载最高 8.12。并行有其他任务，只有起止与任务返回时的负载样本，单对小差异无统计保证。N₂ 峰值上界从约 489 降至 418 MiB。两端及旧氮对照均复核。十倍目标未达到。

[计算](xps_scf.py)只读原几何。[计分](xps_pair.py)通过分子与化学位点映射实验编号，重建每一条线，并保留[原状态与计时](xps_pair.json)。按[来源说明](../non_xas/scan.md)准备原件。下述命令使用 bash，d 为三份原件所在目录，out 为空目录。

```bash
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
for g in 3 4; do
  taskset -c 0-4 .venv/bin/python -m docs.spectra_atlas.xps_scf "$d/coordinates.txt" "$out/grid$g.json" --grid "$g"
done
for mode in a1 b1 b2 a2; do
  opts=()
  if [[ $mode == a* ]]; then opts+=(--separate); fi
  taskset -c 5 .venv/bin/python -m docs.spectra_atlas.xps_scf "$d/coordinates.txt" "$out/$mode.json" --nitrogen --grid 3 "${opts[@]}"
done
.venv/bin/python -m docs.spectra_atlas.xps_pair "$out" "$d/primary.pdf" "$d/scan.pdf" "$out/replay.json"
.venv/bin/python -m pytest -q tests/test_xps_pair.py
```
