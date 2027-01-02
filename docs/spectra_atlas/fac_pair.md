# Kα 双线在 FAC 中的独立计算

同一 [NIST SRD 128 Direct](https://physics.nist.gov/PhysRefData/XrayTrans/Html/experimental.html) 的 12 元素 24 条线，分别计算 [atomx 磁场响应](../nist_causal/hg_pair.md)、旧 C+B、FAC 和同表 Theory 的误差。Ne 合并峰不拆分。比较中性母体单 K 孔向 L₂、L₃ 空穴的绝对发射能。各软件用自己的原子模型，原子量、核半径、电子关联和辐射修正没有逐项对齐。全部实验早已公开。这项检验回答同一线位谁更接近实测，无法确定某个算符的误差。

## 先定计算协议

在 [FAC](https://github.com/flexible-atomic-code/fac) 1.1.5 的 sfac 新进程中分别建立 K、L 两个组，各含一个非相对论组态。Pd 为 [Kr]4d¹⁰，Yb 为 [Xe]4f¹⁴6s²。先以 ConfigEnergy(0) 分组优化均能，OptimizeRadial 使用 K 孔场，再以 ConfigEnergy(1) 修正共用轨道后的组态均能，按组求解。采用 SetBreit(-1,1)，其余修正使用本构建默认值。此处的 FAC 单组态配置不能代表多组态极限。输入不读实验表。

- 先跑 3200 点，再跑 4800 点，近原点对数步长缩为 2/3，远区每波长点数按 3/2 增加。主报细网格。两网格逐线差都须小于 0.01 eV。只检验这一项离散化。
- 固定 Z、电子数、主壳占据、开壳、宇称、2J 及谱线端点。每支以同一张能级表的 K 孔能量减 L 孔能量，两个 E1 记录再各自核对。能级表和跃迁表分别显示九位和七位有效数，最大打印舍入总量取 0.0051 eV。重复、漏线、身份不符都停止计分。
- [原样记录](fac_pair.json)含两档输入脚本的 SHA-256、二进制指纹、原生文本表和用时。[复验](fac_pair.py)从实测库按 ID 读数。sfac 二进制指纹为 d364e867895460efb8924dbb80eccf6addae5d842c08002aff0fc58f3cc21deb。其他构建应另存重算，脚本在存档后拒绝直接混用。

## 结果

FAC 逐线 MAE 为 2.09084 eV，最大偏差 4.72210 eV。Hg 的 KL₂、KL₃ 分别偏低 4.70601 和 4.72210 eV，两条同向偏低，劈裂却只偏低 0.01609 eV。网格最大漂移为 0.0072 eV。单核 CPU 6 串行完成全部 24 个新进程，含生成输入、分组径向优化、求解及输出读取共 137.86 s，子进程 CPU 137.81 s，单进程最高 RSS 1,269,400 KiB。此处两档径向网格、孔场和多体模型与 atomx 不同，不能用时间之比作加速倍数。

在仓库根目录指定 FAC 可执行文件和一个不存在的输出目录。仅复核文本表时只需最后一行。

```bash
export PYTHONPATH=src:. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 6 .venv/bin/python -m docs.spectra_atlas.fac_pair "$sfac" "$out"
.venv/bin/python -m pytest -q tests/test_fac_pair.py
```
