# Si 光学在第二份实测表上的检验

[全谱图](README.md) · [原算例及物理范围](../non_xas/optics.md) · [复算程序](si_pair.py) · [评分和原始计算输出](si_pair.json)

**相同 12³ 网格的 ε₂ 排序对取样敏感。** 按 Jellison 原表 186 点等权，atomx 的 R 为 0.29831，exciting 为 0.28488。两份实验共用 38 个波长时，两表的 R 都是 atomx 更低，MAE 都是 exciting 更低。没有通过双细网格联合判据。

## 实验与协议

[G. E. Jellison Jr.，Optical Materials 1，41–47 (1992)](https://doi.org/10.1016/0925-3467(92)90015-F) 用双通道偏振调制椭偏法测量室温硅。使用 [refractiveindex.info 的 Jellison 条目](https://refractiveindex.info/?shelf=main&book=Si&page=Jellison)，室温、〈100〉、n 型、0.2–0.3 Ω·cm。该表与原 Aspnes–Studna 的〈111〉样品分开。模型为理想立方硅，未显式模拟掺杂、表面或晶向差别。论文摘要提及误差传播，CC0 转录未附逐点不确定度，故没有按误差加权。

[原字节](si_pair.yml)来自[数据库的 CC0 转录文件](https://raw.githubusercontent.com/polyanskiy/refractiveindex.info-database/main/database/data/main/Si/nk/Jellison.yml)，DATA 中 tabulated nk 三列依次为真空波长 μm、折射率和消光系数。SHA-256 分别覆盖转录文件和按原行序的三列小端 float64 字节。见 [report.observation](si_pair.json)。两列光学常数与推得的两个介电分量共用扫描编号 `si-jellison-1992-100`，合计一份独立文献样品。此次为已归档预测的外部复核。未修改默认数据库，不重复统计重采样或派生通道。

在评分前沿用[原实验的网格协议](../non_xas/mesh.py)。原表 0.234–0.840 μm 的每一行等权，能量为 1.2398419843320026 eV·μm 除以波长，覆盖 1.4760–5.2985 eV。实验由 ε = (n + i k)² 求得。只沿能量轴线性插值两套理论到实验点，不外推、不平移、不归一化。R 是残差平方和与实验平方和之比，MAE 是逐点绝对误差均值，两项均越低越好。另存 Pearson r。

atomx 使用 ABACUS 冻结输入、100 Ry、32 带、裸动量迹平均和 0.01 Ha 展宽的因果双极点 IPA。exciting 使用原 LDA_PW 的 33 分量。两码使用相同的 k 网格大小、频率轴、实验与评分窗口。赝势、全电子基组与算符近似仍有区别。两边都未为本次实验重算 SCF。

|网格|方法|ε₁ R|ε₁ MAE|ε₂ R|ε₂ MAE|ε₂ r|
|---|---|---:|---:|---:|---:|---:|
|4³|atomx + ABACUS|1.58007|23.323|2.48302|22.395|0.3663|
|4³|exciting|1.35126|21.696|1.92535|20.430|0.3156|
|8³|atomx + ABACUS|0.37857|10.879|0.53040|10.939|0.6184|
|8³|exciting|0.38914|10.662|0.48839|10.237|0.5666|
|12³|atomx + ABACUS|0.20270|8.035|0.29831|7.706|0.7899|
|12³|exciting|0.22431|7.622|0.28488|7.413|0.7609|

8³ 与 12³ 上，atomx 的 ε₁ R 均较小，ε₁ MAE 与 ε₂ 两项误差均较大。两码的这四个指标从 8³ 到 12³ 均未达到各自相对变化小于 5% 的要求。振子矩阵元与角向采样仍需分别检验，不能把差异归给单一理论项。

## 附加控制

看到上述全表排序后才追加此项。取 [Aspnes–Studna](https://doi.org/10.1103/PhysRevB.27.985) 表在 Jellison 范围内的全部 38 个原波长，0.2384–0.8266 μm。保留 Aspnes 原值，Jellison 则按波长先分别线性插值 n 与 k，再算 ε。两码预测均未改变。以下为 12³ 的 ε₂。

|实验与采样|atomx R|exciting R|atomx MAE|exciting MAE|
|---|---:|---:|---:|---:|
|Aspnes 原 46 点|0.20789|0.21153|6.341|6.147|
|Aspnes 共同 38 点|0.21427|0.21756|7.558|7.222|
|Jellison 共同 38 点|0.22146|0.22705|7.573|7.388|
|Jellison 原 186 点|0.29831|0.28488|7.706|7.413|

仅在 Jellison 表内改用共同采样即可使 R 排序反转。这里同时改变采样密度、窗口和插值，三者影响未单独区分。8³ 时在共同 38 点两表的 ε₂ R 都是 exciting 更小。附加控制仅作敏感性分析。

## 离线重放

[结果文件](si_pair.json)的 spectra 保存三个原始 EPSILON_33.OUT 计算文本。逐个核对[原始清单](../non_xas/mesh.json)的 SHA-256、400 点频率轴和投影到旧 46 点实验的结果。用 [4³ 输入](../non_xas/si.npz)和 [8³、12³ 输入](../non_xas/mesh.npz)重算 atomx 的 896、3248、8064 个跃迁，保留原双极点直接求和与正负频率校验。report.runs 是主评分，report.common 是附加控制。单次 CPU 20 离线复核含 Python 启动和输出，用时 0.37 s，CPU 0.36 s，峰值 RSS 342060 KiB。未包括两码基态、波函数导出或 exciting 求解。

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m docs.spectra_atlas.si_pair
.venv/bin/python -m pytest -q tests/test_si_pair.py
```

若有原始计算目录，另用 `--export ROOT --archive NEW.json` 读取 ex4、ex8、ex12 子目录并写入新文件。任一波形、网格、输入或样品身份变化即停止。
