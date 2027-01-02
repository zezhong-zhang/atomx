# FP-A 吸收的输入身份和旧缓存复核

[计算脚本](../../scripts/fp_xas_atomx.py) · [缓存测试](../../tests/test_fp_xas_cache.py) · [共享态](thermal.md) · [NiO 固定输入](nio_inputs.json) · [双谱对照](check_thermal.py)

## NiO 旧文件只能作历史记录

2027-01-02 核对四份存档输入的 SHA-256，在临时目录复制这四份文件和旧谱，固定 FP-Aci+Jex 的 d⁸ 投影、交换场 6J₂、κ = 0.8228、300 K、L₃/L₂ 全宽 0.30/0.60 eV。旧文件仅按样品及模型命名，缺少能确认生成条件的输入指纹。在相同 2504 点能轴上，新旧未展宽到仪器分辨率的吸收最大绝对差为 0.011724831413。不能据此确定哪一项旧输入或实现造成差异。

加 0.2 eV 高斯仪器全宽，按 [NiO 脚本](check_thermal.py) 在相对主峰 14–21 eV 窗内选两个最强峰。

|曲线|L₂ 双峰间距 / eV|高能支与低能支强度比|
|---|---:|---:|
|[历史报告](../FP_XAS_L23_zh.md)对应的无键存档|1.24|1.270644|
|本次重新计算|1.26|1.260290|

新谱与 `check_thermal.pipeline(True)` 逐点最大绝对差为零。两者使用同一底层求解器。重读新缓存并调用原 PEY 评分，Pearson r 为 0.9491，归一化 RMS 为 0.0581。间距、强度比仍未过实验门限。此次没有采集新实验，也未重跑 Wannier 投影和自由离子轨道。

## 可复用边界

- 三遍吸收分别找起点、找谷值、应用分段展宽。用同一 `PreparedL23`，保留独立入口原先的选根约定。初态维数不超过 400 时考虑全谱，其他情形取 24 根。测试覆盖热占据 45 根的稠密反例。
- `run_model` 为本脚本的 FP-A 系列重建两个块的参数，按材料、离子、d 电子数、晶场矩阵、全部块参数、κ、ζ、温度、热截断、步数与展宽生成清单。数组记录类型、形状和数值字节哈希。清单包括三遍扫描脚本、局域簇、角代数、位运算、`ed_dmft` 等实际模块的源文件 SHA-256 及 Python、NumPy、SciPy、Numba 版本。变更源码后应从新进程运行。计算期间检测到源文件变化会中止写入。
- 新路径为 `output/fp_xas/fp_a_cache/<spectrum_key>.npz`。只在清单与键匹配、曲线有限且等长、能轴严格递增、谱及元数据摘要正确时复用。缺失或损坏即重新计算并原子替换该键下的文件。每次重新读取实验评分。已有 `atomx_FP-A*_*.npz` 保留原样。
- 这个键从已解析的投影和积分开始，不能证明上游文件的原始来源。此后 [FP-B 主入口](fpb.md)也已迁移，并在 [NiO 复算](ligand.md)中重验 FP-A。下表与缓存键仍为前一版本。直接读取旧文件的其他脚本和独立实现的 FP-Ady、FP-AciU 尚未迁移。

## 复现

在仓库根目录以项目 Python 运行。单元测试使用合成缺损存档和公开的已解析参数，不需要访问实测。历史分数另需本地四份输入、无键谱和 BL-11 原始数据，使用同一临时目录副本作为 `scripts.fp_xas_atomx.OUT`，执行两次 `run_model("FP-Aci+Jex", "NiO")`。

```bash
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
.venv/bin/python -m pytest -q tests/test_fp_xas_cache.py tests/test_thermal_rixs.py
```

本次对照使用 Python 3.10.21、NumPy 2.2.6、SciPy 1.15.3 和 Numba 0.65.0。保留下表作本次计算标识，后续源码变化会更新键。

|项目|SHA-256|
|---|---|
|旧 NPZ 文件|`541fae46aee24f41f425961a74e9929c2d3037b27bc9bbf4ae4a8999061d1a04`|
|新谱能轴和强度，按双谱脚本 numeric 计算|`5eee30e5179c120a13a5ac46f1081e5a37ad0e4beff54288b61e3936cfea9a7a`|
|新计算的 spectrum_key|`04b465e44bc63a6b2e228363e378f006516eb04e7d609dcc5b4edfa7f18887cb`|
|fp_xas_atomx.py|`e1023c230642907f71e56f564facdd49206dc595d6c2c58dbcde87c28d1f54e1`|
|charge_transfer_multiplet.py|`27643199cdc2879299f0ed26d99284c575773e53e64edbae9325edc6bf928b3a`|
|ed_dmft.py|`785f6eceb3e16ab351d4616a519e2bf1f9be9439c970dd706248cf8cbcdd7db7`|
