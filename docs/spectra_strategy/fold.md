# 类氦光学响应的 P、Q 空间检验

这是 [全谱实施台账](IMPLEMENTATION.md) A5 的有限空间算例。2027-01-02 在 He 和 Ar XVII（Ar¹⁶⁺）上，用同一个实对称 Dirac–Coulomb 矩阵、关联基态和长度规范 E1 源比较三种求法。**对给定的有限模型，消去 Q 的自能、两端顶角及直接背景各计一次才能重建完整响应。** 结果不检验绝对线位或实验精度。真实 GW 核中的 Hartree、交换、环、δW/δG、顶角重复图与速度规范仍需另验。

## 算符与两种调用

沿用[双电子模型与角动量约定](../gw_dyson/atomic.md)。偶宇称基态与奇宇称激发共用正能投影和径向空间。令 H 为奇宇称 J=1 矩阵减去偶宇称基态能量，d 为作用于完整关联基态的实约化 E1 源。P 保留恰有一个参考 1s 的组态。Q 是同一正交基中的全部补空间。该矩阵已经含投影后的直接与交换作用，不追加单粒子 GW 位移、独立 BSE 核或材料屏蔽参数。

[光学接口](../../src/atomx/methods/pair_response.py) 复用[逐频下折叠](../../src/atomx/methods/pair_dyson.py)，用一次 Q 线性求解处理右端 $[H_{QP},d_Q]$。重复调用可先对角化 $H_{QQ}=U D U^T$，复用[带符号极点列](../../src/atomx/methods/dyson_spinor.py)。将 $V=[H_{PQ};d_Q^T]U$ 按行分块，得到

$$
V(z-D)^{-1}V^T =
\begin{pmatrix}\Sigma & u\\ u^T & b\end{pmatrix},\qquad
M=zI-H_{PP}-\Sigma,\quad v=d_P+u.
$$

两端取同一复频率处的解析转置。直接 Q 项 $b=d_Q^T(z-H_{QQ})^{-1}d_Q$ 包含与 P 完全不耦合的光学模式。两个时间顺序合成各向同性极化率

$$
F(z)=v^TM^{-1}v+b=d^T(z-H)^{-1}d,\qquad
\alpha(z)=-\frac{F(z)+F(-z^*)^*}{3}
=\sum_j\frac{f_j}{\omega_j^2-z^2},\qquad
f_j=\frac{2}{3}\omega_j|d^Tx_j|^2 .
$$

频率以 Ha 计，极化率以原子单位计。$\mathrm{Im}\,z\ge 0$，实轴求值须避开 H 与 Q 块的极点。上半平面 $-\mathrm{Im}\,F=\mathrm{Im}\,z\,\|(z-H)^{-1}d\|^2$。正实部时极化率的虚部非负。$\eta$ 是指定频率的虚部，不代表测得的线宽。

```python
from atomx.methods import pair_dyson
from atomx.methods.pair_response import PairResponse
from docs.nist_causal.gw import parent

model = pair_dyson.build(parent(2, 60), lmax=2, radial=7)
try:
    z = 0.826 + 0.017j
    direct = PairResponse(model)
    alpha_direct = direct.alpha(z)
    response = direct.prepare_response()
    M, vertex, background = response.fold(z)
    F = response.dipole_resolvent(z)
    alpha = response.alpha(z)
finally:
    model.reference.cache.release_shared_banks()
```

预处理保留全部 Q 极点、耦合列、P 块及源的只读数据，后续输入变化须重新构造。预处理按完整奇宇称维数 n 估计 $8(8n^2+16n)$ 字节，含临时矩阵和对角化工作区，默认上限 2 GiB，另计输入与进程开销。预处理后每次计算形成小矩阵的成本为 $O(P^2Q)$，再解 P 空间方程。仅需标量且完整矩阵很小时，全谱求和也应实测。

## 实算与可区分的反例

[输入生成器](../nist_causal/gw.py) 固定 Fermi 核，质量数 4 和 40，1s² Dirac–Fock，60 个 B-spline、阶数 11、箱半径 75 a₀。无 Breit、QED、反冲和开放连续态。$\ell\le2$，每个 κ 收缩到 7 个径向轨道，`residual_p=False`。0⁺ 有 140 个坐标，1⁻ 有 245 个，其中 P 为 14 个，Q 为 231 个。采用[原四根检验](../../tests/test_gw_dyson_pair.py)及[新复频率检验](../../tests/test_pair_fold_response.py)。下表中第二根按能量排序。

|量|He|Ar XVII|
|---|---:|---:|
|基态能量，Ha|−2.90139212|−314.24044590|
|第二根，Ha|0.77766565|115.48539335|
|第二根振子强度|0.27460943|0.75706501|
|完整振子强度和，含盒态|2.00230339|1.97473104|
|α(0)|1.38763925|0.00009140796|
|复频率 z，Ha|0.826+0.017i|115.5+0.1i|
|α(z)|0.65904208+2.57716719i|−0.00466444+0.03210453i|

用完整 H 的线性方程求 F，用全部本征对求 α，分别对照两条下折叠路径。在零频、第一根的一半、虚轴、表中 z、镜像点和第一根的 $(1.2+0.1i)$ 倍处，F 和 α 最大绝对差分别低于 $2.3\times10^{-14}$ 和 $8.6\times10^{-14}$。断言采用绝对 $10^{-11}$、相对 $10^{-10}$。令 $\eta$ 为第二根最近间距的 $10^{-5}$ 倍，用 $2\omega_2\eta\,\mathrm{Im}\,\alpha(\omega_2+i\eta)$ 提取振子强度。再以 $\xi=10^5\omega_{\max}$ 检验 $-\xi\,\mathrm{Im}\,F(i\xi)\to d^Td$ 和 $\xi^2\alpha(i\xi)\to\sum_jf_j$。三项相对偏差均小于 $3\times10^{-12}$，固定测试门限 $10^{-9}$。

在表中复频率故意改坏一项，记录 $|F_{\rm changed}-F_{\rm full}|$。这些误差只表示同一矩阵的恒等式被破坏。

|反例|He|Ar XVII|
|---|---:|---:|
|删去或重复一次直接 Q 项|0.0170501|1.499×10⁻⁸|
|单侧改用裸顶角|0.213353|2.620×10⁻⁵|
|左顶角改用共轭转置|0.00432683|3.164×10⁻⁸|
|重复一次自能|5.02090|0.0504937|

**保留的数值失败。** 取 $H_{PP}=2$、$H_{QQ}=3$、耦合 0.3、$d=(0.1,0.7)^T$。在 $z=3+10^{-12}i$，完整解的虚部为 $-7.12\times10^{-11}$，直接相加可得到错误的 $+1.22\times10^{-4}$。Q 极点附近两项各自发散，双精度相消可失去符号。对上半平面，若 $-\mathrm{Im}\,F$ 小于两项虚部绝对值之和的 $\sqrt{\epsilon_{64}}$ 倍，标量接口报错。这个判据只筛查严重相消，不是严格误差界。程序没有自动加宽、删除极点或改换求解器。

## 重放与计时

在仓库根目录激活项目虚拟环境，设置 `PYTHONPATH=src:.`，将 `OPENBLAS_NUM_THREADS`、`OMP_NUM_THREADS`、`MKL_NUM_THREADS`、`NUMBA_NUM_THREADS` 均设为 1。运行 `python -m pytest -q tests/test_pair_fold_response.py tests/test_gw_dyson_pair.py`。实测基线 `3fd7850b` 加本次代码，`pair_response.py` 的 SHA-256 为 `dcdcf402f0ad98e9010b1cd69ce35769c30d009eab8b64d46f325e70ebd2026b`。最初直接编辑 `pair_dyson.py` 触发历史来源校验失败。现已恢复原始字节并改用独立模块，历史档案与验收线均未改动。按 H、P 掩码、d 的 C 序字节连续计算 SHA-256，He 为 `d712de18ead5a6c9c372093ccb939f8399aeb1102d8fc249915a1154f94fb994`，Ar XVII 为 `44d011c474c8ef0b7f4d87fecf2e04067f20b915d2a046c21eec56c86721b52e`。

下表是 32 个复频率的两次墙钟毫秒数。A 逐频消去 Q，B 包括一次 Q 对角化和全部频率，C 包括完整 H 对角化及矢量化谱求和。顺序 ABCCBA。复用已构造的原子与双电子模型，Numba 编译缓存已热。He 和 Ar XVII 模型构建分别用时 899 和 425 ms，未纳入表内。AMD Ryzen 9 9950X3D、Python 3.10.21、NumPy 2.2.6、SciPy 1.15.3。进程峰值 310804 KiB，单次 CPU 与墙钟差小于 0.04 ms。**负载门未过。** 一分钟负载 13.12 超出预设上限 8。保留原始观测值供排查，不能用于受控性能结论。

|模型|A，ms|B，ms|C，ms|B 与 A 的最大 α 差|C 与 A 的最大 α 差|
|---|---:|---:|---:|---:|---:|
|He|85.28 / 82.57|6.96 / 7.57|4.00 / 3.82|5.23×10⁻¹⁴|2.53×10⁻¹³|
|Ar XVII|98.35 / 115.58|7.60 / 8.00|6.29 / 5.95|3.50×10⁻¹⁸|3.30×10⁻¹⁵|

C 只提供标量极化率。若需要逐频自能、有效顶角和背景，可使用 A 或 B。32 个复频率的数值一致性已核验，尚无整段加速或扩大空间后的性能结论。

```python
from time import perf_counter, process_time
from resource import getrusage, RUSAGE_SELF
from hashlib import sha256
from os import getloadavg
import numpy as np
from scipy.linalg import eigh
from atomx.methods import pair_dyson
from atomx.methods.pair_response import PairResponse
from docs.nist_causal.gw import parent

for Z, lo, hi, width in ((2, .72, .91, .017), (18, 110., 140., .1)):
    start = perf_counter()
    pair = pair_dyson.build(parent(Z, 60), lmax=2, radial=7)
    try:
        grid = np.linspace(lo, hi, 32) + width * 1j
        digest = sha256()
        for a in (pair.h, pair.primary, pair.source):
            digest.update(a.tobytes())
        print(Z, digest.hexdigest(), "build s", perf_counter() - start)
        for mode in "ABCCBA":
            t, cpu = perf_counter(), process_time()
            if mode == "C":
                w, u = eigh(pair.h)
                f = 2 / 3 * w * (pair.source @ u)**2
                alpha = np.sum(f[:, None] / (w[:, None]**2 - grid**2), axis=0)
            else:
                response = PairResponse(pair)
                if mode == "B":
                    response = response.prepare_response()
                alpha = np.array([response.alpha(z) for z in grid])
            wall = perf_counter() - t
            cost = process_time() - cpu
            if mode == "A":
                baseline = alpha
            print(mode, wall * 1000, cost * 1000, np.max(abs(alpha-baseline)),
                  getrusage(RUSAGE_SELF).ru_maxrss, getloadavg()[0])
            np.testing.assert_allclose(alpha, baseline, atol=1e-11, rtol=1e-10)
    finally:
        pair.reference.cache.release_shared_banks()
```
