# Fe XVII 纯 Dirac–Coulomb 同旋量径向复核

[八线历史对照](../spectra_atlas/fe_balance.md)使用各自的径向场，AtomX − FAC 为 +508 至 +762 meV。本轮在 AtomX `d8e9348c` 上固定 FAC 的场和旋量，检验一体及二体径向算符。**同输入下最大的单个积分差约 10⁻⁵ Ha。尚未比较角系数、CSF 矩阵或根，不能据此给八线偏差归因或设上限。**

后续[完整 CI 与占据场对照](fe_ci.md)已执行矩阵和根的比较。[原生取表时机](fe_native.md)表明本页核验的表在跃迁计算后取得，应另取 CI 求解时的缓存积分来复核原生根。

## 两步证据

1. 独立运行原 `sfac`，复用 [deck("dc")](../spectra_atlas/fe_balance.py)。Fe¹⁶⁺ 冻结 1s，L 壳单、双激发至 n≤4，只优化基态，关闭 ConfigEnergy、质量项、Breit、SE、VP。[存档](../spectra_atlas/fe_balance.json)中 15 条能级、14 条跃迁的原始行全部复现（忽略行尾空白）。这一步没有调用 AtomX 径向积分。
2. 本机静态库重跑同一输入，16 份 `WaveFuncTable` 与原程序逐字节相同。文本第 5、6 列 P、Q 只有七位有效数字，用于识别列与相位。实际积分用库内双精度数组，按 n 递增、κ 从 −n 到 n−1 跳过 0 排序。取 `wfun[i]` 与 `wfun[maxrp+i]` 至 ilast（含），之后补零。保留原始正负号，未插值、归一化或正交化。若改用独立轨道，必须按同 κ 的带符号重叠匹配，P 与 Q 同时变号并传递至矩阵，近简并子空间另验。

|量|项数|最大绝对差|对应项，AtomX / FAC（Ha）|
|---|---:|---:|---|
|同 κ 重叠与单位阵|30|1.520×10⁻⁷|2s 与 1s，无量纲|
|扣静质量的一体 h|30|1.042×10⁻⁵ Ha|1s 对角 −340.949639301 / −340.949649721|
|库仑 Rᵏ|3881|9.259×10⁻⁷ Ha|1s 四重 k=0，16.108851129 / 16.108850203|

FAC `faclib/structure.c:2081` 的一体项取 ResidualPotential 加对角轨道能。AtomX [网格 h](../../src/atomx/physics/csf/matrix.py)直接做对称化导数积分。FAC `faclib/radial.c:9366` 的 Slater(a,b,c,d,k,0) 与 [SLAG6](../../src/atomx/numerics/shooting/coulomb.py)都配对 (a,c)、(b,d)，密度 PP+QQ。k 为实际多极阶，按每对 j 三角条件、ℓ 和 k 偶宇称筛选，利用对内和对间交换去重。未见反号。例 R¹(2p₃/₂,3d₅/₂,3d₅/₂,3p₃/₂) 为 −0.394718477 / −0.394718495 Ha。五项预检与全表抽取中同一 FAC 非对角项 R⁰(1s,2p₃/₂,2s,2p₃/₂) 相差 1.74×10⁻⁹ Ha，未定位原因，不宣称逐位可复现。

**边界。** FAC 输出质量 55.85，Fermi RMS 3.7377 fm，a、c 分别为 9.89059×10⁻⁶、7.78595×10⁻⁵ a₀。本机 [nuclear_profile(26)](../../src/atomx/potentials/nuclear.py) 默认 RMS 3.93133 fm（A=65），不据此推断历史运行。此次直接传 FAC 的 rV = −Z(r) 和 dr/dρ。1500 点首点 3.84615×10⁻⁸ a₀，偏离 AtomX shooting 工作区要求的零起点。这是外部网格诊断，原点、尾端、常数和积分收敛仍需独立控制。下一步固定同一批 h、Rᵏ，先验基态 0⁺、空穴态 1⁻ 的组态块及根，再交换优化场。

<details>
<summary>复算命令与临时探针</summary>

FAC 1.1.5 本机源码基线 `35f9846c1d93d5b6eb3b47ce66038388aeb6b70c`，使用已有构建，未从头重编验证。SHA-256 如下。

```text
d364e867895460efb8924dbb80eccf6addae5d842c08002aff0fc58f3cc21deb  bin/sfac
b15cbe8420fc20b3f87412a0dc16f8370f95ac8c5e5fadebf024f504c0aaac6b  libfac.a
fe1af5c1689b008d58be4c4f506dfce9594000100407f9813890c267e7f83e08  sfac/sfac.c
c1a020c5b693cf9cadb74d71cc6052377c916c808cb0879104914e11fb793d3c  faclib/radial.c
8c8d2996221187b44c79a1c226f6a771464de45843af2e97834db24f88d7eb3a  run.sf
0bb6ead11e1f0003ddf72a6f6c4426a9f9a297df677b53138c2ae72356f28e7d  lib/raw
60f252b30b3b99a1a1c7c07da6e5c7126958c5103b5338f9d7df6d64c0912def  lib/values
```

在 AtomX 根目录的虚拟环境执行。下例单线程、4 GiB 地址空间，未作计时比较。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONPATH=src:. o=$(mktemp -d) f=/data/code/fac
mkdir "$o/lib"
ulimit -v 4194304
python - <<'PY'
from pathlib import Path
import os
from docs.spectra_atlas.fe_balance import deck
a = deck("dc") + "PrintNucleus(0,'nuc')\nGetPotential('pot')\n"
a += "".join(f"WaveFuncTable('w{n}_{k}',{n},{k})\n"
             for n in range(1,5) for k in range(-n,n) if k)
Path(os.environ["o"], "run.sf").write_text(a)
PY
(cd "$o" && "$f/bin/sfac" run.sf)
```

把以下两段分别存为 `$o/probe.c` 与 `$o/check.py`。

```c
#define main fac_driver
#include "sfac.c"
#undef main
static int allowed(int a,int b,int k) {
    int x=GetOrbitalSolved(a)->kappa,y=GetOrbitalSolved(b)->kappa;
    int l=abs(x)-(x<0),m=abs(y)-(y<0);
    return !((l+m+k)%2) && abs(abs(x)-abs(y))<=k && k<abs(x)+abs(y);
}
int main(int argc,char**argv) {
    if(fac_driver(argc,argv)) return 1;
    POTENTIAL *p=RadialPotential();
    int id[16], count=0, m=p->maxrp;
    FILE *f=fopen("raw","wb");
    fwrite(p->rad,8,m,f); fwrite(p->dr_drho,8,m,f); fwrite(p->Z,8,m,f);
    for(int n=1;n<=4;n++) for(int k=-n;k<n;k++) if(k){
        int a=id[count++]=OrbitalIndex(n,k,0.);
        ORBITAL *o=GetOrbitalSolved(a);
        for(int j=0;j<2;j++) for(int i=0;i<m;i++){
            double v=i<=o->ilast?o->wfun[j*m+i]:0;
            fwrite(&v,8,1,f);
        }
        for(int b=0;b<count;b++) if(GetOrbitalSolved(id[b])->kappa==k) {
            double h; ResidualPotential(&h,a,id[b]);
            printf("H %d %d %.17g\n",count-1,b,h+(a==id[b]?o->energy:0));
        }
    }
    fclose(f);
    for(int k=0;k<=6;k++)
    for(int a=0;a<16;a++) for(int c=a;c<16;c++) if(allowed(id[a],id[c],k))
    for(int b=a;b<16;b++) for(int d=(a==b?c:b);d<16;d++)
    if(allowed(id[b],id[d],k)){
        double s;
        if(Slater(&s,id[a],id[b],id[c],id[d],k,0)) return 2;
        printf("R %d %d %d %d %d %.17g\n",a,b,c,d,k,s);
    }
    return 0;
}
```

```python
from pathlib import Path
import json
import numpy as np
from atomx.physics.csf.matrix import GridCIWorkspace, _grid_h_one_body, slag6
from atomx.numerics.shooting.coulomb import _slater_integral_slag6 as rk
o = Path(__file__).resolve().parent
d = json.loads(Path('docs/spectra_atlas/fe_balance.json').read_text())['fac']['dc']
for f in ('lev','tr'):
    lines = {line.rstrip() for line in (o/f).read_text().splitlines()}
    print(f, len(d[f]['rows']), all(q.rstrip() in lines for q in d[f]['rows']))
r,j,z,*v = np.fromfile(o/'lib/raw',dtype='<f8').reshape(35,-1)
w = np.array(v).reshape(16,2,-1)
keys = [(n,k) for n in range(1,5) for k in range(-n,n) if k]
for i,(n,k) in enumerate(keys):
    t = f'w{n}_{k}'
    assert (o/t).read_bytes() == (o/'lib'/t).read_bytes()
    f = np.loadtxt(o/t)
    np.testing.assert_allclose(w[i,:,:len(f)].T, f[:,4:6],rtol=5.1e-7,atol=0)
def pair(a,b):
    return (w[a]*w[b]).sum(axis=0)
ws = GridCIWorkspace(r,j,-z)
err, sl = [], []
for line in (o/'lib/values').read_text().splitlines():
    q,*idx,b = line.split()
    ix = list(map(int,idx))
    b = float(b)
    if q == 'R':
        a,d,c,e,k = ix
        x = rk(pair(a,c),pair(d,e),k,r,j,len(r))
        sl.append((abs(x-b),ix,x,b))
    else:
        a,d = ix
        x = _grid_h_one_body(*w[a],*w[d],keys[a][1],ws)
        g = slag6(1.,pair(a,d)*j,len(r))[-1]
        err.append((abs(g-(a==d)),abs(x-b),ix,x,b))
print(len(sl),max(sl),sum(x*b<0 for _,ix,x,b in sl))
print(len(r),r[0],len(err),max(err),max(err,key=lambda x:x[1]))
```

```bash
(cd "$o/lib" && gcc -std=gnu17 -O3 -fPIC -I$f -I$f/faclib -I$f/sfac ../probe.c \
    $f/sfac/stoken.c -L$f -lfac -lmlapack -lmblas -fopenmp -pthread \
    -l:libgfortran.so.5 -lm -lquadmath -o probe && ./probe ../run.sf > values)
python "$o/check.py"
(cd "$o" && sha256sum run.sf lib/raw lib/values)
```

</details>
