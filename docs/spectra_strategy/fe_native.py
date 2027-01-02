"""Export native Fe XVII FAC 1.1.5 CI blocks on the fe_radial DC inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import NamedTuple

import numpy as np

from docs.spectra_atlas import fe_balance

DIMS = (238, 554)
RAW = "0bb6ead11e1f0003ddf72a6f6c4426a9f9a297df677b53138c2ae72356f28e7d"
BUILD = "46a122cae12e132e0bab031c85f402f5e2ea7f3ee7dcfba5a19ff540149af8c1"
ROOT_ATOL_HA = 1e-10


class Snapshot(NamedTuple):
    deck: str
    values: str
    values_post: str
    ci: str


SNAPSHOTS = {
    False: Snapshot(
        "8c8d2996221187b44c79a1c226f6a771464de45843af2e97834db24f88d7eb3a",
        "6edd059fee899b72e8a4b0a3c648c8d0c041a3a6c7a1f43c3b8d5a437c4e3a4e",
        "60f252b30b3b99a1a1c7c07da6e5c7126958c5103b5338f9d7df6d64c0912def",
        "ce0d96a6c4d4275490020ff4f9f7919ca13efb4e22c5ba6c9556110382136d31",
    ),
    True: Snapshot(
        "14a12778de58ff768df9ae194ff7cb7103478dac156e3d07c0c0563e0223d2c6",
        "60ce90a0d5a38b5af71eb4041e10306658ffe3116e1e7d01eb57a43a97a97480",
        "b449cc8ecfc9fbed3e429e0dcecf1870b05c1a0b710829ff36882c6620607986",
        "6c50baadf90f09c996f09c2335774e51d1386be97568e61814c80989abf07fff",
    ),
}

# GNU ld redirects only this probe's calls. FAC releases the CI workspaces
# immediately after SaveLevels. No installed files are changed.
PROBE = r"""#define main fac_main
#include "sfac.c"
#undef main

#define REQUIRE(x) do { if (!(x)) { fprintf(stderr,"failed: %s\n",#x); exit(2); } } while (0)

static int allowed(int a,int b,int k) {
    int x=GetOrbitalSolved(a)->kappa,y=GetOrbitalSolved(b)->kappa;
    int l=abs(x)-(x<0),m=abs(y)-(y<0);
    return !((l+m+k)%2) && abs(abs(x)-abs(y))<=k && k<abs(x)+abs(y);
}
static void radial(const char *name) {
    FILE *out = fopen(name, "w");
    REQUIRE(out);
    POTENTIAL *p = RadialPotential();
    REQUIRE(p);
    int id[16], count=0, m=p->maxrp;
    FILE *f = fopen("raw","wb");
    REQUIRE(f && m == 1500);
    fwrite(p->rad,8,m,f); fwrite(p->dr_drho,8,m,f); fwrite(p->Z,8,m,f);
    for(int n=1;n<=4;n++) for(int k=-n;k<n;k++) if(k){
        int a=id[count++]=OrbitalIndex(n,k,0.);
        REQUIRE(a >= 0);
        ORBITAL *o = GetOrbitalSolved(a);
        REQUIRE(o && o->wfun && o->ilast < m);
        for(int j=0;j<2;j++) for(int i=0;i<m;i++){
            double v=i<=o->ilast?o->wfun[j*m+i]:0;
            fwrite(&v,8,1,f);
        }
        for(int b=0;b<count;b++) if(GetOrbitalSolved(id[b])->kappa==k) {
            double h; ResidualPotential(&h,a,id[b]);
            fprintf(out,"H %d %d %.17g\n",count-1,b,h+(a==id[b]?o->energy:0));
        }
    }
    REQUIRE(!ferror(f) && !fclose(f));
    for(int k=0;k<=6;k++)
    for(int a=0;a<16;a++) for(int c=a;c<16;c++) if(allowed(id[a],id[c],k))
    for(int b=a;b<16;b++) for(int d=(a==b?c:b);d<16;d++)
    if(allowed(id[b],id[d],k)){
        double s;
        REQUIRE(!Slater(&s,id[a],id[b],id[c],id[d],k,0));
        fprintf(out,"R %d %d %d %d %d %.17g\n",a,b,c,d,k,s);
    }
    REQUIRE(!ferror(out) && !fclose(out));
}

static void dump(int pj, const char *filename) {
    // The diagonalizer works on a copy. Read the untouched packed upper triangle.
    HAMILTON *h = GetHamilton(pj);
    REQUIRE(h && h->pj == pj && h->dim > 0 && h->n_basis == h->dim && !h->hsp);
    FILE *out = fopen(filename, "wb");
    REQUIRE(out);
    REQUIRE(h->dim == (pj == 0 ? 238 : 554));
    size_t size = h->dim * (h->dim + 1) / 2;
    REQUIRE(fwrite(h->hamilton, sizeof(double), size, out) == size);
    for (int i = 0; i < h->dim; ++i) {
        STATE *s = ArrayGet(&GetSymmetry(pj)->states, h->basis[i]);
        REQUIRE(s && s->kgroup >= 0);
        CONFIG *cfg = GetConfig(s);
        REQUIRE(cfg && cfg->n_shells > 0 && cfg->n_shells <= 6);
        int row[4 + 6*7] = {h->basis[i], s->kgroup, s->kcfg, s->kstate};
        for (int j = 0; j < cfg->n_shells; ++j) {
            SHELL a = cfg->shells[j];
            SHELL_STATE b = cfg->csfs[s->kstate + j];
            int item[7] = {a.n, a.kappa, a.nq, b.shellJ, b.totalJ, b.nu, b.Nr};
            memcpy(row + 4 + j*7, item, sizeof(item));
        }
        REQUIRE(fwrite(row, sizeof(row), 1, out) == 1);
    }
    REQUIRE(!fclose(out));
}

TFILE *__real_OpenFile(char *, F_HEADER *);
TFILE *__wrap_OpenFile(char *name, F_HEADER *header) {
    if (!strcmp(name, "lev.b") && header->type == DB_EN) {
        dump(0, "block0");
        dump(5, "block1");
        radial("values");
    }
    return __real_OpenFile(name, header);
}

int main(int argc, char **argv) {
    REQUIRE(sizeof(double) == 8 && sizeof(int) == 4);
    REQUIRE(!fac_main(argc, argv));
    REQUIRE(!rename("raw", "raw_ci"));
    radial("values_post");
    if (argc == 2 && !strcmp(argv[1], "../control.sf")) {
        ReinitRadial(1);
        radial("values_clear");
    }
    F_HEADER header;
    EN_HEADER en;
    EN_RECORD row;
    int swap;
    TFILE *f = OpenFileRO("../ref/lev.b", &header, &swap);
    REQUIRE(f && header.type == DB_EN && header.nblocks == 1 && header.atom == 26);
    REQUIRE(ReadENHeader(f, &en, swap) > 0 && en.nele == 10 && en.nlevels == 5627);
    FILE *out = fopen("levels", "w");
    REQUIRE(out);
    for (int i = 0; i < en.nlevels; ++i) {
        REQUIRE(ReadENRecord(f, &row, swap) > 0 && row.ilev == i);
        fprintf(out, "%d %d %d %.17g\n", i, row.p < 0, row.j, row.energy);
    }
    FCLOSE(f);
    return fclose(out);
}
"""


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check(path: Path, expected: str) -> None:
    if _sha(path.read_bytes()) != expected:
        raise ValueError(f"FAC digest mismatch: {path}")


def _build_id(fac: Path) -> str:
    files = [
        "bin/sfac",
        "sfac/sfac.c",
        "sfac/stoken.c",
        "faclib/radial.c",
        "faclib/structure.c",
        "faclib/dbase.c",
        "faclib/config.c",
        "libfac.a",
        "libmblas.a",
        "libmlapack.a",
    ]
    files.extend(
        sorted(
            str(f.relative_to(fac))
            for d in ("", "sfac", "faclib")
            for f in (fac / d).glob("*.h")
        )
    )
    return _sha(
        "".join(f"{p} {_sha((fac / p).read_bytes())}\n" for p in files).encode()
    )


def deck(*, disable_yk: bool = False) -> str:
    text = fe_balance.deck("dc")
    if disable_yk:
        text = text.replace("Structure(", "LimitArray(0,0)\nStructure(")
    text += "PrintNucleus(0,'nuc')\nGetPotential('pot')\n"
    text += "".join(
        f"WaveFuncTable('w{n}_{k}',{n},{k})\n"
        for n in range(1, 5)
        for k in range(-n, n)
        if k
    )
    if _sha(text.encode()) != SNAPSHOTS[disable_yk].deck:
        raise ValueError("FAC DC deck drift")
    return text


def _unpack(data: bytes, n: int):
    size = n * (n + 1) // 2
    if len(data) != size * 8 + n * 46 * 4:
        raise ValueError("FAC block length")
    h = np.empty((n, n), dtype="<f8")
    i, j = np.tril_indices(n)
    h[i, j] = h[j, i] = np.frombuffer(data, "<f8", size)
    rows = np.frombuffer(data, "<i4", offset=8 * size).reshape(n, 46)
    return h, rows[:, :4], rows[:, 4:].reshape(n, 6, 7)


def _check_basis(ids, shells, j):
    if not np.array_equal(ids[:, 0], np.arange(len(ids))) or np.any(ids < 0):
        raise ValueError("FAC basis order")
    if len(np.unique(shells, axis=0)) != len(ids):
        raise ValueError("duplicate CSF")
    for row in shells:
        occupied = row[row[:, 0] != 0]
        if (
            np.any(row[len(occupied) :])
            or occupied[:, 2].sum() != 10
            or tuple(occupied[-1, :3]) != (1, -1, 2)
            or len(np.unique(occupied[:, :2], axis=0)) != len(occupied)
        ):
            raise ValueError("FAC CSF occupation")
        coupled = parity = 0
        for n, k, q, s, t, nu, nr in reversed(occupied):
            cap = 2 * abs(k)
            if not (1 <= n <= 4 and -n <= k < n and 1 <= q <= cap):
                raise ValueError("FAC subshell")
            # L holes and virtual particles each <=2. No repeated terms.
            pairs = min(q, cap - q)
            if pairs == 0:
                valid = s == nu == 0
            elif pairs == 1:
                valid = s == cap - 1 and nu == 1
            else:
                valid = (
                    pairs == 2
                    and s in range(0, 2 * cap - 3, 4)
                    and nu == (2 if s else 0)
                )
            if (
                not valid
                or nr != 0
                or t not in range(abs(coupled - s), coupled + s + 1, 2)
            ):
                raise ValueError("FAC CSF coupling")
            coupled = t
            parity += q * (abs(k) - int(k < 0))
        if coupled != 2 * j or parity % 2 != j:
            raise ValueError("FAC CSF symmetry")


def _root_error(h, roots):
    if not np.isfinite(h).all() or not np.array_equal(h, h.T):
        raise ValueError("bad FAC matrix")
    if (
        roots.shape != (len(h),)
        or not np.isfinite(roots).all()
        or np.any(np.diff(roots) < 0)
    ):
        raise ValueError("bad FAC root list")
    error = float(np.max(np.abs(np.linalg.eigvalsh(h) - roots)))
    if not error <= ROOT_ATOL_HA:
        raise ValueError(f"FAC absolute spectrum differs by {error} Ha")
    return error


def _validate(data, disable_yk):
    keys = ("H", "ids", "shells", "roots")
    if set(data) != {f"{k}{j}" for k in keys for j in (0, 1)}:
        raise ValueError("FAC keys")
    errors = []
    for j, n in enumerate(DIMS):
        h, ids, shells, roots = [data[f"{k}{j}"] for k in keys]
        if (
            h.shape != (n, n)
            or ids.shape != (n, 4)
            or shells.shape != (n, 6, 7)
            or h.dtype != "<f8"
            or roots.dtype != "<f8"
            or ids.dtype != "<i4"
            or shells.dtype != "<i4"
        ):
            raise ValueError("FAC dimensions or dtype")
        _check_basis(ids, shells, j)
        errors.append(_root_error(h, roots))
    fingerprint = _sha(b"".join(data[key].tobytes() for key in sorted(data)))
    if fingerprint != SNAPSHOTS[disable_yk].ci:
        raise ValueError("FAC signed matrix, basis or reference identity")
    return errors


def load(path: Path, *, disable_yk: bool = False) -> dict[str, np.ndarray]:
    """Validate ordered basis, signed blocks and absolute binary SFAC roots."""
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    _validate(data, disable_yk)
    return data


def _collect(folder: Path):
    levels = np.loadtxt(folder / "levels")
    if levels.shape != (5627, 4) or not np.array_equal(levels[:, 0], np.arange(5627)):
        raise ValueError("native FAC level count or sequence")
    data = {}
    for j, n in enumerate(DIMS):
        h, ids, shells = _unpack((folder / f"block{j}").read_bytes(), n)
        data[f"H{j}"], data[f"ids{j}"], data[f"shells{j}"] = h, ids, shells
        data[f"roots{j}"] = levels[(levels[:, 1] == j) & (levels[:, 2] == 2 * j), 3]
    return data


def export(
    fac: Path, out: Path, *, disable_yk: bool = False, check_reset: bool = False
) -> dict:
    """Run an independent sfac, then a local library probe in a fresh directory."""
    fac, out = fac.resolve(), out.resolve()
    if _build_id(fac) != BUILD:
        raise ValueError("unexpected FAC build")
    text = deck(disable_yk=disable_yk)
    out.mkdir(parents=True, exist_ok=False)
    ref, lib = out / "ref", out / "lib"
    ref.mkdir()
    lib.mkdir()
    (out / "run.sf").write_text(text)
    (out / "probe.c").write_text(PROBE)
    env = dict(
        os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"
    )
    subprocess.run([fac / "bin/sfac", "../run.sf"], cwd=ref, check=True, env=env)
    subprocess.run(
        [
            "gcc",
            "-std=gnu17",
            "-O3",
            "-fPIC",
            f"-I{fac}",
            f"-I{fac}/faclib",
            f"-I{fac}/sfac",
            "../probe.c",
            fac / "sfac/stoken.c",
            "-Wl,--wrap=OpenFile",
            fac / "libfac.a",
            fac / "libmlapack.a",
            fac / "libmblas.a",
            "-fopenmp",
            "-pthread",
            "-l:libgfortran.so.5",
            "-lm",
            "-lquadmath",
            "-o",
            "probe",
        ],
        cwd=lib,
        check=True,
        env=env,
    )
    subprocess.run(["./probe", "../run.sf"], cwd=lib, check=True, env=env)
    waves = list(ref.glob("w*"))
    if len(waves) != 16 or any(
        p.read_bytes() != (lib / p.name).read_bytes() for p in waves
    ):
        raise ValueError("FAC wave table mismatch")
    snapshot = SNAPSHOTS[disable_yk]
    for name in ("raw_ci", "raw"):
        _check(lib / name, RAW)
    _check(lib / "values", snapshot.values)
    _check(lib / "values_post", snapshot.values_post)
    data = _collect(lib)
    errors = _validate(data, disable_yk)
    if check_reset:
        control = out / "control"
        control.mkdir()
        (out / "control.sf").write_text(
            "".join(
                line
                for line in text.splitlines(True)
                if not line.startswith(("TRTable(", "PrintTable('tr.b'"))
            )
        )
        subprocess.run(
            ["../lib/probe", "../control.sf"], cwd=control, check=True, env=env
        )
        _validate(_collect(control), disable_yk)
        for name in ("raw_ci", "raw"):
            _check(control / name, RAW)
        _check(control / "values", snapshot.values)
        _check(control / "values_post", snapshot.values)
        _check(control / "values_clear", snapshot.values_post)
    np.savez(out / "ci.npz", **data)
    return dict(
        disable_yk=disable_yk,
        check_reset=check_reset,
        dimensions=DIMS,
        max_absolute_errors_Ha=errors,
        build=BUILD,
        raw=RAW,
        **snapshot._asdict(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fac", type=Path, required=True, help="local FAC build root")
    parser.add_argument("--out", type=Path, required=True, help="new local directory")
    parser.add_argument("--disable-yk", action="store_true")
    parser.add_argument(
        "--check-reset", action="store_true", help="omit TRTable, then reset explicitly"
    )
    print(json.dumps(export(**vars(parser.parse_args())), indent=2))
