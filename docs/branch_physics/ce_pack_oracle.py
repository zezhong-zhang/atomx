"""Rebuild PySCF's own complete integral matrices for the joint stencil.

Neither geometry sharing nor D2 sectors are used for this comparison. The
two mean fields per point and the 45 unsymmetric first-order transition
densities come from exactly one batched run. No new spectrum is scored here.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import resource
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from docs.branch_physics import (
    ce_df_control,
    ce_mutual,
    ce_outer,
    ce_pack,
    ce_pack_run,
    ce_structure,
)
from docs.branch_physics import (
    ce_transmit_sample as ts,
)


def matches(measured):
    """The first ABBA preceded a lint-only comment on the joined closure."""
    actual = ce_pack_run.source()
    if measured == actual:
        return True
    path = Path(ce_pack_run.__file__)
    old = path.read_bytes().replace(b"  # noqa: F821", b"", 1)
    actual[str(path.relative_to(ce_outer.ROOT))] = hashlib.sha256(old).hexdigest()
    return measured == actual


def jk(d, payload, index, pool):
    """PySCF rebuilds and whitens all AO pairs in its original shell order."""
    obj = d.host.with_df
    # PySCF's cap uses the process RSS. All five separate factors fit
    # concurrently. Do not allow the first one to force siblings to disk.
    obj.max_memory = 48000
    obj.build()
    if not isinstance(obj._cderi, np.ndarray):
        raise MemoryError("in-memory control required")

    overlap = d.host.get_ovlp()

    def check(name):
        dm, j, k = payload[f"{name}_{index}"]
        ne = 186 if name == "free" else 26
        if not (
            abs(np.sum(dm * overlap) - ne) < 1e-9
            and np.linalg.norm(dm @ overlap @ dm - 2 * dm) < 1e-8
        ):
            raise ValueError("inconsistent AO density")
        j0, k0 = obj.get_jk(dm, hermi=1)
        error = [float(np.max(abs(a - b))) for a, b in ((j, j0), (k, k0))]
        if not np.max(error) < 1e-9:
            raise ArithmeticError(f"JK discrepancy {index} {error}")
        return name, error

    return dict(pool.map(check, ("free", "ghost")))


def driven(center, payload, c, workers):
    from pyscf import lib

    from docs.branch_physics import ce_modes

    mol = center.host.mol
    env = ce_mutual._bath(mol, center.shape, center.outer)
    o, v = payload["o"], payload["v"]
    z = np.column_stack([o, v])
    if not np.linalg.norm(z.T @ center.host.get_ovlp() @ z - np.eye(mol.nao)) < 1e-9:
        raise ArithmeticError("wrong canonical metric")
    if not (
        np.max(abs(2 * o @ o.T - payload["free_0"][0])) < 1e-9
        and np.linalg.norm(o.T @ center.host.get_ovlp() @ c) < 1e-8
    ):
        raise ArithmeticError("wrong occupied or attachment projector")
    with mol.with_common_orig(mol.atom_coord(0)):
        mu = -mol.intor_symmetric("int1e_r", comp=3)
    drive = (ce_modes._AXES @ mu.reshape(3, -1)).reshape(mu.shape)
    fields = np.empty((len(env.a), o.shape[1], v.shape[1]))
    for i in range(0, len(fields), 8):
        fields[i : i + 8] = o.T @ lib.unpack_tril(env.field[i : i + 8]) @ v
    data = dict(
        gaps=payload["gaps"],
        dipole=o.T @ drive @ v,
        hessian=env.a,
        fo=fields,
        cell=center.shape[0],
    )
    w, terms = payload["w"], payload["terms"]
    roots = [
        tuple(payload[f"{k}_{axis}"] for k in ("xy", "p", "q")) for axis in range(3)
    ]

    def point(pair):
        axis, i = pair
        xy, p, q = roots[axis]
        return ce_df_control.ao_check(
            center.host.with_df,
            o,
            v,
            c,
            data,
            axis,
            w[i],
            *xy[:, i],
            p[i],
            q[i],
            terms[i, :, axis],
        )

    rows = [[] for _ in range(3)]
    start = perf_counter()
    tasks = [(axis, i) for i in range(15) for axis in range(3)]
    with ThreadPoolExecutor(workers) as pool:
        for (axis, i), r in zip(tasks, pool.map(point, tasks), strict=True):
            rows[axis].append(r)
            print(
                "checked",
                axis,
                i,
                max(r["residual"]),
                perf_counter() - start,
                flush=True,
            )
    return rows


def run(path):
    from pyscf.df import df_jk

    workers = len(os.sched_getaffinity(0))
    src = ce_pack_run.ce_live.source()
    before = ce_structure.sha(__file__)
    if not (workers <= 12 and set(src["threads"].values()) == {"1"}):
        raise ValueError("use one BLAS thread, at most 12 CPUs")
    parent = json.loads(path.read_bytes())
    folder = path.with_suffix("")
    snapshot = folder / "oracle.npz"
    if not (
        ce_structure.sha(snapshot) == parent["oracle_sha256"]
        and matches(parent["resident_source"])
        and src["sha256"] == parent["source"]["sha256"]
    ):
        raise ValueError("changed integral or optical source")
    t = perf_counter()
    shape, _ = ce_outer.structure("film")
    times = []
    errors = {}
    ref = ce_outer.HERE / "ce_joint_light_film.json"
    if ce_structure.sha(ref) != parent["control_sha256"]:
        raise ValueError("different optical control")
    with np.load(snapshot) as payload:
        np.testing.assert_allclose(
            payload["terms"],
            json.loads(ref.read_bytes())["tensors"],
            rtol=0,
            atol=1e-9,
            equal_nan=False,
        )
        np.testing.assert_array_equal(
            payload["w"], parent["optics"]["checks"]["omega_Ha"]
        )

        def rebuild(index):

            d = ce_pack.systems(ts.ce_ct_vib._shift(shape, ts.Q[index]))
            pt = parent["mode"]["points"][index]
            frame = folder / f"c16_{index}.npz"
            if (
                ce_structure.sha(frame) != pt["frame_sha256"]
                or pt["q_bohr"] != ts.Q[index]
            ):
                raise ValueError("unmatched point")
            result = jk(d, payload, index, pool)
            return result, d if index == 0 else None, perf_counter() - t

        with (
            ThreadPoolExecutor(max(1, workers - 4)) as pool,
            ThreadPoolExecutor(min(5, workers)) as build,
        ):
            jobs = [build.submit(rebuild, i) for i in range(5)]
            for index, job in enumerate(jobs):
                result, center, dt = job.result()
                if index == 0:
                    d = center
                errors[str(index)] = result
                times.append(dt)
                print("PySCF", index, result, dt, flush=True)
        gc.collect()
        frame = folder / "c16_0.npz"
        with np.load(frame) as f:
            w = ce_pack_run.ce_live.ce_light_run.frequencies(
                f["diag"], f["matrix"], True
            )
            np.testing.assert_allclose(
                payload["w"], w, atol=1e-12, rtol=0, equal_nan=False
            )
            rows = driven(d, payload, f["c"], workers)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if peak >= 48 * 2**20:
        raise MemoryError("oracle over 48 GiB")
    if ce_structure.sha(__file__) != before or not matches(parent["resident_source"]):
        raise ValueError("verification source changed")
    return dict(
        sha256=before,
        control_sha256=ce_structure.sha(ce_df_control.__file__),
        pyscf_sha256=ce_structure.sha(df_jk.__file__),
        parent_sha256=ce_structure.sha(path),
        payload_sha256=parent["oracle_sha256"],
        ground=errors,
        through_s=times,
        ao=rows,
        wall_s=perf_counter() - t,
        affinity=src["affinity"],
        peak_KiB=peak,
    )


if __name__ == "__main__":
    ce_structure.dump(sys.argv[2], run(Path(sys.argv[1])))
