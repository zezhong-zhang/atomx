"""Independent unprojected PySCF AO checks and same-frame optical replay.

No experimental observation enters a solve. The film control rebuilds
the stationary state using a previously generated gas parent. This
additional J/K audit is outside the timed four production runs.
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from docs.branch_physics import (
    ce_df_live,
    ce_df_solve,
    ce_joint_light_frame,
    ce_joint_light_run,
    ce_light,
    ce_light_frame,
    ce_light_run,
    ce_modes,
    ce_mutual,
    ce_mutual_panel,
    ce_outer,
    ce_shells,
    ce_structure,
)


def ao_check(dfobj, o, v, c, data, axis, w, z, m, p, external, terms):
    """PySCF contracts the actual unsymmetric AO transition density, hermi=0."""
    x, y = z + m, z - m
    dm = v @ x.T @ o.T + o @ y @ v.T
    j, k = dfobj.get_jk(dm, hermi=0)
    potential = 2 * j - k
    gaps = data["gaps"]
    f = data["fo"].reshape(len(p), -1)
    drive = data["dipole"][axis] - (p @ f).reshape(gaps.shape)
    u = np.tile(ce_modes._AXES[axis], len(p) // 3)
    a = data["hessian"]
    pole = w**2 / ce_light.inverse_mass(float(data["cell"]))
    residual = np.array(
        [
            np.linalg.norm((gaps - w) * x + drive + (v.T @ potential @ o).T),
            np.linalg.norm((gaps + w) * y + drive + o.T @ potential @ v),
            np.linalg.norm(a @ p - pole * p - 4 * (f @ z.ravel()) + u),
            np.linalg.norm(a @ external - pole * external + u),
        ]
    )
    difference = np.max(
        abs(np.stack([c.T @ (2 * j) @ c, -c.T @ k @ c]) - terms[2:4]), axis=(1, 2)
    )
    if not (residual.max() < 1e-8 and difference.max() < 1e-9):
        raise ArithmeticError(f"AO response mismatch {residual}, {difference}")
    return dict(residual=residual.tolist(), active_error=difference.tolist())


def source():
    s = ce_joint_light_run.identity()
    s["resident"] = ce_df_live.source()
    s["ao_sha256"] = ce_structure.sha(__file__)
    return s


def compare(key, data, w, ref, db, observer=None):
    start = perf_counter()
    terms, report = ce_df_solve.driven(data, w, observer=observer)
    delta = np.max(abs(terms - ref["tensors"]), axis=(0, 2, 3, 4))
    if not delta.max() < 1e-9:
        raise ArithmeticError(f"signed tensor drift {delta}")
    predicted = ce_light_run.amplitudes(data["diag"], data["increment"], terms)
    for k in ("dynamic_gram", "dynamic_axes", "bands_cm1"):
        np.testing.assert_allclose(
            predicted[k],
            ref["prediction"][k],
            rtol=0,
            atol=1e-7 if k == "bands_cm1" else 1e-10,
        )
    score = ce_light_run.score(key, predicted, db)
    for name in ("relative", "observed_cm1", "error_cm1"):
        np.testing.assert_allclose(
            score[name], ref["experiment"][name], rtol=0, atol=1e-8
        )
    return dict(
        checks=report,
        signed_error=delta.tolist(),
        bands_cm1=predicted["bands_cm1"],
        dynamic_f=predicted["f"]["dynamic"],
        experiment=score,
        response_and_score_s=perf_counter() - start,
    )


def run(key, db, folder):
    from pyscf.df import df_jk

    start = perf_counter()
    src = source()
    load = [os.getloadavg()[0]]
    origin = ce_structure.sha(db)
    path = ce_outer.HERE / f"ce_joint_light_{key}.json"
    ref = json.loads(path.read_bytes())
    parent = ref["frame"]
    workers = len(src["frame"]["affinity"])
    if not (1 < workers <= 8 and set(src["frame"]["threads"].values()) == {"1"}):
        raise ValueError("use two to eight CPUs and one thread per kernel")
    for name, digest in {**parent["source"]["sha256"], **ref["sha256"]}.items():
        if ce_structure.sha(ce_outer.ROOT / name) != digest:
            raise ValueError("changed reference source " + name)
    result = dict(
        key=key,
        source=src,
        database_sha256=origin,
        reference_sha256=ce_structure.sha(path),
        pyscf_jk_sha256=ce_structure.sha(df_jk.__file__),
    )
    roots = []

    def observe(trial, terms):
        roots.extend((trial, terms))

    if key == "film":
        shape, meta = ce_outer.structure(key)
        atom, ion = ce_outer.restore(folder)
        if not (
            meta == parent["structure"]
            and ion["reference"] == parent["reference"]
            and ce_structure.sha(folder / "radial.npz") == parent["radial_sha"]
        ):
            raise ValueError("different radial parent or specimen")
        gas, ghost, clamp, host, ground = ce_mutual.solve(
            shape, "cc-pvdz", ce_mutual_panel.INNER, ce_outer.AUX, workers=workers
        )
        for k in ("geometry_sha256", "basis_sha256", "nao", "naux", "dipoles"):
            if ground[k] != parent["ground"][k]:
                raise ValueError("unmatched electronic basis or geometry")
        for k in ("gas", "ghost", "clamped", "free"):
            if (
                not abs(ground[k]["energy_Ha"] - parent["ground"][k]["energy_Ha"])
                < 1e-8
            ):
                raise ArithmeticError("unmatched stationary reference")
        row, basis = ce_shells.optical(gas, host, ghost, atom)
        c = basis["host"]
        o, v, *_ = ce_joint_light_frame.canonical(host, c)
        data, audit, bath_error = ce_df_live.transform(host, c, shape, workers)
        data.update(diag=atom[2], increment=np.asarray(row["matrix_Ha"]))
        result.update(
            ground=ground, df=data["df"], canonical=audit, bath_error_Ha=bath_error
        )
    elif key in ("paterek", "film_aug"):
        frame = folder / (key + ".npz")
        if ce_light_frame.digest(frame) != parent["frame_sha"]:
            raise ValueError("unmatched archived stationary frame")
        with np.load(frame) as f:
            data = dict(f)
        result.update(frame_sha=parent["frame_sha"])
    else:
        raise ValueError("unregistered case")
    for k, name in (("diag", "diagonal"), ("increment", "increment")):
        np.testing.assert_allclose(data[k], ref[name], rtol=0, atol=1e-10)
    w = ce_light_run.frequencies(data["diag"], data["increment"], True)
    result.update(compare(key, data, w, ref, db, observe if key == "film" else None))
    load.append(os.getloadavg()[0])
    if key == "film":
        for name in ("oo", "ov", "vv"):
            del data[name]
        trial, terms = roots

        def independent(task):
            axis, i = task
            full, p, q = trial[axis]
            return ao_check(
                host.with_df,
                o,
                v,
                c,
                data,
                axis,
                w[i],
                *full[:, i],
                p[i],
                q[i],
                terms[i, :, axis],
            )

        begin = perf_counter()
        checks = [[] for _ in trial]
        tasks = [(axis, i) for i in range(len(w)) for axis in range(3)]
        with ThreadPoolExecutor(workers) as pool:
            for (axis, i), check in zip(
                tasks, pool.map(independent, tasks), strict=True
            ):
                checks[axis].append(check)
                print("AO", axis, i, check, perf_counter() - begin, flush=True)
        result.update(ao=checks, ao_s=perf_counter() - begin)
    if src != source() or origin != ce_structure.sha(db):
        raise ValueError("changed input or source")
    return dict(result, wall_s=perf_counter() - start, load=load + [os.getloadavg()[0]])


if __name__ == "__main__":
    key, db, folder, out = sys.argv[1:]
    ce_structure.dump(out, run(key, Path(db), Path(folder)))
