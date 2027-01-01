"""One timed, fresh CeO16 film calculation, including displacement controls.

Three gas workers are retired before two disjoint two-core displacement
crews start. The eight-core center solves the constrained and free ground,
projects the fresh spinors, keeps the transformed factors in memory and
checks every shifted TDHF equation. By default the center is audited by a
second SCF. With --share the same stationary state also supplies q=0.
With --resident the shared center also supplies the packed factors for
a CUDA solve. Four CPU cores then move from the center to the outer
two probes. Separate runs provide the independent numerical audit.
Only predictions created in this invocation enter the experimental scores.
"""

from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import numpy as np

from docs.branch_physics import (
    ce_dispatch,
    ce_joint_light,
    ce_joint_light_frame,
    ce_joint_light_run,
    ce_light_run,
    ce_mutual,
    ce_mutual_panel,
    ce_outer,
    ce_shared,
    ce_shells,
    ce_structure,
    ce_thermal,
    ce_transmit,
    ce_transmit_mode,
    ce_transmit_multi,
    ce_transmit_run,
    ce_transmit_sample,
)
from scripts.experimental_sources import ce_temperature


def source():
    s = ce_joint_light_run.identity()
    sha = dict(s["frame"]["sha256"])
    sha.update(s["sha256"], **ce_transmit_sample.source()["sha256"])
    for f in [
        __file__,
        ce_dispatch.__file__,
        ce_shared.__file__,
        ce_thermal.__file__,
        ce_transmit.__file__,
        ce_transmit_multi.__file__,
        ce_transmit_mode.__file__,
        ce_transmit_run.__file__,
        ce_temperature.__file__,
        ce_temperature.FACTS,
        ce_transmit.HERE / "ce_transmit_yag.json",
        ce_transmit.HERE / "ce_transmit_phonons.json",
    ]:
        path = Path(f).resolve()
        sha[str(path.relative_to(ce_outer.ROOT))] = ce_structure.sha(path)
    return dict(s["frame"], sha256=sha)


def launch(cpus, module, *args):
    command = [
        "taskset",
        "-c",
        ",".join(map(str, cpus)),
        sys.executable,
        "-u",
        "-m",
        module.__name__,
    ]
    subprocess.run(command + list(map(str, args)), check=True)


def probes(cpus, ids, folder):
    for i in ids:
        launch(cpus, ce_transmit_sample, 16, i, folder, folder)


def central(start, folder, gas, *, share=False, engine=None, release=None):
    cpu, load = sum(os.times()[:2]), os.getloadavg()[0]
    shape, meta = ce_outer.structure("film")
    empty, ghost, clamped, host, ground = ce_mutual.solve(
        shape, "cc-pvdz", ce_mutual_panel.INNER, ce_outer.AUX, workers=8
    )
    if not (
        ground["free"]["retained_gradient_Ha"] < 1e-10
        and ground["free"]["clamped"] == 0
        and host.mol.nelectron == 186
        and ground["dipoles"] == 152
    ):
        raise ArithmeticError("wrong host or nonstationary reference")
    through_ground = perf_counter() - start
    gas.result()
    atom, ion = ce_outer.restore(folder)
    print("ground and GW", perf_counter() - start, flush=True)
    clamp, _ = ce_shells.optical(empty, clamped, ghost, atom)
    row, basis = ce_shells.optical(empty, host, ghost, atom)
    frame = dict(
        ground=ground,
        reference=ion["reference"],
        radial_sha=ce_structure.sha(folder / "radial.npz"),
        structure=meta,
    )
    diag, inc = atom[2], np.asarray(row["matrix_Ha"])
    if share:
        ce_shared.publish(host, basis, row, frame, diag, folder, start, cpu, load)
    # Publish before importing CUDA or allocating the optical frame.
    with release() if release is not None else nullcontext():
        transform = (
            ce_joint_light_frame.transform if engine is None else engine.transform
        )
        driven = ce_joint_light.driven if engine is None else engine.driven
        data, audit, error = transform(
            host, basis["host"], shape, len(os.sched_getaffinity(0))
        )
        frame.update(canonical=audit, bath_error_Ha=error)
        del basis, empty, ghost, clamped, host, atom
        through_transform = perf_counter() - start
        w = ce_light_run.frequencies(diag, inc, True)
        terms, checks = driven(data, w)
    prediction = ce_light_run.amplitudes(diag, inc, terms)
    np.testing.assert_allclose(
        prediction["bands_cm1"], row["bands"]["bands_cm1"][:2], atol=1e-7, rtol=0
    )
    np.testing.assert_allclose(
        prediction["f"]["bare"],
        row["bands"]["oscillator_strength"][:2],
        atol=1e-10,
        rtol=0,
    )
    return dict(
        frame=frame,
        diagonal=diag,
        increment=inc,
        tensors=terms,
        prediction=prediction,
        checks=checks,
        clamped=clamp["bands"],
        ion=ion,
        through_ground_s=through_ground,
        through_transform_s=through_transform,
        through_optics_s=perf_counter() - start,
    )


def run(db, folder, *, share=False, resident=False):
    engine = None
    if resident:
        if not share:
            raise ValueError("resident schedule requires the shared center")
        from docs.branch_physics import ce_df_live as engine
    extra = engine.source() if resident else None
    left, right = ce_shared.layout(share)
    src = source()
    cpus = src["affinity"]
    if (
        len(cpus) != 12
        or set(src["threads"].values()) != {"1"}
        or any(folder.iterdir())
    ):
        raise ValueError("use 12 CPUs, one BLAS thread and a new empty directory")
    before = ce_structure.sha(db)
    load = [os.getloadavg()[0]]
    start, cpu = perf_counter(), sum(os.times()[:4])

    def radial():
        launch(cpus[:3], ce_outer, "prepare", db, folder)
        return perf_counter() - start

    def sweep(gas, cpus, ids):
        gas.result()
        # Only spawn displacement children from a light supervisor. On
        # Linux a child can carry a pre-exec RSS high-water mark from
        # the caller's current resident set, including the TDHF tensors.
        subprocess.run(
            [
                "taskset",
                "-c",
                ",".join(map(str, cpus)),
                sys.executable,
                "-u",
                "-m",
                "docs.branch_physics.ce_live",
                "sweep",
                str(folder),
                *map(str, ids),
            ],
            check=True,
        )
        return perf_counter() - start

    with ThreadPoolExecutor(5 if resident else 3) as pool:
        gas = pool.submit(radial)
        pending = [
            pool.submit(sweep, gas, cpus[:2], left[:1] if resident else left),
            pool.submit(sweep, gas, cpus[2:4], right[:1] if resident else right),
        ]

        def release():
            pending.extend(
                [
                    pool.submit(sweep, gas, cpus[4:6], left[1:]),
                    pool.submit(sweep, gas, cpus[6:8], right[1:]),
                ]
            )
            return ce_dispatch.bind(cpus[8:])

        with ce_dispatch.bind(cpus[4:]):
            optical = central(
                start,
                folder,
                gas,
                share=share,
                engine=engine,
                release=release if resident else None,
            )
        load.append(os.getloadavg()[0])
        through_probes = [f.result() for f in pending]
    _, mode = ce_transmit_mode.derive(
        16, folder, 5, optical=optical, allow_affinity_change=True
    )
    d = optical["prediction"]["thermal"]
    position = ce_light_run.score("film", optical["prediction"], db)
    film = ce_transmit_run.score(d, mode, db)
    prediction = ce_thermal.predict(d, mode)
    score = ce_thermal.evaluate(prediction, ce_temperature.read(db))
    elapsed = perf_counter() - start
    cpu = sum(os.times()[:4]) - cpu
    load.append(os.getloadavg()[0])
    if (
        src != source()
        or before != ce_structure.sha(db)
        or (resident and extra != engine.source())
    ):
        raise RuntimeError("changed sources or database")
    # Large tensors stay local. Check all Cartesian signed components
    # against the independent serialized frame, outside the timed section.
    path = ce_outer.HERE / "ce_joint_light_film.json"
    old = json.loads(path.read_bytes())
    errors = {}
    for key, atol in [("increment", 1e-10), ("diagonal", 1e-10), ("tensors", 1e-9)]:
        result = optical.pop(key)
        np.testing.assert_allclose(result, old[key], rtol=0, atol=atol)
        errors[key] = float(np.max(abs(result - np.asarray(old[key]))))
    return dict(
        source=src,
        shared_center=share,
        resident_source=extra,
        reference_error=errors,
        database_sha256=before,
        control_sha256=ce_structure.sha(path),
        wall_s=elapsed,
        cpu_s=cpu,
        load=load,
        through_gas_s=gas.result(),
        through_probes_s=through_probes,
        peak_KiB=[
            resource.getrusage(r).ru_maxrss
            for r in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)
        ],
        optics=optical,
        position=position,
        mode=mode,
        film=film,
        ceramic=score,
        thermal=prediction,
    )


if __name__ == "__main__":
    if sys.argv[1] == "sweep":
        probes(
            sorted(os.sched_getaffinity(0)),
            [int(i) for i in sys.argv[3:]],
            Path(sys.argv[2]),
        )
    else:
        if sys.argv[4:] not in ([], ["--share"], ["--resident"]):
            raise SystemExit("expected DB FOLDER OUT [--share | --resident]")
        ce_structure.dump(
            sys.argv[3],
            run(
                Path(sys.argv[1]),
                Path(sys.argv[2]),
                share=bool(sys.argv[4:]),
                resident=sys.argv[4:] == ["--resident"],
            ),
        )
