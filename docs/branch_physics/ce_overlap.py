"""Overlap four independently audited CeO16 SCFs with fresh atomic GW.

The molecular SCF does not consume the radial GW snapshot. Start the inner
pair immediately. Admit the outer pair when gas workers exit. The attachment
projection in every child waits on a one-shot pipe and verifies the same
immutable radial input. Retain the scalar solver and its reduction order.
"""

from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from docs.branch_physics import (
    ce_df_live,
    ce_dispatch,
    ce_live,
    ce_mutual,
    ce_outer,
    ce_pack_run,
    ce_structure,
)
from docs.branch_physics import ce_transmit_sample as sample


def source():
    return {
        **ce_pack_run.source(),
        "docs/branch_physics/ce_overlap.py": ce_structure.sha(__file__),
    }


def layout(cpus):
    if len(cpus) != 12 or len(set(cpus)) != 12:
        raise ValueError("require twelve distinct CPUs")
    return [cpus[i : i + 2] for i in range(0, 8, 2)]


def point(i, folder, stream):
    src = sample.source()
    if not (
        len(src["affinity"]) == 2
        and i in (1, 2, 3, 4)
        and set(src["threads"].values()) == {"1"}
    ):
        raise ValueError(
            "registered displacement, two cores and serial kernels required"
        )
    version = source()
    load = [os.getloadavg()[0]]
    t, cpu = perf_counter(), sum(os.times()[:2])

    def ready():
        marker = stream.readline().strip()
        if len(marker) != 64 or marker != ce_structure.sha(folder / "radial.npz"):
            raise RuntimeError("missing or mismatched gas completion")

    if i > 2:
        ready()
    begin = perf_counter()
    shape, meta = ce_outer.structure("film")
    shape = sample.ce_ct_vib._shift(shape, sample.Q[i])
    g, ghost, _, host, ground = ce_mutual.solve(
        shape, "cc-pvdz", sample.BASIS, ce_outer.AUX, workers=2
    )
    stop = perf_counter()
    load.append(os.getloadavg()[0])
    free = ground["free"]
    if not (
        free["retained_gradient_Ha"] < 1e-10
        and free["dipole_residual"] < 1e-10
        and free["clamped"] == 0
        and host.mol.nelectron == 186
        and abs(host.e_tot - free["energy_Ha"]) < 1e-9
        and ground["gas"]["gradient_Ha"] < 1e-10
        and ground["ghost"]["gradient_Ha"] < 1e-10
    ):
        raise ArithmeticError("unconverged displaced state")
    if i <= 2:
        ready()
    after = perf_counter()
    atom, ion = ce_outer.restore(folder)
    d = SimpleNamespace(gas=g, ghost=ghost, free=host, host=host, ground=ground)
    row = ce_pack_run.project(d, i, atom, ion, meta, folder)[0]
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if not (peak < 11 * 2**20 and source() == version and src == sample.source()):
        raise RuntimeError("memory limit or source changed")
    row.update(
        source=src,
        producer="overlap",
        producer_sha256=version["docs/branch_physics/ce_overlap.py"],
        wall_excluding_gw_s=stop - begin + perf_counter() - after,
        seconds_before_scf=begin - t,
        through_scf_s=stop - t,
        child_wall_s=perf_counter() - t,
        cpu_s=sum(os.times()[:2]) - cpu,
        peak_KiB=peak,
        load=load + [os.getloadavg()[0]],
    )
    ce_structure.dump(folder / f"c16_{i}.json", row)


def child(cpus, i, folder, gas, start):
    """Spawn from the lightweight parent and release only on successful GW."""
    cmd = [
        "taskset",
        "-c",
        ",".join(map(str, cpus)),
        sys.executable,
        "-u",
        "-m",
        "docs.branch_physics.ce_overlap",
        "point",
        str(i),
        str(folder),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, text=True) as proc:
        try:
            gas.result()
        except BaseException:
            proc.communicate()
            raise
        marker = ce_structure.sha(folder / "radial.npz")
        proc.communicate(marker + "\n")
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, cmd)
    return perf_counter() - start


def run(db, folder):
    src = ce_live.source()
    cpus = src["affinity"]
    crews = layout(cpus)
    if set(src["threads"].values()) != {"1"} or any(folder.iterdir()):
        raise ValueError("serial kernels and a fresh output directory required")
    initial = source()
    before = ce_structure.sha(db)
    load = [os.getloadavg()[0]]
    start, cpu = perf_counter(), sum(os.times()[:4])

    def radial():
        ce_live.launch(cpus[:3], ce_outer, "prepare", db, folder)
        return perf_counter() - start

    with ThreadPoolExecutor(5) as pool:
        gas = pool.submit(radial)
        jobs = [
            pool.submit(child, crew, i, folder, gas, start)
            for i, crew in enumerate(crews, 1)
        ]
        with ce_dispatch.bind(cpus[4:]):
            optical = ce_live.central(
                start,
                folder,
                gas,
                share=True,
                engine=ce_df_live,
                release=lambda: ce_dispatch.bind(cpus[8:]),
            )
        load.append(os.getloadavg()[0])
        probes = [f.result() for f in jobs]
    _, mode = ce_live.ce_transmit_mode.derive(
        16, folder, 5, optical=optical, allow_affinity_change=True
    )
    d = optical["prediction"]["thermal"]
    position = ce_live.ce_light_run.score("film", optical["prediction"], db)
    film = ce_live.ce_transmit_run.score(d, mode, db)
    temp = ce_live.ce_thermal.predict(d, mode)
    ceramic = ce_live.ce_thermal.evaluate(temp, ce_live.ce_temperature.read(db))
    elapsed = perf_counter() - start
    cost = sum(os.times()[:4]) - cpu
    load.append(os.getloadavg()[0])
    if src != ce_live.source() or before != ce_structure.sha(db) or initial != source():
        raise RuntimeError("source or database changed")
    path = ce_outer.HERE / "ce_joint_light_film.json"
    old = json.loads(path.read_bytes())
    errors = {}
    for key, atol in (("increment", 1e-10), ("diagonal", 1e-10), ("tensors", 1e-9)):
        arr = optical.pop(key)
        np.testing.assert_allclose(arr, old[key], atol=atol, rtol=0, equal_nan=False)
        errors[key] = float(np.max(abs(arr - old[key])))
    return dict(
        source=src,
        resident_source=ce_df_live.source(),
        schedule=initial,
        shared_center=True,
        reference_error=errors,
        database_sha256=before,
        control_sha256=ce_structure.sha(path),
        wall_s=elapsed,
        cpu_s=cost,
        load=load,
        through_gas_s=gas.result(),
        through_probes_s=probes,
        peak_KiB=[
            resource.getrusage(k).ru_maxrss
            for k in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)
        ],
        optics=optical,
        position=position,
        mode=mode,
        film=film,
        ceramic=ceramic,
        thermal=temp,
    )


if __name__ == "__main__":
    if sys.argv[1] == "point":
        point(int(sys.argv[2]), Path(sys.argv[3]), sys.stdin)
    elif sys.argv[4:] == ["--resident"]:
        ce_structure.dump(sys.argv[3], run(Path(sys.argv[1]), Path(sys.argv[2])))
    else:
        raise SystemExit("DB NEW_FOLDER OUT --resident")
