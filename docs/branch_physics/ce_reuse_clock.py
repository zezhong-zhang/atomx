"""Match exact AO fields, signed observables and full timing endpoints."""

from __future__ import annotations

import json
import os
import resource
import sys
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from docs.branch_physics import (
    ce_bath,
    ce_live,
    ce_pack_clock,
    ce_share_clock,
)
from docs.branch_physics import (
    ce_overlap_clock as previous,
)
from docs.branch_physics import (
    ce_reuse as reuse,
)

HERE = reuse.ce_outer.HERE
sha = reuse.sha


def full_fields(folder):
    """Recompute all 456 packed AO field rows per geometry in PySCF."""
    from pyscf.gto import moleintor

    src = reuse.source()
    if len(os.sched_getaffinity(0)) != 1 or set(
        ce_live.source()["threads"].values()
    ) != {"1"}:
        raise ValueError("serial field control required")
    t, cpu = perf_counter(), process_time()
    load = [os.getloadavg()[0]]
    cache = folder / "independent.npz"
    result = []
    for i, q in enumerate(reuse.sample.Q):
        shape = reuse.sample.ce_ct_vib._shift(reuse.ce_outer.structure("film")[0], q)
        outer = reuse.ce_mutual.ce_aimp.centers(shape, 8)
        mol = reuse.ce_mutual._molecule(
            shape, outer, reuse.sample.BASIS, "cc-pvdz", False
        )
        points = ce_bath._centers(*shape[:3], np.vstack((shape[3][:8], outer)), 0.75)
        if (mol.nao, len(points)) != (541, 152):
            raise ValueError("incomplete orbital or dipole space")
        start = perf_counter()
        full = ce_bath._fields(mol, points)
        full_s = perf_counter() - start
        digest = reuse.digest(full)
        start = perf_counter()
        if i == 0:
            sig = reuse.export(mol, points, full, cache)
        trial, identity, cols = reuse.rebuild(mol, points, cache)
        partial_s = perf_counter() - start
        if not (
            identity == sig
            and np.array_equal(full, trial)
            and reuse.digest(trial) == digest
        ):
            raise ArithmeticError("different full Cartesian field")
        result.append(
            dict(
                q_bohr=q,
                field=digest,
                columns=cols,
                signature=sig,
                full_s=full_s,
                partial_s=partial_s,
                components=full.size,
                coords=reuse.digest(mol.atom_coords()),
            )
        )
        del full, trial
        load.append(os.getloadavg()[0])
        print(i, full_s, partial_s, digest, flush=True)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if peak >= 4 * 2**20 or src != reuse.source():
        raise RuntimeError("field oracle resource or source change")
    return dict(
        sha256=sha(__file__),
        source=src,
        integrals_sha256=sha(moleintor.__file__),
        affinity=sorted(os.sched_getaffinity(0)),
        load=load,
        peak_KiB=peak,
        wall_s=perf_counter() - t,
        cpu_s=process_time() - cpu,
        rows=result,
    )


def verify_reuse(profile, reference):
    for name in ("static", "bath"):
        tag = profile[name]
        if not (
            len(tag["fingerprint"]) == len(tag["key"]) == 64
            and 0 < tag["build_s"] < np.inf
            and 0 < tag["read_s"] < np.inf
        ):
            raise ValueError("missing central field")
    full = reference["rows"]
    if [x["q_bohr"] for x in full] != list(reuse.sample.Q):
        raise ValueError("different geometry order")
    observed = [profile["center"], *profile["probes"]]
    for i, (a, b) in enumerate(zip(observed, full, strict=True)):
        if not (
            a["field"] == b["field"]
            and a["signature"] == b["signature"] == full[0]["signature"]
            and a["columns"] == b["columns"] == 15051
            and b["components"] == 456 * 146611
            and 0 < a["grid_s"] < np.inf
            and (not i or a["source"] == reuse.source())
        ):
            raise ValueError("different PySCF field or shell layout")


def combine(folder):
    from pyscf.gto import moleintor

    fields = json.loads((folder / "fields.json").read_bytes())
    control = HERE / "ce_overlap.json"
    prior = json.loads(control.read_bytes())
    if not (
        fields["source"] == reuse.source()
        and fields["sha256"] == sha(__file__)
        and fields["integrals_sha256"] == sha(moleintor.__file__)
        and prior["sha256"] == sha(previous.__file__)
        and prior["audit_sha256"] == previous.audit_sources()
    ):
        raise ValueError("changed field oracle or AO checker")
    paths = [folder / "clock" / f"{i}.json" for i in range(4)]
    rows = [json.loads(p.read_bytes()) for p in paths]
    a = rows[0]
    if not (
        a["source"] == json.loads(json.dumps(ce_live.source()))
        and a["control_sha256"] == sha(HERE / "ce_joint_light_film.json")
        and a["database_sha256"] == prior["database_sha256"]
    ):
        raise ValueError("source, database or process layout mismatch")
    arms = []
    for row, path, b in zip(rows, paths, (False, True, True, False), strict=True):
        stats = previous.schedule(row, False)
        if b:
            if row["reuse_source"] != reuse.source():
                raise ValueError("changed reuse code")
            verify_reuse(row["reuse"], fields)
        elif "reuse" in row:
            raise ValueError("unexpected reference arm")
        arm = ce_pack_clock.audit(path, paths[0], row, a, False)
        arm.update(
            shared=b,
            reuse=row.get("reuse"),
            transform_s=row["optics"]["through_transform_s"],
            worker_peaks_KiB=stats["worker_peaks_KiB"],
        )
        # The older AO action is valid only for the identical signed solution,
        # DF bytes, field, geometry, canonical frame and software.
        ao = previous.check_oracle(prior["oracle"], row)
        if not (
            ao == prior["ao_residual"]
            and arm["frame_sha256"] == prior["arms"][0]["frame_sha256"]
        ):
            raise ArithmeticError("cannot transfer archived full-space check")
        arms.append(arm)
    report = ce_share_clock.ratio(arms)
    report["raw_absolute_ok"] = not any(r["raw_failures"] for r in arms)
    report["tenfold"] &= report["raw_absolute_ok"]
    return dict(
        sha256=sha(__file__),
        source=a["source"],
        resident_source=a["resident_source"],
        reuse_source=reuse.source(),
        archive_sha256=sha(control),
        database_sha256=a["database_sha256"],
        control_sha256=a["control_sha256"],
        ao_residual=ao,
        fields=fields,
        ion_lines=a["optics"]["ion"]["lines"],
        position=a["position"],
        **report,
    )


if __name__ == "__main__":
    mode, folder, path = sys.argv[1:]
    reuse.ce_structure.dump(
        path, {"fields": full_fields, "combine": combine}[mode](Path(folder))
    )
