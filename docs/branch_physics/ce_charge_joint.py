"""Independent 186-electron vertical check of periodic GFN2 geometries."""

import json
import os
import resource
import sys
from pathlib import Path
from time import perf_counter

from docs.branch_physics import (
    ce_chargeforce_optics as co,
)
from docs.branch_physics import (
    ce_light_run,
    ce_mutual,
    ce_mutual_panel,
    ce_outer,
    ce_shells,
    ce_structure,
)


def source():
    s = ce_mutual_panel.source()
    s["sha256"].update(co.source()["sha256"])
    for f in (__file__, ce_light_run.__file__):
        p = Path(f).resolve()
        s["sha256"][str(p.relative_to(ce_outer.ROOT))] = ce_structure.sha(p)
    return s


def run(cell, folder, db):
    s = source()
    if not (
        cell["method"] == "GFN2-xTB"
        and len(s["affinity"]) == 2
        and set(s["threads"].values()) == {"1"}
    ):
        raise ValueError(
            "periodic GFN2 positions and two single-threaded cores required"
        )
    t, cpu, load = perf_counter(), os.times(), os.getloadavg()[0]
    geom = co.embedding(cell)
    atom, ion = ce_outer.restore(folder)
    g, gh, c, h, a = ce_mutual.solve(
        geom.shape, "cc-pvdz", ce_mutual_panel.INNER, ce_outer.AUX, workers=2
    )
    if not (
        a["free"]["retained_gradient_Ha"] < 1e-10
        and a["ghost"]["gradient_Ha"] < 1e-10
        and a["free"]["clamped"] == 0
        and a["dipoles"] == 152
        and h.mol.nelectron == 186
    ):
        raise ArithmeticError("different or unconverged quantum region")
    z = {}
    for tag, host in [("clamped", c), ("free", h)]:
        row, basis = ce_shells.optical(g, host, gh, atom)
        co.opt.ce_strain.polarized(atom, host.mol, row, basis["host"], None)
        if not (
            row["replay"]["bands_cm1"] < 1e-7
            and row["replay"]["oscillator_strength"] < 1e-10
        ):
            raise ArithmeticError("unmatched length operator")
        z[tag] = row
    target = {"efg": "paterek", "free": "film"}[cell["key"]]
    match = co.ce_precision.score(
        z["free"]["bands"]["bands_cm1"], *ce_outer.studies(db, ion)
    )[target]
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if source() != s or peak >= 11 * 2**20:
        raise ValueError("changed dependencies or memory cap")
    return dict(
        source=s,
        geometry=geom.info,
        sample=target,
        ground=a,
        match=match,
        database_sha256=ce_structure.sha(db),
        radial_sha=ce_structure.sha(folder / "radial.npz"),
        reference=ion["reference"],
        wall_after_gas_s=perf_counter() - t,
        cpu_after_gas_s=sum(os.times()[:4]) - sum(cpu[:4]),
        peak_KiB=peak,
        load=[load, os.getloadavg()[0]],
        **z,
    )


if __name__ == "__main__":
    cellpath, folder, db, out = map(Path, sys.argv[1:])
    fingerprint = ce_structure.sha(cellpath)
    result = run(json.loads(cellpath.read_bytes()), folder, db)
    if fingerprint != ce_structure.sha(cellpath):
        raise RuntimeError("changed geometry")
    print(result["match"], flush=True)
    ce_structure.dump(out, dict(result, cell_sha256=fingerprint))
