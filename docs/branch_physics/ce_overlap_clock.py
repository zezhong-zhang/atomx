"""Gate the dependency experiment on the original signed observables and PySCF."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from docs.branch_physics import (
    ce_df_clock,
    ce_df_control,
    ce_df_live,
    ce_live,
    ce_outer,
    ce_overlap,
    ce_pack_clock,
    ce_share_clock,
    ce_structure,
)

sha = ce_structure.sha


def audit_sources():
    return {
        m.__name__: sha(m.__file__)
        for m in (ce_pack_clock, ce_share_clock, ce_df_clock, ce_df_control)
    }


def check_oracle(oracle, row):
    """Match the independent AO J/K application to the actual central solution."""
    from pyscf.df import df_jk

    optics = row["optics"]
    frame = optics["frame"]
    checks = optics["checks"]
    src = oracle["source"]
    expected = json.loads(json.dumps(ce_df_control.source()))
    cpus = src["frame"]["affinity"]
    expected["frame"]["affinity"] = cpus
    if not (
        src == expected
        and len(cpus) == len(set(cpus)) == 8
        and oracle["key"] == "film"
        and oracle["database_sha256"] == row["database_sha256"]
        and oracle["reference_sha256"] == row["control_sha256"]
        and src["resident"] == row["resident_source"]
        and oracle["pyscf_jk_sha256"] == sha(df_jk.__file__)
        and oracle["experiment"] == row["position"]
        and oracle["canonical"] == frame["canonical"]
        and oracle["dynamic_f"] == optics["prediction"]["f"]["dynamic"]
        and oracle["bands_cm1"] == optics["prediction"]["bands_cm1"]
        and oracle["checks"]["axes"] == checks["axes"]
        and len(oracle["signed_error"]) == 5
        and all(0 <= err < 1e-9 for err in oracle["signed_error"])
        and 0 < oracle["checks"]["peak_reserved_bytes"] < 34 * 2**30
        and 0 < oracle["ao_s"] <= oracle["wall_s"] < math.inf
        and oracle["ground"]["free"]["retained_gradient_Ha"] < 1e-10
        and oracle["ground"]["free"]["dipole_residual"] < 1e-10
    ):
        raise ValueError("unmatched AO control")
    for k in ("sha256", "basis_id", "packed_bytes"):
        if oracle["df"][k] != checks["df"][k]:
            raise ValueError("unmatched DF tensor")
    for k in ("geometry_sha256", "basis_sha256", "nao", "naux", "dipoles"):
        if oracle["ground"][k] != frame["ground"][k]:
            raise ValueError("unmatched AO space")
    for k in ("gas", "ghost", "clamped", "free"):
        delta = oracle["ground"][k]["energy_Ha"] - frame["ground"][k]["energy_Ha"]
        if not abs(delta) < 1e-10:
            raise ArithmeticError("unmatched stationary solution")
    ce_df_clock.check_grid(oracle["checks"], checks)
    return ce_df_clock.residual(oracle["ao"], ao=True)


def schedule(row, overlap):
    cpus = row["source"]["affinity"]
    center, *points = row["mode"]["points"]
    teams = ce_overlap.layout(cpus)
    if not (
        center["affinity"] == cpus[4:]
        and [p["affinity"] for p in points] == teams
        and row.get("schedule") == (ce_overlap.source() if overlap else None)
        and row["resident_source"] == ce_df_live.source()
    ):
        raise ValueError("different CPU or GPU schedule")
    stamps = []
    for p in points:
        if not overlap:
            if "producer" in p:
                raise ValueError("unexpected baseline worker")
            continue
        start, stop, end = (
            p[k] for k in ("seconds_before_scf", "through_scf_s", "child_wall_s")
        )
        if not (
            p["producer"] == "overlap"
            and p["producer_sha256"] == sha(ce_overlap.__file__)
            and 0 <= start < stop < end <= row["wall_s"]
        ):
            raise ValueError("unverified displaced process")
        stamps.append([start, stop, end])
    # Sum of high-water marks for the numerical workers, including three
    # potential GW children. Not synchronized RSS or a count of launcher memory.
    gas = row["optics"]["ion"]["timing"]
    rss = (
        row["peak_KiB"][0]
        + sum(p["peak_KiB"] for p in points)
        + gas["process_peak_rss_KiB"]
        + 3 * gas["child_peak_rss_KiB"]
    )
    if not 0 < rss < 62 * 2**20:
        raise MemoryError("numerical worker budget")
    return dict(overlap=overlap, probe_clocks_s=stamps, worker_peaks_KiB=rss)


def compare(folder):
    paths = [folder / "clock" / f"{i}.json" for i in range(4)]
    rows = [json.loads(p.read_bytes()) for p in paths]
    a = rows[0]
    if not (
        a["source"] == json.loads(json.dumps(ce_live.source()))
        and a["control_sha256"] == sha(ce_outer.HERE / "ce_joint_light_film.json")
    ):
        raise ValueError("replay with matching sources, affinity and threads")
    arms = []
    for p, r, b in zip(paths, rows, ce_df_clock.ORDER, strict=True):
        stats = schedule(r, b)
        result = ce_pack_clock.audit(p, paths[0], r, a, False)
        result.pop("shared")  # This flag denotes a batched SCF in the old experiment.
        stats.update(
            result,
            gas_timing=r["optics"]["ion"]["timing"],
            transform_s=r["optics"]["through_transform_s"],
        )
        arms.append(stats)
    # The existing ratio function uses 'shared' as its ABBA selector.
    report = ce_share_clock.ratio([dict(x, shared=x["overlap"]) for x in arms])
    report["arms"] = arms
    report["raw_absolute_ok"] = not any(x["raw_failures"] for x in arms)
    report["tenfold"] &= report["raw_absolute_ok"]
    return rows, report


def combine(folder):
    rows, report = compare(folder)
    path = folder / "film.json"
    oracle = json.loads(path.read_bytes())
    for row in rows:
        ao = check_oracle(oracle, row)
    a = rows[0]
    return dict(
        sha256=sha(__file__),
        audit_sha256=audit_sources(),
        source=a["source"],
        schedule=rows[1]["schedule"],
        resident_source=a["resident_source"],
        control_sha256=a["control_sha256"],
        database_sha256=a["database_sha256"],
        ion_lines=a["optics"]["ion"]["lines"],
        position=a["position"],
        oracle_sha256=sha(path),
        oracle=oracle,
        ao_residual=ao,
        **report,
    )


if __name__ == "__main__":
    ce_structure.dump(sys.argv[2], combine(Path(sys.argv[1])))
