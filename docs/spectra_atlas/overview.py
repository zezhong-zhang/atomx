"""Recompute native discrepancies and account for the complete historical register.

A record is an evidence entry, not an independent experiment.  Selection of
method, window and observable precedes statistical reduction. Do not pool
the energy, shape, intensity and sign metrics.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from docs.spectra_atlas import build

DOC = build.HERE.parent
SOURCES = (
    "non_xas/xfel.json",
    "systematic_xray_2026_10_02/yield.csv",
    "systematic_xray_2026_10_02/scattering.csv",
    "scattering_spectrum_review_2026_09_24/results.json",
    "../benchmarks/results_fac_pi_rr.csv",
    "spectra_atlas/overview.py",
    "spectra_atlas/build.py",
    "spectra_atlas/matched.json",
    "spectra_atlas/fe17.json",
    "branch_physics/ce_reuse.json",
    "branch_physics/ce_cold.json",
    "branch_physics/ce_dephase.json",
    "branch_physics/ce_absorbance.csv",
    "spectra_tier2/satellites/feff_control.json",
    "spectra_tier2/heldout/report.json",
    "spectra_tier2/kgrid/scores.json",
    "spectra_tier2/exafs/nio/loss/report.json",
    "spectra_tier2/exafs/nio/loss/prediction.csv",
)
# Compact labels share this order with the source-linked, six-column register.
# Names, source locators and complete rows are frozen in the generated manifest.
PANELS = (
    "L",
    "L",
    "abs",
    "abs",
    "abs",
    "foil",
    "foil",
    "abs",
    "abs",
    "loss",
    "loss",
    "xps16",
    "xps14",
    "atomic",
    "abs",
    "code",
    "code",
    "la",
    "ka",
    "gap",
    "gap",
    "code",
    "si",
    "gap",
    "gap",
    "atomic",
    "atomic",
    "atomic",
    "atomic",
    "atomic",
    "atomic",
    "code",
    "code",
    "code",
    "code",
    "code",
    "atomic",
    "code",
    "gap",
)


def register(rows):
    """Fingerprint only the original comparison rows, not navigation around them."""
    result = []
    for row, group in zip(rows, PANELS, strict=True):
        area, kind, subject, *_ = row
        match = re.fullmatch(r"\[([^]]+)\]\(([^)]+)\)", subject)
        if not match or len(row) != 7:
            raise ValueError("unidentified atlas record")
        name, link = match.groups()
        source = (build.HERE / link).resolve()
        if not source.is_file() or not source.is_relative_to(DOC):
            raise ValueError("missing reference")
        if (kind == "外码") != (group == "code") or (kind == "待验") != (
            group == "gap"
        ):
            raise ValueError("external checks and unscored tasks cannot be experiments")
        result.append(
            dict(
                area=area,
                kind=kind,
                name=name,
                panel=group,
                source=str(source.relative_to(DOC)),
                sha256=hashlib.sha256(
                    json.dumps(row, ensure_ascii=False).encode()
                ).hexdigest(),
            )
        )
    counts = Counter(r["kind"] for r in result)
    if counts != {"同测": 14, "实验": 11, "外码": 9, "待验": 5} or len(
        {r["name"] for r in result}
    ) != len(result):
        raise ValueError("review the historical register before changing scope")
    return dict(records=result, counts=dict(counts))


def paired_edges(edges):
    paired, _, external = build.groups(edges)
    if paired["count"] != 19 or external["count"] != 4:
        raise ValueError("L-edge selection changed")
    sample = [edges[i] for i in paired["indices"]]
    if len({(e["scan"], e["observation"]) for e in sample}) != len(sample):
        raise ValueError("repeated spectrum")
    distance = {}
    for key in build.METHODS:
        corr = np.array([e["methods"][key]["r"] for e in sample])
        if not np.all(np.abs(corr) <= 1):
            raise ValueError("bad Pearson r")
        distance[key] = (1 - corr).tolist()
    return dict(
        scans=[[e["material"], e["scan"]] for e in sample],
        distance=distance,
        paired=paired,
        external=external,
    )


def foil():
    cases = build.cu()["cases"]
    result = {}
    for i, label in enumerate(("full", "high")):
        a = np.array([v[i] for v in cases.values()])
        if a.shape != (17, 3) or not np.all(np.isfinite(a) & (a >= 0)):
            raise ValueError("incomplete EXAFS pairing")
        # FEFF10 + the shared kernel is auxiliary. Keep the native baseline.
        result[label] = {
            k: dict(
                R293=cases["293"][i][j],
                median=float(np.median(a[:, j])),
                wins=int(np.sum(a[:, 0] < a[:, j])),
                ties=int(np.sum(a[:, 0] == a[:, j])),
            )
            for j, k in enumerate(("atomx", "kernel", "native"))
        }
        for field in ("wins", "ties"):
            del result[label]["atomx"][field]
    return dict(keys=list(cases), **result)


def discrepancies(theory, measured):
    a, b = np.asarray(theory, dtype=float), np.asarray(measured, dtype=float)
    if (
        a.ndim != 1
        or not a.size
        or a.shape != b.shape
        or not np.all(np.isfinite(a) & np.isfinite(b) & (b > 0))
    ):
        raise ValueError("positive finite experimental positions required")
    delta = a - b
    signed = delta / b
    return dict(
        signed_cm1=delta.tolist(),
        relative=signed.tolist(),
        mae_cm1=float(np.mean(abs(delta))),
        mean_cm1=float(np.mean(delta)),
        max_relative=float(np.max(abs(signed))),
        within=int(np.sum(abs(signed) <= 0.01)),
        n=len(delta),
    )


def cerium():
    def read(name):
        return build.read(DOC / "branch_physics" / f"ce_{name}.json")

    trial, cold, timed = map(read, ("dephase", "cold", "reuse"))
    v, p = trial["validation"], trial["prediction"]
    if not (
        v["database_sha256"] == timed["database_sha256"] == cold["database_sha256"]
    ):
        raise ValueError("changed experimental source")
    lines = timed["ion_lines"]
    labels = ("0-2", "0-3", "1-3")
    if set(lines) != set(labels):
        raise ValueError("unmatched gas lines")
    ordered = [lines[key] for key in labels]
    gas = discrepancies(
        [r["theory_cm1"] for r in ordered],
        [1e7 / r["measured_nm"] for r in ordered],
    )
    np.testing.assert_allclose(
        gas["signed_cm1"], [r["error_cm1"] for r in ordered], rtol=0, atol=1e-8
    )
    bands = {}
    for sample in ("film", "paterek"):
        exp = v["positions"][sample]
        bands[sample] = {}
        for mode in ("vertical", "count"):
            row = discrepancies(p["positions_cm1"][sample][mode], exp["observed_cm1"])
            np.testing.assert_allclose(
                row["relative"], exp["errors"][mode]["relative"], atol=1e-12, rtol=0
            )
            bands[sample][mode] = row
    np.testing.assert_allclose(
        bands["film"]["vertical"]["relative"],
        timed["position"]["relative"],
        rtol=0,
        atol=1e-12,
    )
    raw = np.loadtxt(
        DOC / "branch_physics/ce_absorbance.csv", delimiter=",", skiprows=1
    )
    nm, y = raw[:, 2:].T
    t = p["film"]["stack"][1]
    film = v["film"]["stack"][1]
    if not (len(nm) == 56 and t["thickness_um"] == film["thickness_um"] == 10):
        raise ValueError("changed observation grid or thickness")
    np.testing.assert_array_equal(nm, p["film"]["nm"])
    keep = (nm >= 300) & (nm <= 550)
    plot = np.stack([y, t["signal"]])[:, keep]
    r = np.corrcoef(plot)[0, 1]
    np.testing.assert_allclose(r, film["pearson_300_550"], atol=1e-12, rtol=0)
    plot /= plot.max(axis=1, keepdims=True)
    thermal = v["observed"]
    if thermal["temperature_K"][::7] != [123, 473] or thermal["nm"] != [340, 460]:
        raise ValueError("changed endpoints")
    absorption = np.asarray(p["absorption_cm_1"]["count"]["total"])
    if absorption.shape != (8, 2) or not np.all(
        np.isfinite(absorption) & (absorption > 0)
    ):
        raise ValueError("invalid total absorption")
    ratio = absorption[:, 0] / absorption[:, 1]
    np.testing.assert_allclose(
        ratio, v["comparison"]["count"]["ratio_340_460"], atol=1e-12, rtol=0
    )
    return dict(
        gas=gas,
        bands=bands,
        film=dict(
            series=[nm[keep].tolist(), *plot.tolist()],
            r=float(r),
            areas=[v["film"]["measured"]["ratio"], film["areas"]["ratio"]],
        ),
        thermal=dict(
            measured=thermal["endpoint_340_460"] + thermal["hot_over_cold"],
            model=ratio[[0, -1]].tolist() + (absorption[-1] / absorption[0]).tolist(),
            cold=absorption[0].tolist(),
            old=cold["fine"]["absorption_cm_1"]["gaussian"]["total"][0],
        ),
    )


def external():
    """Ratios to other codes. These have no experimental denominator."""

    def rows(name):
        with (DOC / name).open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    scatter = rows("systematic_xray_2026_10_02/scattering.csv")
    grid = {(z, n) for z in ("Ne", "Ar", "Fe") for n in (1000, 8000, 20000)}
    if (
        len(scatter) != 9
        or {(r["element"], int(r["photon_eV"])) for r in scatter} != grid
    ):
        raise ValueError("changed elastic or inelastic scattering grid")

    def limits(model, ref):
        ratios = np.array([float(r[model]) / float(r[ref]) for r in scatter])
        if not np.all(np.isfinite(ratios) & (ratios > 0)):
            raise ValueError("nonpositive cross section ratio")
        return [float(ratios.min()), float(ratios.max())]

    rr = [
        r
        for r in rows("../benchmarks/results_fac_pi_rr.csv")
        if r["case"] == "Fe25+ -> Fe24+(1s²) RR"
    ]
    if len(rr) != 6 or sorted(float(r["E_eV"]) for r in rr) != [
        1,
        15.116,
        36.857,
        70.291,
        121.59,
        200,
    ]:
        raise ValueError("different recombination window")
    err = [
        float(r["sigma_atomx_1e20cm2"]) / float(r["sigma_fac_1e20cm2"]) - 1 for r in rr
    ]
    np.testing.assert_allclose(
        err, [float(r["rel_diff"]) for r in rr], rtol=0, atol=1e-10
    )
    dw = build.read(DOC / "scattering_spectrum_review_2026_09_24/results.json")[
        "live_fac_comparison"
    ]
    if set(dw) != {"10", "26", "54"}:
        raise ValueError("unexpected DW ion set")
    excitation = np.array(
        [np.divide(r["atomx_omega"], r["omega"]) - 1 for r in dw.values()]
    )
    if excitation.shape != (3, 3) or not np.isfinite(excitation).all():
        raise ValueError("unexpected DW sample")
    return dict(
        rayleigh=limits("atomx_rayleigh_barn", "xatom_rayleigh_barn"),
        rayleigh_fac=limits("atomx_rayleigh_barn", "fac_rayleigh_barn"),
        compton_wh=limits("atomx_compton_WH_barn", "xatom_compton_WH_barn"),
        compton_kn=limits("atomx_compton_KN_barn", "fac_compton_KN_barn"),
        rr_max=max(map(abs, err)),
        ce_rms=float(np.mean(excitation**2) ** 0.5),
    )


def neon():
    """One 1s vacancy. Use external rates, not the old LS column of yield.csv."""
    from atomx.constants import AU_RATE_PER_S, HARTREE_EV

    anchor = build.read(DOC / "non_xas/xfel.json")["experimental_anchors"]
    with (DOC / "systematic_xray_2026_10_02/yield.csv").open() as f:
        (ne,) = [
            r for r in csv.DictReader(f) if r["element"] == "Ne" and r["Z"] == "10"
        ]
    obs = anchor["observables"]
    metrics = ("total_eV", "yield")
    out = {tag: [obs[k][tag] for k in metrics] for tag in ("experiment", "uncertainty")}
    for name, row, prefix in (
        ("atomx", anchor, ""),
        ("FAC", ne, "fac_"),
        ("XATOM", ne, "xatom_"),
    ):
        rad, auger = [
            float(row[prefix + key + "_per_s"]) for key in ("radiative", "auger")
        ]
        if not (rad > 0 and auger > 0):
            raise ValueError("missing rates")
        total = rad + auger
        out[name] = [total * HARTREE_EV / AU_RATE_PER_S, rad / total]
        ref = (
            [obs[k]["model"] for k in metrics]
            if name == "atomx"
            else [float(row[prefix + "omega_K"])]
        )
        np.testing.assert_allclose(out[name][-len(ref) :], ref, rtol=1e-12, atol=0)
    return out


def summary():
    fe = build.read(build.HERE / "fe17.json")
    np.testing.assert_allclose(
        fe["ratio"], fe["window"][0]["f"] / fe["window"][1]["f"], rtol=1e-12
    )
    nio = build.nio()
    return dict(
        catalog=register(build.table()),
        external=external(),
        neon=neon(),
        edges=paired_edges(build.read(build.HERE / "matched.json")["edges"]),
        cu=foil(),
        nio={k: v["300"] for k, v in nio.items()},
        ce=cerium(),
        fe17=dict(measured=3.51, atomx=fe["ratio"], paper=3.55),
    )


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(
        json.dumps(summary(), ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )
