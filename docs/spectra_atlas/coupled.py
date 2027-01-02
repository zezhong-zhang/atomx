"""Reconstruct paired research diagnostics without promoting them to the baseline."""

import json

import numpy as np

from docs.nist_causal import ka_fast, ka_response
from docs.spectra_atlas import cu_bound, pairs, reference_set

SOURCES = (
    "spectra_atlas/coupled.py",
    "../src/atomx/atom.py",
    "../src/atomx/properties/transitions/calculator.py",
    "spectra_tier2/lattice/shells.csv",
    "spectra_tier2/six_shells/shells.csv",
    *(
        f"{stem}.{ext}"
        for stem in (
            "spectra_atlas/cu_bound",
            "spectra_atlas/reference_set",
            "nist_causal/ka_response",
            "nist_causal/ka_fast",
            "branch_physics/ce_modes2",
        )
        for ext in ("py", "md", "json")
    ),
)


def read(stem):
    return json.loads((pairs.DOC / (stem + ".json")).read_bytes())


def summary(cover, baseline):
    raw = read("nist_causal/ka_response")
    r = ka_response.replay(raw)
    ref = baseline["ka"]
    for name, errors in r["errors_eV"].items():
        order = [
            f"nist-{a.lower()}-{l.lower()}" for a in errors for l in ("KL2", "KL3")
        ]
        if order != ref["ids"]:
            raise ValueError("changed NIST line set")
        values = np.array([s[l] for s in errors.values() for l in ("KL2", "KL3")])
        pairs._match(abs(values).mean(), r["summary"][name]["mae_eV"])
        if name == "theory":
            pairs._match(values, ref["reference"]["signed"])
    fast = read("nist_causal/ka_fast")
    if ka_fast.summary(fast) != fast["report"]:
        raise ValueError("inconsistent parallel run")
    fe = read("spectra_atlas/reference_set")
    if fe["report"] != reference_set.summary(fe):
        raise ValueError("changed Fe reference")
    ce = read("branch_physics/ce_modes2")
    timing = ce["timing"]
    runs = timing["runs"]
    if (
        not fast["report"]["controlled"]
        or not timing["load_ok"]
        or [r["explicit"] for r in runs] != [True, False, False, True]
        or not all(
            0 < r["wall_s"] < np.inf
            and len(r["load"]) == 2
            and all(0 <= x < 16 for x in r["load"])
            for r in runs
        )
        or not 0 <= timing["relative_response"] < 1e-12
        or not 0 <= timing["relative_L1"] < 1e-12
    ):
        raise ValueError("unverified timing or response")
    thermal = pairs.thermal_samples(cover, ce, ("condon", "bare", "static", "dynamic"))
    for k in thermal:
        thermal[k]["oscillator"] = ce["prediction"][k]["oscillator"][0][1]
    cu = read("spectra_atlas/cu_bound")
    if cu_bound.nearest() != cu["nearest"]:
        raise ValueError("wrong nearest-neighbour variance")
    for name, w in [
        ("all", cu_bound.WINDOWS),
        ("preserve", ("full", "mid5", "preserve")),
    ]:
        for field in ("gain", "d"):
            if (
                cu_bound.common(cu["cases"], cu["cases"], w, field)
                != cu["groups"][name][field]
            ):
                raise ValueError("changed Cu constraints")
    return dict(
        ka={
            k: r[k]
            for k in ("summary", "errors_eV", "components_eV", "max_grid_eV", "wins")
        },
        ka_wall=raw["clock"]["wall_s"],
        hg=fast["report"] | dict(wall=[q["wall_s"] for q in fast["runs"]]),
        fe=fe["report"],
        fe_exp=fe["source"],
        fe_speed=reference_set.paired(fe["clocks"], fe["runs"]["bq4"]),
        fe_wall=[q["fresh"] for q in fe["clocks"]],
        cu=cu["groups"],
        msrd=cu["nearest"],
        ce=thermal,
        ce_wall=[v["wall_s"] for v in runs],
    )
