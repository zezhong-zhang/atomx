"""Link the coupled-channel probes to the frozen experimental cohorts."""

import json
from pathlib import Path

import numpy as np

from docs.branch_physics import ce_efg
from docs.nist_causal import ka_mix
from docs.spectra_atlas import cu_path, fe_double, fe_fast, pairs

SOURCES = (
    "spectra_atlas/propagate.py",
    *("../src/atomx/" + f for f in fe_fast.FILES + fe_fast.EXTRA),
    *(
        f"{stem}.{ext}"
        for stem in (
            "spectra_atlas/cu_path",
            "spectra_atlas/fe_double",
            "spectra_atlas/fe_fast",
            "nist_causal/ka_mix",
        )
        for ext in ("py", "md", "json")
    ),
    "branch_physics/ce_efg.py",
    "branch_physics/ce_efg.md",
    "branch_physics/ce_efg_response.json",
)


def replay(module):
    path = (
        ce_efg.ARCHIVE
        if module is ce_efg
        else Path(module.__file__).with_suffix(".json")
    )
    data = json.loads(path.read_bytes())
    report = module.summary(data)
    if report != data["report"]:
        raise ValueError(f"mismatched summary for {path.name}")
    return report, data


def summary():
    k, ka = replay(ka_mix)
    fe, _ = replay(fe_double)
    cu, rows = replay(cu_path)
    speed, _ = replay(fe_fast)
    ce, _ = replay(ce_efg)
    base = json.loads((pairs.DOC / "nist_causal/ka_response.json").read_bytes())
    for key in ("ion", "free", "theory"):
        if k["errors_eV"][key] != base["report"]["errors_eV"][key]:
            raise ValueError("K-alpha reference drift")
    ref = json.loads((pairs.DOC / "spectra_atlas/reference_set.json").read_bytes())[
        "report"
    ]
    for key in ("signed", "f"):
        np.testing.assert_allclose(fe["s"][key], ref["bq4"][key], rtol=0, atol=1e-9)
    return dict(
        ka=k,
        ka_wall=ka["clock"]["wall_s"],
        fe=fe,
        cu=cu,
        cu_wall=rows["wall"],
        intersection=rows["rows"]["293"]["mid5"]["gradient"][0][0],
        ce=ce,
        speed=speed,
    )
