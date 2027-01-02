"""Reconcile physical controls and end-to-end measurements with the fixed cohorts."""

import numpy as np

from docs.branch_physics import ce_ygrid
from docs.nist_causal import ka_cross
from docs.spectra_atlas import cu_coherent, fe_balance, fe_blocks, fe_virtual, propagate

SOURCES = (
    "spectra_atlas/static_suite.py",
    "../src/atomx/" + fe_blocks.PAIR,
    *(
        f"{stem}.{extension}"
        for stem in (
            "nist_causal/ka_cross",
            "spectra_atlas/fe_balance",
            "spectra_atlas/fe_virtual",
            "spectra_atlas/fe_blocks",
            "spectra_atlas/cu_coherent",
            "branch_physics/ce_ygrid",
        )
        for extension in ("py", "json", "md")
    ),
)


def stages(rows):
    def timings(pair):
        values = []
        for i in pair:
            s = rows[i]["stages"]
            values.append([sum(s["df"]), s["ci"][0], sum(s["ci"])])
        return np.mean(values, axis=0).tolist()

    return dict(A=timings((0, 3)), B=timings((1, 2)))


def summary(previous):
    k, _ = propagate.replay(ka_cross)
    fe, _ = propagate.replay(fe_balance)
    virtual, _ = propagate.replay(fe_virtual)
    cu, returns = propagate.replay(cu_coherent)
    ce, _ = propagate.replay(ce_ygrid)
    speed, t = propagate.replay(fe_blocks)
    for key in ("free", "ion", "theory", "channel"):
        a, b = k["errors_eV"][key], previous["ka"]["errors_eV"][key]
        if tuple(a) != tuple(b):
            raise ValueError("changed element order")
        for element, row in a.items():
            for term, v in row.items():
                np.testing.assert_allclose(v, b[element][term], atol=1e-8, rtol=0)
    for key in ("d4", "facd4"):
        np.testing.assert_allclose(
            fe[key]["signed"], previous["fe"][key]["signed"], atol=1e-8, rtol=0
        )
    if (
        set(cu["scores"]["full"]) != set(previous["cu"])
        or ce["observed_ratio"][0] != previous["ce"]["thermal"]["observed"][0]
    ):
        raise ValueError("changed Cu or Ce observations")
    for key, sample in ce["samples"].items():
        if sample["observed_cm1"] != previous["ce"]["samples"][key]["observed_cm1"]:
            raise ValueError("changed crystal sample")
    return dict(
        ka=k,
        fe=fe,
        virtual=virtual,
        cu=cu,
        cu_wall=returns["wall"],
        ce=ce,
        speed=speed,
        stages=dict(single=stages(t["runs"]), double=stages(t["sd"]["runs"])),
    )
