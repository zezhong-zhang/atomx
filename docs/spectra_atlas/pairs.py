"""Join the research branches by experimental identity, preserving the frozen baselines."""

import json
from pathlib import Path

import numpy as np

from docs.nist_causal import hg_pair
from docs.spectra_atlas import fac_pair, si_pair, xps_pair

DOC = Path(__file__).resolve().parents[1]
SOURCES = (
    "spectra_atlas/pairs.py",
    "spectra_atlas/xps_scf.py",
    "spectra_atlas/si_pair.yml",
    "non_xas/nitrogen.json",
    "non_xas/uks.json",
    "non_xas/uks.py",
    *(
        f"{name}_pair.{ext}"
        for name in (
            "spectra_atlas/cu",
            "spectra_atlas/si",
            "spectra_atlas/fac",
            "spectra_atlas/xps",
            "nist_causal/hg",
            "branch_physics/ce",
        )
        for ext in ("py", "json", "md")
    ),
)


def _read(name):
    return json.loads((DOC / f"{name}_pair.json").read_bytes())


def _match(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-10, equal_nan=False)


def doublets(baseline):
    raw = _read("nist_causal/hg")
    hg = hg_pair.replay(raw)
    fac_raw = _read("spectra_atlas/fac")
    f = fac_pair.summary(fac_raw)
    if f["ids"] != baseline["ids"] or not f["grid_ok"]:
        raise ValueError("mismatched FAC lines or grid drift")

    def vector(name):
        return [
            hg["errors_eV"][name][el][edge]
            for el in fac_pair.PARENTS
            for edge in ("KL2", "KL3")
        ]

    _match(baseline["atomx"]["signed"], vector("C+B"))
    _match(baseline["reference"]["signed"], vector("theory"))
    s = np.asarray(vector("paired"))
    _match(np.mean(np.abs(s)), hg["summary"]["paired"]["mae_eV"])
    _match(np.mean(s), hg["signed_mean_eV"])
    sf = np.array(f["signed"]).reshape(-1, 2)
    metrics = hg["summary"] | dict(
        fac=dict(
            mae_eV=f["mae"],
            max_eV=f["max_abs"],
            split_mae_eV=float(np.mean(np.abs(sf[:, 1] - sf[:, 0]))),
            centroid_mae_eV=float(np.mean(np.abs((sf[:, 0] + 2 * sf[:, 1]) / 3))),
        )
    )
    return dict(
        ids=f["ids"],
        paired=s.tolist(),
        fac=f["signed"],
        fac_drift=f["grid_max_eV"],
        comparison=metrics,
        signed_mean=hg["signed_mean_eV"],
        rmse=hg["rmse_eV"],
        wins=hg["wins"]["theory"],
        fac_wins=int(np.count_nonzero(np.abs(s) < np.abs(f["signed"]))),
        shifts=hg["states_eV"]["Hg"]["effects"],
        spread=hg["sensitivity"]["independent_direct_range_eV"],
        wall_s=raw["live"]["wall_s"],
        fac_wall_s=fac_raw["wall_s"],
    )


def thermal_samples(cover, raw, models):
    ref = json.loads((DOC / "branch_physics/ce_dephase.json").read_bytes())[
        "validation"
    ]
    old = cover["ce"]
    data = {}
    for k in models:
        v, p = raw["validation"][k], raw["prediction"][k]
        if (
            v["database_sha256"] != ref["database_sha256"]
            or v["observed"] != ref["observed"]
        ):
            raise ValueError("changed Ce reference")
        counts = np.asarray(p["absorption_cm_1"]["count"]["total"])
        if (
            counts.shape != (8, 2)
            or not np.isfinite(counts).all()
            or not (counts > 0).all()
        ):
            raise ValueError("invalid temperature channels")
        ratio = counts[:, 0] / counts[:, 1]
        _match(ratio, v["comparison"]["count"]["ratio_340_460"])
        change = counts[-1] / counts[0]
        bands = {}
        for sample in ("film", "paterek"):
            m = v["positions"][sample]
            if m["scan"] != ref["positions"][sample]["scan"]:
                raise ValueError("changed sample")
            exp = np.asarray(ref["positions"][sample]["observed_cm1"])
            _match(m["observed_cm1"], exp)
            diff = np.asarray(p["positions_cm1"][sample]["count"]) - exp
            _match(diff / exp, m["errors"]["count"]["relative"])
            bands[sample] = dict(
                relative=(diff / exp).tolist(), spacing=float(diff[1] - diff[0])
            )
        st = p["film"]["stack"][1]
        film = v["film"]["stack"][1]
        if st["thickness_um"] != 10 or film["thickness_um"] != 10:
            raise ValueError("changed optical path")
        nm = np.asarray(p["film"]["nm"])
        use = (nm >= 300) & (nm <= 550)
        x, y, base = old["film"]["series"]
        _match(nm[use], x)
        profile = np.asarray(st["signal"])[use]
        profile /= profile.max()
        _match(np.corrcoef(y, profile)[0, 1], film["pearson_300_550"])
        _match(v["film"]["measured"]["ratio"], old["film"]["areas"][0])
        if k == "shared":
            _match(base, profile)
            _match(counts[0], old["thermal"]["cold"])
        data[k] = dict(
            bands=bands,
            cold=counts[0].tolist(),
            ratios=ratio[[0, -1]].tolist() + change.tolist(),
            r=film["pearson_300_550"],
            area=film["areas"]["ratio"],
            profile=profile.tolist(),
        )
    return data


def thermometry(cover):
    raw = _read("branch_physics/ce")
    data = thermal_samples(cover, raw, ("shared", "transfer"))
    samples = raw["resonance"]["measurements"]
    if [m["paired"] for m in samples] != [False, True, True, False]:
        raise ValueError("unpaired trace timing")
    ref = np.asarray(samples[0]["result"]["full"])
    error = max(
        float(np.max(abs(np.asarray(m["result"]["full"]) / ref - 1))) for m in samples
    )
    if error >= 1e-10:
        raise ValueError("changed integrated weights")
    return data | dict(
        wall_s=[m["wall_s"] for m in samples],
        relative_error=error,
        full_change=float(ref[0, 1] / raw["resonance"]["diagonal"][0][1] - 1),
    )


def summary(cover, baseline):
    cu = _read("spectra_atlas/cu")["cases"]["293"]
    _match(cu["full"]["atomx"], cover["cu"]["full"]["atomx"]["R293"])
    _match(cu["full"]["feff"], cover["cu"]["full"]["kernel"]["R293"])
    _match(
        sum(cu[k]["gap"] * cu[k]["share"] for k in ("low", "mid5", "high")),
        cu["full"]["gap"],
    )
    si = si_pair.replay(_read("spectra_atlas/si"))
    x = _read("spectra_atlas/xps")
    return dict(
        cu=cu,
        si={
            k: si[k] for k in ("runs", "samples", "common", "stable", "beats_exciting")
        },
        ce=thermometry(cover),
        ka=doublets(baseline["ka"]),
        xps=xps_pair.summary(x) | dict(wall_s=[x[k]["wall_s"] for k in ("3", "4")]),
    )
