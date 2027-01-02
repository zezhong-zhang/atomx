"""Replay the atlas optics and RIXS comparisons. EELS is score-only.

Plots use the measured coordinates in each native acquisition. Si has an
external, matched exciting comparator. The other overlays are model controls.
No energy or intensity fitting and no export of the local EELS arrays.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

from atomx.reference_data.spectra import describe
from docs.branch_physics import rixs_n2 as n2
from docs.non_xas import mesh, optics, rixs
from scripts.experimental_spectra import records

DOC = Path(__file__).resolve().parents[1]
SOURCES = (
    "spectra_atlas/loss.py",
    "non_xas/comparison.json",
    "non_xas/si.npz",
    "non_xas/mesh.npz",
    "non_xas/mesh.json",
    "non_xas/optics.py",
    "non_xas/eels.json",
    "non_xas/eels.md",
    "non_xas/rixs.py",
    "nist_causal/la.json",
    "nist_causal/la.md",
    "branch_physics/rixs_n2.py",
    "branch_physics/rixs_n2.csv",
    "branch_physics/rixs_n2.json",
    "branch_physics/rixs_response.json",
    "../data/experimental_spectra/catalog.json",
    "../data/experimental_spectra/points.npz",
)
SI = "si-aspnes-studna-1983"
LA = ("previous", "dynamic", "full")


def _read(path):
    return json.loads((DOC / path).read_bytes())


def _match(x, y):
    np.testing.assert_allclose(x, y, atol=1e-10, rtol=0, equal_nan=False)


def _silicon(db, reference):
    channels = []
    for label in ("n", "k"):
        meta, x, y = db[f"{SI}-{label}"]
        if (
            meta["scan_id"],
            meta["channel"],
            meta["x_unit"],
            meta["y_unit"],
            meta["license"],
        ) != (SI, label, "μm", "1", "CC0-1.0"):
            raise ValueError("different silicon specimen, axis or channel")
        describe(meta, x, y)
        channels.append((x, y))
    np.testing.assert_array_equal(channels[0][0], channels[1][0])
    table = np.column_stack((*channels[0], channels[1][1]))
    source = _read("non_xas/mesh.json")
    if (
        optics.digest(optics.ARCHIVE) != source["sources"]["si.npz"]
        or optics.digest(mesh.ARCHIVE) != source["mesh_sha256"]
    ):
        raise ValueError("different Si meshes")
    with (
        np.load(optics.ARCHIVE, allow_pickle=False) as small,
        np.load(mesh.ARCHIVE, allow_pickle=False) as big,
    ):
        np.testing.assert_array_equal(table, small["nk"])
        x = optics.coordinates(table)[::-1]
        obs = (table[::-1, 1] + 1j * table[::-1, 2]) ** 2
        w = small["omega"]
        if not (np.all(np.diff(w) > 0) and w[0] <= x[0] < x[-1] <= w[-1]):
            raise ValueError("optical grid would require extrapolation")
        pred = optics.paired(big["de12"], big["s12"], w, float(small["volume"]))
        models = {"atomx": np.interp(x, w, pred), "exciting": big["ex12"][::-1]}
    comparison = reference["Optics"]
    if (
        source["runs"] != comparison["scores"]
        or source["stable"] != comparison["stable"]
    ):
        raise ValueError("changed optical scorecard")
    scores = {k: optics.score(y, obs) for k, y in models.items()}
    out = dict(
        scan=SI,
        n=len(x),
        mesh=12,
        stable=comparison["stable"],
        passed=comparison["passed"],
        labels=["Aspnes–Studna", "atomx + ABACUS", "exciting"],
        doi=optics.DOI,
        license="CC0-1.0",
    )
    for panel, field in zip(reference["panels"][:2], ("imag", "real"), strict=True):
        items = {k: v[field] for k, v in scores.items()}
        for name, values in items.items():
            for metric, value in values.items():
                _match(value, comparison["scores"]["12"][name][field][metric])
        series = np.stack(
            [
                x * optics.bo.EV_PER_HA,
                *[getattr(a, field) for a in (obs, *models.values())],
            ]
        )
        np.testing.assert_allclose(
            series, panel["series"], atol=6e-8, rtol=0, equal_nan=False
        )
        out[field] = dict(series=series.tolist(), **items)
    return out


def _eels(db):
    score = _read("non_xas/eels.json")
    ids = {"cu": ["21635", "21634"], "hbn": ["21614", "21611"]}
    for number in sum(ids.values(), []):
        meta, x, y = db["eelsdb-" + number]
        if not (
            meta["sha256"] == score["experiment_sha256"][number]
            and meta["access"] == "local"
            and meta["x_unit"] == "eV"
            and x is None
            and y is None
        ):
            raise ValueError("expected the reviewed, metadata-only EELS records")
    cu = score["cu"]
    g = cu["scores"]["all"]
    fine = score["hbn"]["5"]["models"]
    return dict(
        cu=dict(
            window_eV=[930.0, 970.0],
            access="scores_only",
            core_and_low_ids=ids["cu"],
            anchor_eV=932.7,
            labels=["Gaussian", "Lorentz"],
            primary=g["gaussian"],
            control=g["lorentz"],
            segments=cu["scores"],
            passed=cu["passed"],
        ),
        hbn=dict(
            window_eV=[188.0, 210.0],
            access="scores_only",
            core_and_low_ids=ids["hbn"],
            anchor_eV=195.0,
            labels=["exciting singlet + atomx", "exciting IP + atomx"],
            primary=fine["singlet"]["scores"]["longitudinal"],
            control=fine["IP"]["scores"]["longitudinal"],
            meshes={
                k: {
                    model: dict(
                        shift_eV=m["shift_eV"],
                        scores=m["scores"],
                        spacing_eV=m["peaks"]["longitudinal"]["spacing_eV"],
                    )
                    for model, m in r["models"].items()
                }
                for k, r in score["hbn"].items()
            },
            measured_spacing_eV=score["hbn"]["5"]["observed_peaks"]["spacing_eV"],
            passed=score["hbn_passed"],
        ),
    )


def _lanthanum(db):
    source = _read("nist_causal/la.json")
    films = {}
    for tag, (meta, x, y) in rixs.films(db.values()).items():
        if meta["license"] != "CC-BY-4.0" or not np.all(np.diff(x) > 0):
            raise ValueError("changed La rights or energy loss axis")
        obs = y / trapezoid(y, x)
        series = [x, obs]
        scores = {}
        for key in LA:
            model = source["films"][tag][key]
            profile = np.asarray(model["normalized_profile"])
            if not (
                x.shape == profile.shape
                and np.all(profile >= 0)
                and model["maximum_eV"] == x[profile.argmax()]
            ):
                raise ValueError("profile on wrong film or axis")
            _match(trapezoid(profile, x), 1.0)
            residual = obs - profile
            err = model["d1_eV"] - rixs.FILMS[tag][1]
            r = np.corrcoef(obs, profile)[0, 1]
            R = residual @ residual / (obs @ obs)
            _match(
                [r, R, err],
                [model["absolute"]["r"], model["absolute"]["R"], model["d1_error_eV"]],
            )
            scores[key] = dict(
                r=r, R=R, d1_error_eV=err, window_fraction=model["window_fraction"]
            )
            series.append(profile)
        films[tag] = dict(
            id=meta["id"],
            data_sha256=meta["data_sha256"],
            series=np.stack(series).tolist(),
            scores=scores,
        )
    means = {}
    for key in LA:
        scores = [s["scores"][key] for s in films.values()]
        means[key] = {
            k: np.mean([s[k] for s in scores]) for k in ("R", "r", "window_fraction")
        }
        means[key]["mae_eV"] = np.mean([abs(s["d1_error_eV"]) for s in scores])
        for metric, v in means[key].items():
            _match(v, source["means"][key][metric])
    # The archived joint gate tests the tight-4f dispersive branch, not
    # the full-fragment static diagnostic, against the retained calculation.
    passed = means["dynamic"]["mae_eV"] < means["previous"]["mae_eV"] and all(
        s["dynamic"]["r"] > s["previous"]["r"]
        and s["dynamic"]["R"] < s["previous"]["R"]
        and s["dynamic"]["window_fraction"] > s["previous"]["window_fraction"]
        for s in (row["scores"] for row in films.values())
    )
    return dict(
        films=films,
        means=means,
        primary="previous",
        labels=["experiment", *LA],
        passed=bool(passed),
        incident_eV=rixs.INCIDENT,
        license="CC-BY-4.0",
        doi="10.5281/zenodo.17701942",
    )


def _nitrogen():
    old = _read("branch_physics/rixs_n2.json")
    new = _read("branch_physics/rixs_response.json")
    x, y = n2.read_data()
    for src in (old["source"], new["source"]):
        if not (
            src["license"] == "CC BY 4.0"
            and src["paper_sha256"] == n2.PAPER_SHA
            and src["sha256"]["docs/branch_physics/rixs_n2.csv"] == n2.CSV_SHA
        ):
            raise ValueError("changed N2 Figure 3 source")
    if new["protocol"]["affine_fit"] or not np.all(np.diff(x) > 0):
        raise ValueError("changed nominal loss reference")
    keep = (x >= -0.25) & (x <= 3.0)

    def check(row, pred, control):
        peaks = n2._matched_peaks(x, y, pred, control)
        if not (
            row["peaks"] == peaks
            and len(peaks) == 21
            and keep.sum() == row["samples_per_scan"]
            and row["incident_eV"] == n2.INCIDENT.tolist()
        ):
            raise ValueError("changed N2 windows")
        out = dict(
            peak_count=len(peaks),
            samples_per_scan=row["samples_per_scan"],
            incident_eV=row["incident_eV"],
            peak_mae_meV={},
            window_eV=[-0.25, 3.0],
        )
        for name, v in (("coherent", pred), ("two_step", control)):
            r = n2.correlations(x, y, v)
            mae = 1000 * np.mean(
                [abs(a[name + "_eV"] - a["measured_eV"]) for a in peaks]
            )
            _match(r, row[name + "_r"])
            _match(
                [r.mean(), mae],
                [row["mean_" + name + "_r"], row["peak_mae_meV"][name + "_eV"]],
            )
            out[name + "_r"] = r.tolist()
            out["mean_" + name + "_r"] = r.mean()
            out["peak_mae_meV"][name + "_eV"] = mae
        # Only the display is rescaled. Preserve the negative digitized points.
        out["series"] = np.stack(
            [x[keep], *[v[0, keep] / v[0, keep].max() for v in (y, pred, control)]]
        ).tolist()
        return out

    models = []
    for coherent in (True, False):
        label, v, zero = next(n2._response_spectra(x, coherent, 1601, 20, 32))
        if label != "thin_nominal" or np.any(zero):
            raise ValueError("wrong N2 transfer or shift")
        models.append(v)
    out = check(new["response"]["thin_nominal"], *models)
    out["field_free"] = check(old["field_free"], n2.predict(x), n2.predict(x, False))
    _match(out["series"], out["field_free"]["series"])
    return dict(
        protocol="thin_nominal",
        labels=["experiment", "coherent", "two_step"],
        doi=new["source"]["doi"],
        license=new["source"]["license"],
        **out,
    )


def summary():
    """Keep acquisitions and native shape metrics separate across techniques."""
    reference = _read("non_xas/comparison.json")
    for name in ("mesh", "eels"):
        if optics.digest(DOC / f"non_xas/{name}.json") != reference["inputs"][name]:
            raise ValueError(f"changed {name} comparison")
    db = {
        m["id"]: (m, x, y)
        for m, x, y in records()
        if m["id"].startswith((SI, rixs.PREFIX, "eelsdb-"))
    }
    return dict(
        si=_silicon(db, reference), eels=_eels(db), la=_lanthanum(db), n2=_nitrogen()
    )
