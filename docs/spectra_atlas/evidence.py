"""Build the figure arrays in the project environment, before PDF typesetting."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from docs.branch_physics import rixs_n2
from docs.gw_feedback import feedback
from docs.non_xas import compare
from docs.spectra_atlas import build
from docs.spectra_tier2.satellites import figure

HERE = Path(__file__).resolve().parent
DOC = HERE.parent


def read(path):
    return json.loads((DOC / path).read_bytes())


def evidence():
    report = compare.report()
    original = read("non_xas/comparison.json")
    if (
        report["matched_ids"] != original["matched_ids"]
        or report["inputs"] != original["inputs"]
    ):
        raise ValueError("changed non-XAS cohort")
    for a, b in zip(report["panels"], original["panels"], strict=True):
        np.testing.assert_allclose(a["series"], b["series"], atol=2e-7, rtol=0)
    targets, curves, rows = figure.load()
    k = figure.K
    cu = [
        k,
        targets["293"],
        *[figure.select(curves[m], "293") * k**2 for m in ("candidate", "feff")],
    ]
    for m, y in zip(("candidate", "feff"), cu[2:], strict=True):
        for window, lo in [("R", 3), ("high_R", 7)]:
            mask = k >= lo
            r = np.sum((y[mask] - cu[1][mask]) ** 2) / np.sum(cu[1][mask] ** 2)
            np.testing.assert_allclose(r, rows["293"][m][window], atol=1e-9, rtol=0)

    edges = read("spectra_atlas/matched.json")["edges"]
    groups = build.groups(edges)
    if [g["count"] for g in groups] != [19, 11, 4]:
        raise ValueError("changed edge membership")
    e = [edges[i] for i in groups[0]["indices"]]
    materials = {}
    for m in dict.fromkeys(r["material"] for r in e):
        vals = [
            [r["methods"][name]["r"] for name in build.METHODS]
            for r in e
            if r["material"] == m
        ]
        materials[m] = [len(vals), *np.mean(vals, axis=0).tolist()]
    _, freq, experiment = feedback.samples()
    si = read("gw_feedback/feedback.json")["cases"]["n4"]["spectra"]
    # The solver follows the n,k wavelength order. Sort the entire tuple once.
    series = [
        freq * feedback.cycle.q_si.EV,
        experiment.imag,
        si["dynamic"]["imag"],
        si["fixed"]["imag"],
    ]
    ordered = np.asarray(series)[:, ::-1]
    np.testing.assert_allclose(
        ordered[:2], original["panels"][0]["series"][:2], atol=6e-8, rtol=0
    )
    for name, y in zip(("dynamic", "fixed"), ordered[2:], strict=True):
        np.testing.assert_allclose(
            np.mean(abs(y - ordered[1])), si[name]["score"]["imag"]["MAE"]
        )
    la = read("nist_causal/la.json")
    traces = {}
    for film in la["films"]:
        panel = next(
            s for s in original["panels"] if " · " + film.upper() + " · " in s["label"]
        )
        x, y = panel["series"][:2]
        tr = [x, y]
        for k in ("previous", "full"):
            f = la["films"][film][k]
            pred = f["normalized_profile"]
            r = np.sum(np.square(np.subtract(y, pred))) / np.dot(y, y)
            np.testing.assert_allclose(r, f["absolute"]["R"], atol=2e-7, rtol=0)
            tr.append(pred)
        traces[film] = tr
    x, y = rixs_n2.read_data()
    kh, seq = rixs_n2.predict(x), rixs_n2.predict(x, False)
    n = read("branch_physics/rixs_n2.json")["field_free"]
    for model, name in ((kh, "coherent_r"), (seq, "two_step_r")):
        np.testing.assert_allclose(
            rixs_n2.correlations(x, y, model), n[name], rtol=0, atol=1e-10
        )
    window = (x >= -0.25) & (x <= 3)
    profiles = np.stack(
        [x[window], *[z[0, window] / z[0, window].max() for z in (y, kh, seq)]]
    )
    film = np.loadtxt(
        DOC / "branch_physics/ce_absorbance.csv", skiprows=1, delimiter=","
    )
    return dict(
        cohort=original["matched_ids"],
        groups=groups,
        edges=materials,
        cu=np.array(cu).tolist(),
        cu_score=rows["293"],
        si=ordered.tolist(),
        la=traces,
        n2=profiles.tolist(),
        film=film[:, 2:].T.tolist(),
    )


def inputs():
    files = [
        "spectra_atlas/matched.json",
        "spectra_atlas/build.py",
        "spectra_atlas/evidence.py",
        "spectra_atlas/report.py",
        "gw_feedback/feedback.json",
        "gw_feedback/README.md",
        "non_xas/comparison.json",
        "non_xas/compare.py",
        "nist_causal/la.json",
        "nist_causal/magnetic.json",
        "nist_causal/README.md",
        "spectra_tier2/satellites/prediction.csv",
        "spectra_tier2/satellites/feff_control.json",
        "branch_physics/rixs_n2.csv",
        "branch_physics/rixs_n2.json",
        "branch_physics/ce_absorbance.csv",
        "branch_physics/ce_samples.json",
        "branch_physics/ce_strain.json",
        "branch_physics/ce_light_film.json",
        "branch_physics/ce_light_film_aug.json",
        "branch_physics/ce_mutual.json",
        "branch_physics/rixs_n2.py",
        "branch_physics/rixs_response.json",
        "spectra_tier2/satellites/figure.py",
        "spectra_tier2/satellites/report.json",
        "non_xas/si.npz",
        "non_xas/eels.json",
        "nist_causal/ca.md",
        "gw_feedback/radial.json",
        "branch_physics/ce_ionpanel.json",
        "branch_physics/ce_crossover.json",
        "branch_physics/ce_temperature.json",
        "branch_physics/ce_defect_relax.json",
        "branch_physics/ce_limits.json",
        "branch_physics/ce_joint_light_film.json",
        "branch_physics/ce_joint_light_film_aug.json",
        "branch_physics/ce_joint_light_paterek.json",
        "branch_physics/ce_transmit_modes.json",
        "branch_physics/ce_transmit.json",
        "branch_physics/ce_transmit_yag.json",
        "branch_physics/ce_transmit_phonons.json",
        "branch_physics/ce_thermal.json",
        "branch_physics/ce_hot_dipole.json",
        "branch_physics/ce_live.json",
        "branch_physics/ce_chargeforce.json",
        "branch_physics/ce_chargeforce_gfn2.json",
        "branch_physics/ce_charge_joint.json",
        "branch_physics/ce_pw_init.json",
        "branch_physics/ce_mforce.json",
        "branch_physics/ce_mforce_check.json",
        "branch_physics/ce_dvertex.json",
        "branch_physics/ce_force_chain.json",
        "branch_physics/ce_share_clock.json",
        "branch_physics/ce_df_gradient.json",
        "branch_physics/ce_df_long.json",
        "branch_physics/ce_df_clock.json",
        "branch_physics/ce_pack_clock.json",
        "branch_physics/ce_localpole.json",
        "branch_physics/ce_fastpole.json",
        "branch_physics/ce_khess.json",
        "branch_physics/ce_cold.json",
        "branch_physics/ce_overlap.json",
        "branch_physics/ce_wstar.json",
        "branch_physics/ce_dring.json",
        "branch_physics/ce_nucresp.json",
        "branch_physics/ce_dephase.json",
        "branch_physics/ce_reuse.json",
        "branch_physics/ce_reuse_ao.json",
        "branch_physics/ce_grad_probe.json",
        "branch_physics/ce_exgrad.json",
        "branch_physics/ce_exgrad_refine.json",
        "branch_physics/ce_dcorr.json",
        "branch_physics/ce_sideband.json",
        "branch_physics/ce_ygauss.json",
        "branch_physics/ce_dispatch6.json",
        "branch_physics/ce_dispatch12.json",
    ]
    return {
        f"docs/{f}": hashlib.sha256((DOC / f).read_bytes()).hexdigest() for f in files
    }


if __name__ == "__main__":
    output = Path(sys.argv[1])
    output.write_text(
        json.dumps(
            dict(sha256=inputs(), data=evidence()),
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
        )
        + "\n"
    )
