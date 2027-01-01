"""Combine the two independently screened coordinate directions, then score.

The film electronic frame and nuclear Hamiltonian are frozen before the
ceramic absorption experiment is read. This is a retrospective transfer.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from docs.branch_physics import (
    ce_ceiling,
    ce_dvertex,
    ce_mforce,
    ce_moment,
    ce_opposed,
    ce_outer,
    ce_structure,
    ce_thermal,
    ce_transmit_run,
)

HERE = ce_outer.HERE
CASES = ("condon", "bare", "static", "dynamic")


def read(name):
    return json.loads((HERE / f"ce_{name}.json").read_bytes())


def _opposed(points, force):
    a, b = points
    if a["source"] != b["source"]:
        raise ValueError("different opposed probe solvers")
    rows = {(p["q_bohr"], p["s_bohr"]): p for p in force["rows"]}
    h = force["raw"]["step_bohr"]
    for i, point in enumerate((a, b)):
        row = rows[0.0, (2 * i - 1) * h]
        ref = rows[0.0, 0.0]
        r = point["response"]
        if not (
            point["index"] == i
            and point["s_bohr"] == row["s_bohr"]
            and point["frames"] == [ref["frame_sha256"], row["frame_sha256"]]
            and point["radial_sha"] == ref["radial_sha"] == row["radial_sha"]
            and point["peak_KiB"] < 28 * 2**20
            and min(point["cos2"]) > 0.5
            and point["ground"]["free"]["retained_gradient_Ha"] < 1e-10
            and all(
                point["ground"][k] == row["ground"][k]
                for k in ("basis_sha256", "geometry_sha256", "dipoles", "nao", "naux")
            )
            and sorted(r["axes"]) == [1, 2, 3]
            and len(r["checks"]) == 45
            and np.all(np.asarray([c["residual"] for c in r["checks"]]) < 1e-8)
        ):
            raise ValueError("opposed probe does not match geometry or response")
        e = np.array(row["attachment_Ha"])
        w = np.r_[0.0, (e[None, 7:9] - e[:7, None]).ravel()]
        np.testing.assert_allclose(w, r["omega_Ha"], atol=1e-10, rtol=0)
        np.testing.assert_allclose(row["cos2"], point["cos2"], atol=1e-8, rtol=0)
    return {
        k: (
            ce_dvertex.unpack(b["amplitudes"][k])
            - ce_dvertex.unpack(a["amplitudes"][k])
        )
        / (2 * h)
        for k in CASES[1:]
    }


def combine(force, radial, points):
    mode = force["mode"]
    opp = _opposed(points, force)
    ref = read("transmit_modes")["modes"]["16"]
    q = ce_dvertex.slopes(radial["points"], ref)
    if (
        ref["step_bohr"] != force["raw"]["step_bohr"]
        or radial["points"][0]["frames"][0] != points[0]["frames"][0]
    ):
        raise ValueError("inconsistent central frames")
    mu = ce_dvertex.unpack(radial["dynamic_center"])
    deriv = {k: np.stack([q[k], opp[k]]) for k in opp}
    bare = np.array(
        [ce_dvertex.unpack(mode["derivatives"][k]) for k in ("breathing", "opposed")]
    )
    np.testing.assert_allclose(bare, deriv["bare"], rtol=0, atol=1e-8)
    for k in deriv:
        np.testing.assert_allclose(
            q[k], ce_dvertex.unpack(radial["derivatives"][k]), atol=1e-12, rtol=0
        )
    return mu, dict(condon=np.zeros_like(bare), **deriv)


def predict(force, mu, deriv):
    thermal = read("joint_light_film")["prediction"]["thermal"]
    mode, raw = force["mode"], force["raw"]
    output = {}
    controls = []
    for distinct in (False, True):
        for tag in CASES:
            name = ("distinct_" if distinct else "common_") + tag
            sequence = []
            for t in (*ce_thermal.T, 295.0):
                rows = ce_moment.resolved(
                    thermal, mode, raw, t, mu, deriv[tag], distinct=distinct
                )
                if tag == "condon":
                    ref = (
                        ce_mforce.quadratic(thermal, mode, raw, t)
                        if distinct
                        else ce_mforce.modes(thermal, mode, t)
                    )
                    for a, b in zip(rows, ref, strict=True):
                        for key in ("area", "population", "center", "sigma"):
                            if not np.isclose(a[key], b[key], rtol=1e-9, atol=1e-12):
                                raise ArithmeticError("Condon control mismatch")
                        controls.extend(abs(a[k] - b[k]) for k in ("center", "sigma"))
                sequence.append(rows)
            output[name] = sequence
    output["external_first"] = [
        ce_thermal.ce_transmit_multi.transfer(v, t)
        for v, t in zip(output["distinct_dynamic"], (*ce_thermal.T, 295.0), strict=True)
    ]
    return output, float(max(controls))


def evaluate(results, cell, db):
    m, nm, signal = ce_transmit_run.ce_absorbance.read(db)
    p = ce_transmit_run.ce_film.read(db)
    if any(v["metadata"]["scan_id"] != m["scan_id"] for v in p.values()):
        raise ValueError("different samples in trace and positions")
    ref = np.array([1e7 / p[k]["nm"] for k in ("5d1", "5d2")])
    y = ce_thermal.obs.read(db)
    thermal = {}
    films = {}
    ceilings = {}
    for name, seq in results.items():
        ceilings[name] = [ce_ceiling.bound(row, cell) for row in seq[:-1]]
        for variant in (
            ("native", "fixed_e", "fixed_ph")
            if name == "distinct_dynamic"
            else ("native",)
        ):
            samples = []
            for row in seq[:-1]:
                lines = [
                    dict(s, population=p["population"])
                    for s, p in zip(
                        seq[0] if variant == "fixed_ph" else row,
                        seq[0] if variant == "fixed_e" else row,
                        strict=True,
                    )
                ]
                samples.append(ce_thermal.alpha(lines, cell))
            label = name if variant == "native" else name + "_" + variant
            thermal[label] = {
                k: np.array([s[k] for s in samples]).tolist() for k in samples[0]
            }
        cases = ce_transmit_run._scenario(
            seq[-1], nm, signal, ref, cell, all_thicknesses=True
        )
        films[name] = dict(branches=seq[-1], cases=cases)
    # Use the same total wave index for the loss of each branch. Retain
    # model populations and branch identities, not digitized marker values.
    attribution = [
        dict(
            temperature_K=int(t),
            branches=seq,
            alpha_cm_1=ce_mforce.contributions(seq, cell).tolist(),
        )
        for t, seq in zip(ce_thermal.T, results["distinct_dynamic"][:-1], strict=True)
    ]
    return dict(
        attribution=attribution,
        ceilings=ceilings,
        thermal=thermal,
        comparison=ce_thermal.evaluate(dict(absorption_cm_1=thermal), y),
        observed=ce_thermal.observation(y),
        film=dict(
            scan_id=m["scan_id"],
            nm=nm.tolist(),
            observed_cm1=ref.tolist(),
            observed=ce_transmit_run.areas(nm, signal),
            cases=films,
        ),
    )


def report(points, db):
    force = read("mforce")
    radial = read("dvertex")
    before = ce_structure.sha(db)
    if not before == force["database_sha256"] == radial["database_sha256"]:
        raise ValueError("different experimental databases")
    mu, deriv = combine(force, radial, points)
    results, control = predict(force, mu, deriv)
    score = evaluate(results, force["mode"]["cell_A"], db)
    sha = dict(points[0]["source"]["sha256"])
    files = [
        __file__,
        ce_ceiling.__file__,
        ce_moment.__file__,
        ce_thermal.ce_transmit.__file__,
        ce_thermal.ce_transmit_multi.__file__,
        ce_thermal.obs.__file__,
        ce_thermal.obs.FACTS,
        ce_transmit_run.ce_weight.__file__,
        ce_transmit_run.ce_film.__file__,
        ce_transmit_run.ce_film.FACTS,
        ce_transmit_run.ce_absorbance.__file__,
        ce_transmit_run.ce_absorbance.TABLE,
        ce_opposed.__file__,
        ce_dvertex.__file__,
        ce_mforce.__file__,
        ce_thermal.__file__,
        ce_transmit_run.__file__,
    ]
    for path in [
        *files,
        *[
            HERE / f"ce_{key}.json"
            for key in (
                "mforce",
                "dvertex",
                "transmit_modes",
                "joint_light_film",
                "transmit_yag",
                "transmit_phonons",
            )
        ],
    ]:
        p = Path(path).resolve()
        sha[str(p.relative_to(ce_outer.ROOT))] = ce_structure.sha(p)
    if before != ce_structure.sha(db) or any(
        ce_structure.sha(ce_outer.ROOT / k) != h for k, h in sha.items()
    ):
        raise ValueError("changed sources")
    return dict(
        sha256=sha,
        database_sha256=before,
        opposed=points,
        control_cm1=control,
        derivative_norm={
            k: np.linalg.norm(v.reshape(2, -1), axis=1).tolist()
            for k, v in deriv.items()
        },
        **score,
    )


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    points = (
        json.loads(folder.read_bytes())["opposed"]
        if folder.is_file()
        else [json.loads((folder / f"opp{i}.json").read_bytes()) for i in (0, 1)]
    )
    ce_structure.dump(sys.argv[3], report(points, Path(sys.argv[2])))
