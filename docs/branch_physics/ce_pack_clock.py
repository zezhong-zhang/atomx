"""Matched fresh-process A/B/B/A. Preserve all failures of the old raw gate."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from docs.branch_physics import (
    ce_df_clock,
    ce_df_control,
    ce_df_live,
    ce_live,
    ce_outer,
    ce_pack_oracle,
    ce_share_clock,
    ce_structure,
)

sha = ce_structure.sha


def differences(a, b):
    """Original absolute tolerances. Never normalize away a failed comparison."""
    worst = {}

    def walk(x, y, path):
        if isinstance(x, dict) and isinstance(y, dict) and x.keys() == y.keys():
            for key in x:
                if key != "wall_s":
                    walk(x[key], y[key], path + "." + key)
        elif isinstance(x, list) and isinstance(y, list):
            for u, v in zip(x, y, strict=True):
                walk(u, v, path)
        elif isinstance(x, float) and isinstance(y, float):
            tol = 1e-6 if path.endswith("cm1") else 1e-10
            err = abs(x - y)
            if not np.isfinite(err):
                raise ValueError(path)
            if err > worst.get(path, {}).get("abs", 0):
                worst[path] = dict(
                    abs=err, relative_to_scale=err / max(1.0, abs(x)), a=x, b=y, tol=tol
                )
        elif x != y:
            raise ValueError("different observable " + path)

    for k in ("position", "film", "thermal", "ceramic"):
        walk(a[k], b[k], k)
    for k in ("prediction", "clamped"):
        walk(a["optics"][k], b["optics"][k], k)
    for k in ("omega_cm1", "f", "square", "cross", "slopes_cm1_bohr"):
        walk(a["mode"][k], b["mode"][k], k)
    return {k: v for k, v in worst.items() if v["abs"] >= v["tol"]}


def sensitivity(a, b):
    """Isolate curvature sensitivity after scoring. Never use a hybrid for fitting."""

    def total(row):
        return np.asarray(row["absorption_cm_1"]["native"]["total"])

    def diff(x, y):
        return float(np.max(abs(total(x) - total(y))))

    mode = b["mode"]
    thermal = b["optics"]["prediction"]["thermal"]
    ref = a["thermal"]
    replay = ce_live.ce_thermal.predict(thermal, mode)
    if not diff(replay, b["thermal"]) < 1e-10:
        raise ArithmeticError("cannot replay thermal observable")
    key = "force_cm1_bohr2"
    held = ce_live.ce_thermal.predict(thermal, dict(mode, **{key: a["mode"][key]}))
    pot = [p["potential_Ha"] for p in mode["points"]]
    return dict(
        potential_Ha=pot,
        step_bohr=mode["step_bohr"],
        mass_me=mode["mass_me"],
        force_cm1_bohr2=mode[key],
        native_error_cm_1=diff(replay, ref),
        fixed_force_error_cm_1=diff(held, ref),
    )


def audit(path, refpath, r, a, batch):
    for k in ("source", "control_sha256", "database_sha256"):
        if r[k] != a[k]:
            raise ValueError("source or experimental input changed")
    optics = r["optics"]
    for k in ("structure", "reference", "radial_sha"):
        if optics["frame"][k] != a["optics"]["frame"][k]:
            raise ValueError("different central frame")
    if optics["ion"]["lines"] != a["optics"]["ion"]["lines"]:
        raise ValueError("different gas lines")
    checks = optics["checks"]
    pts = r["mode"]["points"]
    errors = r["reference_error"]
    if not (
        r["shared_center"] is True
        and checks["sizes"] == [10416] * 4
        and 0
        < checks["peak_allocated_bytes"]
        <= checks["peak_reserved_bytes"]
        < 34 * 2**30
        and len(r["through_probes_s"]) == (1 if batch else 4)
        and r["wall_s"] >= max(optics["through_optics_s"], *r["through_probes_s"])
        and 0 <= errors["tensors"] < 1e-9
        and all(0 <= errors[k] < 1e-10 for k in ("diagonal", "increment"))
        and [p["q_bohr"] for p in pts] == list(ce_live.ce_transmit_sample.Q)
        and pts[0]["ground"] == optics["frame"]["ground"]
        and pts[0]["producer"] == ("batch" if batch else "shared")
    ):
        raise ArithmeticError("incompatible timing arm or signed optics")
    residual = ce_df_clock.check_grid(checks, a["optics"]["checks"])
    frame_error = {k: 0.0 for k in ("c", "mu", "diag", "matrix")}
    delta = []
    for j, (u, v) in enumerate(zip(a["mode"]["points"], pts, strict=True)):
        for k in (
            "geometry",
            "basis_coords_sha256",
            "ion_reference",
            "radial_sha",
            "mass_me",
        ):
            if u[k] != v[k]:
                raise ValueError("different coordinate")
        g = v["ground"]
        for k in ("basis_sha256", "geometry_sha256", "dipoles", "nao", "naux"):
            if g[k] != u["ground"][k]:
                raise ValueError("different SCF space")
        if not (
            (g["nao"], g["naux"], g["dipoles"]) == (541, 2774, 152)
            and abs(g["free"]["electrons"] - 186) < 1e-9
            and g["free"]["retained_gradient_Ha"] < 1e-10
            and g["free"]["dipole_residual"] < 1e-10
        ):
            raise ArithmeticError("stationarity")
        delta.append(
            [
                g[k]["energy_Ha"] - u["ground"][k]["energy_Ha"]
                for k in ("clamped", "free", "gas", "ghost")
            ]
        )
        frame = path.with_suffix("") / f"c16_{j}.npz"
        if sha(frame) != v["frame_sha256"]:
            raise ValueError("probe fingerprint mismatch")
        with (
            np.load(frame) as new,
            np.load(refpath.with_suffix("") / frame.name) as old,
        ):
            for k in frame_error:
                np.testing.assert_allclose(
                    new[k], old[k], rtol=0, atol=1e-10, equal_nan=False
                )
                frame_error[k] = max(
                    frame_error[k], float(np.max(abs(new[k] - old[k])))
                )
    if not np.max(np.abs(delta)) < 1e-10:
        raise ArithmeticError("unmatched ground energy")
    if batch:
        profile = r["profile"]
        stages = profile["stages"]
        if not (
            len(r["load"]) == 5
            and len(optics["ion"]["timing"]["load"]) == 2
            and set(stages) == {"ghost", "clamp", "relax"}
            and profile["shared_shape"] == [1606, 15051]
            and profile["saved_values"] == 96687624
            and max(profile["factor_peak"], profile["transform_peak"]) < 34 * 2**30
            and sum(r["peak_KiB"]) < 62 * 2**20
        ):
            raise ValueError("joint geometry budget or missing clock")
        load = (
            r["load"]
            + optics["ion"]["timing"]["load"]
            + [s["load"] for s in stages.values()]
        )
    else:
        children = ce_share_clock.samples(r)
        if not all(p["peak_KiB"] < 11 * 2**20 for p in pts):
            raise MemoryError("scalar worker cap")
        load = r["load"] + children["gas"] + sum(children["probes"], [])
    film = r["film"]
    (channel,) = [
        v["substrate_blank"]
        for v in film["scenarios"]["condon_295"]["films"]
        if v["thickness_um"] == 10
    ]
    absorption = r["thermal"]["absorption_cm_1"]["native"]["total"]
    if not (
        film["scan_id"] == r["position"]["scan"]
        and len(film["nm"]) == len(channel["values"]) == 56
        and np.shape(absorption) == (8, 2)
    ):
        raise ValueError("experimental grid")
    return dict(
        shared=batch,
        raw_sha256=sha(path),
        load=load,
        wall_s=r["wall_s"],
        cpu_s=r["cpu_s"],
        peak_KiB=r["peak_KiB"],
        through_probes_s=r["through_probes_s"],
        gas_s=r["through_gas_s"],
        ground_s=optics["through_ground_s"],
        optics_s=optics["through_optics_s"],
        profile=r.get("profile"),
        preparation_s=[p["ground"]["timing"]["prepared_s"] for p in pts]
        if batch
        else [],
        delta_Ha=delta,
        scf_residual_Ha=[p["ground"]["free"]["retained_gradient_Ha"] for p in pts],
        frame_error=frame_error,
        frame_sha256=[p["frame_sha256"] for p in pts],
        checks=checks,
        residual=residual,
        reference_error=errors,
        omega_cm1=r["mode"]["omega_cm1"],
        film_condon_295_10um=channel,
        film_observed=film["observed"],
        absorption_cm_1=absorption,
        sensitivity=sensitivity(a, r),
        raw_failures=differences(a, r),
    )


def validate_oracle(data, parent, digest):
    if not (
        data["parent_sha256"] == digest
        and data["payload_sha256"] == parent["oracle_sha256"]
        and data["sha256"] == sha(ce_pack_oracle.__file__)
        and data["control_sha256"] == sha(ce_df_control.__file__)
        and set(data["ground"]) == set(map(str, range(5)))
    ):
        raise ValueError("unmatched PySCF control")
    jk = np.array(
        [[row[k] for k in ("free", "ghost")] for row in data["ground"].values()]
    )
    if not (jk.shape == (5, 2, 2) and jk.min() >= 0 and jk.max() < 1e-9):
        raise ArithmeticError("ground J/K mismatch")
    return dict(
        jk_max=jk.max(axis=(0, 1)).tolist(),
        residual=ce_df_clock.residual(data["ao"], ao=True),
        active_max=np.asarray(
            [[r["active_error"] for r in axis] for axis in data["ao"]]
        )
        .max(axis=(0, 1))
        .tolist(),
    )


def combine(folder):
    paths = [folder / "clock" / f"{i}.json" for i in range(4)]
    rows = [json.loads(p.read_bytes()) for p in paths]
    a = rows[0]
    if not (
        a["source"] == json.loads(json.dumps(ce_live.source()))
        and a["control_sha256"] == sha(ce_outer.HERE / "ce_joint_light_film.json")
    ):
        raise ValueError("changed software, control or affinity")
    arms = []
    for p, r, b in zip(paths, rows, ce_df_clock.ORDER, strict=True):
        if not (
            ce_pack_oracle.matches(r["resident_source"])
            if b
            else r["resident_source"] == ce_df_live.source()
        ):
            raise ValueError("wrong backend")
        arms.append(audit(p, paths[0], r, a, b))
    if rows[1]["resident_source"] != rows[2]["resident_source"]:
        raise ValueError("different B sources")
    perf = ce_share_clock.ratio(arms)
    perf["raw_absolute_ok"] = not any(r["raw_failures"] for r in arms)
    perf["tenfold"] &= perf["raw_absolute_ok"]
    oracle = json.loads((folder / "oracle.json").read_bytes())
    control = validate_oracle(oracle, rows[1], sha(paths[1]))
    pilot = folder / "pilot" / "1.json"
    old = json.loads(pilot.read_bytes()) if pilot.exists() else None
    return dict(
        sha256=sha(__file__),
        source=a["source"],
        resident_source=rows[1]["resident_source"],
        replay_source=ce_pack_oracle.ce_pack_run.source(),
        database_sha256=a["database_sha256"],
        control_sha256=a["control_sha256"],
        ion_lines=a["optics"]["ion"]["lines"],
        position=a["position"],
        oracle=oracle,
        control=control,
        pilot=None
        if old is None
        else dict(
            sha256=sha(pilot),
            source=old["resident_source"],
            profile=old["profile"],
            wall_s=old["wall_s"],
            reference_error=old["reference_error"],
            preparation_s=max(
                p["ground"]["timing"]["prepared_s"] for p in old["mode"]["points"]
            ),
        ),
        **perf,
    )


if __name__ == "__main__":
    ce_structure.dump(sys.argv[2], combine(Path(sys.argv[1])))
