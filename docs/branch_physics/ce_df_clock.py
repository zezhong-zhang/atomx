"""Compare fresh CPU and resident runs without confusing kernel and wall time."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np

from docs.branch_physics import (
    ce_df_control,
    ce_df_live,
    ce_live,
    ce_outer,
    ce_share_clock,
    ce_structure,
)

ORDER = (False, True, True, False)


def residual(axes, *, ao=False):
    if len(axes) != 3 or any(len(a) != 15 for a in axes):
        raise ValueError("require three directions and all fifteen frequencies")
    rows = [record for col in axes for record in col]
    r = np.array([x["residual"] for x in rows])
    if not (r.shape == (45, 4) and r.min() >= 0 and r.max() < 1e-8):
        raise ArithmeticError("full residual failure")
    if ao:
        e = np.array([x["active_error"] for x in rows])
        if not (e.shape == (45, 2) and e.min() >= 0 and e.max() < 1e-9):
            raise ArithmeticError("active response failure")
    else:
        for axis in axes:
            if not (
                axis[0]["exchange_skew"] < 1e-10
                and min(x["exchange_skew"] for x in axis[1:]) > 1e-6
                and min(x["polarizability_au"] for x in axis) > 0
            ):
                raise ArithmeticError("invalid optical response")
    return r.max(axis=0).tolist()


def check_grid(checks, reference):
    """Require the signed Cartesian order, every shift and all projected residuals."""
    w = np.asarray(checks["omega_Ha"])
    rel = np.asarray([row["relative"] for row in checks["krylov"]])
    if not (
        w.shape == (15,)
        and w[0] == 0
        and len(np.unique(w)) == 15
        and np.isfinite(w).all()
        and np.allclose(w, reference["omega_Ha"], rtol=0, atol=1e-12)
        and checks["irreps"] == reference["irreps"]
        and sorted(checks["irreps"]) == [1, 2, 3]
        and checks["sizes"] == reference["sizes"]
        and rel.shape == (3, 15)
        and rel.min() >= 0
        and rel.max() < 1e-13
    ):
        raise ValueError("different optical space or incomplete frequency grid")
    return residual(checks["axes"])


def summary(arms):
    if tuple(row["resident"] for row in arms) != ORDER:
        raise ValueError("require CPU CUDA CUDA CPU")
    wall = np.array([x["wall_s"] for x in arms])
    load = np.array([x["load"] for x in arms])
    if not (
        load.shape == (4, 19)
        and np.isfinite(load).all()
        and load.min() >= 0
        and np.isfinite(wall).all()
        and wall.min() > 0
    ):
        raise ValueError("incomplete or invalid clocks")
    a, b = wall[[0, 3]], wall[[1, 2]]
    pairs = a / b
    ok = bool(load.max() < 16)
    return dict(
        pairs=pairs.tolist(),
        elapsed_ratio=float(a.sum() / b.sum()),
        load_range=[float(load.min()), float(load.max())],
        load_ok=ok,
        tenfold=bool(
            ok and pairs.min() >= 10 and all(x["raw_absolute_ok"] for x in arms)
        ),
    )


def compare(base, trial):
    """Preserve the old raw gate, report relative errors of derived ratios too.

    In the ion-only 340 nm channel, division by an almost-dark cold
    intensity gives a diagnostic near 1e29. The unit in its last place
    already exceeds the old absolute threshold. Keep the old verdict and
    check the actual absorption arrays and every other observable unchanged.
    """
    energy = base["optics"]["ion"]
    other = trial["optics"]["ion"]
    if energy["reference"] != other["reference"]:
        raise ValueError("changed atomic reference")
    if energy["lines"].keys() != other["lines"].keys():
        raise ValueError("different gas transitions")
    for key, row in energy["lines"].items():
        c = other["lines"][key]
        if (
            row["measured_nm"] != c["measured_nm"]
            or not abs(c["theory_cm1"] - row["theory_cm1"]) < 1e-6
        ):
            raise ArithmeticError("changed atomic observable")
    a, b = (dict(row, ceramic=copy.deepcopy(row["ceramic"])) for row in (base, trial))
    diagnostics = []
    for case, record in a["ceramic"].items():
        x = record["scores"]["ce"]["channels"][0]
        y = b["ceramic"][case]["scores"]["ce"]["channels"][0]
        for k in ("mae", "hot_over_cold"):
            scale = max(1.0, abs(x[k]))
            diagnostics.append(
                dict(
                    case=case,
                    key=k,
                    cpu=x[k],
                    trial=y[k],
                    absolute=abs(x[k] - y[k]),
                    relative=abs(x[k] - y[k]) / scale,
                )
            )
            x[k] /= scale
            y[k] /= scale
    agreement = ce_share_clock.check(a, b)
    strict = all(d["absolute"] < 1e-10 for d in diagnostics)
    if strict:
        ce_share_clock.check(base, trial)
    return agreement, diagnostics, strict


def splitting_bound(prediction, observed):
    """Necessary interval for E2-E1 if both absolute errors are within one percent.

    No parameter is chosen or applied. The difference removes every common
    energy zero, including an arbitrary sample-specific rigid translation.
    """
    calc, obs = (np.asarray(x, dtype=float) for x in (prediction, observed))
    for row in (calc, obs):
        if row.shape != (2,) or not (np.isfinite(row).all() and 0 < row[0] < row[1]):
            raise ValueError("require two ordered positive band positions")
    delta, target = (float(row[1] - row[0]) for row in (calc, obs))
    radius = 0.01 * float(obs.sum())
    return dict(
        calculated_cm1=delta,
        observed_cm1=target,
        allowed_cm1=[target - radius, target + radius],
        minimum_decrease_cm1=max(0.0, delta - target - radius),
        minimum_increase_cm1=max(0.0, target - delta - radius),
    )


def combine(folder):
    paths = [folder / "clock" / f"{i}.json" for i in range(4)]
    runs = [json.loads(p.read_bytes()) for p in paths]
    src = json.loads(json.dumps(ce_live.source()))
    extra = ce_df_live.source()
    base = runs[0]
    if src != base["source"]:
        raise ValueError("replay with matching affinity and sources")
    arms = []
    for i, (r, resident) in enumerate(zip(runs, ORDER, strict=True)):
        if not (
            r["shared_center"] is True
            and r["resident_source"] == (extra if resident else None)
        ):
            raise ValueError("unexpected timing arm")
        err, ratios, strict = compare(base, r)
        o = r["optics"]
        checks = o["checks"]
        if not (
            checks["sizes"] == [10416] * 4
            and r["reference_error"]["tensors"] < 1e-9
            and max(r["reference_error"][k] for k in ("diagonal", "increment")) < 1e-10
            and len(r["through_probes_s"]) == (4 if resident else 2)
            and r["wall_s"] >= max([o["through_optics_s"], *r["through_probes_s"]])
        ):
            raise ValueError("incompatible optical or timing scope")
        snapshots = []
        frame_error = {k: 0.0 for k in ("c", "mu", "diag", "matrix")}
        for j, point in enumerate(r["mode"]["points"]):
            path = folder / "clock" / str(i) / f"c16_{j}.npz"
            digest = ce_structure.sha(path)
            if digest != point["frame_sha256"]:
                raise ValueError("probe fingerprint mismatch")
            with np.load(path) as f, np.load(folder / "clock" / "0" / path.name) as a:
                for k in frame_error:
                    new, old = f[k], a[k]
                    np.testing.assert_allclose(
                        new, old, atol=1e-10, rtol=0, equal_nan=False
                    )
                    frame_error[k] = max(frame_error[k], float(np.max(abs(new - old))))
            snapshots.append(digest)
        load = ce_share_clock.samples(r)
        if resident and not (
            0
            < checks["peak_allocated_bytes"]
            <= checks["peak_reserved_bytes"]
            < 34 * 2**30
        ):
            raise MemoryError("invalid peak GPU budget")
        absorption = r["thermal"]["absorption_cm_1"]
        film = r["film"]
        (ten_um,) = [
            v
            for v in film["scenarios"]["condon_295"]["films"]
            if v["thickness_um"] == 10
        ]
        channel = ten_um["substrate_blank"]
        if not (
            film["scan_id"] == r["position"]["scan"]
            and len(film["nm"]) == len(channel["values"]) == 56
        ):
            raise ValueError("unexpected film sampling")
        arms.append(
            dict(
                resident=resident,
                wall_s=r["wall_s"],
                cpu_s=r["cpu_s"],
                peak_KiB=r["peak_KiB"],
                load=r["load"] + load["gas"] + sum(load["probes"], []),
                gas_s=r["through_gas_s"],
                ground_s=o["through_ground_s"],
                transform_s=o["through_transform_s"],
                optics_s=o["through_optics_s"],
                probes_s=r["through_probes_s"],
                ground_by_point_s=[
                    pt["ground"]["wall_s"] for pt in r["mode"]["points"]
                ],
                probe_lag_s=max(r["through_probes_s"]) - o["through_optics_s"],
                frame_sha256=snapshots,
                frame_error=frame_error,
                scf_residual_Ha=[
                    pt["ground"]["free"]["retained_gradient_Ha"]
                    for pt in r["mode"]["points"]
                ],
                raw_sha256=ce_structure.sha(paths[i]),
                reference_error=r["reference_error"],
                max_difference=err,
                ion_ratios=ratios,
                raw_absolute_ok=strict,
                gas_reference=o["ion"]["reference"],
                gas_timing=o["ion"]["timing"],
                gas_lines=o["ion"]["lines"],
                film_condon_295_10um=channel,
                film_scan=film["scan_id"],
                film_observed=film["observed"],
                thermal_total=r["ceramic"]["native"]["scores"]["total"],
                absorption=absorption,
                absorption_error_cm_1={
                    case: float(
                        np.max(
                            np.abs(
                                np.array(row["total"])
                                - base["thermal"]["absorption_cm_1"][case]["total"]
                            )
                        )
                    )
                    for case, row in absorption.items()
                },
                checks=checks,
                residual=check_grid(checks, base["optics"]["checks"]),
            )
        )
    controls = {}
    for key in ("film", "paterek", "film_aug"):
        trial = json.loads((folder / f"{key}.json").read_bytes())
        if not (
            trial["key"] == key
            and trial["source"]["resident"] == extra
            and trial["source"]["ao_sha256"] == ce_structure.sha(ce_df_control.__file__)
            and trial["reference_sha256"]
            == ce_structure.sha(ce_outer.HERE / f"ce_joint_light_{key}.json")
            and trial["database_sha256"] == base["database_sha256"]
            and max(trial["signed_error"]) < 1e-9
        ):
            raise ValueError("mismatched optical replay")
        ref = json.loads((ce_outer.HERE / f"ce_joint_light_{key}.json").read_bytes())
        if key != "film" and trial["frame_sha"] != ref["frame"]["frame_sha"]:
            raise ValueError("different stationary frame")
        trial["residual"] = check_grid(trial["checks"], ref["checks"])
        if not (
            0
            < trial["checks"]["peak_allocated_bytes"]
            <= trial["checks"]["peak_reserved_bytes"]
            < 34 * 2**30
        ):
            raise MemoryError("invalid control GPU budget")
        if key == "film":
            trial["ao_residual"] = residual(trial["ao"], ao=True)
            for arm in arms[1:3]:
                if any(
                    arm["checks"]["df"][k] != trial["df"][k]
                    for k in ("sha256", "basis_id", "packed_bytes")
                ):
                    raise ValueError("different DF tensor")
        trial["splitting"] = splitting_bound(
            trial["bands_cm1"], trial["experiment"]["observed_cm1"]
        )
        controls[key] = trial
    return dict(
        source=src,
        control_sha256=base["control_sha256"],
        resident_source=extra,
        database_sha256=base["database_sha256"],
        clock_sha256=ce_structure.sha(__file__),
        arms=arms,
        controls=controls,
        **summary(arms),
    )


if __name__ == "__main__":
    ce_structure.dump(sys.argv[2], combine(Path(sys.argv[1])))
