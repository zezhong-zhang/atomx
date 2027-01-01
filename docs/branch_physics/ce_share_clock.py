"""Audit matched independent/shared-center runs and two-mode moment timing."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from docs.branch_physics import (
    ce_dvertex,
    ce_live,
    ce_mforce,
    ce_moment,
    ce_outer,
    ce_shared,
    ce_structure,
    ce_thermal,
)

HERE = ce_outer.HERE
ORDER = (False, True, True, False)


def ratio(rows):
    if tuple(x["shared"] for x in rows) != ORDER:
        raise ValueError("expected four arms in ABBA order")
    samples = np.array([x["wall_s"] for x in rows])
    if not (np.isfinite(samples).all() and samples.min() > 0):
        raise ValueError("invalid timing")
    a, b = samples[[0, 3]], samples[[1, 2]]
    load = np.array([y for r in rows for y in r["load"]])
    if (
        any(not len(r["load"]) for r in rows)
        or not np.isfinite(load).all()
        or np.min(load) < 0
    ):
        raise ValueError("missing or invalid load checks")
    ok = bool(np.max(load) < 16)
    return dict(
        arms=rows,
        ratio=float(a.sum() / b.sum()),
        pairs=(a / b).tolist(),
        load_range=[float(load.min()), float(load.max())],
        load_ok=ok,
        tenfold=bool(ok and np.min(a / b) >= 10),
    )


def check(a, b):
    for key in ("source", "control_sha256", "database_sha256"):
        if a[key] != b[key]:
            raise ValueError("source or experimental input mismatch")
    fa, fb = (x["optics"]["frame"] for x in (a, b))
    for key in ("structure", "reference", "radial_sha"):
        if fa[key] != fb[key]:
            raise ValueError("different parent")
    for trial in (a, b):
        points = trial["mode"]["points"]
        if not (
            len(points) == 5
            and [p["q_bohr"] for p in points] == list(ce_live.ce_transmit_sample.Q)
            and (points[0].get("producer") == "shared") == trial["shared_center"]
            and all(
                p["peak_KiB"] < 11 * 2**20
                and p["ground"]["free"]["retained_gradient_Ha"] < 1e-10
                for p in points
            )
        ):
            raise ValueError("invalid stencil")
        if trial["shared_center"] and (
            points[0]["ground"] != trial["optics"]["frame"]["ground"]
            or points[0]["producer_sha256"] != ce_structure.sha(ce_shared.__file__)
        ):
            raise ValueError("unmatched shared frame")
    for u, v in zip(a["mode"]["points"], b["mode"]["points"], strict=True):
        for k in (
            "geometry",
            "basis_coords_sha256",
            "ion_reference",
            "radial_sha",
            "mass_me",
        ):
            if u[k] != v[k]:
                raise ValueError("different coordinate")
        for k in ("basis_sha256", "geometry_sha256", "dipoles", "nao", "naux"):
            if u["ground"][k] != v["ground"][k]:
                raise ValueError("changed ground space")
        for k in ("clamped", "free", "gas", "ghost"):
            if (
                not abs(u["ground"][k]["energy_Ha"] - v["ground"][k]["energy_Ha"])
                < 1e-10
            ):
                raise ArithmeticError("unmatched energy")
    report = {}

    def compare(x, y, path):
        if isinstance(x, dict) and x.keys() == y.keys():
            for k in x:
                if k != "wall_s":
                    compare(x[k], y[k], path + "." + k)
        elif isinstance(x, list):
            for u, v in zip(x, y, strict=True):
                compare(u, v, path)
        elif isinstance(x, float) and isinstance(y, float):
            tol = 1e-6 if path.endswith("cm1") else 1e-10
            if not abs(x - y) < tol:
                raise ArithmeticError((path, x, y))
            name = path.split(".")[0]
            report[name] = max(report.get(name, 0.0), abs(x - y))
        elif x != y:
            raise ValueError("changed observable " + path)

    for k in ("position", "film", "thermal", "ceramic"):
        compare(a[k], b[k], k)
    for k in ("prediction", "clamped"):
        compare(a["optics"][k], b["optics"][k], k)
    for k in ("omega_cm1", "f", "square", "cross", "slopes_cm1_bohr"):
        compare(a["mode"][k], b["mode"][k], k)
    return report


def samples(r):
    """Preserve the three supervisor samples and include all child checks."""
    host = r["load"]
    gas = r["optics"]["ion"]["timing"]["load"]
    probes = [p["load"] for p in r["mode"]["points"]]
    counts = [2 if r["shared_center"] else 3, 3, 3, 3, 3]
    if len(host) != 3 or len(gas) != 2 or list(map(len, probes)) != counts:
        raise ValueError("missing load checks")
    return dict(supervisor=host, gas=gas, probes=probes)


def combine(folder):
    paths = [folder / f"{i}.json" for i in range(4)]
    trials = [json.loads(p.read_bytes()) for p in paths]
    s = ce_live.source()
    if json.loads(json.dumps(s)) != trials[0]["source"]:
        raise ValueError("unmatched code or CPU layout")
    rows = []
    for i, r in enumerate(trials):
        o = r["optics"]
        frame = r["mode"]["points"]
        for j, p in enumerate(frame):
            f = folder / str(i) / f"c16_{j}.npz"
            if ce_structure.sha(f) != p["frame_sha256"]:
                raise ValueError("unmatched frame fingerprint")
            with np.load(f) as a, np.load(folder / "0" / f"c16_{j}.npz") as b:
                for key in ("c", "mu", "diag", "matrix"):
                    np.testing.assert_allclose(a[key], b[key], atol=1e-10, rtol=0)
        snapshot = samples(r)
        rows.append(
            dict(
                shared=r["shared_center"],
                run_sha256=ce_structure.sha(paths[i]),
                wall_s=r["wall_s"],
                cpu_s=r["cpu_s"],
                peak_KiB=r["peak_KiB"],
                load_sources=snapshot,
                load=r["load"]
                + snapshot["gas"]
                + [value for seq in snapshot["probes"] for value in seq],
                gas_s=r["through_gas_s"],
                ground_s=o["through_ground_s"],
                transform_s=o["through_transform_s"],
                optics_s=o["through_optics_s"],
                response_s={
                    key: o["checks"][key] for key in ("gram_s", "solve_s", "check_s")
                },
                probes_s=r["through_probes_s"],
                max_error=check(trials[0], r),
                frames=[p["frame_sha256"] for p in frame],
                ground_peaks=[p["peak_KiB"] for p in frame],
                residual=max(
                    max(x["residual"]) for a in o["checks"]["axes"] for x in a
                ),
            )
        )
    return dict(
        source=s,
        database_sha256=trials[0]["database_sha256"],
        control_sha256=trials[0]["control_sha256"],
        **ratio(rows),
    )


def micro():
    """Time identical FC envelope outputs over nine temperatures. No SCF or I/O."""
    m = json.loads((HERE / "ce_mforce.json").read_bytes())
    t = json.loads((HERE / "ce_joint_light_film.json").read_bytes())["prediction"][
        "thermal"
    ]
    mu = ce_dvertex.central()["dynamic"]
    b = np.zeros((2, *mu.shape), dtype=complex)
    temperatures = (*ce_thermal.T, 295.0)

    def batch(fast):
        return np.array(
            [
                [
                    [line[k] for k in ("population", "area", "center", "sigma")]
                    for line in (
                        ce_moment.resolved(
                            t, m["mode"], m["raw"], temp, mu, b, distinct=False
                        )
                        if fast
                        else ce_mforce.modes(t, m["mode"], temp)
                    )
                ]
                for temp in temperatures
            ]
        )

    ref = batch(False)
    error = np.abs(ref - batch(True)).max(axis=(0, 1))
    if not (np.all(error[:2] < 1e-12) and np.all(error[2:] < 1e-7)):
        raise ArithmeticError("invalid warm up")
    rows = []
    for fast in ORDER:
        load = os.getloadavg()[0]
        start = perf_counter()
        results = [batch(fast) for _ in range(10)]
        wall = perf_counter() - start
        rows.append(dict(shared=fast, wall_s=wall, load=[load, os.getloadavg()[0]]))
        for x in results:
            np.testing.assert_allclose(x, ref, rtol=1e-9, atol=1e-12)
    return dict(
        temperatures=temperatures, repeats=10, error=error.tolist(), **ratio(rows)
    )


if __name__ == "__main__":
    result = combine(Path(sys.argv[1]))
    files = [
        __file__,
        ce_moment.__file__,
        ce_mforce.__file__,
        ce_dvertex.__file__,
        HERE / "ce_mforce.json",
    ]
    result.update(
        sha256={
            str(Path(f).resolve().relative_to(ce_outer.ROOT)): ce_structure.sha(f)
            for f in files
        }
    )
    with ce_live.ce_dispatch.bind(result["source"]["affinity"][:1]):
        result["moments"] = micro()
    ce_structure.dump(sys.argv[2], result)
