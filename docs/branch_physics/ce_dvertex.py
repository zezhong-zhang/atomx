"""Screened Herzberg–Teller control for the CeO16 breathing coordinate.

Keep the same vertical dynamic amplitude, absolute photon energies,
ground preparation, harmonic forces, envelope, sample and transmission
for every comparison. Change only the signed first derivative. The
displaced TDHF solves follow the *local* transition frequencies, so
derivatives include d omega/dq. No derivative of the free-ion GW.
"""

import json
import sys
from pathlib import Path

import numpy as np

from atomx.constants import HARTREE_CM1
from docs.branch_physics import (
    ce_dvertex_point as probe,
)
from docs.branch_physics import (
    ce_hot_dipole,
    ce_structure,
    ce_survey,
    ce_thermal,
    ce_transmit,
    ce_transmit_mode,
    ce_transmit_run,
)

ARCHIVE = Path(__file__).with_suffix(".json")
CASES = ("bare", "exterior_only", "static", "dynamic")


def _read(path):
    return json.loads(path.read_bytes())


def unpack(record):
    re, im = np.asarray(record["real"]), np.asarray(record["imag"])
    if not (
        re.shape == im.shape == (7, 2, 12)
        and all(np.isrealobj(x) and np.isfinite(x).all() for x in (re, im))
    ):
        raise ValueError("expected finite doublet amplitudes")
    return re + 1j * im


def central():
    center = _read(probe.FILM)
    u = np.linalg.eigh(
        np.diag(center["diagonal"]) + ce_survey._lift(center["increment"])
    )[1]
    return ce_transmit_mode._operators(u, np.asarray(center["tensors"]))


def gram(a, b, mode):
    if not a.shape == b.shape == (7, 2, 12):
        raise ValueError("wrong E1 ordering")
    metric = np.asarray(mode["lines_cm1"]) / (3 * HARTREE_CM1)
    return metric * (a.conj() * b).real.sum(axis=-1)


def _check(point, i, mode):
    record = mode["points"][i]
    response = point["response"]
    checks = response["checks"]
    ground = point["ground"]
    if not (
        point["index"] == i
        and point["q_bohr"]
        == record["q_bohr"]
        == (-1 if i == 1 else 1) * mode["step_bohr"]
        and point["frames"]
        == [mode["points"][0]["frame_sha256"], record["frame_sha256"]]
        and point["radial_sha"] == record["radial_sha"]
        and all(
            ground[k] == record["ground"][k]
            for k in ("basis_sha256", "geometry_sha256", "dipoles", "nao", "naux")
        )
        and ground["free"]["retained_gradient_Ha"] < 1e-10
        and len(checks) == 45
        and sorted(response["axes"]) == [1, 2, 3]
        and all(
            len(r["residual"]) == 4 and all(0 <= x < 1e-8 for x in r["residual"])
            for r in checks
        )
        and set(point["amplitudes"]) == set(CASES)
        and len(point["cos2"]) == 12
        and min(point["cos2"]) > 0.5
        and point["peak_KiB"] < 28 * 2**20
    ):
        raise ValueError("unmatched displacement, optical check or basis")
    np.testing.assert_allclose(point["cos2"], record["cos2"], atol=1e-8, rtol=0)
    e = np.asarray(record["attachment_Ha"])
    expected = np.r_[0.0, (e[None, 7:9] - e[:7, None]).ravel()]
    np.testing.assert_allclose(response["omega_Ha"], expected, atol=1e-10, rtol=0)


def slopes(points, mode):
    """Verify both geometries and recover the signed atomic-unit derivatives."""
    a, b = points
    if a["source"] != b["source"]:
        raise ValueError("changed point driver")
    for i, point in enumerate(points, 1):
        _check(point, i, mode)
    return {
        k: (unpack(b["amplitudes"][k]) - unpack(a["amplitudes"][k]))
        / (b["q_bohr"] - a["q_bohr"])
        for k in CASES
    }


def with_slope(mode, mu, dmu):
    """Return only the dynamic-center branch. Remove incompatible bare fields."""
    np.testing.assert_allclose(
        gram(mu, mu, mode), mode["f"]["dynamic"], atol=1e-11, rtol=0
    )
    return dict(
        {
            k: mode[k]
            for k in (
                "omega_cm1",
                "force_cm1_bohr2",
                "gradient_Ha_bohr",
                "step_bohr",
                "mass_me",
                "cell_A",
                "slopes_cm1_bohr",
                "lines_cm1",
                "cluster",
            )
        },
        f={"dynamic": mode["f"]["dynamic"]},
        cross={"dynamic": gram(mu, dmu, mode).tolist()},
        square=gram(dmu, dmu, mode).tolist(),
    )


def derive(points=None):
    """Rebuild a single-mode input to ce_transmit.resolved(..., ht=True)."""
    if points is None:
        record = _read(ARCHIVE)
        points = record["points"]
        center = unpack(record["dynamic_center"])
    else:
        center = central()["dynamic"]
    mode = _read(probe.MODES)["modes"]["16"]
    d = slopes(points, mode)
    _validate_gauge(mode, center, d["bare"])
    return with_slope(mode, center, d["dynamic"])


def _validate_gauge(mode, center, derivative):
    # Energy ordering and norms alone cannot establish signed agreement.
    rebuilt = with_slope(mode, center, derivative)
    for k in ("cross", "square"):
        a, b = rebuilt[k], mode[k]
        if k == "cross":
            a, b = a["dynamic"], b["dynamic"]
        np.testing.assert_allclose(a, b, rtol=1e-7, atol=1e-10)


def pieces(mode, d):
    """Cumulative derivative increments, including their signed interference."""
    parts = np.stack(
        [
            d["bare"],
            d["static"] - d["bare"],
            d["dynamic"] - d["static"],
        ]
    )
    # Static contains the bare vertex and its static environment. The exterior
    # control contains a frequency-dependent bath. Keep its control separate.
    matrix = np.array([[gram(x, y, mode) for y in parts] for x in parts])
    np.testing.assert_allclose(
        matrix.sum((0, 1)),
        gram(d["dynamic"], d["dynamic"], mode),
        atol=1e-13,
        rtol=1e-10,
    )
    return dict(
        order=["bare", "static-bare", "dynamic-static"],
        gram=matrix.tolist(),
    )


def film(thermal, mode, db):
    """Same predeclared optical thicknesses and digitized wavelength grid."""
    meta, nm, y = ce_transmit_run.ce_absorbance.read(db)
    obs = ce_transmit_run.ce_film.read(db)
    if not all(r["metadata"]["scan_id"] == meta["scan_id"] for r in obs.values()):
        raise ValueError("inconsistent sample")
    ref = np.array([1e7 / obs[k]["nm"] for k in ("5d1", "5d2")])
    rows = ce_transmit.resolved(thermal, mode, 295.0, ht=True)
    coarse = ce_transmit.resolved(thermal, mode, 295.0, ht=True, nmax=96)
    error = max(
        abs(a[k] - b[k])
        for a, b in zip(rows, coarse, strict=True)
        for k in ("center", "sigma")
    )
    if not error < 1e-7:
        raise ArithmeticError("unconverged vibrational moments")
    result = ce_transmit_run._scenario(
        rows, nm, y, ref, mode["cell_A"], all_thicknesses=True
    )
    return dict(
        scan_id=meta["scan_id"],
        observed=ce_transmit_run.areas(nm, y),
        branches=[
            {
                k: float(r[k])
                for k in ("center", "sigma", "area", "population", "closure")
            }
            for r in rows
        ],
        cutoff_delta_cm1=error,
        films=result,
    )


def run(points, db, *, dynamic_center=None):
    mode = _read(probe.MODES)["modes"]["16"]
    thermal = _read(probe.FILM)["prediction"]["thermal"]
    baseline = _read(probe.HERE / "ce_thermal.json")
    hot = _read(probe.HERE / "ce_hot_dipole.json")
    trans = _read(probe.HERE / "ce_transmit.json")
    sha = dict(points[0]["source"]["sha256"])
    for entry in (baseline, hot, trans):
        sha.update(entry["sha256"])
    for f in [
        __file__,
        ce_hot_dipole.__file__,
        ce_thermal.__file__,
        ce_transmit_run.__file__,
        *(
            probe.HERE / f"ce_{name}.json"
            for name in ("thermal", "hot_dipole", "transmit")
        ),
    ]:
        path = Path(f).resolve()
        sha[str(path.relative_to(ce_thermal.ce_outer.ROOT))] = ce_structure.sha(path)
    for key, h in sha.items():
        if ce_structure.sha(ce_thermal.ce_outer.ROOT / key) != h:
            raise ValueError(f"changed source {key}")
    center = (
        central() if dynamic_center is None else {"dynamic": unpack(dynamic_center)}
    )
    d = slopes(points, mode)
    variants = {k: with_slope(mode, center["dynamic"], v) for k, v in d.items()}
    _validate_gauge(mode, center["dynamic"], d["bare"])
    absorption = {"condon": baseline["predictions"]["16"]["absorption_cm_1"]["native"]}
    films = {}
    for k, m in variants.items():
        absorption[k] = ce_hot_dipole.partial(thermal, m)
        films[k] = film(thermal, m, db)
    for k in absorption["bare"]:
        np.testing.assert_allclose(
            absorption["bare"][k],
            hot["absorption_cm_1"]["16"][k],
            atol=1e-10,
            rtol=1e-7,
        )
    old = trans["results"]["16"]
    for a, b in zip(
        films["bare"]["films"], old["scenarios"]["bare_slope_295"]["films"], strict=True
    ):
        np.testing.assert_allclose(
            a["substrate_blank"]["values"],
            b["substrate_blank"]["values"],
            atol=1e-10,
            rtol=1e-7,
        )
    obs = ce_thermal.obs.read(db)
    if json.loads(json.dumps(ce_thermal.observation(obs))) != baseline["observed"]:
        raise ValueError("changed thermal observations")
    comparison = ce_thermal.evaluate(dict(absorption_cm_1=absorption), obs)
    return dict(
        sha256=sha,
        database_sha256=ce_structure.sha(db),
        points=points,
        dynamic_center=probe.packed(center["dynamic"]),
        decomposition=pieces(mode, d),
        derivatives={k: probe.packed(v) for k, v in d.items()},
        model=variants["dynamic"],
        films=films,
        observed=baseline["observed"],
        absorption_cm_1=absorption,
        comparison=comparison,
    )


if __name__ == "__main__":
    path = Path(sys.argv[1])
    if path.is_file():
        archive = _read(path)
        result = run(
            archive["points"],
            Path(sys.argv[2]),
            dynamic_center=archive["dynamic_center"],
        )
    else:
        result = run(
            [_read(path / f"point{i}.json") for i in (1, 2)], Path(sys.argv[2])
        )
    ce_structure.dump(sys.argv[3], result)
