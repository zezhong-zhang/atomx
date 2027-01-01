"""CeO16 two-coordinate local model and independent Condon controls.

Both radial combinations of the two oxygen shells are active. Curvatures
are those of the embedded 186-electron host plus the lowest attachment
eigenvalue. All electronic states share that quadratic form. A common
linear counterforce holds the imposed reference structure. Absolute
force residuals and changes of curvature are reported independently.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from atomx.constants import HARTREE_CM1
from atomx.embedding import vibronic
from docs.branch_physics import (
    ce_aimp,
    ce_mutual,
    ce_outer,
    ce_structure,
    ce_survey,
    ce_thermal,
    ce_transmit,
    ce_transmit_mode,
    ce_transmit_run,
)
from docs.branch_physics import ce_mforce_sample as sample

HERE = ce_outer.HERE
KEYS = ("breathing", "opposed")


def _extra(folder, i):
    path = folder / f"probe{i}.npz"
    row = json.loads(path.with_suffix(".json").read_bytes())
    q, s = sample.STEPS[i]
    shape, meta = ce_outer.structure("film")
    shape = sample.shift(shape, q, s)
    m = ce_mutual._molecule(
        shape, ce_aimp.centers(shape, 8), sample.radial.BASIS, "cc-pvdz", False
    )
    if not (
        row["q_bohr"] == q
        and row["s_bohr"] == s
        and row["geometry"] == meta
        and row["frame_sha256"] == ce_structure.sha(path)
        and hashlib.sha256(m.atom_coords().tobytes()).hexdigest()
        == row["basis_coords_sha256"]
        and row["peak_KiB"] <= 9.5 * 2**20
    ):
        raise ValueError("changed anti-phase probe or resource cap")
    with np.load(path) as f:
        return row, m, dict(f)


def _frames(radial, extra, optical, count):
    """Polar alignment in each doublet, with an independent q-axis check."""
    from pyscf import gto

    ref = optical["frame"]
    provenance = (sample.radial.source(), sample.source())
    _, u = np.linalg.eigh(
        np.diag(optical["diagonal"]) + ce_survey._lift(optical["increment"])
    )
    terms = np.array(optical["tensors"])
    central = ce_transmit_mode._operators(u, terms)["bare"]
    points = []
    amplitudes = {}
    for i in range(5 + count):
        row, m, y = (
            ce_transmit_mode._read(radial, 16, i) if i < 5 else _extra(extra, i - 5)
        )
        src = row.pop("source")
        expected = json.loads(json.dumps(provenance[int(i >= 5)]))
        expected["affinity"] = src["affinity"]
        gr = row["ground"]
        if not (
            src == expected
            and len(src["affinity"]) == 2
            and set(src["threads"].values()) == {"1"}
            and row["ion_reference"] == ref["reference"]
            and row["radial_sha"] == ref["radial_sha"]
            and row["mass_me"] == sample.radial.ce_ct_vib._mass()
            and row["cluster"] == 16
            and row["geometry"] == ref["structure"]
            and gr["free"]["retained_gradient_Ha"] < 1e-10
            and gr["free"]["dipole_residual"] < 1e-10
            and gr["gas"]["gradient_Ha"] < 1e-10
            and gr["ghost"]["gradient_Ha"] < 1e-10
            and gr["dipoles"] == 152
            and abs(gr["free"]["electrons"] - 186) < 1e-9
            and max(row["replay"].values()) < 1e-9
            and np.array_equal(y["diag"], optical["diagonal"])
        ):
            raise ValueError("mixed source or unverified electronic frame")
        ev, v = np.linalg.eigh(np.diag(y["diag"]) + ce_survey._lift(y["matrix"]))
        if np.max(abs(ev[::2] - ev[1::2])) >= 1e-11:
            raise ValueError("split Kramers doublet")
        if i == 0:
            m0, c0 = m, y["c"]
            if not (
                np.max(abs(y["matrix"] - optical["increment"])) < 1e-10
                and np.max(abs(y["mu"] - terms[0, 0])) < 1e-10
                and all(
                    abs(gr[k]["energy_Ha"] - ref["ground"][k]["energy_Ha"]) < 1e-8
                    for k in ("free", "ghost", "gas")
                )
            ):
                raise ValueError("changed central frame")
        cross = c0.T @ gto.intor_cross("int1e_ovlp", m0, m) @ y["c"]
        transported, weights = ce_transmit_mode.align(u, v, ce_survey._spin_map(cross))
        if i < 5:
            row["s_bohr"] = 0.0
        key = (row["q_bohr"], row["s_bohr"])
        amplitudes[key] = ce_transmit_mode.amplitude(transported, y["mu"])
        points.append(
            dict(
                row,
                affinity=src["affinity"],
                cos2=weights,
                attachment_Ha=ev[:18:2].tolist(),
            )
        )
    if not np.linalg.norm(amplitudes[0.0, 0.0] - central) < 1e-9:
        raise ArithmeticError("invalid central gauge")
    return points, amplitudes


def stencil(rows, h):
    """Use a nine-point square to keep q-s coupling in each absolute surface."""
    frame = {(r["q_bohr"], r["s_bohr"]): r for r in rows}
    if len(frame) != len(rows) or h <= 0:
        raise ValueError("duplicate frame or invalid step")

    zero = frame[0.0, 0.0]["ground"]["free"]["energy_Ha"]

    def values(q, s):
        row = frame[q, s]
        levels = np.asarray(row["attachment_Ha"])
        base = (row["ground"]["free"]["energy_Ha"] - zero) + levels[0]
        return np.r_[base, (levels - levels[0])] * HARTREE_CM1

    origin = values(0.0, 0.0)
    m = np.array([values(-h, 0.0), values(0.0, -h)])
    p = np.array([values(h, 0.0), values(0.0, h)])
    gradient = (p - m) / (2 * h)
    curvature = (p + m - 2 * origin) / h**2
    mixed = (values(h, h) + values(-h, -h) - values(h, -h) - values(-h, h)) / (4 * h**2)
    tensor = np.array([[curvature[0], mixed], [mixed, curvature[1]]])
    return dict(
        step_bohr=h,
        gradient_Ha_bohr=(gradient[:, 0] / HARTREE_CM1).tolist(),
        force_Ha_bohr=(-(gradient[:, :1] + gradient[:, 1:]) / HARTREE_CM1).tolist(),
        slopes_cm1_bohr=gradient[:, 1:].tolist(),
        hessian_cm1_bohr2=tensor[:, :, 0].tolist(),
        gap_hessian_cm1_bohr2=tensor[:, :, 1:].tolist(),
    )


def _derivative(amplitudes, h):
    return np.array(
        [
            (amplitudes[h, 0.0] - amplitudes[-h, 0.0]) / (2 * h),
            (amplitudes[0.0, h] - amplitudes[0.0, -h]) / (2 * h),
        ]
    )


def derive(radial, extra, count=12):
    if count not in (6, 12):
        raise ValueError("incomplete square stencil")
    optical = json.loads((HERE / "ce_joint_light_film.json").read_bytes())
    thermal = optical["prediction"]["thermal"]
    rows, amplitudes = _frames(radial, extra, optical, count)
    h = sample.H
    raw = stencil(rows, h)
    mass = rows[0]["mass_me"]
    deriv = _derivative(amplitudes, h)
    k, v = np.linalg.eigh(raw["hessian_cm1_bohr2"])
    if not np.all(k > 0):
        raise ArithmeticError("unstable local two-coordinate system")
    mode = dict(
        force_cm1_bohr2=k.tolist(),
        omega_cm1=np.sqrt(k * HARTREE_CM1 / mass).tolist(),
        mass_me=mass,
        cell_A=rows[0]["geometry"]["cell_A"],
        rotation=v.tolist(),
        slopes_cm1_bohr=(v.T @ raw["slopes_cm1_bohr"]).tolist(),
        lines_cm1=thermal["lines_cm1"],
        f={"dynamic": thermal["models"]["dynamic"]["f"]},
        cluster=16,
        derivatives={
            key: dict(real=d.real.tolist(), imag=d.imag.tolist())
            for key, d in zip(KEYS, deriv, strict=True)
        },
    )
    result = dict(rows=rows, raw=raw, mode=mode)
    if count == 12:
        coarse = stencil(rows, 2 * h)
        checks = {
            key: float(
                np.linalg.norm(np.subtract(raw[key], coarse[key]))
                / np.linalg.norm(raw[key])
            )
            for key in ("hessian_cm1_bohr2", "slopes_cm1_bohr", "gap_hessian_cm1_bohr2")
        }
        change = deriv - _derivative(amplitudes, 2 * h)
        checks["dipole"] = float(np.linalg.norm(change) / np.linalg.norm(deriv))
        result.update(coarse=coarse, relative_change=checks)
    return result


def _fc(g, k, omega, mass, temperature, nmax):
    """Two independent displaced oscillators. Sum stick moments before broadening."""
    zpl = 0.0
    center = 0.0
    variance = 0.0
    hr = 0.0
    closure = 0.0
    analytic = 0.0
    for (gi, gf), force, w in zip(g, k, omega, strict=True):
        p, _, q0, var = ce_transmit.oscillator(w, mass, temperature, nmax)
        alpha = (gf - gi) / (2 * force * q0)
        fc = vibronic.fc_matrix(alpha, nmax)[:, :-1]
        weights = abs(fc) ** 2 * p
        diff = np.subtract.outer(np.arange(nmax + 1), np.arange(nmax)) * w
        residual = abs(weights.sum() - 1)
        shift = (gi**2 - gf**2) / (2 * force)
        mean = (weights * diff).sum()
        zpl += shift
        hr += alpha**2
        center += shift + mean
        variance += (weights * (diff - mean) ** 2).sum()
        analytic += (gf - gi) ** 2 * var
        closure = max(closure, residual, abs(mean / w - alpha**2))
    if not (
        closure < 1e-10
        and variance > 0
        and np.isclose(variance, analytic, rtol=1e-9, atol=1e-10)
        and abs(center + np.sum((g[:, 1] - g[:, 0]) * g[:, 0] / k)) < 1e-7
    ):
        raise ArithmeticError("failed Condon moment closure")
    return dict(
        center=float(center),
        sigma=float(np.sqrt(variance)),
        S=float(hr),
        zpl=float(zpl),
        closure=float(closure),
    )


def modes(thermal, mode, T, *, nmax=128):
    """Fourteen Condon envelopes with vibrationally shifted initial energies."""
    nu = np.array(thermal["lines_cm1"])
    f = np.array(thermal["models"]["dynamic"]["f"])
    e = np.array(thermal["initial_cm1"])
    g = np.array(mode["slopes_cm1_bohr"])
    k = np.array(mode["force_cm1_bohr2"])
    omega = np.array(mode["omega_cm1"])
    mass = mode["mass_me"]
    if not (
        mode["cluster"] == 16
        and g.shape == (2, 9)
        and k.shape == omega.shape == (2,)
        and np.all(k > 0)
        and nu.shape == f.shape == (7, 2)
        and e.shape == (7,)
        and np.all(f > 0)
        and np.allclose(omega, np.sqrt(k * HARTREE_CM1 / mass), rtol=1e-11, atol=0)
        and np.allclose(nu, mode["lines_cm1"], rtol=0, atol=1e-6)
        and np.allclose(f, mode["f"]["dynamic"], rtol=0, atol=1e-10)
        and np.allclose(e[:, None] + nu, nu[0], rtol=0, atol=1e-6)
    ):
        raise ValueError("unmatched electronic frame or force constants")
    population = ce_transmit._boltzmann(
        e - np.sum(g[:, :7] ** 2 / (2 * k[:, None]), axis=0), T
    )
    result = []
    for i, j in np.ndindex(7, 2):
        line = _fc(g[:, [i, j + 7]], k, omega, mass, T, nmax)
        line["center"] += float(nu[i, j])
        line["zpl"] += float(nu[i, j])
        if not line["center"] > 9 * line["sigma"]:
            raise ArithmeticError("envelope extends into negative frequencies")
        result.append(
            dict(
                line,
                i=i,
                j=j,
                area=float(f[i, j] / nu[i, j]),
                population=float(population[i]),
            )
        )
    return result


def surface(raw, mass, T):
    """Harmonic surfaces in common real coordinates. No interpolation in T."""
    k = np.moveaxis(np.asarray(raw["gap_hessian_cm1_bohr2"]), 2, 0) + np.asarray(
        raw["hessian_cm1_bohr2"]
    )
    g = np.array(raw["slopes_cm1_bohr"]).T
    if not (
        k.shape == (9, 2, 2)
        and g.shape == (9, 2)
        and np.allclose(k, k.swapaxes(1, 2), atol=1e-10, rtol=0)
        and np.isfinite(g).all()
        and T >= 0
        and mass > 0
        and np.isfinite(T + mass)
    ):
        raise ValueError("incompatible local potential")
    values, axes = np.linalg.eigh(k)
    if not np.all(values > 0):
        raise ArithmeticError("unstable local surface")
    omega = np.sqrt(HARTREE_CM1 * values / mass)
    minima = -np.linalg.solve(k, g[..., None])[..., 0]
    base = 0.5 * (g * minima).sum(axis=-1)
    zpl = base + 0.5 * omega.sum(axis=-1)
    kt = ce_transmit.KT * T
    z = np.exp(-omega / kt) if kt else np.zeros_like(omega)
    free = zpl + kt * np.log1p(-z).sum(axis=-1)
    var = HARTREE_CM1 * (1 + z) / (2 * mass * omega * (1 - z))
    cov = (axes * var[:, None, :]) @ axes.swapaxes(1, 2)
    return dict(
        k=k, g=g, omega=omega, axes=axes, minima=minima, cov=cov, free=free, zpl=zpl
    )


def moments(d, cov, dg, dk):
    """First moment shift and variance for a Condon transition.

    The thermal trace of both squared Hamiltonians and the two mixed
    terms equals the expectation of (Vf - Vi)^2 because rho commutes
    with Hi. This reduction does not apply to all higher moments.
    """
    slope = dg + dk @ d
    a = dk @ cov
    shift = dg @ d + 0.5 * (d @ dk @ d + np.trace(a))
    variance = slope @ cov @ slope + 0.5 * np.trace(a @ a)
    return float(shift), float(variance)


def quadratic(thermal, mode, raw, T):
    """Thermal exact Condon moments for two distinct curvature matrices."""
    surfaces = surface(raw, mode["mass_me"], T)
    e = np.asarray(thermal["initial_cm1"])
    nu = np.asarray(thermal["lines_cm1"])
    f = np.asarray(thermal["models"]["dynamic"]["f"])
    if not (
        np.allclose(mode["lines_cm1"], nu, rtol=0, atol=1e-6)
        and np.allclose(mode["f"]["dynamic"], f, rtol=0, atol=1e-10)
        and np.allclose(e[:, None] + nu, nu[0], rtol=0, atol=1e-6)
        and np.allclose(surfaces["omega"][0], mode["omega_cm1"], rtol=1e-10, atol=0)
        and np.allclose(
            np.array(mode["rotation"]).T @ raw["slopes_cm1_bohr"],
            mode["slopes_cm1_bohr"],
            rtol=1e-10,
            atol=1e-10,
        )
    ):
        raise ValueError("different force or optical state")
    p = ce_transmit._boltzmann(e + surfaces["free"][:7], T)
    result = []
    for i, j in np.ndindex(7, 2):

        def delta(key, i=i, l=j + 7):
            return surfaces[key][l] - surfaces[key][i]

        shift, variance = moments(
            surfaces["minima"][i], surfaces["cov"][i], delta("g"), delta("k")
        )
        center = float(nu[i, j] + shift)
        if not (variance > 0 and center > 9 * np.sqrt(variance)):
            raise ArithmeticError("invalid quadratic spectral envelope")
        result.append(
            dict(
                i=i,
                j=j,
                center=center,
                sigma=float(np.sqrt(variance)),
                population=float(p[i]),
                area=float(f[i, j] / nu[i, j]),
                zpl=float(nu[i, j] + delta("zpl")),
            )
        )
    return result


def contributions(lines, cell_A, ce_per_formula=0.003):
    """Signed absorptive terms by transition, with one common refractive index."""
    x = 1e7 / ce_thermal.NM
    n0 = ce_transmit.index(ce_thermal.NM)
    density = 8 * ce_per_formula / (cell_A * 1e-10) ** 3
    parts = np.stack([ce_transmit.susceptibility([line], x, density) for line in lines])
    index = np.sqrt(n0**2 + parts.sum(axis=0))
    branch = parts.imag * 2 * np.pi * x / index.real
    np.testing.assert_allclose(
        branch.sum(axis=0),
        ce_thermal.alpha(lines, cell_A, ce_per_formula)["ce"],
        atol=1e-12,
        rtol=1e-10,
    )
    return branch.reshape(7, 2, 2)


def diagnostic(series, cell_A):
    cases = {}
    for name in ("native", "cold_electrons", "cold_envelope"):
        signals = []
        for row in series:
            pops = series[0] if name == "cold_electrons" else row
            shapes = series[0] if name == "cold_envelope" else row
            lines = [
                dict(b, population=p["population"])
                for p, b in zip(pops, shapes, strict=True)
            ]
            signals.append(ce_thermal.alpha(lines, cell_A))
        cases[name] = {
            key: np.stack([r[key] for r in signals]).tolist() for key in signals[0]
        }
    return dict(
        absorption_cm_1=cases,
        branch_alpha_cm_1=[contributions(r, cell_A).tolist() for r in series],
    )


def compare(thermal, mode, db, *, raw=None):
    t = perf_counter()
    meta, nm, signal = ce_transmit_run.ce_absorbance.read(db)
    positions = ce_transmit_run.ce_film.read(db)
    if not all(p["metadata"]["scan_id"] == meta["scan_id"] for p in positions.values()):
        raise ValueError("changed film scan")
    reference = np.array([1e7 / positions[k]["nm"] for k in ("5d1", "5d2")])
    films = {}
    series = []
    errors = []
    for temp in (*ce_thermal.T, 295.0):
        if raw is not None:
            lines = quadratic(thermal, mode, raw, temp)
        else:
            lines = modes(thermal, mode, temp)
            short = modes(thermal, mode, temp, nmax=96)
            errors.append(
                max(
                    abs(a[key] - b[key])
                    for a, b in zip(lines, short, strict=True)
                    for key in ("center", "sigma")
                )
            )
        if temp == 295:
            films = dict(
                scan_id=meta["scan_id"],
                observed_cm1=reference.tolist(),
                branches=lines,
                observed=ce_transmit_run.areas(nm, signal),
                cases=ce_transmit_run._scenario(
                    lines, nm, signal, reference, mode["cell_A"], all_thicknesses=True
                ),
            )
        else:
            series.append(lines)
    if errors and not max(errors) < 1e-7:
        raise ArithmeticError("insufficient vibrational cutoff")
    prediction = diagnostic(series, mode["cell_A"])
    y = ce_thermal.obs.read(db)
    return dict(
        film=films,
        observation=ce_thermal.observation(y),
        prediction=prediction,
        comparison=ce_thermal.evaluate(prediction, y),
        cutoff_delta_cm1=max(errors, default=None),
        wall_score_s=perf_counter() - t,
    )


def run(radial, extra, db):
    t = perf_counter()
    db_hash = ce_structure.sha(db)
    optical = HERE / "ce_joint_light_film.json"
    thermal = json.loads(optical.read_bytes())["prediction"]["thermal"]
    source = sample.source()
    sha = dict(source["sha256"])
    for file in (
        __file__,
        ce_thermal.__file__,
        ce_thermal.obs.__file__,
        ce_thermal.obs.FACTS,
        ce_transmit_mode.__file__,
        ce_transmit.__file__,
        ce_transmit_run.__file__,
        ce_transmit_run.ce_absorbance.__file__,
        ce_transmit_run.ce_absorbance.TABLE,
        ce_transmit_run.ce_film.FACTS,
        ce_transmit_run.ce_film.__file__,
        ce_transmit_run.ce_weight.__file__,
        vibronic.__file__,
        optical,
        HERE / "ce_transmit_yag.json",
    ):
        path = Path(file).resolve()
        sha[str(path.relative_to(ce_outer.ROOT))] = ce_structure.sha(path)
    result = derive(radial, extra)
    evaluation = compare(thermal, result["mode"], db)
    alternate = compare(thermal, result["mode"], db, raw=result["raw"])
    if db_hash != ce_structure.sha(db) or any(
        ce_structure.sha(ce_outer.ROOT / k) != h for k, h in sha.items()
    ):
        raise ValueError("input drift")
    return dict(
        result,
        source=dict(source, sha256=sha),
        database_sha256=db_hash,
        evaluation=evaluation,
        quadratic=alternate,
        load=os.getloadavg()[0],
        wall_reduction_s=perf_counter() - t,
    )


if __name__ == "__main__":
    ce_structure.dump(sys.argv[4], run(*map(Path, sys.argv[1:4])))
