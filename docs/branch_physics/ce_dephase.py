"""Finite-T Ce:YAG quantum bath control, separate from local two-mode spectra.

The archived partial Huang–Rhys weights describe bulk 4f to lowest 5d.
Sharing them with the higher band and the samples is a transfer hypothesis.
Keep the elastic pole separate. Only the residual sideband density is
smoothed, at fixed net phonon number and using its exact first two moments.
"""

from __future__ import annotations

import json
import os
import resource
import sys
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import scipy
from scipy.optimize import brentq, minimize_scalar
from scipy.special import i0e, ive, log_ndtr, ndtr, wofz

from atomx import constants
from docs.branch_physics import (
    ce_cold,
    ce_structure,
    ce_survey,
    ce_thermal,
    ce_transmit,
    ce_weight,
)
from docs.branch_physics import (
    ce_transmit_multi as hr,
)
from docs.branch_physics import (
    ce_transmit_run as run,
)
from scripts.experimental_sources import ce_absorbance, ce_efg, ce_film

HERE = Path(__file__).parent
CASES = ("film", "paterek")
CUTOFFS = (44, 60)


def read(tag):
    return json.loads((HERE / f"ce_{tag}.json").read_bytes())


def jumps(temperature):
    if not (np.isfinite(temperature) and temperature > 0):
        raise ValueError("need a positive temperature")
    w, s = hr.spectral_density()
    # Equal-energy oscillators reduce to one coupled combination.
    w, labels = np.unique(w, return_inverse=True)
    s = np.bincount(labels, weights=s)
    minus = s / np.expm1(w / (ce_transmit.KT * temperature))
    return w, s + minus, minus


def conditional(w, p, q, cutoff):
    """Poisson jumps of +w and -w with intensities p and q.

    Differentiate the joint generating function in energy before extracting
    coefficients of the net number. Retain the zero-change line independently
    of inelastic events that happen to have the same net count.
    """
    w, p, q = map(np.asarray, (w, p, q))
    if not (
        w.ndim == 1
        and len(w) > 1
        and w.shape == p.shape == q.shape
        and np.isfinite(w + p + q).all()
        and (w > 0).all()
        and (np.diff(w) > 0).all()
        and (p >= q).all()
        and (q > 0).all()
        and type(cutoff) is int
        and cutoff > 1
    ):
        raise ValueError("expected distinct positive modes and two Poisson rates")
    a, b = p.sum(), q.sum()
    n = np.arange(-cutoff - 2, cutoff + 3)
    pk = np.exp(0.5 * n * np.log(a / b) - (np.sqrt(a) - np.sqrt(b)) ** 2) * ive(
        abs(n), 2 * np.sqrt(a * b)
    )
    pp, p1, weight, q1, qq = (pk[j : j + 2 * cutoff + 1] for j in range(5))
    weight = weight.copy()
    elastic = np.exp(
        np.sum(np.log(i0e(2 * np.sqrt(p * q))) - (np.sqrt(p) - np.sqrt(q)) ** 2)
    )
    weight[cutoff] -= elastic
    if not (
        np.isfinite(pk).all()
        and weight.min() > 0
        and abs(weight.sum() + elastic - 1) < 1e-12
    ):
        raise ArithmeticError("incomplete phonon counts")
    u, v = p @ w, q @ w
    mean = (u * p1 - v * q1) / weight
    raw2 = (
        (p @ w**2) * p1
        + (q @ w**2) * q1
        + u * u * pp
        + v * v * qq
        - 2 * u * v * pk[2:-2]
    ) / weight
    variance = raw2 - mean**2
    if not (variance > 0).all():
        raise ArithmeticError("singular conditional Gaussian")
    np.testing.assert_allclose(
        [weight @ mean, weight @ raw2],
        [u - v, (p + q) @ w**2 + (u - v) ** 2],
        rtol=1e-11,
        atol=0,
    )
    return elastic, weight, mean, np.sqrt(variance)


def correlate(t, w, p, q):
    """Exact harmonic characteristic function with energy measured from ZPL."""
    phase = np.expm1(1j * np.outer(t, w))
    return np.exp(phase @ p + phase.conj() @ q)


def bath(temperature, cutoff):
    w, p, q = jumps(temperature)
    z, weight, m, s = conditional(w, p, q, cutoff)
    exact = hr.moments(temperature)
    lam = exact["lambda_cm1"]
    sigma = exact["sigma_cm1"]
    # t is conjugate to wavenumber, not ordinary laboratory time.
    crossing = brentq(
        lambda t: abs(correlate([t], w, p, q)[0]) - np.exp(-1),
        0,
        np.pi / w.max(),
        xtol=1e-15,
    )
    grid = np.linspace(0, 10, 1001)
    t = grid[:, None] / sigma
    ref = correlate(t, w, p, q)
    smooth = z + np.exp(1j * t * m - 0.5 * (t * s) ** 2) @ weight
    diff = abs(smooth - ref)
    # One full cycle of the lowest supplied phonon probes longer times.
    cycle = 2 * np.pi / w.min()
    exact_cycle = abs(correlate([cycle], w, p, q)[0])
    approx_cycle = abs(z + weight @ np.exp(1j * cycle * m - 0.5 * (cycle * s) ** 2))
    # Exact continuum would have P(-E)=exp(-beta E) P(E). Compare
    # the two integrated sides after removing the elastic pole.
    beta = 1 / (ce_transmit.KT * temperature)
    stokes = weight @ np.exp(
        -beta * m + 0.5 * (beta * s) ** 2 + log_ndtr(m / s - beta * s)
    )
    anti = weight @ ndtr(-m / s)
    var = weight @ ((m - lam) ** 2 + s * s) + z * lam**2
    skew = weight @ ((m - lam) ** 3 + 3 * (m - lam) * s * s) - z * lam**3
    np.testing.assert_allclose(var, sigma**2, rtol=1e-10)
    return dict(
        temperature_K=temperature,
        elastic=z,
        net_count_probability=weight.tolist(),
        mean_cm1=m.tolist(),
        sigma_cm1=s.tolist(),
        exact=exact,
        first_decay_fs=crossing * 1e15 / (2 * np.pi * ce_cold.C_CM_S),
        cycle_fs=cycle * 1e15 / (2 * np.pi * ce_cold.C_CM_S),
        correlation_cycle_exact=exact_cycle,
        correlation_cycle_approx=approx_cycle,
        characteristic_error_1=diff[grid <= 1].max(),
        characteristic_error_10=diff.max(),
        gaussian_skew_cm3=skew,
        anti_stokes=anti,
        balance_defect=anti - stokes,
    )


def electronic(sample, t):
    d = sample["prediction"]["thermal"]
    e = np.asarray(d["lines_cm1"])
    f = np.asarray(d["models"]["dynamic"]["f"])
    initial = np.asarray(d["initial_cm1"])
    if not (
        e.shape == f.shape == (7, 2)
        and (e > 0).all()
        and (f >= 0).all()
        and initial.shape == (7,)
        and initial[0] == 0
    ):
        raise ValueError("changed doublets")
    np.testing.assert_allclose(
        e + initial[:, None], np.broadcast_to(e[0], e.shape), atol=1e-7, rtol=0.0
    )
    np.testing.assert_allclose(
        e[0], sample["prediction"]["bands_cm1"], atol=1e-7, rtol=0.0
    )
    pop = ce_transmit._boltzmann(initial, t)
    return e, (f / e) * pop[:, None]


def branches(sample, block, *, single=False, electronic_K=None):
    """Columns are vertical transitions. Preserve each area f/E and first moment f."""
    e, area = electronic(
        sample, block["temperature_K"] if electronic_K is None else electronic_K
    )
    if single:
        return (
            e.ravel(),
            area.ravel(),
            np.full(e.size, block["exact"]["sigma_cm1"]),
            np.array([]),
            np.array([]),
        )
    zpl = e - block["exact"]["lambda_cm1"]
    weight, mean, sigma = map(
        np.asarray,
        (block["net_count_probability"], block["mean_cm1"], block["sigma_cm1"]),
    )
    elastic = area * block["elastic"]
    center = zpl[..., None] + mean
    w = area[..., None] * weight
    if not (
        (zpl > 0).all()
        and np.isfinite(w).all()
        and (w >= 0).all()
        and (ndtr(-center / sigma) @ weight < 1e-12).all()
    ):
        raise ArithmeticError("unresolved negative-frequency mass")
    np.testing.assert_allclose(
        (center * w).sum(-1) + zpl * elastic, e * area, rtol=1e-11, atol=0
    )
    return (
        center.ravel(),
        w.ravel(),
        np.broadcast_to(sigma, center.shape).ravel(),
        zpl.ravel(),
        elastic.ravel(),
    )


def response(lines, x):
    """Retarded kernel without density prefactor at nonresonant probes."""
    e, w, s, z, we = lines
    if not (x.ndim == 1 and np.isfinite(x).all() and (x > 0).all()):
        raise ValueError("invalid probe")
    d = z[:, None] - x
    if (d == 0).any():
        raise ValueError("elastic pole needs an independently known resolution")
    pole = we @ (z[:, None] / (d * (z[:, None] + x)))
    # Same signed Hilbert transform as ce_transmit, batched across branches.
    a = 1 / (np.sqrt(2) * s)
    pos = wofz((x - e[:, None]) * a[:, None])
    neg = wofz((-x - e[:, None]) * a[:, None])
    return pole + 0.5j * np.sqrt(np.pi) * ((w * a) @ (pos - neg.conj()))


def thermal(sample, blocks):
    cell = sample["frame"]["structure"]["cell_A"]
    out = {}
    for case in ("count", "single", "fixed_e", "fixed_ph"):
        traces = []
        for block in blocks:
            lines = branches(
                sample,
                blocks[0] if case == "fixed_ph" else block,
                single=case == "single",
                electronic_K=blocks[0]["temperature_K"]
                if case == "fixed_e"
                else block["temperature_K"],
            )
            traces.append(response(lines, 1e7 / ce_thermal.NM))
        out[case] = ce_cold.absorption(np.stack(traces), cell)
    return out


def electronic_share(sample, block):
    """Initial-by-final fractions of the Ce dissipative part for each probe."""
    e, w, s, z, we = branches(sample, block)
    x = 1e7 / ce_thermal.NM
    # The separate elastic pole contributes no absorption off resonance.
    traces = np.stack(
        [
            response((u, v, r, z[i : i + 1], we[i : i + 1]), x)
            for i, (u, v, r) in enumerate(
                zip(*(a.reshape(len(z), -1) for a in (e, w, s)), strict=True)
            )
        ]
    )
    ref = response((e, w, s, z, we), x)
    np.testing.assert_allclose(traces.sum(0), ref, rtol=1e-10, atol=0.0)
    return (traces.imag / ref.imag).reshape(7, 2, 2).tolist()


def peaks(lines, nstep):
    """Smooth oscillator-strength density peaks. No singular line is binned."""
    e, w, s, _, _ = lines

    def density(x):
        arg = (x - e) / s
        return x * (w / s) @ np.exp(-0.5 * arg * arg)

    result = []
    for low, high in ce_weight.WINDOWS:
        grid = np.linspace(1e7 / high, 1e7 / low, nstep + 1)
        y = np.array([density(x) for x in grid])
        best = [grid[0], grid[-1]]
        for j in 1 + np.flatnonzero((y[1:-1] > y[2:]) & (y[1:-1] >= y[:-2])):
            fit = minimize_scalar(
                lambda x: -density(x), bounds=grid[[j - 1, j + 1]], method="bounded"
            )
            if not fit.success:
                raise ArithmeticError("missing band extremum")
            best.append(fit.x)
        result.append(max(best, key=density))
    return result


def disorder(archive, film):
    """Oscillator-weighted cold site centroids. Unknown antisite fractions stay unknown."""
    rows = archive["rows"]
    diagonal = np.asarray(film["diagonal"])
    if set(rows) != {"y", "z", "mixed", "free", "efg", "antisite_a", "antisite_b"}:
        raise ValueError("unexpected site set")
    energies = {}
    strength = {}
    for key, row in rows.items():
        if row["radial_sha"] != film["frame"]["radial_sha"]:
            raise ValueError("different radial spaces")
        h = np.diag(diagonal) + ce_survey._lift(row["matrix_Ha"])
        e = np.linalg.eigvalsh(h)
        np.testing.assert_allclose(e[::2], e[1::2], atol=1e-11, rtol=0)
        bands = (e[14::2] - e[0]) * constants.HARTREE_CM1
        np.testing.assert_allclose(
            bands, row["bands"]["bands_cm1"], rtol=0.0, atol=1e-7
        )
        energies[key] = bands[:2]
        strength[key] = np.asarray(row["bands"]["oscillator_strength"][:2])
        if not (np.isfinite(strength[key]).all() and (strength[key] > 0).all()):
            raise ValueError("cold site bound needs positive oscillator strengths")
    keys = ("y", "z", "mixed")
    mult = np.array([rows[k]["structure"]["multiplicity"] for k in keys])
    if mult.tolist() != [1, 1, 4]:
        raise ValueError("changed site orientations")
    e = np.stack([energies[k] for k in keys])
    f = np.stack([strength[k] for k in keys]) * mult[:, None]
    weights = f / f.sum(0)
    center = (weights * e).sum(0)
    sigma = np.sqrt((weights * (e - center) ** 2).sum(0))
    sites = ("efg", "antisite_a", "antisite_b")
    e = np.stack([energies[k] for k in sites])
    return dict(
        sites={
            k: dict(energy_cm1=v.tolist(), f=strength[k].tolist())
            for k, v in energies.items()
        },
        oriented_cm1=center.tolist(),
        oriented_sigma_cm1=sigma.tolist(),
        efg_min_cm1=e.min(0).tolist(),
        efg_max_cm1=e.max(0).tolist(),
        efg_sigma_upper_cm1=(np.ptp(e, axis=0) / 2).tolist(),
    )


def film_transmission(sample, lines, nm):
    structure = sample["frame"]["structure"]
    density = 8 * structure["Ce_per_formula"] / (structure["cell_A"] * 1e-10) ** 3
    base = ce_transmit.index(nm)
    chi = (
        density
        * constants.ALPHA**2
        * constants.BOHR_RADIUS_M
        / (np.pi * 1e4)
        * response(lines, 1e7 / nm)
    )
    medium = np.sqrt(base**2 + chi)
    blank = ce_transmit.stack(nm, base, base, 0.0, run.SUBSTRATE_MM)["T"]
    return [
        dict(
            thickness_um=h,
            signal=(
                -np.log10(
                    ce_transmit.stack(nm, medium, base, h, run.SUBSTRATE_MM)["T"]
                    / blank
                )
            ).tolist(),
        )
        for h in run.THICKNESS_UM
    ]


def source():
    modules = (
        constants,
        ce_cold,
        ce_survey,
        ce_structure,
        ce_thermal,
        ce_thermal.obs,
        ce_transmit,
        hr,
        run,
        ce_weight,
        ce_absorbance,
        ce_film,
        ce_efg,
    )
    names = [
        "cold",
        "transmit_phonons",
        "transmit_yag",
        "defect_relax",
        *[f"joint_light_{key}" for key in CASES],
    ]
    paths = [
        Path(__file__),
        *[Path(m.__file__) for m in modules],
        *[HERE / f"ce_{key}.json" for key in names],
        ce_absorbance.TABLE,
        ce_thermal.obs.FACTS,
        ce_efg.FACTS,
        ce_film.FACTS,
    ]
    return {
        str(p.resolve().relative_to(HERE.resolve().parents[1])): ce_structure.sha(p)
        for p in paths
    }


def predict():
    samples = {k: read("joint_light_" + k) for k in CASES}
    if not all(
        k == row["frame"]["structure"]["geometry"] for k, row in samples.items()
    ):
        raise ValueError("changed sample assignment")
    film = samples["film"]
    coarse, blocks = ([bath(t, n) for t in ce_thermal.T] for n in CUTOFFS)
    reference = thermal(film, coarse)
    signals = thermal(film, blocks)
    err = max(
        np.max(abs(np.asarray(reference["count"][k]) / signals["count"][k] - 1.0))
        for k in ("total", "ce")
    )
    if not err < 1e-9:
        raise ArithmeticError("temperature trace changed with count cutoff")
    room = bath(295, CUTOFFS[-1])
    lines = {}
    for key, sample in samples.items():
        cold = np.array(sample["prediction"]["bands_cm1"])
        physical = branches(sample, room)
        continuum = peaks(physical, 128)
        np.testing.assert_allclose(continuum, peaks(physical, 64), rtol=0, atol=1e-3)
        lines[key] = dict(
            vertical=cold.tolist(),
            elastic=(cold - room["exact"]["lambda_cm1"]).tolist(),
            count=continuum,
            single=peaks(branches(sample, room, single=True), 128),
        )
    # Probe coordinates only. Read the separate experimental signals after prediction.
    nm = np.loadtxt(ce_absorbance.TABLE, skiprows=1, delimiter=",", usecols=2)
    stack = film_transmission(film, branches(film, room), nm)
    sites = disorder(read("defect_relax"), film)
    return dict(
        blocks=blocks,
        room=room,
        max_relative_change=err,
        ce_fractions=[electronic_share(film, b) for b in blocks],
        absorption_cm_1=signals,
        positions_cm1=lines,
        geometry=sites,
        film=dict(nm=nm.tolist(), stack=stack),
    )


def validate(prediction, db):
    cold = read("cold")
    if ce_structure.sha(db) != cold["database_sha256"]:
        raise ValueError("different thermal database")
    y = ce_thermal.obs.read(db)
    observed = ce_thermal.observation(y)
    if json.loads(json.dumps(observed)) != cold["observed"]:
        raise ValueError("changed thermal trace")
    score = ce_thermal.evaluate(prediction, y)
    previous = cold["comparison"]["gaussian"]
    target = observed["endpoint_340_460"][0]
    gates = dict(
        thermal=score["count"]["scores"]["total"]["both"],
        cold_ratio=bool(
            abs(score["count"]["ratio_340_460"][0] - target)
            < abs(previous["ratio_340_460"][0] - target)
        ),
    )
    positions = {}
    for key, module in zip(CASES, (ce_film, ce_efg), strict=True):
        obs = module.read(db)
        e = np.array([1e7 / obs[k]["nm"] for k in ("5d1", "5d2")])
        errors = {}
        for model, value in prediction["positions_cm1"][key].items():
            change = np.asarray(value) - e
            errors[model] = dict(
                delta_cm1=change.tolist(),
                relative=(change / e).tolist(),
                spacing_error_cm1=change[1] - change[0],
            )
        gates[key] = bool(np.max(abs(np.asarray(errors["count"]["relative"]))) <= 0.01)
        positions[key] = dict(
            scan=obs["5d1"]["metadata"]["scan_id"],
            observed_cm1=e.tolist(),
            errors=errors,
        )
    # A positive mixture cannot leave the range of its site centroids.
    sites = prediction["geometry"]
    e = np.asarray(positions["paterek"]["observed_cm1"])
    nearest = np.clip(e, sites["efg_min_cm1"], sites["efg_max_cm1"])
    positions["paterek"]["static_mixture_min_relative_error"] = abs(
        nearest / e - 1
    ).tolist()
    meta, nm, data = ce_absorbance.read(db)
    if not (
        meta["scan_id"] == positions["film"]["scan"]
        and np.array_equal(nm, prediction["film"]["nm"])
    ):
        raise ValueError("different sample or measured wavelengths")
    use = (nm >= 300) & (nm <= 550)
    stack = []
    for row in prediction["film"]["stack"]:
        od = np.array(row["signal"])
        stack.append(
            dict(
                thickness_um=row["thickness_um"],
                areas=run.areas(nm, od),
                flat=run.areas(nm, od, True),
                pearson_300_550=np.corrcoef(data[use], od[use])[0, 1],
            )
        )
    return dict(
        database_sha256=cold["database_sha256"],
        observed=observed,
        comparison=score,
        positions=positions,
        film=dict(measured=run.areas(nm, data), stack=stack),
        gates=gates,
    )


def report(db):
    start, cpu = perf_counter(), process_time()
    load = os.getloadavg()[0]
    threads = {
        k: os.environ.get(k)
        for k in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMBA_NUM_THREADS",
        )
    }
    affinity = sorted(os.sched_getaffinity(0))
    if len(affinity) != 1 or set(threads.values()) != {"1"}:
        raise ValueError("require one CPU thread")
    refs = source()
    prediction = predict()
    validation = validate(prediction, db)
    if refs != source():
        raise ArithmeticError("inputs changed during analysis")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if peak >= 4 * 2**20:
        raise MemoryError("exceeded 4 GiB host budget")
    return dict(
        sha256=refs,
        cutoffs=CUTOFFS,
        prediction=prediction,
        validation=validation,
        wall_s=perf_counter() - start,
        cpu_s=process_time() - cpu,
        load=[load, os.getloadavg()[0]],
        peak_KiB=peak,
        affinity=affinity,
        threads=threads,
        python=sys.version.split()[0],
        numpy=np.__version__,
        scipy=scipy.__version__,
    )


if __name__ == "__main__":
    db = Path(sys.argv[1])
    result = report(db)
    ce_structure.dump(sys.argv[2], result)
    if sys.argv[3:] == ["--local-table"]:
        exp = ce_thermal.obs.read(db)
        sim = np.array(result["prediction"]["absorption_cm_1"]["count"]["total"])
        print("T(K) experiment 340/460 relative, modeled 340/460 relative")
        for t, row in zip(
            ce_thermal.T, np.column_stack([exp / exp[0], sim / sim[0]]), strict=True
        ):
            print(t, *row)
