"""CeO16 vacuum E1 lifetime control at two fixed wavelengths.

Keep explicit coherent two-mode strengths. A final vibronic state has
one width from all retained lower channels, without Boltzmann weighting.
No phonon dephasing, local-field correction, or instrument convolution.
"""

from __future__ import annotations

import json
import os
import resource
import sys
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from atomx.constants import ALPHA, BOHR_RADIUS_M, HARTREE_CM1
from atomx.lineshapes import profiles
from atomx.properties.transitions import rates
from docs.branch_physics import ce_sideband as sb
from docs.branch_physics import ce_structure, ce_thermal, ce_transmit

C_CM_S = 29979245800.0
# Initial absorption, final absorption, lower-state emission shells.
CUTOFFS = ((24, 36, 46), (30, 52, 60))


def rate(energy, strength):
    """Spontaneous s^-1 for each upper state from one lower doublet.

    The sum runs down each column over lower vibrations. The strength
    includes both Kramers partners on each side and all polarizations.
    """
    e, s = map(np.asarray, (energy, strength))
    if not (
        e.ndim == 2
        and e.size
        and s.shape == e.shape
        and np.isrealobj(e)
        and np.isrealobj(s)
        and np.isfinite(e).all()
        and np.isfinite(s).all()
        and (s >= 0).all()
    ):
        raise ValueError("invalid lower by upper E1 table")
    cube = np.maximum(e, 0.0) / HARTREE_CM1
    cube **= 3
    return 0.5 * rates.einstein_A_prefactor(1.0, 1) * np.einsum("nm,nm->m", cube, s)


def reverse_closure(surface, mass, j, b, mu, slope):
    """Sum over a *complete* lower harmonic basis for each upper number state."""
    w = surface["omega"][j]
    mean = mu + surface["minima"][j] @ slope
    variance = (b + 0.5) * HARTREE_CM1 / (mass * w)
    norm = np.sum(abs(surface["axes"][j].T @ slope) ** 2, axis=1)
    return np.vdot(mean, mean).real + variance @ norm


def kernel(e, x, gamma):
    """Retarded poles at ±e - i gamma in cm^-1, per unit dipole area."""
    if not (np.isfinite(gamma).all() and np.all(np.asarray(gamma) > 0)):
        raise ValueError("need positive upper-state half widths")
    return e / ((e - x - 1j * gamma) * (e + x + 1j * gamma))


def prefactor(cell_A):
    density = 8 * 0.003 / (cell_A * 1e-10) ** 3
    return density * ALPHA**2 * BOHR_RADIUS_M / (np.pi * 1e4)


def off_resonance(e, x):
    """Bound |K| and Im(K)/gamma by dropping gamma² from both factors."""
    delta = abs(e - x) * (e + x)
    if not (x > 0 and (e >= 0).all() and (delta > 0).all()):
        raise ValueError("requires nonnegative lines away from the probe")
    return e / delta, 2 * x * e / delta**2


def interval(envelope, cell_A):
    """Given gamma<=G, bound alpha between lo and hi+slope*G."""
    eps = ce_transmit.index(ce_thermal.NM) ** 2
    x = 1e7 / ce_thermal.NM
    modulus, slope = prefactor(cell_A) * envelope
    if not (
        np.isfinite(envelope).all()
        and (envelope >= 0).all()
        and (eps.real > modulus).all()
    ):
        raise ValueError("cannot bound the real index away from zero")
    n_min = np.sqrt(eps.real - modulus)
    n_max = np.sqrt(abs(eps) + modulus)
    a = 2 * np.pi * x * eps.imag
    return dict(
        lo=(a / n_max).tolist(),
        hi=(a / n_min).tolist(),
        slope=(2 * np.pi * x * slope / n_min).tolist(),
    )


def necessary_width(bounds, observed):
    """Necessary lower bound on the largest HWHM, never fed into a spectrum."""
    lo, hi, slope = (np.asarray(bounds[k]) for k in ("lo", "hi", "slope"))

    def required(a, b, ratio):
        # lo[a]/(hi[b]+slope[b]*G) <= alpha[a]/alpha[b]
        return max(0.0, (lo[a] / ratio - hi[b]) / slope[b])

    hot = observed["hot_over_cold"]
    return dict(
        cold_340_460=required((0, 0), (0, 1), observed["endpoint_340_460"][0]),
        hot_cold_340=required((0, 0), (-1, 0), 1 / hot[0]),
        hot_cold_460=required((-1, 1), (0, 1), hot[1]),
    )


def absorption(response, cell_A):
    """Same YAG background and 0.1 mol% nominal site fraction as ce_thermal."""
    x = 1e7 / ce_thermal.NM
    chi = prefactor(cell_A) * response
    n0 = ce_transmit.index(ce_thermal.NM)
    n = np.sqrt(n0**2 + chi)
    total = 4 * np.pi * x * n.imag
    scale = 2 * np.pi * x / n.real
    ce = scale * chi.imag
    if not (np.isfinite(n).all() and (ce >= 0).all()):
        raise ArithmeticError("non-passive response")
    np.testing.assert_allclose(total, ce + scale * (n0**2).imag, rtol=1e-12, atol=0)
    return dict(
        total=total.tolist(),
        ce=ce.tolist(),
        excess=(total - 4 * np.pi * x * n0.imag).tolist(),
    )


def resolve(ni, nf, nr):
    if not ni <= nr:
        raise ValueError("reverse ladder must include the absorption states")
    force = sb.chain.read("mforce")
    old = sb.chain.read("force_chain")
    mu, deriv = sb.chain.combine(force, sb.chain.read("dvertex"), old["opposed"])
    mode = force["mode"]
    mass = mode["mass_me"]
    surface = sb.ce_mforce.surface(force["raw"], mass, 0.0)
    x = 1e7 / ce_thermal.NM
    a, b = sb._shells(ni)[0], sb._shells(nf)[0]
    val = np.zeros((3, len(ce_thermal.T), len(x)), complex)
    envelope = np.zeros((2, len(ce_thermal.T), len(x)))
    max_width = 0.0
    upper_width = 0.0
    strongest = [dict(value=0.0) for _ in x]
    zpl = []
    max_area_error = 0.0
    ground_rates = []
    for j in range(2):
        r = np.zeros(len(b))
        tail = np.zeros_like(r)
        sticks = []
        for i in range(7):
            e, s, c, h = sb.sticks(
                surface,
                mass,
                i,
                7 + j,
                mode["lines_cm1"][i][j],
                mu[i, j],
                deriv["dynamic"][:, i, j],
                nr,
                nf,
            )
            del c, h
            r += rate(e, s)
            # Strength missed above nr has a known total, and its
            # emission energy cannot exceed e[0] minus (nr+1)*min(w).
            exact = reverse_closure(
                surface, mass, 7 + j, b, mu[i, j], deriv["dynamic"][:, i, j]
            )
            missing = exact - s.sum(0)
            if not (missing >= -1e-10 * exact).all():
                raise ArithmeticError("inconsistent reverse ladder closure")
            top = e[0] - (nr + 1) * surface["omega"][i].min()
            tail += rate(top[None, :], np.maximum(missing, 0.0)[None, :])
            sticks.append((e[: len(a)].copy(), s[: len(a)].copy()))
            del e, s
        g = profiles.natural_width(r) / C_CM_S
        max_width = max(max_width, g.max())
        upper_width = max(upper_width, profiles.natural_width(r + tail).max() / C_CM_S)
        ground_rates.append(r[0])
        for i, (e, s) in enumerate(sticks):
            rows = [row["branches"][2 * i + j] for row in old["attribution"]]
            if not all((row["i"], row["j"]) == (i, j) for row in rows):
                raise ValueError("branch mismatch")
            pop = np.array([row["population"] for row in rows])
            z = np.exp(
                -surface["omega"][i]
                / (ce_transmit.KT * np.array(ce_thermal.T)[:, None])
            )
            p = (1 - z).prod(1)[:, None] * np.exp(np.log(z) @ a.T)
            np.testing.assert_allclose(p.sum(1), 1.0, rtol=1e-11, atol=0.0)
            s[e <= 0] = 0.0
            s /= 3 * HARTREE_CM1
            area = p @ s.sum(1)
            err = abs(area / np.array([row["area"] for row in rows]) - 1).max()
            if not err < 1e-10:
                raise ArithmeticError("lost dipole area")
            max_area_error = max(max_area_error, err)
            zpl.append(dict(i=i, j=j, energy_cm1=e[0, 0], area=s[0, 0], hwhm_cm1=g[0]))
            for k, probe in enumerate(x):
                for h, bound in enumerate(off_resonance(np.maximum(e, 0.0), probe)):
                    envelope[h, :, k] += pop * (p @ (s * bound).sum(1))
                lines = kernel(e, probe, g) * s
                t = p @ lines.sum(1)
                val[:, :, k] += np.stack([pop * t, pop[0] * t, pop * t[0]])
                cold = pop[0] * p[0, :, None] * lines.imag
                n, m = np.unravel_index(cold.argmax(), cold.shape)
                if cold[n, m] > strongest[k]["value"]:
                    strongest[k] = dict(
                        value=cold[n, m],
                        i=i,
                        j=j,
                        n=a[n].tolist(),
                        m=b[m].tolist(),
                        energy_cm1=e[n, m],
                        detuning_cm1=e[n, m] - probe,
                        hwhm_cm1=g[m],
                    )
    for k, entry in enumerate(strongest):
        entry["fraction_ce"] = entry.pop("value") / val[0, 0, k].imag
    traces = {
        name: absorption(t, mode["cell_A"])
        for name, t in zip(("radiative", "fixed_e", "fixed_ph"), val, strict=True)
    }
    return dict(
        cutoffs=[ni, nf, nr],
        max_relative_area_error=max_area_error,
        zero_phonon=zpl,
        upper_ground_rate_s=ground_rates,
        cold_largest=strongest,
        max_hwhm_cm1=max_width,
        upper_max_hwhm_cm1=upper_width,
        alpha_bounds=interval(envelope, mode["cell_A"]),
        absorption_cm_1=traces,
    )


def source():
    refs = sb.source()
    if refs != sb.chain.read("sideband")["sha256"]:
        raise ValueError("changed sideband input")
    for path in (
        Path(__file__),
        Path(rates.__file__),
        Path(profiles.__file__),
        sb.chain.HERE / "ce_sideband.json",
        sb.chain.HERE / "ce_transmit_yag.json",
    ):
        refs[str(path.resolve().relative_to(sb.chain.ce_outer.ROOT))] = (
            ce_structure.sha(path)
        )
    return refs


def report(db):
    start, cpu = perf_counter(), process_time()
    load = os.getloadavg()[0]
    refs = source()
    threads = {
        key: os.environ.get(key)
        for key in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMBA_NUM_THREADS",
        )
    }
    if len(os.sched_getaffinity(0)) != 1 or set(threads.values()) != {"1"}:
        raise ValueError("one CPU, one thread required")
    coarse, fine = (resolve(*c) for c in CUTOFFS)
    errors = {}
    for case, signals in fine["absorption_cm_1"].items():
        for key in ("total", "ce"):
            errors[case + "_" + key] = abs(
                np.array(signals[key]) / coarse["absorption_cm_1"][case][key] - 1
            ).max()
    errors["ground_rates"] = abs(
        np.asarray(fine["upper_ground_rate_s"]) / coarse["upper_ground_rate_s"] - 1
    ).max()
    for k, v in fine["alpha_bounds"].items():
        errors["bound_" + k] = abs(np.asarray(v) / coarse["alpha_bounds"][k] - 1).max()
    if not np.all(np.asarray(list(errors.values())) < 1e-7):
        raise ArithmeticError(f"cutoff change {errors}")
    old = sb.chain.read("force_chain")
    prediction = fine["absorption_cm_1"]
    prediction["gaussian"] = old["thermal"]["distinct_dynamic"]
    digest = ce_structure.sha(db)
    if digest != old["database_sha256"]:
        raise ValueError("different database")
    y = ce_thermal.obs.read(db)
    observed = ce_thermal.observation(y)
    if json.loads(json.dumps(observed)) != old["observed"] or refs != source():
        raise ValueError("changed source or observation")
    comparison = ce_thermal.evaluate(dict(absorption_cm_1=prediction), y)
    target = observed["endpoint_340_460"][0]
    errs = {k: abs(v["ratio_340_460"][0] - target) for k, v in comparison.items()}
    gates = dict(
        cold_ratio=bool(errs["radiative"] < errs["gaussian"]),
        thermal=comparison["radiative"]["scores"]["total"]["both"],
    )
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if peak >= 3 * 2**20:
        raise MemoryError("memory budget exceeded")
    return dict(
        sha256=refs,
        database_sha256=digest,
        observed=observed,
        comparison=comparison,
        gates=gates,
        necessary_max_hwhm_cm1=necessary_width(fine["alpha_bounds"], observed),
        coarse=coarse,
        fine=fine,
        max_relative_change=errors,
        threads=threads,
        affinity=sorted(os.sched_getaffinity(0)),
        load=[load, os.getloadavg()[0]],
        numpy=np.__version__,
        python=sys.version.split()[0],
        requested_limit_bytes=3 * 2**30,
        peak_KiB=peak,
        wall_s=perf_counter() - start,
        cpu_s=process_time() - cpu,
    )


if __name__ == "__main__":
    db = Path(sys.argv[1])
    data = report(db)
    ce_structure.dump(sys.argv[2], data)
    # Only print the local-only comparison on explicit request.
    if sys.argv[3:] == ["--local-table"]:
        series = data["fine"]["absorption_cm_1"]
        print("T(K) normalized 340/460 nm pairs: experiment, Gaussian, radiative")
        pairs = [
            ce_thermal.obs.read(db),
            np.asarray(series["gaussian"]["total"]),
            np.asarray(series["radiative"]["total"]),
        ]
        for t, row in zip(
            ce_thermal.T, np.column_stack([a / a[0] for a in pairs]), strict=True
        ):
            print(t, *row)
