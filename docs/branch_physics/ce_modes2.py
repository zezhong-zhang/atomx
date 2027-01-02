"""Coherent dynamic dipole derivatives in a partitioned Ce:YAG quantum bath.

Keep the CeO16 energy matrix of ce_pair. Resolve two local modes explicitly,
and put only the remaining positive displacement Gram in the DFT bath.
Both branches of the optical operator act before net-count smoothing.
"""

from __future__ import annotations

import os
import resource
import sys
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import scipy
from scipy.special import ive, ndtr

from atomx.constants import HARTREE_CM1
from docs.branch_physics import (
    ce_dephase as d,
)
from docs.branch_physics import (
    ce_force_chain as chain,
)
from docs.branch_physics import (
    ce_mforce,
    ce_moment,
    ce_pair,
    ce_sideband,
    ce_structure,
    ce_thermal,
    ce_transmit,
    ce_transmit_mode,
)

# Total net count, and per-local-mode net counts (both signs).
CUTS = ((60, 10), (76, 14))


def branch_coefficients(w, mass, delta, t, limit):
    """Thermal measures for 1, x and x² products at each net phonon count.

    x measured from the initial well. Use the Poisson shift identity
    instead of dividing by delta, including exactly coincident minima.
    """
    if not (
        type(limit) is int
        and limit > 2
        and np.isfinite([w, mass, delta, t]).all()
        and min(w, mass, t) > 0
    ):
        raise ValueError("invalid local mode")
    b = 1 / (ce_transmit.KT * t)
    v = HARTREE_CM1 / (2 * mass * w)
    n = 1 / np.expm1(b * w)
    s = delta**2 / (4 * v)
    k = np.arange(-limit - 2, limit + 3)
    p, q = s * (1 + n), s * n
    if s:
        base = np.exp(0.5 * b * w * k - (np.sqrt(p) - np.sqrt(q)) ** 2) * ive(
            abs(k), 2 * np.sqrt(p * q)
        )
    else:
        base = (k == 0).astype(float)

    def shift(a):
        return -0.5 * delta * ((1 + n) * a[:-2] - n * a[2:] - a[1:-1])

    x = shift(base)
    xx = shift(x) + v * ((1 + n) * base[1:-3] + n * base[3:-1])
    return base[2:-2], x[1:-1], xx


def local(w, mass, qi, qf, mu, slopes, t, limit):
    """Sum all (initial, final) occupation pairs sharing signed changes."""
    if not (
        w.shape == qi.shape == qf.shape == (2,)
        and mu.ndim == 1
        and slopes.shape == (2, mu.size)
        and np.isfinite(mu).all()
        and np.isfinite(slopes).all()
    ):
        raise ValueError("unmatched transition and derivatives")
    a, x, xx = branch_coefficients(w[0], mass, qf[0] - qi[0], t, limit)
    b, y, yy = branch_coefficients(w[1], mass, qf[1] - qi[1], t, limit)
    m = np.vstack([mu + qi @ slopes, slopes])
    g = (m @ m.conj().T).real
    z = (
        g[0, 0] * np.outer(a, b)
        + g[1, 1] * np.outer(xx, b)
        + g[2, 2] * np.outer(a, yy)
        + 2
        * (
            g[0, 1] * np.outer(x, b)
            + g[0, 2] * np.outer(a, y)
            + g[1, 2] * np.outer(x, y)
        )
    )
    if not (z.min() >= 0 and np.isfinite(z).all() and z.sum() > 0):
        raise ArithmeticError("invalid coherent weights")
    return z


def frames():
    """Positive split of the transfer Gram, plus central optical amplitudes."""
    force = d.read("mforce")
    film, efg = (d.read("joint_light_" + k) for k in d.CASES)
    if not (
        [r["frame"]["structure"]["geometry"] for r in (film, efg)] == list(d.CASES)
        and film["frame"]["radial_sha"] == efg["frame"]["radial_sha"]
        and film["diagonal"] == efg["diagonal"]
        and force["mode"]["cluster"] == 16
    ):
        raise ValueError("changed Ce frame")
    mass = force["mode"]["mass_me"]
    matrix = ce_pair.gram(force["raw"], mass, "transfer")
    raw = dict(force["raw"], gap_hessian_cm1_bohr2=np.zeros((2, 2, 9)))
    s = ce_mforce.surface(raw, mass, 0)
    local_g = -0.5 * s["g"] @ s["minima"].T
    rem = matrix - local_g
    residual = ce_pair.endpoints(film, rem)
    np.testing.assert_allclose(
        matrix, d.read("pair")["prediction"]["transfer"]["gram_cm1"], rtol=1e-11
    )
    center, deriv = chain.combine(
        force, d.read("dvertex"), d.read("force_chain")["opposed"]
    )

    def eig(model):
        return np.linalg.eigh(
            np.diag(model["diagonal"]) + d.ce_survey._lift(model["increment"])
        )[1]

    u = eig(film)
    v, cos2 = ce_transmit_mode.align(u, eig(efg), np.eye(len(u)))
    samples = []
    for case, frame in ((film, u), (efg, v)):
        state = ce_pair.endpoints(case, matrix)
        mu = ce_transmit_mode._operators(frame, np.array(case["tensors"]))["dynamic"]
        np.testing.assert_allclose(
            (abs(mu) ** 2).sum(2) / (3 * HARTREE_CM1), state["area"], atol=0, rtol=1e-10
        )
        samples.append((case, state, mu))
    np.testing.assert_allclose(samples[0][2], center, atol=1e-12, rtol=0)
    primary = dict(
        mass=mass,
        raw=raw,
        w=s["omega"][0],
        rotation=s["axes"][0],
        residual_factor=np.array(residual["factors"]),
        local_gram_cm1=local_g,
        minima=s["minima"] @ s["axes"][0],
    )
    return primary, samples, deriv, min(cos2)


def merge(weight, w, factor, bath, count, limit):
    """Convolve exact local net counts with bulk conditional raw moments.

    No elastic area is smoothed. Zero total count need not be elastic.
    """
    n = np.arange(-limit, limit + 1)
    k = n[:, None] + n[None, :]
    energy = w[0] * n[:, None] + w[1] * n[None, :]
    m0, m1, m2 = [
        np.bincount((k + 2 * limit).ravel(), (weight * energy**j).ravel())
        for j in range(3)
    ]
    wb, p, q = bath
    extra = 2 * limit
    z, a, m, r = d.conditional(wb, p * factor, q * factor, count + extra)
    c = a * m
    h = a * (m * m + r * r)
    a[count + extra] += z
    y = np.convolve(m0, a, "valid")
    e = np.convolve(m1, a, "valid") + np.convolve(m0, c, "valid")
    e2 = (
        np.convolve(m2, a, "valid")
        + 2 * np.convolve(m1, c, "valid")
        + np.convolve(m0, h, "valid")
    )
    elastic = z * weight[limit, limit]
    y[count] -= elastic
    if not (
        np.all(y > 0)
        and np.isclose(elastic + y.sum(), weight.sum(), atol=0, rtol=1e-11)
    ):
        raise ArithmeticError("net count mass")
    mean = e / y
    variance = e2 / y - mean**2
    if not np.all(variance > 0):
        raise ArithmeticError("conditional width")
    return y, mean, np.sqrt(variance), elastic


def solve(primary, sample, derivative, t, cuts, *, explicit=False):
    """Return the same causal line representation as the previous comparison."""
    _, state, mu = sample
    count, limit = cuts
    mass = primary["mass"]
    w = primary["w"]
    q = primary["minima"]
    zpl = np.array(state["zpl_cm1"])
    if not (derivative.shape == (2, 7, 2, 12) and mu.shape == (7, 2, 12)):
        raise ValueError("expected two complete optical gradients")
    pop = ce_transmit._boltzmann(np.array(state["initial_cm1"]), t)
    bath = d.jumps(t)
    f = primary["residual_factor"]
    if abs(np.subtract.outer(w, bath[0])).min() < 1e-8:
        raise ArithmeticError("unresolved equal-frequency modes")
    i, j = np.indices((7, 2)).reshape(2, -1)
    sf = ce_mforce.surface(primary["raw"], mass, t)
    e = np.asarray(sample[0]["prediction"]["thermal"]["lines_cm1"])
    local_reorg = (
        np.sum((q[:7, None] - q[7:]) ** 2 * w**2, axis=2) * mass / (2 * HARTREE_CM1)
    )
    np.testing.assert_allclose(
        f * ((bath[1] - bath[2]) @ bath[0]) + local_reorg,
        np.array(state["centers_cm1"]) - zpl,
        atol=1e-7,
        rtol=0,
    )
    a, m, r = ce_moment.moments(
        e.ravel(), mu[i, j], derivative[:, i, j].transpose(1, 0, 2), sf, mass, i, j + 7
    )
    packets = []
    local_weights = []
    for ii, jj in zip(i, j, strict=True):
        b = derivative[:, ii, jj]
        if explicit:
            grid = direct(sf, mass, ii, jj + 7, e[ii, jj], mu[ii, jj], b, t, limit)
        else:
            grid = local(
                w,
                mass,
                q[ii],
                q[jj + 7],
                mu[ii, jj],
                primary["rotation"].T @ b,
                t,
                limit,
            )
        local_weights.append(grid * pop[ii] / (3 * HARTREE_CM1))
        packets.append(merge(local_weights[-1], w, f[ii, jj], bath, count, limit))
    y, mean, width, elastic = map(np.array, zip(*packets, strict=True))
    pole = zpl.ravel()
    energy = pole[:, None] + mean
    area = y.sum(1) + elastic
    shift = (y * mean).sum(1) / area
    spread = np.sqrt((y * (width**2 + mean**2)).sum(1) / area - shift**2)
    # Independent closure with exact quantum moments, including kinetic terms.
    np.testing.assert_allclose(area, a * pop[i] / (3 * HARTREE_CM1), rtol=1e-10, atol=0)
    local_pole = e.ravel() + sf["zpl"][j + 7] - sf["zpl"][i]
    np.testing.assert_allclose(
        shift,
        m - local_pole + f.ravel() * ((bath[1] - bath[2]) @ bath[0]),
        rtol=0,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        spread,
        np.sqrt(r * r + f.ravel() * ((bath[1] + bath[2]) @ bath[0] ** 2)),
        rtol=0,
        atol=1e-6,
    )
    if not np.all((ndtr(-energy / width) * y).sum(1) < 1e-12 * area):
        raise ArithmeticError("negative energy tail")
    return (energy.ravel(), y.ravel(), width.ravel(), pole, elastic), np.stack(
        local_weights
    )


def direct(sf, mass, i, j, gap, mu, b, t, limit):
    """Independent finite-shell trace as a timing and accuracy control."""
    ni, nf = ce_sideband.CUTOFFS[-1]
    _, strength, _, _ = ce_sideband.sticks(sf, mass, i, j, gap, mu, b, ni, nf)
    a, c = (ce_sideband._shells(k)[0] for k in (ni, nf))
    u = -sf["omega"][i] / (ce_transmit.KT * t)
    p = np.prod(-np.expm1(u)) * np.exp(a @ u)
    offset = c[None, :, :] - a[:, None, :] + limit
    valid = np.all((offset >= 0) & (offset <= 2 * limit), axis=2)
    size = 2 * limit + 1
    bins = offset[:, :, 0] * size + offset[:, :, 1]
    return np.bincount(
        bins[valid], (p[:, None] * strength)[valid], minlength=size * size
    ).reshape(size, size)


def windows(primary, pair, t, step):
    """Bracket the discrete harmonic integral, before conditional smoothing."""
    (first, mass_grid), (second, next_grid) = pair
    z = first[3]
    np.testing.assert_array_equal(z, second[3])
    bounds = 1e7 / np.stack([ce_thermal.NM + 0.5, ce_thermal.NM - 0.5], axis=-1)
    limit = mass_grid.shape[-1] // 2
    n = np.arange(-limit, limit + 1)
    w = primary["w"]
    delta = (n[:, None] * w[0] + n[None, :] * w[1]).ravel()
    intervals = (
        bounds[None, :, None, :] - z[:, None, None, None] - delta[None, None, :, None]
    )
    pairs, alias = ce_pair.cdf_pair(
        *d.jumps(t),
        step,
        32768.0,
        primary["residual_factor"].ravel(),
        intervals.reshape(14, -1, 2),
    )
    kernel = pairs.reshape(14, 2, -1, 2)

    # Add the per-branch relative area tolerance checked independently in solve.
    # Allow both vertices to reach this tolerance in the signed difference.
    slack = 2e-10 * (mass_grid.sum() + next_grid.sum())

    # Reuse exactly the same rounded residual distributions for the two vertices.
    def totals(weights):
        a = weights.reshape(14, -1)
        return (
            np.einsum("nk,njki->ji", np.maximum(a, 0), kernel)
            + np.einsum("nk,njki->ji", np.minimum(a, 0), kernel[..., ::-1])
            + np.array([-slack, slack])
        ).tolist()

    result = []
    for lines, weights in pair:
        x, y, s, z, elastic = lines
        smooth = []
        for low, high in bounds:
            smooth.append(
                y @ (ndtr((high - x) / s) - ndtr((low - x) / s))
                + elastic[(z >= low) & (z <= high)].sum()
            )
        result.append(
            dict(
                step_cm1=step,
                K=t,
                alias_probability_bound=alias,
                dipole_bounds=totals(weights),
                gaussian=smooth,
            )
        )
    result[1]["dynamic_minus_condon"] = totals(next_grid - mass_grid)
    return result


def thermal_response(p, film, b, cuts):
    """Evaluate the probe amplitudes and retain both optical channels."""
    trace = []
    areas = []
    oscillator = []
    for t in ce_thermal.T:
        lines, mat = solve(p, film, b, t, cuts)
        branches = [row.reshape(14, -1) for row in lines]
        probe = 1e7 / ce_thermal.NM
        parts = np.stack([d.response(v, probe) for v in zip(*branches, strict=True)])
        np.testing.assert_allclose(
            parts.sum(0), d.response(lines, probe), rtol=1e-10, atol=0
        )
        trace.append(parts)
        x, y, _, z, elastic = branches
        areas.append(mat.sum((1, 2)).reshape(7, 2).sum(0).tolist())
        oscillator.append(
            ((x * y).sum(1) + z.ravel() * elastic.ravel()).reshape(7, 2).sum(0).tolist()
        )
    chi = np.array(trace)
    cell = film[0]["frame"]["structure"]["cell_A"]
    absorption = d.ce_cold.absorption(chi.sum(1), cell)
    shares = chi.imag / chi.imag.sum(1, keepdims=True)
    rates = shares * np.array(absorption["ce"])[:, None, :]
    np.testing.assert_allclose(rates.sum(1), absorption["ce"], rtol=1e-11, atol=0)
    return dict(
        absorption_cm_1=dict(count=absorption),
        ce_4f_5d_probe_cm1=rates.reshape(-1, 7, 2, 2).tolist(),
        dipole_area=areas,
        oscillator=oscillator,
        narrow_windows=[],
    )


def predict(primary, samples, deriv):
    nm = np.loadtxt(d.ce_absorbance.TABLE, skiprows=1, delimiter=",", usecols=2)
    result = {}
    for name in chain.CASES:
        b = deriv[name]
        pred = thermal_response(primary, samples[0], b, CUTS[-1])
        chk = thermal_response(primary, samples[0], b, CUTS[0])
        rel = max(
            np.max(
                abs(
                    np.array(pred["absorption_cm_1"]["count"][k])
                    / chk["absorption_cm_1"]["count"][k]
                    - 1
                )
            )
            for k in ("total", "ce")
        )
        if rel > 1e-9:
            raise ArithmeticError("count truncation")
        positions = {}
        for key, sample in zip(d.CASES, samples, strict=True):
            lines, _ = solve(primary, sample, b, 295, CUTS[1])
            peaks = d.peaks(lines, 128)
            coarse, _ = solve(primary, sample, b, 295, CUTS[0])
            np.testing.assert_allclose(peaks, d.peaks(coarse, 64), rtol=0, atol=1e-3)
            positions[key] = dict(count=peaks)
            if key == "film":
                pred["film"] = dict(
                    nm=nm.tolist(), stack=d.film_transmission(sample[0], lines, nm)
                )
        result[name] = dict(
            pred, positions_cm1=positions, peak_relative_count_error=rel
        )
    for t in (123, 473):
        keys = ("condon", "dynamic")
        pair = [solve(primary, samples[0], deriv[k], t, CUTS[1]) for k in keys]
        for h in ce_pair.MESH:
            for key, val in zip(keys, windows(primary, pair, t, h), strict=True):
                result[key]["narrow_windows"].append(val)
    return result


def validate(pred, db):
    checks = {}
    sites = d.read("dephase")["prediction"]["geometry"]
    for k, value in pred.items():
        report = d.validate(dict(value, geometry=sites), db)
        del report["positions"]["paterek"]["static_mixture_min_relative_error"]
        checks[k] = report
    return checks


def transfer_field(primary, samples, b):
    """A second EFG hypothesis: transfer local changes in the Hamiltonian.

    Shift the entire reduced Ce matrix at each axial displacement by
    the zero-displacement sample difference. Rediagonalize before
    differencing. The host curvature remains the archived film curvature.
    """
    film, efg = samples
    f = d.read("mforce")
    matrices = d.read("khess")["original_matrices_Ha"]
    matrices.update(
        {
            p["basis_coords_sha256"]: p["matrix_Ha"]
            for p in d.read("exgrad_refine")["points"]
        }
    )
    coords = {
        (r["q_bohr"], r["s_bohr"]): np.asarray(matrices[r["basis_coords_sha256"]])
        for r in f["rows"]
    }
    origin = coords[0, 0]
    np.testing.assert_array_equal(origin, film[0]["increment"])
    h = primary["raw"]["step_bohr"]
    gradients = []
    cos = []
    for sample, _, _ in samples:
        h0 = np.diag(sample["diagonal"]) + d.ce_survey._lift(sample["increment"])
        u = np.linalg.eigh(h0)[1]

        def gaps(pos, h0=h0, u=u):
            e, v = np.linalg.eigh(h0 + d.ce_survey._lift(coords[tuple(pos)] - origin))
            np.testing.assert_allclose(e[::2], e[1::2], rtol=0, atol=1e-10)
            _, cs = ce_transmit_mode.align(u, v, np.eye(len(u)))
            cos.append(min(cs))
            return (e[:18:2] - e[0]) * HARTREE_CM1

        gradients.append(
            np.stack(
                [(gaps(h * axis) - gaps(-h * axis)) / (2 * h) for axis in np.eye(2)]
            )
        )
    np.testing.assert_allclose(
        gradients[0], primary["raw"]["slopes_cm1_bohr"], atol=1e-6, rtol=0
    )
    raw = dict(primary["raw"], slopes_cm1_bohr=gradients[1])
    mass = primary["mass"]
    surf = ce_mforce.surface(raw, mass, 0)
    lg = -0.5 * surf["g"] @ surf["minima"].T
    gram = ce_pair.gram(raw, mass, "transfer")
    residual = ce_pair.endpoints(efg[0], gram - lg)
    model = dict(
        primary,
        raw=raw,
        residual_factor=np.array(residual["factors"]),
        local_gram_cm1=lg,
        minima=surf["minima"] @ primary["rotation"],
    )
    state = (efg[0], ce_pair.endpoints(efg[0], gram), efg[2])
    coarse, fine = [
        d.peaks(solve(model, state, b, 295, cut)[0], size)
        for cut, size in zip(CUTS, [64, 128], strict=True)
    ]
    np.testing.assert_allclose(coarse, fine, atol=1e-3, rtol=0)
    return dict(
        cos2_min=min(cos),
        slopes_cm1_bohr=gradients[1].tolist(),
        relative_change=np.linalg.norm(gradients[1] - gradients[0])
        / np.linalg.norm(gradients[0]),
        peaks_cm1=fine,
    )


def agreement(primary, film, b):
    """Matched 473 K all-branch measurement, including bath and probe."""
    records = []
    traces = []
    grids = []
    for explicit in (True, False, False, True):
        load = os.getloadavg()[0]
        t, c = perf_counter(), process_time()
        lines, weights = solve(primary, film, b, 473, CUTS[-1], explicit=explicit)
        traces.append(d.response(lines, 1e7 / ce_thermal.NM))
        grids.append(weights)
        records.append(
            dict(
                explicit=explicit,
                wall_s=perf_counter() - t,
                cpu_s=process_time() - c,
                load=[load, os.getloadavg()[0]],
            )
        )
    rel = np.max(abs(np.array(traces) / traces[0] - 1))
    tv = np.max(
        np.sum(abs(np.array(grids) - grids[0]), axis=(-1, -2)) / grids[0].sum((1, 2))
    )
    if not max(rel, tv) < 1e-10:
        raise ArithmeticError("explicit shell control failed")
    return dict(
        runs=records,
        relative_response=rel,
        relative_L1=tv,
        load_ok=max(max(r["load"]) for r in records) < 16,
    )


def source():
    refs = ce_pair.source() | ce_sideband.source()
    for path in (Path(__file__), d.HERE / "ce_pair.json", Path(ce_pair.__file__)):
        refs[str(path.resolve().relative_to(d.HERE.resolve().parents[1]))] = (
            ce_structure.sha(path)
        )
    return refs


def report(db):
    start, cpu = perf_counter(), process_time()
    load = os.getloadavg()[0]
    affinity = sorted(os.sched_getaffinity(0))
    threads = {
        k: os.getenv(k)
        for k in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMBA_NUM_THREADS",
        )
    }
    if len(affinity) != 1 or set(threads.values()) != {"1"}:
        raise ValueError("one thread required")
    refs = source()
    if ce_pair.source() != d.read("pair")["sha256"]:
        raise ValueError("changed original transfer frame")
    primary, samples, deriv, min_cos = frames()
    timing = agreement(primary, samples[0], deriv["dynamic"])
    field = transfer_field(primary, samples, deriv["dynamic"])
    pred = predict(primary, samples, deriv)
    pred["dynamic"]["positions_cm1"]["paterek"]["transfer_field"] = field["peaks_cm1"]
    checks = validate(pred, db)
    if refs != source():
        raise ValueError("source drift")
    return dict(
        sha256=refs,
        temperature_K=list(ce_thermal.T),
        cuts=CUTS,
        local_gram_cm1=primary["local_gram_cm1"].tolist(),
        residual_factor=primary["residual_factor"].tolist(),
        coefficient_min_cos2=min_cos,
        prediction=pred,
        validation=checks,
        field=field,
        timing=timing,
        wall_s=perf_counter() - start,
        cpu_s=process_time() - cpu,
        load=[load, os.getloadavg()[0]],
        affinity=affinity,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        threads=threads,
        python=sys.version.split()[0],
        numpy=np.__version__,
        scipy=scipy.__version__,
    )


if __name__ == "__main__":
    ce_structure.dump(sys.argv[2], report(Path(sys.argv[1])))
