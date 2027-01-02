"""Ce:YAG state-dependent displacements and an unsmoothed window check.

The bulk bath is known only for the lowest transition.  Transfer ratios of
the local elastic energies using a common potential for all nine states.
The probe response uses the earlier conditional Gaussian approximation.
Separately enclose narrow-window dipole weights of the discrete harmonic
measure by rounding every signed phonon jump both ways before convolution.
"""

from __future__ import annotations

import os
import resource
import sys
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import scipy
from scipy.fft import irfft, rfft
from scipy.linalg import block_diag
from scipy.special import ndtr

from docs.branch_physics import ce_dephase as d
from docs.branch_physics import (
    ce_exgrad,
    ce_mforce,
    ce_structure,
    ce_thermal,
    ce_transmit,
    ce_transmit_mode,
)

CUTOFFS = (60, 76)
MESH = (0.125, 0.0625)


def gram(raw, mass, model):
    """Gram matrix of relaxed displacement energies, referenced to 4f1."""
    surface = ce_mforce.surface(raw, mass, 0.0)
    g = surface["g"]
    k = surface["k"][0]
    if np.any(g[0] != 0):
        raise ValueError("ground counterforce not removed")
    local = 0.5 * g @ np.linalg.solve(k, g.T)
    target = d.hr.moments(0.0)["lambda_cm1"]
    upper = np.r_[np.zeros(7), np.ones(2)]
    if not 0 < local[7, 7] < target:
        raise ValueError("unsupported partition of relaxation energy")
    if model == "transfer":
        return local * (target / local[7, 7])
    if model == "residual":
        return local + (target - local[7, 7]) * np.outer(upper, upper)
    if model == "shared":
        return target * np.outer(upper, upper)
    raise ValueError("unknown transfer model")


def endpoints(sample, matrix):
    """Absorption from equilibrated displaced 4f oscillators."""
    e, _ = d.electronic(sample, 295)
    thermal = sample["prediction"]["thermal"]
    initial = np.asarray(thermal["initial_cm1"])
    dipole = np.asarray(thermal["models"]["dynamic"]["f"]) / e
    if not (
        matrix.shape == (9, 9)
        and np.isfinite(matrix).all()
        and np.allclose(matrix, matrix.T, atol=1e-10, rtol=0)
        and np.linalg.eigvalsh(matrix).min() >= -1e-9
        and not np.any(matrix[0])
    ):
        raise ValueError("inconsistent displacement metric")
    lower, upper = np.diag(matrix)[:7], np.diag(matrix)[7:]
    zpl = e + lower[:, None] - upper
    distance = lower[:, None] + upper - 2 * matrix[:7, 7:]
    factors = distance / d.hr.moments(0.0)["lambda_cm1"]
    if not (np.all(zpl > 0) and np.all(factors > 0)):
        raise ValueError("expected finite nonzero sidebands")
    return dict(
        initial_cm1=(initial - lower).tolist(),
        zpl_cm1=zpl.tolist(),
        centers_cm1=(zpl + distance).tolist(),
        factors=factors.tolist(),
        area=dipole.tolist(),
    )


def lines_at(state, temp, cutoff):
    w, p, q = d.jumps(temp)
    pop = ce_transmit._boltzmann(np.array(state["initial_cm1"]), temp)
    areas = np.array(state["area"]) * pop[:, None]
    zpl = np.ravel(state["zpl_cm1"])
    branches = [
        d.conditional(w, p * a, q * a, cutoff) for a in np.ravel(state["factors"])
    ]
    z, weight, mean, width = map(np.array, zip(*branches, strict=True))
    elastic = z * areas.ravel()
    centers = zpl[:, None] + mean
    weights = areas.ravel()[:, None] * weight
    if not np.all((ndtr(-centers / width) * weight).sum(1) < 1e-12):
        raise ArithmeticError("unresolved negative-frequency tail")
    np.testing.assert_allclose(
        (weights * centers).sum(1) + zpl * elastic,
        areas.ravel() * np.ravel(state["centers_cm1"]),
        rtol=1e-11,
        atol=0,
    )
    return centers.ravel(), weights.ravel(), width.ravel(), zpl, elastic


def thermal(state, cell, cutoff):
    """Sum susceptibilities before taking the index and splitting dissipation."""
    parts = []
    x = 1e7 / ce_thermal.NM
    for t in ce_thermal.T:
        lines = lines_at(state, t, cutoff)
        branches = [v.reshape(14, -1) for v in lines]
        traces = np.stack([d.response(b, x) for b in zip(*branches, strict=True)])
        np.testing.assert_allclose(traces.sum(0), d.response(lines, x), rtol=1e-11)
        parts.append(traces)
    chi = np.stack(parts)
    total = chi.sum(1)
    absorption = d.ce_cold.absorption(total, cell)
    rates = np.asarray(absorption["ce"]) / total.imag
    per_branch = (chi.imag * rates[:, None]).reshape(len(parts), 7, 2, 2)
    np.testing.assert_allclose(per_branch.sum((1, 2)), absorption["ce"], rtol=1e-12)
    return absorption, per_branch.tolist()


def jump_grid(w, p, q, step, half, sign):
    """Log characteristic function per unit coupling on a periodic grid."""
    if not (
        w.ndim == 1
        and w.shape == p.shape == q.shape
        and np.isfinite(w + p + q).all()
        and w.size > 0
        and (w > 0).all()
        and (p >= 0).all()
        and (q >= 0).all()
        and sign in (-1, 1)
        and step > 0
        and np.frexp(step)[0] == 0.5
        and half % step == 0
        and 1 < half / step <= 2**21
        and w.max() + step < half
    ):
        raise ValueError("invalid grid or bath")
    increments = np.r_[w, -w]
    rates = np.r_[p, q]
    bins = sign * np.ceil(sign * increments / step).astype(int)
    n = 2 * int(half / step)
    histogram = np.bincount(bins % n, weights=rates, minlength=n)
    exponent = rfft(histogram)
    exponent -= rates.sum()
    tilt = 2.0 / (w.max() + step)
    # Bound left and right aliasing before cylindrical folding.
    cumulant = np.expm1(np.outer([-tilt, tilt], bins * step)) @ rates
    return exponent, tilt, cumulant


def cdf_pair(w, p, q, step, half, factors, bounds):
    """Probability enclosures for a closed interval per branch and probe.

    X_down <= X <= X_up for every realization.  Lower probability uses
    F_up(high) - F_down(low-).  Upper uses F_down(high) - F_up(low-).
    """
    if (
        factors.ndim != 1
        or not factors.size
        or not np.all(np.isfinite(factors) & (factors > 0))
        or bounds.ndim != 3
        or bounds.shape[0] != len(factors)
        or bounds.shape[-1] != 2
        or not (abs(bounds) < half).all()
        or (bounds[..., 0] > bounds[..., 1]).any()
    ):
        raise ValueError("invalid intervals or factors")
    out = np.zeros_like(bounds, dtype=float)
    alias = 0.0
    for sign in (-1, 1):
        exponent, tilt, cumulant = jump_grid(w, p, q, step, half, sign)
        n = len(exponent) - 1
        bins = bounds / step
        lower = n + np.ceil(bins[..., 0]).astype(int)
        upper = n + np.floor(bins[..., 1]).astype(int) + 1
        tail = np.exp(factors[:, None] * cumulant - tilt * half).sum(1)
        alias = max(alias, tail.max())
        if not np.isfinite(tail).all() or alias > 1e-10:
            raise ArithmeticError("insufficient span for Poisson tails")
        for a in np.unique(factors):
            mask = factors == a
            prob = irfft(np.exp(a * exponent))
            cdf = np.r_[0.0, np.cumsum(np.roll(prob, n))]
            if abs(cdf[-1] - 1) > 1e-10 or prob.min() < -1e-12:
                raise ArithmeticError("invalid cyclic sum")
            error = tail[mask, None] + 1e-10
            out[mask, :, int(sign < 0)] += cdf[upper[mask]] - sign * error
            out[mask, :, int(sign > 0)] -= cdf[lower[mask]] - sign * error
    if np.any(out[..., 0] > out[..., 1]):
        raise ArithmeticError("inverted window interval")
    return out.clip(0, 1), alias


def windows(state, temp, step):
    """Integrated thermal dipole strength, separate from point absorption."""
    x, y, s, z, elastic = lines_at(state, temp, CUTOFFS[-1])
    nm = ce_thermal.NM
    limits = 1e7 / np.stack([nm + 0.5, nm - 0.5], -1)
    bounds = limits - z[:, None, None]
    w, p, q = d.jumps(temp)
    factors = np.ravel(state["factors"])
    pair, alias = cdf_pair(w, p, q, step, 32768.0, factors, bounds)
    pop = ce_transmit._boltzmann(np.array(state["initial_cm1"]), temp)
    strength = (pop[:, None] * state["area"]).ravel()
    discrete = np.einsum("i,ijk->jk", strength, pair)
    smooth = []
    for low, high in limits:
        weight = y @ (ndtr((high - x) / s) - ndtr((low - x) / s))
        smooth.append(weight + elastic[(low <= z) & (z <= high)].sum())
    return dict(
        K=temp,
        step_cm1=step,
        alias_probability_bound=alias,
        dipole_bounds=discrete.tolist(),
        gaussian=smooth,
    )


def predict():
    force = d.read("mforce")
    archive = d.read("dephase")
    if archive["sha256"] != d.source():
        raise ValueError("changed comparison baseline")
    film, efg = (d.read("joint_light_" + k) for k in d.CASES)
    mode = force["mode"]
    if not (
        mode["cluster"] == 16
        and all(r["radial_sha"] == film["frame"]["radial_sha"] for r in force["rows"])
        and efg["frame"]["radial_sha"] == film["frame"]["radial_sha"]
        and [a["frame"]["structure"]["geometry"] for a in (film, efg)] == list(d.CASES)
    ):
        raise ValueError("different radial space or geometry")
    np.testing.assert_allclose(
        mode["lines_cm1"], d.electronic(film, 295)[0], rtol=0, atol=1e-7
    )
    cell = film["frame"]["structure"]["cell_A"]
    nm = np.loadtxt(d.ce_absorbance.TABLE, skiprows=1, delimiter=",", usecols=2)
    predictions = {}
    for key in ("transfer", "coarse", "residual", "shared"):
        matrix = gram(
            force["coarse" if key == "coarse" else "raw"],
            mode["mass_me"],
            "transfer" if key == "coarse" else key,
        )
        state = endpoints(film, matrix)
        lines = lines_at(state, 295, CUTOFFS[-1])
        absorption, parts = thermal(state, cell, CUTOFFS[-1])
        ref, _ = thermal(state, cell, CUTOFFS[0])
        error = max(
            np.max(abs(np.array(absorption[k]) / ref[k] - 1)) for k in ("total", "ce")
        )
        if error >= 1e-9:
            raise ArithmeticError("unconverged phonon counts")
        positions = {}
        for k, sample in zip(d.CASES, (film, efg), strict=True):
            # Transfer the film displacement matrix only, never its optical frame.
            sample_lines = lines_at(endpoints(sample, matrix), 295, CUTOFFS[-1])
            peak = d.peaks(sample_lines, 128)
            np.testing.assert_allclose(
                peak, d.peaks(sample_lines, 64), rtol=0, atol=1e-3
            )
            positions[k] = dict(count=peak)
        checks = []
        if key in ("transfer", "shared"):
            for temp in (ce_thermal.T[0], ce_thermal.T[-1]):
                checks.extend(windows(state, temp, step) for step in MESH)
        predictions[key] = dict(
            gram_cm1=matrix.tolist(),
            state=state,
            peak_relative_count_error=error,
            positions_cm1=positions,
            film=dict(nm=nm.tolist(), stack=d.film_transmission(film, lines, nm)),
            absorption_cm_1=dict(count=absorption),
            ce_4f_5d_probe_cm1=parts,
            narrow_windows=checks,
        )
    baseline = archive["prediction"]
    np.testing.assert_allclose(
        predictions["shared"]["absorption_cm_1"]["count"]["total"],
        baseline["absorption_cm_1"]["count"]["total"],
        rtol=1e-10,
        atol=0,
    )
    return predictions


def coupling():
    """Linear off-diagonal 4f model in the archived Ce coefficient frame."""
    film = d.read("joint_light_film")
    f = d.read("mforce")
    frames = d.read("exgrad_refine")["points"]
    matrices = dict(d.read("khess")["original_matrices_Ha"])
    matrices.update({p["basis_coords_sha256"]: p["matrix_Ha"] for p in frames})
    rows = {
        (r["q_bohr"], r["s_bohr"]): np.asarray(matrices[r["basis_coords_sha256"]])
        for r in f["rows"]
    }
    np.testing.assert_array_equal(rows[0, 0], film["increment"])
    h = f["raw"]["step_bohr"]
    tangent = np.stack(
        [
            ce_exgrad.derivative(
                np.stack([rows[tuple(t * a)] for t in (0, -h, h, -2 * h, 2 * h)]), h
            )
            for a in np.eye(2)
        ]
    )
    e, u = np.linalg.eigh(np.diag(film["diagonal"]) + d.ce_survey._lift(rows[0, 0]))
    energy = (e[:14] - e[0]) * d.constants.HARTREE_CM1
    np.testing.assert_allclose(
        energy,
        np.repeat(film["prediction"]["thermal"]["initial_cm1"], 2),
        atol=1e-7,
        rtol=0,
    )
    lower = u[:, :14]
    grad = lower.conj().T @ d.ce_survey._lift(tangent) @ lower * d.constants.HARTREE_CM1
    grad -= (
        np.eye(14) * np.trace(grad[:, :2, :2], axis1=1, axis2=2).real[:, None, None] / 2
    )
    mass = f["mode"]["mass_me"]
    surface = ce_mforce.surface(f["raw"], mass, 0)
    # Remove the part of the ground curvature regenerated by the explicit
    # inter-doublet mixing. Keep spectator contributions in the common K.
    mix = -np.einsum(
        "aim,bmi,m->ab", grad[:, :2, 2:], grad[:, 2:, :2], 1 / energy[2:]
    ).real
    spring = surface["k"][0] - mix
    vals, axes = np.linalg.eigh(spring)
    if not np.all(vals > 0):
        raise ArithmeticError("unstable diabatic reference")
    frequency = np.sqrt(vals * d.constants.HARTREE_CM1 / mass)
    scale = np.sqrt(d.constants.HARTREE_CM1 / (2 * mass * frequency))
    v = np.einsum("ap,p,aij->pij", axes, scale, grad)
    mu = ce_transmit_mode._operators(u, np.asarray(film["tensors"]))["dynamic"]
    dipole = mu.reshape(7, 2, 3, 2, 2).transpose(1, 2, 3, 0, 4).reshape(2, 6, 14)
    weights = (
        2 * (dipole.conj().swapaxes(1, 2) @ dipole) / (3 * d.constants.HARTREE_CM1)
    )
    expected = (
        np.asarray(film["prediction"]["thermal"]["models"]["dynamic"]["f"])
        / d.electronic(film, 295)[0]
    )
    diagonals = weights.diagonal(axis1=1, axis2=2).real.T
    np.testing.assert_allclose(
        diagonals.reshape(7, 2, 2).mean(1), expected, rtol=1e-10, atol=0
    )
    return energy, frequency, v, weights, mix


def factor(v, weights):
    """Parallel transport along a star, then check the full pair graph."""
    rotations = [np.eye(2)]
    for k in range(1, 7):
        edges = v[:, 2 * k : 2 * k + 2, :2]
        edge = edges[np.linalg.norm(edges, axis=(1, 2)).argmax()]
        left, s, right = np.linalg.svd(edge)
        if s.min() < 1e-10:
            raise ValueError("singular link in the Kramers frame")
        rotations.append(left @ right)
    u = block_diag(*rotations)
    out = []
    for x in (v, weights):
        y = u.conj().T @ x @ u
        reduced = y.reshape(2, 7, 2, 7, 2).trace(axis1=2, axis2=4).real / 2
        residual = np.linalg.norm(y - np.kron(reduced, np.eye(2)), axis=(1, 2))
        if np.any(residual > 1e-8 * np.linalg.norm(x, axis=(1, 2))):
            raise ValueError("non-scalar Kramers graph")
        out.extend((reduced, residual))
    return out


def vibronic(energy, frequency, v, weights, cutoff, temperatures, *, paired=False):
    """Exact finite-shell thermal trace for the two local oxygen modes."""
    if not (
        type(cutoff) is int
        and 1 <= cutoff <= 18
        and v.shape == (2, 14, 14)
        and weights.shape == (2, 14, 14)
        and energy.shape == (14,)
        and frequency.shape == (2,)
        and np.all(frequency > 0)
        and all(
            np.isfinite(x).all() for x in (energy, frequency, v, weights, temperatures)
        )
        and np.all(np.asarray(temperatures) > 0)
        and len(temperatures) > 0
        and all(
            np.allclose(x, x.conj().swapaxes(1, 2), atol=1e-10, rtol=0)
            for x in (v, weights)
        )
    ):
        raise ValueError("unsupported oscillator or 4f manifold")
    shell = d.ce_cold.sb._shells(cutoff)[0]
    n = len(shell)
    check = {}
    if paired:
        v, dv, weights, dw = factor(v, weights)
        pair_mean = energy.reshape(7, 2).mean(1)
        pair_error = abs(energy - np.repeat(pair_mean, 2)).max()
        if pair_error > 1e-8:
            raise ValueError("split doublet")
        energy = pair_mean
        # Bound the original finite-matrix perturbation by the product
        # norms of the coordinate ladder and each residual block.
        check = dict(
            error_cm1=pair_error + 2 * np.sqrt(cutoff) * dv.sum(),
            weights_error=dw.tolist(),
        )
    m = len(energy)
    h = np.zeros((n, m, n, m), dtype=np.result_type(v, np.float64))
    for k in range(2):
        i = np.flatnonzero(shell[:, k])
        j = i - shell[i].sum(1) - 1 + k
        h[i, :, j, :] = np.sqrt(shell[i, k, None, None]) * v[k]
        h[j, :, i, :] = h[i, :, j, :]
    h = h.reshape(n * m, n * m)
    np.fill_diagonal(h, energy + (shell @ frequency)[:, None])
    e, u = np.linalg.eigh(h)
    if not paired:
        np.testing.assert_allclose(e[::2], e[1::2], atol=1e-8, rtol=0)
    # Trace over phonons, retaining full electronic coherence. Closure
    # over final vibrations is valid for integrated dipole weights only.
    population = np.exp(
        -(e - e[0]) / (ce_transmit.KT * np.array(temperatures)[:, None])
    )
    population /= population.sum(1)[:, None]
    phi = np.ascontiguousarray(u.reshape(n, m, -1).transpose(2, 1, 0))
    rho = population @ ((phi @ phi.conj().swapaxes(1, 2)).reshape(len(e), -1))
    rho = rho.reshape(-1, m, m)
    np.testing.assert_allclose(rho.trace(axis1=1, axis2=2), 1, atol=1e-11, rtol=0)
    multiplicity = m // 7
    indices = np.arange(m) // multiplicity
    same = indices[:, None] == indices
    second = slice(multiplicity, 2 * multiplicity)
    return dict(
        cutoff=cutoff,
        dimension=n * m,
        pair_checks=check,
        lowest_gaps_cm1=(e[::multiplicity][:5] - e[0]).tolist(),
        full=np.einsum("tij,bji->tb", rho, weights).real.tolist(),
        populations=np.einsum("tij,bji->tb", rho * same, weights).real.tolist(),
        second_4f=rho[:, second, second].trace(axis1=1, axis2=2).real.tolist(),
    )


def resonance():
    energy, frequency, v, weights, mix = coupling()
    temps = ce_thermal.T
    # Diagonal 4f control has an exact partition function by displacement.
    shifts = (abs(v.diagonal(axis1=1, axis2=2)) ** 2 / frequency[:, None]).sum(0)
    p = np.exp(-(energy - shifts) / (ce_transmit.KT * np.array(temps)[:, None]))
    p /= p.sum(1)[:, None]
    ref = p @ weights.diagonal(axis1=1, axis2=2).real.T
    checks = [vibronic(energy, frequency, v, weights, 12, temps)]
    measurements = []
    for paired in (False, True, True, False):
        load = os.getloadavg()[0]
        start, cpu = perf_counter(), process_time()
        result = vibronic(energy, frequency, v, weights, 16, temps, paired=paired)
        measurements.append(
            dict(
                paired=paired,
                wall_s=perf_counter() - start,
                cpu_s=process_time() - cpu,
                load=[load, os.getloadavg()[0]],
                result=result,
            )
        )
    checks.append(measurements[0]["result"])
    for measurement in measurements:
        np.testing.assert_allclose(
            measurement["result"]["lowest_gaps_cm1"],
            checks[1]["lowest_gaps_cm1"],
            rtol=0,
            atol=1e-7,
        )
        for key in ("full", "populations", "second_4f"):
            np.testing.assert_allclose(
                measurement["result"][key], checks[1][key], rtol=1e-8, atol=0
            )
    delta = np.max(abs(np.array(checks[0]["full"]) / checks[1]["full"] - 1))
    if not delta < 1e-6:
        raise ArithmeticError("two-mode thermal trace not converged")
    return dict(
        frequencies_cm1=frequency.tolist(),
        gap_cm1=energy[2],
        mode_couplings_cm1=(
            np.linalg.norm(v[:, :2, 2:4], axis=(1, 2)) / np.sqrt(2)
        ).tolist(),
        mixing_cm1_bohr2=mix.tolist(),
        temperature_K=temps,
        diagonal=ref.tolist(),
        traces=checks,
        measurements=measurements,
        max_change=delta,
    )


def source():
    refs = d.source()
    for path in (
        Path(__file__),
        Path(ce_mforce.__file__),
        Path(ce_transmit_mode.__file__),
        Path(ce_exgrad.__file__),
        Path(d.ce_cold.sb.__file__),
        d.HERE / "ce_khess.json",
        d.HERE / "ce_exgrad_refine.json",
        d.HERE / "ce_mforce.json",
        d.HERE / "ce_dephase.json",
    ):
        refs[str(path.relative_to(d.HERE.parents[1]))] = ce_structure.sha(path)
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
        raise ValueError("require one CPU thread")
    refs = source()
    predictions = predict()
    coupling_check = resonance()
    checks = {}
    old = d.read("dephase")
    for key, value in predictions.items():
        test = d.validate(dict(value, geometry=old["prediction"]["geometry"]), db)
        del test["positions"]["paterek"]["static_mixture_min_relative_error"]
        checks[key] = test
    if refs != source():
        raise ArithmeticError("source drift")
    return dict(
        sha256=refs,
        prediction=predictions,
        resonance=coupling_check,
        validation=checks,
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
