"""Unbroadened two-mode CeO16 sidebands with coherent linear dipoles.

The spectral measure is transition dipole strength, not oscillator strength
or a point absorption coefficient. Keep the frozen electronic frames,
distinct harmonic surfaces and signed HT derivatives from ce_force_chain.
"""

from __future__ import annotations

import json
import os
import resource
import sys
from functools import lru_cache
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.special import ndtr

from atomx import constants
from atomx.constants import HARTREE_CM1
from docs.branch_physics import (
    ce_force_chain as chain,
)
from docs.branch_physics import (
    ce_mforce,
    ce_moment,
    ce_structure,
    ce_thermal,
    ce_transmit,
)

# Complete shells, including the raising leg handled separately.
CUTOFFS = ((24, 36), (30, 52))


@lru_cache(maxsize=8)
def _shells(limit):
    if type(limit) is not int or not 0 <= limit <= 64:
        raise ValueError("invalid total phonon cutoff")
    q = np.array([(a, n - a) for n in range(limit + 1) for a in range(n + 1)])
    n = q.sum(axis=1)
    prev = np.maximum(0, n[:, None] * (n[:, None] - 1) // 2 + q[:, :1] - [1, 0])
    root = np.sqrt(q)
    for a in (q, root, prev):
        a.flags.writeable = False
    return q, root, prev


def overlaps(s, mass, i, j, ni, nf):
    """Analytic overlap of normal modes on two quadratic surfaces.

    G(t) = prefactor exp(d.t + t.R.t / 2) generates normalized overlaps
    with coefficients <n|m> / sqrt(n!m!). The four formal variables
    correspond to the two initial and two final phonon numbers.
    """
    if not (0 <= i < 7 <= j < 9 and mass > 0 and np.isfinite(mass)):
        raise ValueError("invalid surfaces or mass")
    axes = s["axes"][[i, j]]
    q = s["minima"][[i, j]]
    precision = s["omega"][[i, j]] * (mass / HARTREE_CM1)
    k = (axes * precision[:, None, :]) @ axes.swapaxes(1, 2)
    g = np.linalg.inv(k.sum(0))
    x = g @ np.einsum("nij,nj->i", k, q)
    modes = axes * np.sqrt(2 * precision)[:, None, :]
    l = np.column_stack(modes)
    d = np.einsum("ni,nij->nj", x - q, modes).ravel()
    r = l.T @ g @ l - np.eye(4)
    exponent = np.einsum("ni,nij,nj", x - q, k, x - q)
    a, root, prev = _shells(ni)
    b, other, lower = _shells(nf)
    fc = np.empty((len(a), len(b)))
    fc[0, 0] = (
        2
        * np.prod(precision) ** 0.25
        * np.sqrt(np.linalg.det(g))
        * np.exp(-exponent / 2)
    )
    # First create the final-state ladder from the initial ground state.
    for m in range(1, len(b)):
        u = int(b[m, 0] == 0)
        h = lower[m, u]
        val = d[u + 2] * fc[0, h]
        for v in range(2):
            if b[h, v]:
                val += r[u + 2, v + 2] * other[h, v] * fc[0, lower[h, v]]
        fc[0, m] = val / other[m, u]
    # Then create each initial state against the entire final basis.
    for n in range(1, len(a)):
        u = int(a[n, 0] == 0)
        h = prev[n, u]
        val = d[u] * fc[h]
        for v in range(2):
            if a[h, v]:
                val += r[u, v] * root[h, v] * fc[prev[h, v]]
            val += r[u, v + 2] * other[:, v] * fc[h, lower[:, v]]
        fc[n] = val / root[n, u]
    return fc


def sticks(s, mass, i, j, gap, mu, slope, ni, nf):
    """Energies and dipole areas with both HT legs and their interference."""
    mu, slope = np.asarray(mu), np.asarray(slope)
    if not (
        mu.ndim == 1
        and mu.size
        and slope.shape == (2, mu.size)
        and np.isfinite(mu).all()
        and np.isfinite(slope).all()
        and gap > 0
        and np.isfinite(gap)
    ):
        raise ValueError("invalid optical amplitude, gradient or vertical energy")
    a, root, prev = _shells(ni)
    b = _shells(nf)[0]
    fc = overlaps(s, mass, i, j, ni + 1, nf)
    e = (gap + s["zpl"][j] - s["zpl"][i] + b @ s["omega"][j])[None, :] - (
        a @ s["omega"][i]
    )[:, None]
    scale = np.sqrt(HARTREE_CM1 / (2 * mass * s["omega"][i]))
    ff = fc[: len(a)]
    shifted = mu + s["minima"][i] @ slope
    coeff = np.vstack([shifted, scale[:, None] * (s["axes"][i].T @ slope)])
    # The real oscillator functions act on all complex optical components.
    # Compress their signed amplitude Gram factor by real QR, with no cutoff.
    compact = np.linalg.qr(np.hstack([coeff.real, coeff.imag]).T, mode="r")
    basis = np.empty((3, *ff.shape))
    basis[0] = ff
    for v in range(2):
        up = np.arange(len(a)) + a.sum(1) + 2 - v
        basis[v + 1] = (
            root[:, v, None] * fc[prev[:, v]] + np.sqrt(a[:, v, None] + 1) * fc[up]
        )
    amplitudes = compact @ basis.reshape(3, -1)
    strength = np.einsum("ij,ij->j", amplitudes, amplitudes).reshape(e.shape)
    condon = ff**2 * np.vdot(mu, mu).real
    linear = (2 * (coeff @ mu.conj()).real @ basis.reshape(3, -1)).reshape(
        e.shape
    ) * ff - 2 * condon
    return e, strength, condon, linear


def window_bound(energy, low, high):
    """Maximal window probability over even unimodal normalized kernels.

    Such a density is a mixture of centered uniform distributions. For an
    out-of-window stick, the best uniform spans the farther endpoint.
    """
    if not (0 < low < high and np.isfinite(high) and np.isfinite(energy).all()):
        raise ValueError("invalid energy interval")
    radius = np.maximum(high - energy, energy - low)
    return np.where(
        (energy >= low) & (energy <= high), 1.0, (high - low) / (2 * radius)
    )


def _branch(s, mode, i, j, mu, b, rows, ni, nf):
    energy, weight, condon, linear = sticks(
        s, mode["mass_me"], i, j + 7, mode["lines_cm1"][i][j], mu, b, ni, nf
    )
    w = s["omega"][i]
    z = np.exp(-w / (ce_transmit.KT * np.array(ce_thermal.T)[:, None]))
    p = (1 - z).prod(1)[:, None] * np.exp(np.log(z) @ _shells(ni)[0].T)
    area = np.array([row["area"] for row in rows])
    norm = area * (3 * HARTREE_CM1)
    mean = np.array([row["center"] for row in rows])
    width = np.array([row["sigma"] for row in rows])
    probe = ce_thermal.NM[1 - j]
    low, high = 1e7 / (probe + 0.5), 1e7 / (probe - 0.5)
    inside = (energy >= low) & (energy <= high)
    bound = window_bound(energy, low, high)
    detuning = np.floor(abs(energy - 1e7 / probe)).astype(int)

    def trace(x):
        return p @ x.sum(1)

    total = trace(weight)
    center = trace(weight * energy) / total
    var = (
        np.array(
            [
                prob @ (weight * (energy - m) ** 2).sum(1)
                for prob, m in zip(p, center, strict=True)
            ]
        )
        / total
    )
    omitted = (norm - total) / norm
    negative = trace(weight * (energy <= 0)) / norm
    errors = np.array(
        [
            abs(1 - p.sum(1)),
            abs(omitted),
            abs(center - mean),
            abs(np.sqrt(var) - width),
            negative,
        ]
    ).max(axis=1)
    if not np.all(errors < [1e-11, 1e-10, 1e-6, 1e-6, 1e-12]):
        raise ArithmeticError(
            f"phonon truncation or failed moment closure {i},{j} {errors}"
        )
    per_band = np.array([row["population"] for row in rows]) * area
    fractions = np.stack(
        [
            trace(weight * inside) / norm,
            trace(condon * inside) / norm,
            trace(linear * inside) / norm,
            ndtr((high - mean) / width) - ndtr((low - mean) / width),
            trace(weight * bound) / norm + np.maximum(omitted, 0),
            p[:, 0] * weight[0, inside[0]].sum() / norm,
        ],
        axis=1,
    )
    histogram = [
        np.bincount(detuning.ravel(), weights=(prob[:, None] * weight).ravel()) / n
        for prob, n in zip(p, norm, strict=True)
    ]
    # Record the strongest resolved stick inside the cold window, retaining
    # the two phonon labels even when energies coincide across branches.
    first, last = np.nonzero(inside)
    sticker = None
    if len(first):
        cold = p[0, first] * weight[first, last] * per_band[0] / norm[0]
        idx = cold.argmax()
        a, b = first[idx], last[idx]
        sticker = dict(
            i=i,
            n=_shells(ni)[0][a].tolist(),
            m=_shells(nf)[0][b].tolist(),
            energy_cm1=float(energy[a, b]),
            area=float(cold[idx]),
        )
    return per_band, fractions, histogram, errors, float(energy[0, 0]), sticker


def resolve(ni, nf):
    force = chain.read("mforce")
    old = chain.read("force_chain")
    mu, deriv = chain.combine(force, chain.read("dvertex"), old["opposed"])
    thermal = chain.read("joint_light_film")["prediction"]["thermal"]
    mode, raw = force["mode"], force["raw"]
    s = ce_mforce.surface(raw, mode["mass_me"], 0.0)
    rows = [
        ce_moment.resolved(thermal, mode, raw, t, mu, deriv["dynamic"], distinct=True)
        for t in ce_thermal.T
    ]
    for t, seq, archive in zip(ce_thermal.T, rows, old["attribution"], strict=True):
        if archive["temperature_K"] != t:
            raise ValueError("different parent temperature")
        for new, ref in zip(seq, archive["branches"], strict=True):
            if (new["i"], new["j"]) != (ref["i"], ref["j"]):
                raise ValueError("different optical branch")
            for key in ("area", "population", "center", "sigma"):
                np.testing.assert_allclose(new[key], ref[key], atol=0, rtol=1e-10)
    out = {}
    errors = []
    for j in (1, 0):
        n = len(rows)
        area = np.zeros(n)
        values = np.zeros((n, 6))
        cold = []
        hist = np.zeros((n, 100000))
        zpl = []
        initial = []
        for i in range(7):
            subset = [seq[2 * i + j] for seq in rows]
            weights, fractions, h, err, zero, stick = _branch(
                s, mode, i, j, mu[i, j], deriv["dynamic"][:, i, j], subset, ni, nf
            )
            errors.append(err)
            area += weights
            values += weights[:, None] * fractions
            initial.append(weights * fractions[:, 0])
            zpl.append(zero)
            if stick is not None:
                cold.append(stick)
            for dst, src, factor in zip(hist, h, weights, strict=True):
                dst[: len(src)] += src * factor
        scaled = values / area[:, None]
        median = np.argmax(np.cumsum(hist, axis=1) >= 0.5 * area[:, None], axis=1) + 1
        out[str(int(ce_thermal.NM[1 - j]))] = dict(
            zpl_cm1=zpl,
            area=area.tolist(),
            fraction=scaled[:, 0].tolist(),
            condon=scaled[:, 1].tolist(),
            interference=scaled[:, 2].tolist(),
            quadratic=(scaled[:, 0] - scaled[:, 1] - scaled[:, 2]).tolist(),
            gaussian=scaled[:, 3].tolist(),
            upper=scaled[:, 4].tolist(),
            phonon_ground=scaled[:, 5].tolist(),
            strongest_cold=max(cold, key=lambda q: q["area"]),
            median_radius_cm1=median.tolist(),
            initial_fraction=(np.array(initial).T / area[:, None]).tolist(),
        )
    return dict(cutoffs=[ni, nf], max_errors=np.max(errors, axis=0).tolist(), bands=out)


def source():
    keys = ["force_chain", "mforce", "dvertex", "joint_light_film", "transmit_modes"]
    paths = [
        Path(__file__),
        Path(ce_thermal.obs.FACTS),
        *[chain.HERE / f"ce_{key}.json" for key in keys],
    ]
    paths += [
        Path(m.__file__)
        for m in (
            chain,
            ce_structure,
            constants,
            chain.ce_dvertex,
            ce_mforce,
            ce_moment,
            ce_transmit,
            ce_thermal,
            ce_thermal.obs,
        )
    ]
    return {
        str(p.resolve().relative_to(chain.ce_outer.ROOT)): ce_structure.sha(p)
        for p in paths
    }


def report(db):
    load = os.getloadavg()[0]
    start, cpu = perf_counter(), process_time()
    hashes = source()
    threads = {
        k: os.environ.get(k)
        for k in (
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OMP_NUM_THREADS",
            "NUMBA_NUM_THREADS",
        )
    }
    if len(os.sched_getaffinity(0)) != 1 or set(threads.values()) != {"1"}:
        raise ValueError("require one CPU and one thread")
    for k, digest in chain.read("force_chain")["sha256"].items():
        if k in hashes and hashes[k] != digest:
            raise ValueError("changed parent source " + k)
    coarse, fine = (resolve(*c) for c in CUTOFFS)
    for nm, band in fine["bands"].items():
        for name, values in band.items():
            if name == "strongest_cold":
                ref = coarse["bands"][nm][name]
                for tag in ("i", "n", "m", "energy_cm1"):
                    if values[tag] != ref[tag]:
                        raise ArithmeticError("changed leading sideband")
                np.testing.assert_allclose(
                    values["area"], ref["area"], rtol=1e-10, atol=0
                )
            else:
                np.testing.assert_allclose(
                    values, coarse["bands"][nm][name], atol=1e-10, rtol=0
                )
    old = chain.read("force_chain")
    if ce_structure.sha(db) != old["database_sha256"]:
        raise ValueError("different experimental database")
    observed = ce_thermal.observation(ce_thermal.obs.read(db))
    if not (json.loads(json.dumps(observed)) == old["observed"] and hashes == source()):
        raise ValueError("different observation or source")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if peak >= 2 * 2**20:
        raise MemoryError("exceeded sideband budget")
    return dict(
        sha256=hashes,
        threads=threads,
        numpy=np.__version__,
        python=sys.version.split()[0],
        database_sha256=old["database_sha256"],
        temperature_K=ce_thermal.T,
        half_window_nm=0.5,
        observed=observed,
        coarse=coarse,
        fine=fine,
        requested_limit_bytes=2 * 2**30,
        wall_s=perf_counter() - start,
        cpu_s=process_time() - cpu,
        affinity=sorted(os.sched_getaffinity(0)),
        load=[load, os.getloadavg()[0]],
        peak_KiB=peak,
    )


if __name__ == "__main__":
    ce_structure.dump(sys.argv[2], report(Path(sys.argv[1])))
