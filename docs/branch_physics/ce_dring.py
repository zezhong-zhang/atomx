"""Positive direct-ring transfer poles for the frozen Ce attachment frames.

The transfer compression is performed per whole degenerate spectator group.
Two nested levels preserve both the static and high-frequency charge moments.
No bare star, screened exchange, or extra static relaxation is added.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from docs.branch_physics import ce_wstar as w

p = w.p
d = w.d
fast = w.fast
CAP = int(3.8 * 2**30)


def project(legs, operator):
    """L_j^T operator L_j before grouping equal spectator energies."""
    shape = legs.shape
    product = (operator @ legs.reshape(len(operator), -1)).reshape(shape)
    out = np.einsum("pnj,pmj->jnm", legs, product)
    return (out + out.swapaxes(1, 2)) * 0.5


def response(ph, legs, occ, vir):
    """S, C, F(iu), -dF/d(u^2) with u the physical smallest gap."""
    gaps = (vir[None, :] - occ[:, None]).ravel()
    u = float(gaps.min())
    if not (u > 0 and ph.shape == (len(legs), len(occ), len(vir)) and np.isrealobj(ph)):
        raise ValueError("invalid particle-hole space")
    t = u * u
    b = ph.reshape(len(ph), -1)

    def gram(weight):
        z = np.zeros((len(b), len(b)))
        for k in range(0, len(weight), 2048):
            idx = slice(k, k + 2048)
            panel = b[:, idx] * weight[idx]
            z += panel @ panel.T
        return z

    chi = gram(2 / np.sqrt(gaps))
    s = -w.ce_response._reaction(chi, len(chi))[0]
    c = gram(2 * np.sqrt(gaps))
    delta = float(np.sum(s * c))
    exact = float(np.trace(c))
    expected = float(4 * gaps @ np.einsum("ij,ij->j", b, b))
    if abs(exact - expected) > 1e-10 * max(1.0, expected):
        raise ArithmeticError("high-frequency trace")
    meta = dict(
        u_Ha=u,
        trace_S=float(np.trace(s)),
        trace_C_Ha2=exact,
        charge_deficit_Ha2=delta,
        trace_C_error_Ha2=abs(exact - expected),
    )
    out = [project(legs, s), project(legs, c)]
    del chi, s, c
    pi = gram(2 * np.sqrt(gaps / (gaps * gaps + t)))
    f = -w.ce_response._reaction(pi, len(pi))[0]
    inv = np.eye(len(f)) - f
    derivative = inv @ gram(2 * np.sqrt(gaps) / (gaps * gaps + t)) @ inv
    return np.stack([*out, project(legs, f), project(legs, derivative)]), meta


def extract(data, base):
    _, vecs, maps = d._frames(data["f"])
    h, rot, _ = maps[-1]
    if not np.max(abs(h - base["radial"][-1]["static"])) < 1e-10:
        raise ValueError("changed one-body frame")
    legs = (vecs[-1] @ rot).T @ data["leg"]
    e = data["energy"]
    no = base["occupied"]
    blocks, meta = response(data["ph"], legs, e[:no], e[no:])
    return dict(blocks=blocks, energy=e), meta


def identity():
    source = "".join(
        inspect.getsource(f) for f in (project, response, extract, identity, produce)
    )
    return dict(
        source=hashlib.sha256(source.encode()).hexdigest(),
        modules=w.dependencies(),
        screened=fast._digest(Path(w.__file__).with_suffix(".json")),
        raw=fast._digest(p.BASE),
    )


def produce(folder, output):
    start = perf_counter()
    cpu = sum(os.times()[:2])
    affinity = sorted(os.sched_getaffinity(0))
    if len(affinity) != 1 or any(
        os.environ[k] != "1"
        for k in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMBA_NUM_THREADS",
        )
    ):
        raise ValueError("use one core and thread")
    load = [os.getloadavg()[0]]
    _, base = fast.reference()
    src = identity()
    records = {}
    for key in d.KEYS:
        records[key] = {}
        for tag in ("ghost", "host"):
            t = perf_counter()
            ref = base[key]["endpoints"][tag]
            path = folder / f"{key}_{tag}.npz"
            if fast._digest(path) != ref["sha256"]:
                raise ValueError("changed stationary factors")
            with np.load(path) as data:
                values, meta = extract(data, ref)
            out = output / path.name
            with out.open("xb") as file:
                np.savez(file, **values)
            meta.update(
                sha256=ref["sha256"],
                projected_sha256=fast._digest(out),
                wall_s=perf_counter() - t,
            )
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
            if peak >= CAP:
                raise MemoryError("exceeded 3.8 GiB")
            load.append(os.getloadavg()[0])
            print(key, tag, peak, meta, flush=True)
            records[key][tag] = meta
    if src != identity():
        raise ValueError("changed producer")
    d.ce_structure.dump(
        output / "inputs.json",
        dict(
            samples=records,
            identity=src,
            peak_bytes=peak,
            wall_s=perf_counter() - start,
            cpu_s=sum(os.times()[:2]) - cpu,
            load=load,
            affinity=affinity,
        ),
    )


def modes(block, gap, level):
    """Nested projection in the charge space of one spectator energy.

    If S=Y^T Y and C=Y^T T Y, the second trial block is t/(T+t) Y.
    The data F and D fix both its overlap and its energy-weighted metric.
    """
    from scipy.linalg import eigh

    s, c, f, derivative = block
    if not (
        level in (1, 2)
        and gap > 0
        and block.ndim == 3
        and s.shape == (len(s), len(s))
        and np.isrealobj(block)
        and np.max(abs(block - block.swapaxes(-2, -1))) < 1e-10
    ):
        raise ValueError("incompatible charge blocks")
    t = gap**2
    if level == 1:
        metric, matrix = s, c
    else:
        metric = np.block([[s, s - f], [s - f, s - f - t * derivative]])
        matrix = np.block([[c, t * f], [t * f, t * t * derivative]])
    if not np.min(metric.diagonal()) > 0:
        raise ArithmeticError("rank-deficient charge projection")
    # Congruence scaling only. Never discard a small spectral direction.
    scale = 1 / np.sqrt(metric.diagonal())
    m = scale[:, None] * metric * scale
    spectrum = np.linalg.eigvalsh(m)
    if not spectrum[0] > 0:
        raise ArithmeticError("rank-deficient charge projection")
    lam, v = eigh(scale[:, None] * matrix * scale, m)
    if not lam[0] >= t - 1e-10 * max(t, 1.0):
        raise ArithmeticError("spurious low-frequency pole")
    omega = np.sqrt(lam)
    z = metric[: len(s)] @ (scale[:, None] * v)
    coupling = z * np.sqrt(omega / 2)
    static = (coupling * (2 / omega)) @ coupling.T
    high = (coupling * (2 * omega)) @ coupling.T
    finite = (coupling * (2 * omega / (lam + t))) @ coupling.T
    slope = (coupling * (2 * omega / (lam + t) ** 2)) @ coupling.T
    errors = np.array(
        [
            np.max(abs(x - y))
            for x, y in [(s, static), (c, high), (f, finite), (derivative, slope)]
        ]
    )
    lower = np.linalg.eigvalsh(finite - f).min()
    if not (max(errors[: 2 * level]) < 1e-9 and lower >= -1e-10):
        raise ArithmeticError("charge moment mismatch")
    return (
        omega,
        coupling,
        dict(
            errors=errors,
            excess_trace=float(np.trace(finite - f)),
            min_excess=float(lower),
            scaled_condition=float(spectrum[-1] / spectrum[0]),
            min_frequency=float(omega[0]),
        ),
    )


def sector(blocks, energy, gap, anchor, upper, level):
    """All exactly degenerate spectator matrices are summed before reduction."""
    if blocks.shape[1] != len(energy) or not len(energy):
        raise ValueError("missing spectator")
    sign = 1 if upper else -1
    coupled = []
    poles = []
    checks = []
    for ej in np.unique(energy):
        block = blocks[:, energy == ej].sum(axis=1)
        om, g, stats = modes(block, gap, level)
        coupled.append(g)
        poles.append(ej + sign * om)
        checks.append(stats)
    g = np.column_stack(coupled)
    poles = np.concatenate(poles)
    delta = (poles.min() if upper else poles.max()) - anchor
    if sign * delta <= 0:
        raise ArithmeticError("charge pole crossed primary manifold")
    x = delta / (poles - anchor)
    m = np.stack([(g * x**j) @ g.T for j in range(2 * p.ORDER + 1)])
    record = dict(
        delta_Ha=float(delta),
        anchor_Ha=float(anchor),
        moments=((m + m.swapaxes(-2, -1)) / 2).tolist(),
        spectators=len(energy),
        groups=len(coupled),
        poles=len(poles),
        min_frequency_Ha=min(z["min_frequency"] for z in checks),
        max_condition=max(z["scaled_condition"] for z in checks),
        charge_errors=np.max([z["errors"] for z in checks], axis=0).tolist(),
        min_finite_excess=min(z["min_excess"] for z in checks),
        finite_trace=float(np.trace(blocks[2].sum(axis=0))),
        finite_excess=sum(z["excess_trace"] for z in checks),
    )
    return record, g, poles


def roots(h, g, poles, low, high):
    """Monotone matrix Dyson roots followed by a full-star Rayleigh-Ritz check."""
    from scipy.optimize import brentq

    n = len(h)
    if not (
        g.shape == (n, len(poles))
        and low < high
        and np.all((poles < low) | (poles > high))
    ):
        raise ValueError("invalid Dyson gap")

    def kernel(e):
        return h + (g / (e - poles)) @ g.T

    def apply(q):
        return np.vstack([h @ q[:n] + g @ q[n:], g.T @ q[:n] + poles[:, None] * q[n:]])

    columns = []
    for j in range(n):

        def secular(e, index=j):
            return np.linalg.eigvalsh(kernel(e))[index] - e

        e = brentq(secular, low, high, xtol=1e-15, rtol=1e-15)
        u = np.linalg.eigh(kernel(e))[1][:, j]
        columns.append(np.r_[u, (g.T @ u) / (e - poles)])
    basis, r = np.linalg.qr(np.column_stack(columns))
    if not np.linalg.svd(r, compute_uv=False)[-1] > 1e-6:
        raise ArithmeticError("incomplete Dyson space")
    energy, v = np.linalg.eigh(basis.T @ apply(basis))
    y = basis @ v
    residual = np.linalg.norm(apply(y) - y * energy, axis=0)
    u = y[:n]
    # I - dSigma/de, including all tails.
    norm = np.sum(u * u, axis=0) + np.sum(
        ((g.T @ u) / (energy - poles[:, None])) ** 2, axis=0
    )
    err = float(np.max(abs(norm - 1)))
    if not (
        energy[0] > low and energy[-1] < high and max(residual) < 1e-9 and err < 1e-10
    ):
        raise ArithmeticError("full-star residual or normalization failed")
    heff, aligned, info = d.ce_multid._align(energy, y)
    return dict(
        energy_Ha=energy.tolist(),
        residual_Ha=residual.tolist(),
        derivative_error=err,
        residue=np.sum(u**2, axis=0).tolist(),
        heff_Ha=heff.tolist(),
        z=aligned[:n].tolist(),
        min_primary_norm2=info["min_low_norm2"],
    )


def endpoint(blocks, energy, meta, base, level):
    no = base["occupied"]
    gap = meta["u_Ha"]
    h = np.asarray(base["radial"][-1]["static"])
    center = np.mean(np.linalg.eigvalsh(h)[[0, -1]])
    if not abs(gap - (energy[no] - energy[no - 1])) < 1e-10:
        raise ValueError("changed Fermi gap")
    pp, gp, ep = sector(blocks[:, no:], energy[no:], gap, center, True, level)
    hh, gh, eh = sector(blocks[:, :no], energy[:no], gap, center, False, level)
    lower = energy[no - 1] - gap
    upper = energy[no] + gap
    if not (eh.max() < lower and ep.min() > upper):
        # Only a pole exactly on the theoretical edge may require moving inward.
        lower = max(lower, np.nextafter(eh.max(), np.inf))
        upper = min(upper, np.nextafter(ep.min(), -np.inf))
    result = roots(h, np.column_stack([gp, gh]), np.r_[ep, eh], lower, upper)
    return dict(pp=pp, hh=hh, dyson=result)


def bands(key, sample, row):
    """Use full nonlinear poles in exactly the same two endpoint gauges."""
    src = d.HERE / f"ce_joint_light_{key}.json"
    if fast._digest(src) != sample["reference_sha256"]:
        raise ValueError("changed gas reference")
    diagonal = np.asarray(json.loads(src.read_bytes())["diagonal"])
    host, ghost = [row[name]["dyson"] for name in ("host", "ghost")]
    left, right = [
        sample["endpoints"][name]["radial"][-1] for name in ("host", "ghost")
    ]
    field = np.subtract(host["heff_Ha"], ghost["heff_Ha"])
    static = np.subtract(left["static"], right["static"])
    base, initial = d._energies(diagonal, static)
    e, v = d._energies(diagonal, field)
    mu = np.asarray(left["dipole"])
    z = np.asarray(host["z"])
    lift = d.ce_survey._lift
    args = (diagonal[[0, 6, 14, 18]], lift(field))
    result = d.ce_grid128._bands(*args, lift(mu))
    shift = (e - base)[[0, 7, 8]] * d.HARTREE_CM1
    projections = {}
    for tag, entry, ref in [("host", host, left), ("ghost", ghost, right)]:
        delta = np.subtract(entry["heff_Ha"], ref["static"])
        projections[tag] = (d._average(initial, lift(delta)) * d.HARTREE_CM1).tolist()
    result.update(
        absolute_cm1=(e[[0, 7, 8]] * d.HARTREE_CM1).tolist(),
        diagonal_cm1=projections,
        shift_cm1=shift.tolist(),
        mixing_cm1=(
            shift - np.subtract(projections["host"], projections["ghost"])
        ).tolist(),
        projected_e1=d.ce_grid128._bands(*args, lift(z.T @ mu @ z))[
            "oscillator_strength"
        ],
        host_pole_fraction=d._average(v, lift(z.T @ z)).tolist(),
    )
    return result


def evaluate(folder, db):
    from scripts.experimental_sources import ce_efg, ce_film

    start = perf_counter()
    cpu = sum(os.times()[:2])
    ref, base = fast.reference()
    out = json.loads((folder / "inputs.json").read_bytes())
    old = json.loads(Path(w.__file__).with_suffix(".json").read_bytes())
    if (
        out["identity"] != identity()
        or old["sha256"] != fast._digest(Path(w.__file__))
        or set(out["samples"]) != set(d.KEYS)
        or out["affinity"] != sorted(os.sched_getaffinity(0))
    ):
        raise ValueError("changed producer, controls or affinity")
    load = [os.getloadavg()[0]]
    for key, data in out["samples"].items():
        sample = base[key]
        data["levels"] = {"1": {}, "2": {}}
        for tag in ("host", "ghost"):
            meta = data[tag]
            previous = old["samples"][key][tag]
            src = folder / f"{key}_{tag}.npz"
            if not (
                fast._digest(src) == meta["projected_sha256"]
                and meta["sha256"]
                == previous["sha256"]
                == sample["endpoints"][tag]["sha256"]
                and abs(meta["trace_S"] - previous["static"]["trace_screened"]) < 1e-9
                and meta["charge_deficit_Ha2"] >= previous["charge_deficit_lower_Ha2"]
            ):
                raise ValueError("unmatched spectator frame")
            with np.load(src) as raw:
                for level, row in data["levels"].items():
                    row[tag] = endpoint(
                        raw["blocks"],
                        raw["energy"],
                        meta,
                        sample["endpoints"][tag],
                        int(level),
                    )
            load.append(os.getloadavg()[0])
        for row in data["levels"].values():
            row["dyson"] = bands(key, sample, row)
            row["orders"] = fast.predict(key, row, sample)
            top = row["orders"][str(p.ORDER)]
            diff = float(
                np.max(abs(np.subtract(top["bands_cm1"], row["dyson"]["bands_cm1"])))
            )
            if not (top["band_bound_cm1"] is not None and diff < top["band_bound_cm1"]):
                raise ArithmeticError("inconsistent compression bound")
            row["compression_error_cm1"] = diff
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    if peak >= CAP:
        raise MemoryError("exceeded 3.8 GiB")
    out.update(
        projection_s=perf_counter() - start,
        projection_cpu_s=sum(os.times()[:2]) - cpu,
        projection_peak_bytes=peak,
        projection_load=load,
    )
    if fast._digest(db) != ref["database_sha256"]:
        raise ValueError("changed measurement database")
    for key, data in out["samples"].items():
        obs = (ce_efg if key == "paterek" else ce_film).read(db)
        measured = np.array([1e7 / obs[k]["nm"] for k in ("5d1", "5d2")])
        ids = [obs[k]["metadata"]["id"] for k in ("5d1", "5d2")]
        if (
            ids != base[key]["observation_ids"]
            or measured.tolist() != base[key]["observed_cm1"]
        ):
            raise ValueError("changed observation")
        data.update(observation_ids=ids, observed_cm1=measured.tolist())
        for row in data["levels"].values():
            result = row["dyson"]
            err = np.asarray(result["bands_cm1"][:2]) - measured
            result.update(
                error_cm1=err.tolist(),
                relative=(err / measured).tolist(),
                spacing_error_cm1=float(err[1] - err[0]),
            )
    out.update(
        sha256=fast._digest(Path(__file__)), database_sha256=ref["database_sha256"]
    )
    return out


if __name__ == "__main__":
    if sys.argv[1] == "produce":
        produce(Path(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1] == "evaluate":
        d.ce_structure.dump(sys.argv[4], evaluate(Path(sys.argv[2]), Path(sys.argv[3])))
    else:
        raise SystemExit("expected produce DIR SCRATCH or evaluate SCRATCH DB OUT")
