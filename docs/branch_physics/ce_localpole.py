"""Inverse-moment projection of the two time directions of ce_dcorr.

Both baths use the full 36-orbital Ritz construction before selection of
the same twelve primary attachment channels as the archived on-shell test.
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
from scipy.linalg import solve_triangular

from docs.branch_physics import ce_dcorr as d

ORDER = 5
BASE = d.HERE / "ce_dcorr.json"


def moments(parts, legs, one, pair, h, upper, order):
    """M_j = G x^j G^T, x = delta/(P-anchor) in (0,1].

    P is the diagonal spectator-pair Hamiltonian, delta the signed
    distance to its nearest edge. G includes the spin metric 2I-swap.
    """
    n = len(h)
    e, v = np.linalg.eigh(h)
    anchor = (e[0] + e[-1]) / 2
    edge = 2 * pair.min() - one.max() if upper else 2 * pair.max() - one.min()
    if not (edge > e[-1] if upper else edge < e[0]):
        raise ValueError("crossed pole")
    delta = edge - anchor
    m = np.zeros((2 * order + 1, n, n))
    sigma, norm = np.zeros((2, n, n))
    a = len(pair)
    l = np.ascontiguousarray(legs).reshape(len(parts), -1).T
    batch = min(24, max(1, 448**2 // a**2))
    for i in range(0, len(one), batch):
        sl = slice(i, i + batch)
        k = len(one[sl])
        b = np.ascontiguousarray(parts[:, sl]).reshape(len(parts), -1)
        raw = (l @ b).reshape(n, a, k, a)
        g = np.ascontiguousarray(raw.transpose(0, 2, 1, 3))
        poles = (pair[:, None] + pair[None, :])[None, :, :] - one[sl, None, None]
        x = (delta / (poles - anchor)).ravel()
        left = (2 * g - g.swapaxes(-1, -2)).reshape(n, -1)
        right = g.reshape(n, -1)
        # Replay the previous on-shell calculation separately in the aligned basis.
        t = (v.T @ right).reshape(g.shape) / (e[:, None, None, None] - poles)
        sigma += left @ t.reshape(n, -1).T
        norm += (2 * t - t.swapaxes(-1, -2)).reshape(n, -1) @ t.reshape(n, -1).T
        for j in range(2 * order + 1):
            m[j] += left @ right.T
            if j < 2 * order:
                right *= x
    if not np.max(abs(m - m.transpose(0, 2, 1))) < 1e-10:
        raise ArithmeticError("asymmetric moment")
    sigma = sigma @ v.T
    return (
        dict(
            anchor_Ha=float(anchor),
            delta_Ha=float(delta),
            moments=((m + m.transpose(0, 2, 1)) / 2).tolist(),
        ),
        (sigma + sigma.T) / 2,
        v @ norm @ v.T,
    )


def endpoint(data, base):
    _, vecs, maps = d._frames(data["f"])
    h, u, _ = maps[-1]
    leg = (vecs[-1] @ u).T @ data["leg"]
    ph = data["ph"]
    no = ph.shape[1]
    energy = data["energy"]
    occ, vir = energy[:no], energy[no:]
    pp, s, q = moments(ph, leg[:, :, no:], occ, vir, h, True, ORDER)
    hh, t, w = moments(ph.swapaxes(1, 2), leg[:, :, :no], vir, occ, h, False, ORDER)
    ref = base["radial"][-1]
    diff = max(
        np.max(abs(x - ref[k]))
        for x, k in [(h, "static"), (s, "pp"), (t, "hh"), (q + w, "tail")]
    )
    if not diff < 1e-9:
        raise ArithmeticError("different on-shell result")
    return dict(pp=pp, hh=hh, replay_max=float(diff), sha256=base["sha256"])


def _engine():
    src = "".join(inspect.getsource(f) for f in (moments, endpoint, _engine, produce))
    return hashlib.sha256((str(ORDER) + src).encode()).hexdigest()


def produce(folder, path):
    start = perf_counter()
    cpu = sum(os.times()[:2])
    affinity = sorted(os.sched_getaffinity(0))
    if len(affinity) != 1 or any(
        os.environ[k] != "1"
        for k in (
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OMP_NUM_THREADS",
            "NUMBA_NUM_THREADS",
        )
    ):
        raise ValueError("use one core and one thread")
    base = json.loads(BASE.read_bytes())
    source = d._digest(Path(d.__file__))
    if source != base["sha256"]:
        raise ValueError("changed reference")
    load = [os.getloadavg()[0]]
    engine = _engine()
    records = {}
    for key in d.KEYS:
        records[key] = {}
        for tag, row in base["samples"][key]["endpoints"].items():
            begin = perf_counter()
            sourcepath = folder / f"{key}_{tag}.npz"
            if d._digest(sourcepath) != row["sha256"]:
                raise ValueError("changed pair factors")
            with np.load(sourcepath) as inp:
                res = endpoint(inp, row)
            res["wall_s"] = perf_counter() - begin
            records[key][tag] = res
            load.append(os.getloadavg()[0])
            print(key, tag, res["wall_s"], res["replay_max"], flush=True)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    if engine != _engine() or peak >= 3 * 2**30:
        raise ArithmeticError("changed engine or exceeded 3 GiB")
    d.ce_structure.dump(
        path,
        dict(
            samples=records,
            base_sha256=d._digest(BASE),
            engine=engine,
            wall_s=perf_counter() - start,
            cpu_s=sum(os.times()[:2]) - cpu,
            peak_bytes=peak,
            load=load,
            affinity=affinity,
        ),
    )


def bath(record, r, n):
    """Orthogonalize [xG^T,...,x^r G^T] without materializing the pair basis."""
    m = np.asarray(record["moments"])
    if not (
        r >= 1
        and m.shape[0] >= 2 * r + 1
        and m.shape[1:] == (n, n)
        and np.isfinite(m).all()
        and np.max(abs(m - m.transpose(0, 2, 1))) < 1e-10
    ):
        raise ValueError("bad moments")

    def block(offset):
        return np.block([[m[i + j + offset] for j in range(r)] for i in range(r)])

    metric = block(2)
    w = solve_triangular(np.linalg.cholesky(metric), np.eye(n * r), lower=True)
    delta = record["delta_Ha"]
    h = delta * (w @ block(1) @ w.T)
    h = (h + h.T) / 2
    coupling = np.column_stack(m[1 : r + 1]) @ w.T
    if np.linalg.eigvalsh(h / delta).min() < 1 - 1e-7:
        raise ArithmeticError("projected pole crossed continuum edge")
    missing = m[0] - coupling @ coupling.T
    if np.linalg.eigvalsh(missing).min() < -1e-10:
        raise ArithmeticError("negative omitted norm")
    return h, coupling, w, missing


def projection_bound(energy, margin, residual, projected, overlap):
    """Exact-arithmetic gap and polar alignment estimates, not roundoff bounds.

    See ce_localpole.md. A failed gap certificate is reported explicitly,
    without dropping that order or reassigning states.
    """
    rho = np.linalg.norm(residual)
    c = rho / margin
    if c >= 1:
        return None
    s = np.sqrt(1 - c * c)
    displacement = c * np.sqrt(2 / (1 + s))
    if displacement >= np.sqrt(overlap):
        return None
    width = np.ptp(energy)
    rayleigh = (projected + c * rho + c * c * width) / (1 - c * c)
    # U = PY (Y^T P Y)^(-1/2). Bound U^T H U - D before realigning.
    matrix = (projected + c * rho) / (1 - c * c) + width * c * c / ((1 + s) * s)
    rotation = 2 * displacement / np.sqrt(overlap)
    return dict(pole_Ha=float(rayleigh), aligned_Ha=float(matrix + width * rotation))


def solve(h, row, r):
    """Interior poles of the augmented star and residual in the original space."""
    n = len(h)
    a = row["pp"]["anchor_Ha"]
    lo, hi = row["hh"]["delta_Ha"], row["pp"]["delta_Ha"]
    low, high = np.linalg.eigvalsh(h)[[0, -1]]
    if not (
        a == row["hh"]["anchor_Ha"]
        and lo < low - a <= high - a < hi
        and np.max(abs(h - h.T)) < 1e-10
    ):
        raise ValueError("incompatible frames")
    dim = n * (1 + 2 * r)
    mat = np.zeros((dim, dim))
    mat[:n, :n] = h - a * np.eye(n)
    sectors = []
    for k, name in enumerate(("pp", "hh")):
        sl = slice(n * (1 + k * r), n * (1 + (k + 1) * r))
        t, b, w, missing = bath(row[name], r, n)
        mat[sl, sl], mat[:n, sl], mat[sl, :n] = t, b, b.T
        sectors.append((sl, w, missing, row[name]["delta_Ha"]))
    roots, states = np.linalg.eigh(mat)
    primary = states[:n]
    errors = [
        np.max(abs(primary @ primary.T - np.eye(n))),
        np.max(abs((primary * (roots + a)) @ primary.T - h)),
    ]
    selected = (roots > lo) & (roots < hi)
    if selected.sum() != n or not max(errors) < 1e-9:
        raise ArithmeticError("lost pole or spectral moment")
    y = states[:, selected]
    energy = roots[selected] + a
    u = y[:n]
    residual2 = np.zeros(n)
    for sl, w, missing, delta in sectors:
        # The only unspanned direction in (H-E)y is G^T(u + delta*c1).
        first = w.T[:n] @ y[sl]
        coeff = u + delta * first
        residual2 += np.sum(coeff * (missing @ coeff), axis=0)
    heff, aligned, meta = d.ce_multid._align(energy, y)
    z = aligned[:n]
    projected = np.linalg.norm(mat @ y - y * roots[selected], axis=0)
    residual = np.sqrt(np.maximum(0.0, residual2) + projected**2)
    margin = min(energy[0] - a - lo, hi + a - energy[-1])
    bound = projection_bound(
        energy, margin, residual, np.linalg.norm(projected), meta["min_low_norm2"]
    )
    return (
        heff,
        z,
        dict(
            energy_Ha=energy.tolist(),
            residue=np.sum(u**2, axis=0).tolist(),
            min_primary_norm2=meta["min_low_norm2"],
            residual_Ha=residual.tolist(),
            bound=bound,
            projected_residual_Ha=float(np.linalg.norm(projected)),
            sum_rule_errors=np.asarray(errors).tolist(),
            dimension=dim,
        ),
    )


def predict(sample, row, diagonal):
    """Both counterpoise endpoints solved in the same primary and pair spaces."""
    base = {k: v["radial"][-1] for k, v in sample["endpoints"].items()}
    h = {k: np.asarray(v["static"]) for k, v in base.items()}
    static = h["host"] - h["ghost"]
    start, initial = d._energies(diagonal, static)
    mu = np.asarray(base["host"]["dipole"])
    results = {}
    for r in range(1, ORDER + 1):
        host, z, left = solve(h["host"], row["host"], r)
        ghost, _, right = solve(h["ghost"], row["ghost"], r)
        field = host - ghost
        e, v = d._energies(diagonal, field)
        lift = d.ce_survey._lift
        args = diagonal[[0, 6, 14, 18]], lift(field)
        result = d.ce_grid128._bands(*args, lift(mu))
        diagonal_terms = {
            tag: (d._average(initial, lift(op - h[tag])) * d.HARTREE_CM1).tolist()
            for tag, op in [("host", host), ("ghost", ghost)]
        }
        shift = (e - start)[[0, 7, 8]] * d.HARTREE_CM1
        direct = np.subtract(diagonal_terms["host"], diagonal_terms["ghost"])
        bounds = (left["bound"], right["bound"])
        result.update(
            diagonal_cm1=diagonal_terms,
            mixing_cm1=(shift - direct).tolist(),
            band_bound_cm1=float(
                2 * d.HARTREE_CM1 * sum(b["aligned_Ha"] for b in bounds)
            )
            if all(bounds)
            else None,
            projected_e1=d.ce_grid128._bands(*args, lift(z.T @ mu @ z))[
                "oscillator_strength"
            ],
            absolute_cm1=(e[[0, 7, 8]] * d.HARTREE_CM1).tolist(),
            shift_cm1=shift.tolist(),
            host_pole_fraction=d._average(v, lift(z.T @ z)).tolist(),
            host=left,
            ghost=right,
        )
        results[str(r)] = result
    return results


def combine(path, db):
    from scripts.experimental_sources import ce_efg, ce_film

    start = perf_counter()
    raw = json.loads(path.read_bytes())
    base = json.loads(BASE.read_bytes())
    if (
        raw["base_sha256"] != d._digest(BASE)
        or raw["engine"] != _engine()
        or base["sha256"] != d._digest(Path(d.__file__))
    ):
        raise ValueError("changed engine or archive")
    if set(raw["samples"]) != set(d.KEYS):
        raise ValueError("incomplete samples")
    for key, sample in base["samples"].items():
        if any(
            d._digest(d.HERE.parents[1] / k) != sha
            for k, sha in sample["source"]["sha256"].items()
        ):
            raise ValueError("changed dependency")
        path_ref = d.HERE / f"ce_joint_light_{key}.json"
        row = raw["samples"][key]
        if d._digest(path_ref) != sample["reference_sha256"] or any(
            row[k]["sha256"] != v["sha256"] for k, v in sample["endpoints"].items()
        ):
            raise ValueError("changed inputs")
        diag = np.array(json.loads(path_ref.read_bytes())["diagonal"])
        row["orders"] = predict(sample, row, diag)
    raw["projection_s"] = perf_counter() - start
    if d._digest(db) != base["database_sha256"]:
        raise ValueError("changed database")
    for key, sample in base["samples"].items():
        obs = (ce_efg if key == "paterek" else ce_film).read(db)
        measured = np.array([1e7 / obs[k]["nm"] for k in ("5d1", "5d2")])
        ids = [obs[k]["metadata"]["id"] for k in ("5d1", "5d2")]
        if ids != sample["observation_ids"] or not np.array_equal(
            measured, sample["observed_cm1"]
        ):
            raise ValueError("changed measurements")
        row = raw["samples"][key]
        row.update(observed_cm1=measured.tolist(), observation_ids=ids)
        for result in row["orders"].values():
            diff = np.asarray(result["bands_cm1"][:2]) - measured
            result.update(
                error_cm1=diff.tolist(),
                relative=(diff / measured).tolist(),
                spacing_error_cm1=float(diff[1] - diff[0]),
            )
    raw.update(
        database_sha256=base["database_sha256"], sha256=d._digest(Path(__file__))
    )
    return raw


if __name__ == "__main__":
    if sys.argv[1] == "produce":
        produce(Path(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1] == "combine":
        d.ce_structure.dump(sys.argv[4], combine(Path(sys.argv[2]), Path(sys.argv[3])))
    else:
        raise SystemExit("expected produce DIR MOMENTS or combine MOMENTS DB OUT")
