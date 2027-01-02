"""Static direct-RPA ring audit in the frozen local Ce attachment star.

Each residual Coulomb vertex carries the same positive dielectric inverse
square root. The static charge sum rule constrains the direct term only.
There is no added bare star, static COHSEX term, or relaxation potential.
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

from docs.branch_physics import ce_fastpole as fast
from docs.branch_physics import ce_response

p = fast.p
d = p.d
CAP = 3 * 2**30


def polarization(ph, occ, vir):
    """Both spins and time directions, positive sign for minus static Pi."""
    aux, no, nv = ph.shape
    gaps = vir[None, :] - occ[:, None]
    if (no, nv) != gaps.shape or not np.min(gaps) > 0 or np.iscomplexobj(ph):
        raise ValueError("expected positive occupied-virtual gaps and real factors")
    chi = np.zeros((aux, aux))
    factors = ph.reshape(aux, -1)
    weights = 2 / np.sqrt(gaps.ravel())
    for k in range(0, len(weights), 2048):
        idx = slice(k, k + 2048)
        panel = factors[:, idx] * weights[idx]
        chi += panel @ panel.T
    return chi


def dielectric(chi):
    """A chi A = -reaction with A positive. Audit against the existing Dyson solve."""
    if (
        chi.ndim != 2
        or len(chi) != chi.shape[1]
        or np.iscomplexobj(chi)
        or not np.max(abs(chi - chi.T)) < 1e-10
    ):
        raise ValueError("real symmetric kernel required")
    w, u = np.linalg.eigh(chi)
    if not w.min() > -1e-10:
        raise ArithmeticError("nonpositive susceptibility metric")
    a = (u / np.sqrt(1 + w)) @ u.T
    reaction, control = ce_response._reaction(chi, len(chi))
    residual = float(np.max(abs(a @ chi @ a + reaction)))
    if not residual < 1e-9:
        raise ArithmeticError("static direct closure")
    # Replacing A by A^2 on both external vertices loses (I-W)^2.
    trace = float(-np.trace(reaction))
    duplicate = float(np.sum(reaction**2))
    return (
        a,
        reaction,
        dict(
            closure_max=residual,
            eigenvalue_range=[float(w[0]), float(w[-1])],
            trace_chi=float(np.trace(chi)),
            trace_screened=trace,
            double_W_deficit=duplicate,
            **control,
        ),
    )


def active_trace(occupied_leg, h, occ):
    """One-spin static response trace restricted variationally to the active space."""
    energies, rotation = np.linalg.eigh(h)
    gap = energies[:, None] - occ[None, :]
    if not gap.min() > 0:
        raise ArithmeticError("active manifold intersects occupied states")
    rotated = rotation.T @ occupied_leg
    return float(2 * np.sum(np.sum(rotated**2, axis=0) / gap))


def contract(legs, kernel):
    result = (kernel @ legs.reshape(len(kernel), -1)).reshape(legs.shape)
    return np.einsum("pna,pma->nm", legs, result)


def sector(parts, legs, one, pair, anchor, upper):
    """Explicit opposite-spin ordered and same-spin unordered intermediate pairs."""
    aux, n, a = legs.shape
    if parts.shape != (aux, len(one), a) or len(pair) != a:
        raise ValueError("different pair dimensions")
    edge = 2 * pair.min() - one.max() if upper else 2 * pair.max() - one.min()
    sign = 1 if upper else -1
    delta = float(edge - anchor)
    if not sign * delta > 0:
        raise ValueError("crossed pair poles")
    width = min(24, max(1, 448**2 // a**2))
    # Only the equal-spin channel uses the strict upper triangle.
    r, c = np.triu_indices(a, 1)
    left = np.ascontiguousarray(legs).reshape(aux, -1).T
    ordered, opposite, same = np.zeros((3, 2 * p.ORDER + 1, n, n))
    collapsed, equal, exchange = np.zeros((3, n, n))
    for k in range(0, len(one), width):
        sl = slice(k, k + width)
        raw = left @ np.ascontiguousarray(parts[:, sl]).reshape(aux, -1)
        g = np.ascontiguousarray(raw.reshape(n, a, -1, a).transpose(0, 2, 1, 3))
        poles = (pair[:, None] + pair[None, :])[None, :, :] - one[sl, None, None]
        x = delta / (poles - anchor)
        # Independent static test: set the external energy equal to
        # the spectator leg energy so that the remaining gap is b-i.
        gaps = pair[None, :] - one[sl, None]
        if not np.min(sign * gaps) > 0:
            raise ValueError("invalid particle-hole gap")
        y = g.reshape(n, -1)
        collapsed -= 2 * ((g / gaps[None, :, None, :]).reshape(n, -1) @ y.T)
        diagonal = g.diagonal(axis1=2, axis2=3).reshape(n, -1)
        equal += diagonal @ diagonal.T
        swapped = g.swapaxes(2, 3).reshape(n, -1)
        exchange += swapped @ y.T
        spin_left = 2 * y - swapped
        single = (g[:, :, r, c] - g[:, :, c, r]).reshape(n, -1)
        half_x = x[:, r, c].ravel()
        right = y.copy()
        half = single.copy()
        for j in range(len(ordered)):
            ordered[j] += spin_left @ right.T
            opposite[j] += y @ right.T
            same[j] += single @ half.T
            if j + 1 < len(ordered):
                right *= x.ravel()
                half *= half_x
    m = opposite + same
    err = float(np.max(abs(m - ordered)))
    symmetry = float(np.max(abs(m - m.transpose(0, 2, 1))))
    eig = np.linalg.eigvalsh(np.concatenate((same, opposite)))
    if not (max(err, symmetry) < 1e-9 and np.min(eig) > -1e-10):
        raise ArithmeticError("spin or reciprocity check failed")
    return dict(
        anchor_Ha=float(anchor),
        delta_Ha=delta,
        moments=((m + m.transpose(0, 2, 1)) / 2).tolist(),
        collapsed_direct_Ha=collapsed.tolist(),
        ordered_residual=err,
        asymmetry=symmetry,
        equal_index_trace=float(np.trace(equal)),
        exchange_trace=float(np.trace(exchange)),
        opposite_trace=float(np.trace(opposite[0])),
        parallel_trace=float(np.trace(same[0])),
        opposite_anchor_Ha=(-opposite[1] / delta).tolist(),
        parallel_anchor_Ha=(-same[1] / delta).tolist(),
    )


def endpoint(data, base):
    _, vecs, maps = d._frames(data["f"])
    h, u, _ = maps[-1]
    anchor = float(np.mean(np.linalg.eigvalsh(h)[[0, -1]]))
    leg = (vecs[-1] @ u).T @ data["leg"]
    ph = data["ph"]
    no = ph.shape[1]
    energy = data["energy"]
    occ, vir = energy[:no], energy[no:]
    if not (
        no == base["occupied"] and np.max(abs(h - base["radial"][-1]["static"])) < 1e-10
    ):
        raise ValueError("inconsistent stationary frame")
    t = perf_counter()
    chi = polarization(ph, occ, vir)
    vertex, reaction, check = dielectric(chi)
    check["active_alpha_trace"] = active_trace(leg[:, :, :no], h, occ)
    if not 0 < check["active_alpha_trace"] <= check["trace_chi"] / 2 + 1e-9:
        raise ArithmeticError("unphysical active response")
    screened = (vertex @ leg.reshape(len(leg), -1)).reshape(leg.shape)
    result = dict(sha256=base["sha256"], static=check, screen_s=perf_counter() - t)
    for tag, parts, one, pair, sl, scale in [
        ("pp", ph, occ, vir, slice(no, None), 0.5),
        ("hh", ph.swapaxes(1, 2), vir, occ, slice(None, no), -0.5),
    ]:
        t = perf_counter()
        row = sector(parts, screened[:, :, sl], one, pair, anchor, tag == "pp")
        target = scale * contract(leg[:, :, sl], reaction)
        err = float(np.max(abs(target - row["collapsed_direct_Ha"])))
        if not err < 1e-9:
            raise ArithmeticError("static direct channel mismatch")
        row.update(static_error_Ha=err, wall_s=perf_counter() - t)
        result[tag] = row
    return result


def engine():
    funcs = (
        polarization,
        dielectric,
        active_trace,
        contract,
        sector,
        endpoint,
        engine,
        produce,
    )
    return hashlib.sha256(
        "".join(inspect.getsource(x) for x in funcs).encode()
    ).hexdigest()


def dependencies():
    return {
        Path(mod.__file__).name: fast._digest(Path(mod.__file__))
        for mod in (p, d, fast, ce_response)
    }


def produce(folder, path):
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
        raise ValueError("one core and one thread required")
    _, base = fast.reference()
    source = engine()
    modules = dependencies()
    start = perf_counter()
    cpu = sum(os.times()[:2])
    load = [os.getloadavg()[0]]
    samples = {}
    for key in d.KEYS:
        samples[key] = {}
        for tag in ("ghost", "host"):
            t = perf_counter()
            record = base[key]["endpoints"][tag]
            src = folder / f"{key}_{tag}.npz"
            if fast._digest(src) != record["sha256"]:
                raise ValueError("changed pair factors")
            with np.load(src) as inp:
                row = endpoint(inp, record)
            row["wall_s"] = perf_counter() - t
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
            if peak >= CAP:
                raise MemoryError("exceeded 3 GiB")
            print(key, tag, row["wall_s"], peak, row["static"], flush=True)
            load.append(os.getloadavg()[0])
            samples[key][tag] = row
    if source != engine() or modules != dependencies():
        raise ValueError("changed source")
    d.ce_structure.dump(
        path,
        dict(
            samples=samples,
            engine=source,
            modules=modules,
            affinity=affinity,
            wall_s=perf_counter() - start,
            cpu_s=sum(os.times()[:2]) - cpu,
            load=load,
            peak_bytes=peak,
            ref_sha256=fast._digest(fast.REFERENCE),
        ),
    )


def high_frequency_lower_bound(check, gap):
    """Trace deficit of the charge 1/omega^2 moment, not a fitted line correction."""
    if not (gap > 0 and check["trace_chi"] >= check["trace_screened"] >= 0):
        raise ValueError("invalid static response or gap")
    return float(gap**2 * (check["trace_chi"] - check["trace_screened"]))


def compare(sample, row):
    """Separate static contraction and dynamical diagnostics, never sum them."""
    diag = np.asarray(
        json.loads((d.HERE / f"ce_joint_light_{sample['key']}.json").read_bytes())[
            "diagonal"
        ]
    )
    static = [
        np.asarray(sample["endpoints"][tag]["radial"][-1]["static"])
        for tag in ("host", "ghost")
    ]
    _, vec = d._energies(diag, static[0] - static[1])
    fields = ("collapsed_direct_Ha", "opposite_anchor_Ha", "parallel_anchor_Ha")
    report = {}
    for tag in ("pp", "hh"):
        report[tag] = {}
        for name in fields:
            net = np.subtract(row["host"][tag][name], row["ghost"][tag][name])
            values = d._average(vec, d.ce_survey._lift(net))
            report[tag][name.removesuffix("_Ha")] = (values * d.HARTREE_CM1).tolist()
    return report


def combine(path, db):
    from scripts.experimental_sources import ce_efg, ce_film

    start = perf_counter()
    out = json.loads(path.read_bytes())
    ref, base = fast.reference()
    if (
        out["modules"] != dependencies()
        or out["engine"] != engine()
        or out["ref_sha256"] != fast._digest(fast.REFERENCE)
        or set(out["samples"]) != set(d.KEYS)
    ):
        raise ValueError("changed implementation or incomplete samples")
    for key, row in out["samples"].items():
        sample = base[key]
        for tag in ("ghost", "host"):
            if row[tag]["sha256"] != sample["endpoints"][tag]["sha256"]:
                raise ValueError("changed endpoint")
            row[tag]["charge_deficit_lower_Ha2"] = high_frequency_lower_bound(
                row[tag]["static"], sample["endpoints"][tag]["energy_gap_Ha"]
            )
        row["orders"] = fast.predict(key, row, sample)
        row["projections_cm1"] = compare(sample, row)
    out["projection_s"] = perf_counter() - start
    if fast._digest(db) != ref["database_sha256"]:
        raise ValueError("changed experiment database")
    for key, row in out["samples"].items():
        obs = (ce_efg if key == "paterek" else ce_film).read(db)
        observed = np.array([1e7 / obs[k]["nm"] for k in ("5d1", "5d2")])
        ids = [obs[k]["metadata"]["id"] for k in ("5d1", "5d2")]
        if (
            ids != base[key]["observation_ids"]
            or observed.tolist() != base[key]["observed_cm1"]
        ):
            raise ValueError("different specimen")
        row.update(observed_cm1=observed.tolist(), observation_ids=ids)
        for result in row["orders"].values():
            diff = np.asarray(result["bands_cm1"][:2]) - observed
            result.update(
                error_cm1=diff.tolist(),
                relative=(diff / observed).tolist(),
                spacing_error_cm1=float(diff[1] - diff[0]),
            )
    out.update(
        sha256=fast._digest(Path(__file__)), database_sha256=ref["database_sha256"]
    )
    return out


if __name__ == "__main__":
    if sys.argv[1] == "produce":
        produce(Path(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1] == "combine":
        d.ce_structure.dump(sys.argv[4], combine(Path(sys.argv[2]), Path(sys.argv[3])))
    else:
        raise SystemExit("expected produce DIR MOMENTS or combine MOMENTS DB OUT")
