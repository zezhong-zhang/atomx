"""Optional FP64 torch inverse moments and matched timing of the local Ce pole star."""

from __future__ import annotations

import json
import os
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from docs.branch_physics import ce_localpole as p
from docs.branch_physics.ce_dcorr import _digest

REFERENCE = Path(p.__file__).with_suffix(".json")
CAP = 12 * 2**30
TRIALS = ("A0", "B1", "B2", "A3")
LIMITS = dict(
    matrix=1.0e-9,
    energy_Ha=1.0e-9,
    residual_Ha=1.0e-9,
    moments=1.0e-9,
    bound_cm1=1.0e-5,
    bound_Ha=1.0e-9,
    bands_cm1=1.0e-6,
    weights=1.0e-10,
)


def moments(parts, legs, one, pair, h, upper, order):
    """Keep factors and 11 moment accumulators resident for a whole sector."""
    import torch

    n, a = len(h), len(pair)
    if not (
        parts.dtype == legs.dtype == torch.float64
        and parts.device == legs.device
        and parts.shape == (len(parts), len(one), a)
        and legs.shape == (len(parts), n, a)
    ):
        raise ValueError("FP64 pair and leg factors on one device required")
    e, v = np.linalg.eigh(h)
    anchor = (e[0] + e[-1]) / 2
    edge = 2 * pair.min() - one.max() if upper else 2 * pair.max() - one.min()
    if not (edge > e[-1] if upper else edge < e[0]):
        raise ValueError("crossed pole")
    delta = float(edge - anchor)
    values, vec, sites, spectators = [
        torch.as_tensor(x, dtype=torch.float64, device=parts.device)
        for x in (e, v, pair, one)
    ]
    pair_energy = sites[:, None] + sites[None, :]
    matrices = parts.new_zeros((2 * order + 3, n, n))
    left_factor = legs.contiguous().flatten(1).T

    # Retain the identical-particle index for the inner products.
    # Sum short FP64 products instead of one long reduction for each moment.
    def product(x, y):
        return torch.bmm(x.permute(1, 0, 2), y.permute(1, 2, 0)).sum(0)

    batch = max(1, min(96, (2**20) // (a * a)))
    for i in range(0, len(one), batch):
        sl = slice(i, i + batch)
        k = len(one[sl])
        raw = left_factor @ parts[:, sl].contiguous().flatten(1)
        g = raw.view(n, a, k, a).transpose(1, 2).contiguous()
        poles = pair_energy[None] - spectators[sl, None, None]
        x = (delta / (poles - anchor)).flatten(0, 1)
        left = (2 * g - g.transpose(-1, -2)).flatten(1, 2)
        right = g.flatten(1, 2)
        t = (vec.T @ right.flatten(1)).view_as(g) / (
            values[:, None, None, None] - poles
        )
        matrices[-2] += product(left, t.flatten(1, 2))
        matrices[-1] += product(
            (2 * t - t.transpose(-1, -2)).flatten(1, 2), t.flatten(1, 2)
        )
        for j in range(2 * order + 1):
            matrices[j] += product(left, right)
            if j < 2 * order:
                right.mul_(x)
    out = matrices.cpu().numpy()
    m = out[:-2]
    sigma = out[-2] @ v.T
    if not np.max(abs(m - m.transpose(0, 2, 1))) < 1e-10:
        raise ArithmeticError("asymmetric moment")
    record = dict(
        anchor_Ha=float(anchor),
        delta_Ha=delta,
        moments=((m + m.transpose(0, 2, 1)) / 2).tolist(),
    )
    return record, (sigma + sigma.T) / 2, v @ out[-1] @ v.T


def endpoint(data, base, device):
    """Project all 36 saved legs and keep both time directions on one device."""
    import torch

    _, vecs, maps = p.d._frames(data["f"])
    h, u, _ = maps[-1]

    def move(x):
        return torch.as_tensor(x, device=device)

    leg = move((vecs[-1] @ u).T) @ move(data["leg"])
    ph = move(data["ph"])
    no = ph.shape[1]
    energy = data["energy"]
    occ, vir = energy[:no], energy[no:]
    pp, s, q = moments(ph, leg[:, :, no:], occ, vir, h, True, p.ORDER)
    hh, t, w = moments(ph.transpose(1, 2), leg[:, :, :no], vir, occ, h, False, p.ORDER)
    ref = base["radial"][-1]
    diff = max(
        np.max(abs(x - ref[k]))
        for x, k in [(h, "static"), (s, "pp"), (t, "hh"), (q + w, "tail")]
    )
    if not diff < LIMITS["matrix"]:
        raise ArithmeticError("changed signed on-shell matrices")
    return dict(pp=pp, hh=hh, replay_max=float(diff), sha256=base["sha256"])


def reference():
    ref = json.loads(REFERENCE.read_bytes())
    base = json.loads(p.BASE.read_bytes())
    if not (
        ref["sha256"] == _digest(Path(p.__file__))
        and ref["base_sha256"] == _digest(p.BASE)
        and base["sha256"] == _digest(Path(p.d.__file__))
    ):
        raise ValueError("different local reference")
    for sample in base["samples"].values():
        if any(
            _digest(p.d.HERE.parents[1] / k) != v
            for k, v in sample["source"]["sha256"].items()
        ):
            raise ValueError("changed reference dependencies")
    return ref, base["samples"]


def predict(key, row, sample):
    src = p.d.HERE / f"ce_joint_light_{key}.json"
    if _digest(src) != sample["reference_sha256"]:
        raise ValueError("different reference")
    return p.predict(sample, row, np.asarray(json.loads(src.read_bytes())["diagonal"]))


def errors(row, ref):
    """Absolute errors in every retained element, root and optical channel."""
    maxima = dict.fromkeys(LIMITS, 0.0)

    def compare(name, x, y):
        a, b = np.asarray(x), np.asarray(y)
        if a.shape != b.shape or not np.isfinite(a - b).all():
            raise ValueError("inconsistent or nonfinite evidence")
        maxima[name] = max(maxima[name], float(np.max(np.abs(a - b))))

    for endpoint_name in ("ghost", "host"):
        s, t = row[endpoint_name], ref[endpoint_name]
        if s["sha256"] != t["sha256"]:
            raise ValueError("different endpoint")
        compare("matrix", s["replay_max"], 0.0)
        for name in ("pp", "hh"):
            for field in ("moments", "anchor_Ha", "delta_Ha"):
                compare("moments", s[name][field], t[name][field])
    if set(row["orders"]) != set(ref["orders"]):
        raise ValueError("incomplete orders")
    for k, a in row["orders"].items():
        b = ref["orders"][k]
        for name in (
            "bands_cm1",
            "levels_cm1",
            "absolute_cm1",
            "shift_cm1",
            "mixing_cm1",
            "spacing_cm1",
        ):
            compare("bands_cm1", a[name], b[name])
        for name in ("projected_e1", "oscillator_strength", "host_pole_fraction"):
            compare("weights", a[name], b[name])
        compare("energy_Ha", a["kramers_residual_Ha"], 0.0)
        if (a["band_bound_cm1"] is None) != (b["band_bound_cm1"] is None):
            raise ValueError("different band bound availability")
        if a["band_bound_cm1"] is not None:
            compare("bound_cm1", a["band_bound_cm1"], b["band_bound_cm1"])
        for tag in ("host", "ghost"):
            compare("bands_cm1", a["diagonal_cm1"][tag], b["diagonal_cm1"][tag])
            t, s = a[tag], b[tag]
            if (t["bound"] is None) != (s["bound"] is None):
                raise ValueError("different pole bound availability")
            if t["bound"] is not None:
                for field in ("pole_Ha", "aligned_Ha"):
                    compare("bound_Ha", t["bound"][field], s["bound"][field])
            compare("weights", t["residue"], s["residue"])
            compare("weights", t["min_primary_norm2"], s["min_primary_norm2"])
            compare("matrix", t["sum_rule_errors"], np.zeros(2))
            compare("residual_Ha", t["projected_residual_Ha"], 0.0)
            for field in ("residual_Ha", "energy_Ha"):
                compare(field, t[field], s[field])
    return maxima


def trial(folder, tag):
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
        raise ValueError("use one core and one thread")
    if tag not in TRIALS:
        raise ValueError("unknown run")
    cuda = tag.startswith("B")
    ref, base = reference()
    source = _digest(Path(__file__))
    load = [os.getloadavg()[0]]
    start = perf_counter()
    cpu = sum(os.times()[:2])
    runtime = {}
    if cuda:
        import torch

        free = torch.cuda.mem_get_info()[0]
        if free <= 15 * 2**30:
            raise MemoryError("require more than 15 GiB free")
        torch.cuda.set_per_process_memory_fraction(
            CAP / torch.cuda.get_device_properties(0).total_memory
        )
        torch.cuda.reset_peak_memory_stats()
        runtime = dict(
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            device=torch.cuda.get_device_name(),
            free_bytes=free,
        )
    startup = perf_counter() - start
    result = {}
    for key in p.d.KEYS:
        row = {}
        for name in ("ghost", "host"):
            begin = perf_counter()
            current = base[key]["endpoints"][name]
            src = folder / f"{key}_{name}.npz"
            if _digest(src) != current["sha256"]:
                raise ValueError("different DF factors")
            hashed = perf_counter() - begin
            with np.load(src) as data:
                obj = (
                    endpoint(data, current, "cuda")
                    if cuda
                    else p.endpoint(data, current)
                )
            if cuda:
                torch.cuda.synchronize()
            obj.update(wall_s=perf_counter() - begin, hash_s=hashed)
            row[name] = obj
            load.append(os.getloadavg()[0])
            print(tag, key, name, obj["wall_s"], flush=True)
        row["orders"] = predict(key, row, base[key])
        load.append(os.getloadavg()[0])
        result[key] = row
    wall = perf_counter() - start
    cpu = sum(os.times()[:2]) - cpu
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    reserved = torch.cuda.max_memory_reserved() if cuda else 0
    if peak >= 6 * 2**30 or reserved >= CAP:
        raise MemoryError("exceeded allocation")
    if source != _digest(Path(__file__)):
        raise ValueError("source changed")
    return dict(
        tag=tag,
        samples=result,
        affinity=affinity,
        load=load,
        wall_s=wall,
        cpu_s=cpu,
        peak_bytes=peak,
        reserved_bytes=reserved,
        startup_s=startup,
        runtime=runtime,
        sha256=source,
        ref_sha256=_digest(REFERENCE),
        errors={k: errors(row, ref["samples"][k]) for k, row in result.items()},
    )


def condition(record):
    m = np.asarray(record["moments"])
    return [
        float(
            np.linalg.cond(
                np.block([[m[i + j + 2] for j in range(r)] for i in range(r)])
            )
        )
        for r in range(1, p.ORDER + 1)
    ]


def summarize(folder):
    ref, _ = reference()
    rows = []
    source = _digest(Path(__file__))
    ref_hash = _digest(REFERENCE)
    for tag in TRIALS:
        path = folder / f"{tag}.json"
        row = json.loads(path.read_bytes())
        if (
            row["tag"] != tag
            or row["sha256"] != source
            or row["ref_sha256"] != ref_hash
        ):
            raise ValueError("stale trial")
        sample = row.pop("samples")
        if set(sample) != set(p.d.KEYS) or row["errors"] != {
            k: errors(x, ref["samples"][k]) for k, x in sample.items()
        }:
            raise ValueError("inconsistent comparison")
        if tag == "B2":
            saved = sample
        row.update(
            record_sha256=_digest(path),
            endpoints={
                k: {
                    e: {f: x[e][f] for f in ("hash_s", "wall_s")}
                    for e in ("host", "ghost")
                }
                for k, x in sample.items()
            },
        )
        rows.append(row)
    passed = all(
        v < LIMITS[k]
        for run in rows
        for err in run["errors"].values()
        for k, v in err.items()
    )
    controlled = passed and max(max(run["load"]) for run in rows) < 16
    cond = {
        k: {
            tag: {sector: condition(x[tag][sector]) for sector in ("pp", "hh")}
            for tag in ("host", "ghost")
        }
        for k, x in saved.items()
    }
    times = [row["wall_s"] for row in rows]
    return dict(
        trials=rows,
        samples=saved,
        condition=cond,
        passed=passed,
        controlled=controlled,
        limits=LIMITS,
        paired_ratio=[times[0] / times[1], times[3] / times[2]] if controlled else None,
    )


if __name__ == "__main__":
    mode, folder, out = sys.argv[1:]
    if mode == "combine":
        p.d.ce_structure.dump(out, summarize(Path(folder)))
    else:
        tags = {"A0": ["A0"], "B": ["B1", "B2"], "A3": ["A3"]}[mode]
        for tag in tags:
            p.d.ce_structure.dump(Path(out) / f"{tag}.json", trial(Path(folder), tag))
