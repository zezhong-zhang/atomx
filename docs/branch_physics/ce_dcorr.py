"""Second-order electronic attachment in the full 36-dimensional scalar Ce space.

RHF stationary bath. Both time orderings of the bare two-electron correlation
self-energy are counterpoise subtracted after downfolding. No screened or
relaxation shift is added on top. Optical amplitudes are bare diagnostics.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import resource
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import eigh

from atomx.constants import HARTREE_CM1
from docs.branch_physics import (
    ce_fd,
    ce_grid128,
    ce_joint_light_frame,
    ce_modes,
    ce_multid,
    ce_mutual,
    ce_mutual_panel,
    ce_outer,
    ce_project,
    ce_structure,
    ce_survey,
)

HERE = Path(__file__).resolve().parent
KEYS = ("film", "paterek")
LIMIT = 12 * 2**30


def _capacity():
    affinity = sorted(os.sched_getaffinity(0))
    if not (
        len(affinity) == 4
        and all(
            os.environ[k] == "1"
            for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        )
    ):
        raise ValueError("provide four CPUs with one thread per library")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    if peak >= LIMIT:
        raise MemoryError("exceeded 12 GiB")
    return dict(peak_bytes=peak, affinity=affinity)


def _inputs():
    src = ce_joint_light_frame.identity()
    src["prepare_sha256"] = hashlib.sha256(
        "".join(
            inspect.getsource(x)
            for x in (_capacity, _inputs, _pairs, _save_endpoint, prepare)
        ).encode()
    ).hexdigest()
    return src


def _pairs(df, mo, active, no):
    """All occupied-virtual pairs and both active legs from the same JK fit."""
    from pyscf import lib

    n = df.get_naoaux()
    nao, dim = active.shape
    occ, vir = mo[:, :no], mo[:, no:]
    if (n, nao, dim) != (2774, 541, 36) or no not in (13, 93):
        raise ValueError("unexpected stationary frame")
    ph = np.empty((n, no, nao - no))
    leg = np.empty((n, dim, nao))

    def group(i):
        sl = slice(i, i + 8)
        a = lib.unpack_tril(df._cderi[sl])
        ph[sl] = occ.T @ a @ vir
        leg[sl] = active.T @ a @ mo

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(group, range(0, n, 8)))
    return ph, leg


def _save_endpoint(gas, mf, shells, path):
    start = perf_counter()
    _, c, _, _ = ce_project.project(gas, mf)
    for shell in shells:
        c, _ = ce_multid._expand(mf, c, shell)
    s, occ = ce_project._occupied(mf)
    f = mf.get_fock()
    e, mo = eigh(f, s)
    no = occ.shape[1]
    proj = np.linalg.norm(mo[:, no:].T @ s @ occ)
    orth = np.linalg.norm(c.T @ s @ c - np.eye(36))
    err = np.linalg.norm(f @ mo - s @ mo * e)
    if not (e[no] > e[no - 1] and max(proj, orth, err) < 1e-8):
        raise ArithmeticError("inconsistent canonical frame")
    with mf.mol.with_common_orig(mf.mol.atom_coord(0)):
        mu = -mf.mol.intor_symmetric("int1e_r", comp=3)
    local = (ce_modes._AXES @ mu.reshape(3, -1)).reshape(mu.shape)
    ph, leg = _pairs(mf.with_df, mo, c, no)
    with path.open("xb") as file:
        np.savez(file, ph=ph, leg=leg, energy=e, f=c.T @ f @ c, dipole=c.T @ local @ c)
    return dict(
        occupied=no,
        energy_gap_Ha=float(e[no] - e[no - 1]),
        projection=float(proj),
        orthogonality=float(orth),
        eigen_Ha=float(err),
        sha256=_digest(path),
        through_pairs_s=perf_counter() - start,
    )


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def prepare(key, folder):
    """Independent stationary 186e cluster and its 26e ghost in identical AO space."""
    if key not in KEYS:
        raise ValueError("unknown specimen")
    _capacity()
    src = _inputs()
    start = perf_counter()
    load = [os.getloadavg()[0]]
    ref = json.loads((HERE / f"ce_joint_light_{key}.json").read_bytes())["frame"]
    shape, meta = ce_outer.structure(key)
    if meta != ref["structure"]:
        raise ValueError("changed specimen")
    gas, ghost, _, host, ground = ce_mutual.solve(
        shape, "cc-pvdz", ce_mutual_panel.INNER, ce_outer.AUX, workers=4
    )
    old = ref["ground"]
    if not (
        all(
            ground[k] == old[k]
            for k in ("basis_sha256", "geometry_sha256", "nao", "naux", "dipoles")
        )
        and all(
            abs(ground[k]["energy_Ha"] - old[k]["energy_Ha"]) < 1e-8
            for k in ("free", "clamped", "ghost")
        )
        and ground["free"]["retained_gradient_Ha"] < 1e-10
        and ground["ghost"]["gradient_Ha"] < 1e-10
    ):
        raise ArithmeticError("changed ground state")
    cg = ce_project.project(gas, host)[0]
    fs, _ = ce_fd.higher_f(gas, cg)
    shells = [d for d, _ in ce_multid._channels(gas, cg)] + fs
    data = {}
    for name, mf in (("ghost", ghost), ("host", host)):
        data[name] = _save_endpoint(gas, mf, shells, folder / f"{key}_{name}.npz")
        print(key, name, data[name], flush=True)
    if src != _inputs():
        raise ValueError("changed inputs")
    ce_structure.dump(
        folder / f"{key}.json",
        dict(
            key=key,
            source=src,
            ground=ground,
            endpoints=data,
            wall_s=perf_counter() - start,
            load=load + [os.getloadavg()[0]],
            **_capacity(),
        ),
    )


def _spectral(parts, legs, one, pair, roots, workers):
    """Symmetrized on-shell self-energy and norm of the first-order pair tails.

    one names the spectator (hole or particle), pair the two identical
    particles (or holes). parts[P,i,b] and legs[P,n,a] are whitened. The
    ordered a,b sum with 2J-K includes both spectator spins just once.
    Each row of roots is a separate Ritz problem with the same propagator.
    """
    spectators, identical = len(one), len(pair)
    r, m = roots.shape
    if not (
        parts.shape == (len(parts), spectators, identical)
        and legs.shape == (len(parts), r * m, identical)
        and np.all(np.isfinite(roots))
        and (
            roots.max() < 2 * pair.min() - one.max()
            or roots.min() > 2 * pair.max() - one.min()
        )
    ):
        raise ValueError("invalid pair space or crossed pole")
    l = np.ascontiguousarray(legs).reshape(len(parts), -1).T
    batch = min(24, max(1, 448**2 // (identical**2)))
    n = r * m

    def contribution(i):
        sl = slice(i, i + batch)
        k = len(one[sl])
        source = np.ascontiguousarray(parts[:, sl]).reshape(len(parts), -1)
        # n a i b -> n i a b
        raw = (l @ source).reshape(n, identical, k, identical)
        g = np.ascontiguousarray(raw.transpose(0, 2, 1, 3)).reshape(
            r, m, k, identical, identical
        )
        del raw
        poles = (pair[:, None] + pair[None, :])[None, :, :] - one[sl, None, None]
        t = g / (roots[:, :, None, None, None] - poles)

        def flat(x):
            return x.reshape(r, m, -1)

        left = flat(2 * g - g.swapaxes(-1, -2))
        response = flat(t)
        matrix = left @ response.swapaxes(-1, -2)
        tail = flat(2 * t - t.swapaxes(-1, -2)) @ response.swapaxes(-1, -2)
        return np.stack((matrix, tail))

    with ThreadPoolExecutor(workers) as pool:
        matrix, tail = sum(pool.map(contribution, range(0, spectators, batch)))
    if not np.all(np.linalg.eigvalsh(tail) > -1e-10):
        raise ArithmeticError("nonpositive pair norm")
    return (matrix + matrix.transpose(0, 2, 1)) / 2, tail


def _frames(f):
    """Three nested d spaces, all with the complete f space."""
    roots = []
    vecs = []
    maps = []
    for d in (1, 2, 3):
        idx = np.r_[0 : 12 + 5 * (d - 1), 22:36]
        a = f[np.ix_(idx, idx)]
        e, v = np.linalg.eigh(a)
        h, u, stats = ce_multid._reduce(a, 12)
        roots.append(e[:12])
        frame = np.zeros((36, 12))
        frame[idx] = v[:, :12]
        vecs.append(frame)
        rotation = v[:, :12].T @ u
        maps.append((h, rotation, stats))
    return np.array(roots), vecs, maps


def endpoint(data):
    roots, vecs, maps = _frames(data["f"])
    ph = data["ph"]
    energy = data["energy"]
    no = ph.shape[1]
    occ, vir = energy[:no], energy[no:]
    leg = np.column_stack(vecs).T @ data["leg"]
    print("start 2p1h", no, flush=True)
    pp, qp = _spectral(ph, leg[:, :, no:], occ, vir, roots, 4)
    print("start 2h1p", no, flush=True)
    hh, qh = _spectral(ph.swapaxes(1, 2), leg[:, :, :no], vir, occ, roots, 4)
    rows = []
    for k, (h, u, stats) in enumerate(maps):
        frame = vecs[k] @ u
        tail = u.T @ (qp[k] + qh[k]) @ u
        parts = [u.T @ x[k] @ u for x in (pp, hh)]
        if not (
            np.linalg.eigvalsh(parts[0]).max() < 1e-10
            and np.linalg.eigvalsh(parts[1]).min() > -1e-10
        ):
            raise ArithmeticError("noncausal on-shell shift")
        rows.append(
            dict(
                static=h.tolist(),
                pp=parts[0].tolist(),
                hh=parts[1].tolist(),
                tail=tail.tolist(),
                dipole=(frame.T @ data["dipole"] @ frame).tolist(),
                levels_Ha=roots[k].tolist(),
                info=stats,
            )
        )
    return dict(
        counts=[len(occ) * len(vir) ** 2, len(vir) * len(occ) ** 2],
        lower_pole_Ha=float(2 * occ.max() - vir.min()),
        upper_pole_Ha=float(2 * vir.min() - occ.max()),
        radial=rows,
    )


def _engine():
    return hashlib.sha256(
        "".join(
            inspect.getsource(x)
            for x in (_digest, _spectral, _frames, endpoint, _engine, evaluate)
        ).encode()
    ).hexdigest()


def evaluate(key, folder):
    _capacity()
    begin = perf_counter()
    cpu = sum(os.times()[:2])
    load = [os.getloadavg()[0]]
    src = _inputs()
    engine = _engine()
    prep = folder / f"{key}.json"
    data = json.loads(prep.read_bytes())
    if key not in KEYS or data["key"] != key or data["source"] != src:
        raise ValueError("incompatible frame")
    for name, row in data["endpoints"].items():
        path = folder / f"{key}_{name}.npz"
        if _digest(path) != row["sha256"]:
            raise ValueError("different stationary factors")
        with np.load(path) as inp:
            row.update(endpoint(inp))
        load.append(os.getloadavg()[0])
        print(name, "wall", perf_counter() - begin, flush=True)
    if engine != _engine() or src != _inputs():
        raise ValueError("source changed")
    data.update(
        engine=engine,
        through_self_energy_s=perf_counter() - begin,
        response_cpu_s=sum(os.times()[:2]) - cpu,
        response_load=load,
        response_limits=_capacity(),
    )
    ce_structure.dump(folder / f"{key}_corr.json", data)


def folded(h, sigma, tail):
    """Exact projection of the pole star onto first-order dressed Ritz vectors.

    In this 12-vector trial space, S = I+Q and H = h+Sigma+{h,Q}/2.
    The symmetric metric transformation also applies to each bare E1 leg.
    """
    n = len(h)
    if not all(
        a.shape == (n, n) and np.isfinite(a).all() and np.max(abs(a - a.T)) < 1e-10
        for a in (h, sigma, tail)
    ):
        raise ValueError("non-Hermitian input")
    w, v = np.linalg.eigh(tail)
    if w.min() < -1e-10:
        raise ArithmeticError("negative pole norm")
    transform = (v / np.sqrt(1 + w)) @ v.T
    result = transform @ (h + sigma + 0.5 * (h @ tail + tail @ h)) @ transform
    gram = transform @ (np.eye(n) + tail) @ transform
    if np.max(abs(gram - np.eye(n))) > 1e-10:
        raise ArithmeticError("nonorthogonal pole projection")
    return result, transform


def _maps(row):
    h, pp, hh, tail = [np.asarray(row[k]) for k in ("static", "pp", "hh", "tail")]
    effective, z = folded(h, pp + hh, tail)
    return dict(static=h, electronic=h + pp + hh, folded=effective), z


def _centroids(row):
    return {
        k: [
            float(np.trace(np.array(row[k])[sl, sl]) / n * HARTREE_CM1)
            for sl, n in ((slice(0, 7), 7), (slice(7, 12), 5))
        ]
        for k in ("pp", "hh")
    }


def _energies(diag, h):
    e, v = np.linalg.eigh(np.diag(diag) + ce_survey._lift(h))
    return e.reshape(12, 2).mean(axis=1), v


def _average(vec, op):
    return np.diag(vec.conj().T @ op @ vec).real.reshape(12, 2).mean(axis=1)[[0, 7, 8]]


def _compare(diag, host, ghost, observed):
    left, z = _maps(host)
    right, _ = _maps(ghost)
    static = left["static"] - right["static"]
    start, v = _energies(diag, static)
    mu = np.array(host["dipole"])
    results = {"centroids_cm1": dict(host=_centroids(host), ghost=_centroids(ghost))}
    first = {}
    for where, row in (("host", host), ("ghost", ghost)):
        for k in ("pp", "hh"):
            first[where + "_" + k] = (
                _average(v, ce_survey._lift(row[k])) * HARTREE_CM1
            ).tolist()
    results["diagonal_cm1"] = first
    for name in left:
        h = left[name] - right[name]
        e, u = _energies(diag, h)
        shift = (e - start)[[0, 7, 8]] * HARTREE_CM1
        bands = ce_grid128._bands(
            diag[[0, 6, 14, 18]], ce_survey._lift(h), ce_survey._lift(mu)
        )
        x = np.asarray(bands["bands_cm1"][:2])
        diff = x - observed
        bands.update(
            relative=(diff / observed).tolist(),
            error_cm1=diff.tolist(),
            spacing_error_cm1=float(diff[1] - diff[0]),
            absolute_cm1=(e[[0, 7, 8]] * HARTREE_CM1).tolist(),
            shift_cm1=shift.tolist(),
            diagonal_shift_cm1=(
                _average(v, ce_survey._lift(h - static)) * HARTREE_CM1
            ).tolist(),
            mixing_cm1=(
                shift - _average(v, ce_survey._lift(h - static)) * HARTREE_CM1
            ).tolist(),
            d_weight=_average(u, np.diag(np.repeat([0.0, 1.0], [14, 10]))).tolist(),
            baseline_overlap2=[
                float(
                    np.linalg.norm(v[:, k : k + 2].conj().T @ u[:, k : k + 2]) ** 2 / 2
                )
                for k in (0, 14, 16)
            ],
        )
        if name == "folded":
            zmu = z @ mu @ z
            bands["projected_e1"] = ce_grid128._bands(
                diag[[0, 6, 14, 18]], ce_survey._lift(h), ce_survey._lift(zmu)
            )["oscillator_strength"]
            bands["host_pole_fraction"] = _average(u, ce_survey._lift(z @ z)).tolist()
        results[name] = bands
    return results


def summarize(data, observed, ref):
    a, b = [data["endpoints"][k] for k in ("host", "ghost")]
    variants = {}
    diag = np.asarray(ref["diagonal"])
    if not np.array_equal(diag, np.repeat(diag[[0, 6, 14, 18]], [6, 8, 4, 6])):
        raise ValueError("changed spin reference")
    for k, (u, v) in enumerate(zip(a["radial"], b["radial"], strict=True), start=1):
        for endpoint, r in ((a, u), (b, v)):
            low = r["levels_Ha"]
            r["pole_margin_Ha"] = min(
                min(low) - endpoint["lower_pole_Ha"],
                endpoint["upper_pole_Ha"] - max(low),
            )
            if r["pole_margin_Ha"] <= 0:
                raise ArithmeticError("pole crossing")
        variants[str(k)] = _compare(diag, u, v, observed)
    raw = variants["3"]["static"]
    np.testing.assert_allclose(
        raw["bands_cm1"], ref["frame"]["bands"]["bands_cm1"], rtol=0, atol=1e-6
    )
    np.testing.assert_allclose(
        raw["oscillator_strength"],
        ref["frame"]["bands"]["oscillator_strength"],
        rtol=0,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        np.subtract(a["radial"][2]["static"], b["radial"][2]["static"]),
        ref["increment"],
        rtol=0,
        atol=1e-10,
    )
    return variants


def combine(folder, db):
    from scripts.experimental_sources import ce_efg, ce_film

    samples = {}
    for key in KEYS:
        data = json.loads((folder / f"{key}_corr.json").read_bytes())
        src = _inputs()
        if (
            data["key"] != key
            or data["engine"] != _engine()
            or data["source"] != dict(src, affinity=data["affinity"])
        ):
            raise ValueError("changed configuration")
        obs = (ce_efg if key == "paterek" else ce_film).read(db)
        measured = np.array([1e7 / obs[k]["nm"] for k in ("5d1", "5d2")])
        path = HERE / f"ce_joint_light_{key}.json"
        ref = json.loads(path.read_bytes())
        np.testing.assert_allclose(
            measured, ref["experiment"]["observed_cm1"], rtol=0, atol=1e-10
        )
        data.update(
            reference_sha256=_digest(path),
            observed_cm1=measured.tolist(),
            observation_ids=[obs[k]["metadata"]["id"] for k in ("5d1", "5d2")],
            variants=summarize(data, measured, ref),
        )
        samples[key] = data
    return dict(
        samples=samples, sha256=_digest(Path(__file__)), database_sha256=_digest(db)
    )


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "prepare":
        prepare(sys.argv[2], Path(sys.argv[3]))
    elif command == "evaluate":
        evaluate(sys.argv[2], Path(sys.argv[3]))
    elif command == "combine":
        ce_structure.dump(sys.argv[4], combine(Path(sys.argv[2]), Path(sys.argv[3])))
    else:
        raise SystemExit(
            "expected prepare KEY DIR, evaluate KEY DIR, or combine DIR DB OUT"
        )
