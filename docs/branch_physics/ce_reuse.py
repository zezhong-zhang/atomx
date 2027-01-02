"""Single-invocation CeO16 field reuse for the nominal film, FP64 only.

The central optical transform consumes the stationary field of the same SCF.
Each displaced host imports only unwhitened grid derivatives for fixed AO
pairs. It rebuilds the source, full dipole Hessian, whitening and SCF locally.
Process-local overrides below require a dedicated interpreter per geometry.
"""

from __future__ import annotations

import hashlib
import json
import os
import resource
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from docs.branch_physics import (
    ce_bath,
    ce_df_live,
    ce_dispatch,
    ce_live,
    ce_mutual,
    ce_outer,
    ce_pack,
    ce_structure,
)
from docs.branch_physics import ce_transmit_sample as sample

sha = ce_structure.sha


def source():
    return {
        str(Path(f).resolve().relative_to(ce_outer.ROOT)): sha(f)
        for f in (__file__, ce_pack.__file__, ce_bath.__file__, ce_mutual.__file__)
    }


def digest(*items):
    h = hashlib.sha256()
    for x in items:
        if isinstance(x, np.ndarray):
            if x.dtype.hasobject:
                raise TypeError("object array")
            h.update(repr((x.shape, x.dtype.str)).encode())
            h.update(memoryview(np.ascontiguousarray(x)).cast("B"))
        else:
            h.update(repr(x).encode())
        h.update(b"\0")
    return h.hexdigest()


def layout(mol):
    """Return mobile shell limits and the fixed lower-triangle column indices."""
    if (
        mol.natm != 17
        or mol.cart
        or mol.omega
        or mol.nelectron != 186
        or [mol.atom_symbol(i) for i in range(17)] != ["Ce"] + 8 * ["O1"] + 8 * ["O2"]
    ):
        raise ValueError("not the registered spherical CeO16 host")
    shells = mol.aoslice_by_atom()
    if not (
        np.array_equal(shells[1:, 0], shells[:-1, 1])
        and all(
            mol.bas_atom(k) == i
            for i, (first, last, *_) in enumerate(shells)
            for k in range(first, last)
        )
    ):
        raise ValueError("noncontiguous center order")
    first, last = shells[[1, 9], 0]
    lo, hi = shells[[1, 9], 2]
    indices = np.r_[0:lo, hi : mol.nao]
    i, j = np.tril_indices(len(indices))
    cols = indices[i] * (indices[i] + 1) // 2 + indices[j]
    return int(first), int(last), cols


def key(mol, points):
    # For the bare AO pair grid operator there is no nuclear potential.
    # The inner basis metadata and order still determine packed indexing.
    return digest(
        "int1e_grids_ip/sph/sym-bra-ket",
        ce_pack._signature(mol, [0, *range(9, 17)]),
        points,
    )


def export(mol, points, field, path):
    _, _, cols = layout(mol)
    if (
        field.shape != (3 * len(points), mol.nao * (mol.nao + 1) // 2)
        or field.dtype != np.float64
    ):
        raise ValueError("wrong bath shape or dtype")
    block = np.ascontiguousarray(field[:, cols])
    identity = key(mol, points)
    signature = digest(identity, block)
    # Publish before starting any consumer. A partial file is never visible.
    tmp = path.with_suffix(".part")
    with tmp.open("xb") as f:
        np.savez(f, key=identity, block=block, signature=signature)
    os.link(tmp, path)
    tmp.unlink()
    return signature


def rebuild(mol, points, path):
    """Evaluate both bra and ket derivatives for every pair touching an inner O."""
    first, last, cols = layout(mol)
    identity = key(mol, points)
    with np.load(path, allow_pickle=False) as f:
        block = f["block"]
        signature = str(f["signature"])
        if not (
            str(f["key"]) == identity
            and block.shape == (3 * len(points), len(cols))
            and block.dtype == np.float64
            and digest(identity, block) == signature
        ):
            raise ValueError("unmatched stationary field")
    n = mol.nao
    lo, hi = mol.ao_loc_nr()[[first, last]]
    out = np.empty((len(points) * 3, n * (n + 1) // 2))
    out[:, cols] = block
    for offset in range(0, len(points), 16):
        batch = points[offset : offset + 16]
        part = slice(3 * offset, 3 * (offset + len(batch)))

        # PySCF returns (component, site, bra, ket). Build only the lower
        # triangle directly in the final (site, component, packed) buffer.
        def derivative(a, b, c, d, batch=batch):
            return mol.intor("int1e_grids_ip", grids=batch, shls_slice=(a, b, c, d))

        move = derivative(first, last, 0, mol.nbas)
        ce = derivative(0, first, first, last)
        oxygen = derivative(last, mol.nbas, first, last)
        target = out[part].reshape(len(batch), 3, -1).swapaxes(0, 1)
        for i in range(lo, hi):
            start = i * (i + 1) // 2
            x = move[:, :, i - lo, :]
            np.add(
                x[:, :, :lo], ce[:, :, :, i - lo], out=target[:, :, start : start + lo]
            )
            np.add(
                x[:, :, lo : i + 1],
                move[:, :, : i - lo + 1, i],
                out=target[:, :, start + lo : start + i + 1],
            )
        for i in range(hi, n):
            start = i * (i + 1) // 2
            np.add(
                oxygen[:, :, i - hi, :],
                move[:, :, :, i],
                out=target[:, :, start + lo : start + hi],
            )
        del move, ce, oxygen
    return out, signature, len(cols)


def stationary_key(mol, shape, outer, frame=None):
    return digest(
        mol._atm,
        mol._bas,
        mol._env,
        mol._ecpbas,
        mol.cart,
        mol.charge,
        mol.spin,
        *shape,
        outer,
        *(frame or ()),
    )


class Stationary:
    """One writer and one optical reader per field in the central process."""

    def __init__(self, fn, components):
        self.fn = fn
        self.components = components
        self.report = {}

    def __call__(self, *args):
        start = perf_counter()
        tag = stationary_key(*args)
        if not self.report:
            self.value = self.fn(*args)
            arrays = self.components(self.value)
            for x in arrays:
                if isinstance(x, np.ndarray):
                    x.flags.writeable = False
            self.report = dict(
                key=tag, fingerprint=digest(*arrays), build_s=perf_counter() - start
            )
        else:
            if (
                "read_s" in self.report
                or tag != self.report["key"]
                or digest(*self.components(self.value)) != self.report["fingerprint"]
            ):
                raise ValueError("stale or repeated center snapshot")
            self.report["read_s"] = perf_counter() - start
        return self.value


def point(folder, i):
    from pyscf import lib

    if i not in range(1, 5):
        raise ValueError("unregistered displacement")
    version = source()
    info = {}

    def shifted(mol, points):
        t = perf_counter()
        field, sig, columns = rebuild(mol, points, folder / "field.npz")
        info.update(
            signature=sig,
            columns=columns,
            grid_s=perf_counter() - t,
            field=digest(field),
        )
        return field

    with lib.temporary_env(ce_bath, _fields=shifted):
        sample.sample(16, i, folder, folder)
    if source() != version or not info:
        raise RuntimeError("missing field or changed sources")
    ce_structure.dump(
        folder / f"reuse_{i}.json",
        dict(**info, source=version, point_sha256=sha(folder / f"c16_{i}.json")),
    )


def center(start, folder, gas, release, published):
    """Install process-local callbacks only for this fresh SCF and transform."""
    from pyscf import lib

    generate = ce_bath._fields
    info = {}

    def fixed(mol, points):
        t = perf_counter()
        field = generate(mol, points)
        sig = export(mol, points, field, folder / "field.npz")
        published.set_result(sig)
        info.update(
            signature=sig,
            columns=len(layout(mol)[2]),
            grid_s=perf_counter() - t,
            field=digest(field),
        )
        return field

    static = Stationary(ce_mutual._static, lambda a: a)
    bath = Stationary(
        ce_mutual._bath, lambda e: (e.points, e.a, e.const, e.field, e.u, e.bath)
    )
    with (
        lib.temporary_env(ce_bath, _fields=fixed),
        lib.temporary_env(ce_mutual, _static=static, _bath=bath),
    ):
        optical = ce_live.central(
            start, folder, gas, share=True, engine=ce_df_live, release=release
        )
    if not info or any("read_s" not in obj.report for obj in (static, bath)):
        raise ArithmeticError("center reuse did not run")
    return optical, dict(static=static.report, bath=bath.report, center=info)


def run(db, folder):
    src, version, engine = ce_live.source(), source(), ce_df_live.source()
    cpus = src["affinity"]
    if (
        len(cpus) != 12
        or any(folder.iterdir())
        or set(src["threads"].values()) != {"1"}
    ):
        raise ValueError("pin 12 CPUs, single-thread kernels, use fresh folder")
    before = sha(db)
    load = [os.getloadavg()[0]]
    start, cpu = perf_counter(), sum(os.times()[:4])

    published = Future()

    def radial():
        ce_live.launch(cpus[:3], ce_outer, "prepare", db, folder)
        return perf_counter() - start

    def probe(i):
        gas.result()
        published.result()
        ce_live.launch(
            cpus[2 * i - 2 : 2 * i],
            SimpleNamespace(__name__="docs.branch_physics.ce_reuse"),
            "point",
            i,
            folder,
        )
        return perf_counter() - start

    with ThreadPoolExecutor(5) as pool:
        gas = pool.submit(radial)
        jobs = [pool.submit(probe, i) for i in (1, 2)]

        def release():
            jobs.extend(pool.submit(probe, i) for i in (3, 4))
            return ce_dispatch.bind(cpus[8:])

        try:
            with ce_dispatch.bind(cpus[4:]):
                optical, profile = center(start, folder, gas, release, published)
        finally:
            if not published.done():
                published.set_exception(
                    RuntimeError("center failed before field export")
                )
        load.append(os.getloadavg()[0])
        probes = [job.result() for job in jobs]

    _, mode = ce_live.ce_transmit_mode.derive(
        16, folder, 5, optical=optical, allow_affinity_change=True
    )
    d = optical["prediction"]["thermal"]
    position = ce_live.ce_light_run.score("film", optical["prediction"], db)
    film = ce_live.ce_transmit_run.score(d, mode, db)
    temp = ce_live.ce_thermal.predict(d, mode)
    ceramic = ce_live.ce_thermal.evaluate(temp, ce_live.ce_temperature.read(db))
    elapsed = perf_counter() - start
    cost = sum(os.times()[:4]) - cpu
    load.append(os.getloadavg()[0])
    if (src, version, engine, before) != (
        ce_live.source(),
        source(),
        ce_df_live.source(),
        sha(db),
    ):
        raise RuntimeError("changed inputs")
    profile["probes"] = []
    for i in range(1, 5):
        p = json.loads((folder / f"reuse_{i}.json").read_bytes())
        if not (
            p["source"] == version
            and p["signature"] == profile["center"]["signature"]
            and p["point_sha256"] == sha(folder / f"c16_{i}.json")
        ):
            raise ValueError("unmatched field replay")
        profile["probes"].append(p)
    path = ce_outer.HERE / "ce_joint_light_film.json"
    old = json.loads(path.read_bytes())
    errors = {}
    for k, atol in (("increment", 1e-10), ("diagonal", 1e-10), ("tensors", 1e-9)):
        a = optical.pop(k)
        np.testing.assert_allclose(a, old[k], atol=atol, rtol=0, equal_nan=False)
        errors[k] = float(np.max(abs(a - old[k])))
    return dict(
        source=src,
        resident_source=engine,
        reuse=profile,
        reuse_source=version,
        shared_center=True,
        reference_error=errors,
        database_sha256=before,
        control_sha256=sha(path),
        wall_s=elapsed,
        cpu_s=cost,
        load=load,
        through_gas_s=gas.result(),
        through_probes_s=probes,
        peak_KiB=[
            resource.getrusage(k).ru_maxrss
            for k in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)
        ],
        optics=optical,
        position=position,
        mode=mode,
        film=film,
        ceramic=ceramic,
        thermal=temp,
    )


if __name__ == "__main__":
    if sys.argv[1] == "point":
        point(Path(sys.argv[3]), int(sys.argv[2]))
    elif sys.argv[4:] == ["--resident"]:
        ce_structure.dump(sys.argv[3], run(Path(sys.argv[1]), Path(sys.argv[2])))
    else:
        raise SystemExit("DB FOLDER OUT --resident")
