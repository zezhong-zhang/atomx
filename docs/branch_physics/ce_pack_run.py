"""Joint five-geometry ground solve, fresh Ce IV, resident response and experiment.

All five geometries live in one process under a 62 GiB aggregate RSS gate.
No reuse of a previous run's gas, SCF, optical tensors or displaced frames.
"""

from __future__ import annotations

import hashlib
import json
import os
import resource
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from atomx.constants import HARTREE_CM1
from atomx.numerics import df_scf
from docs.branch_physics import (
    ce_batch_gpu,
    ce_df_live,
    ce_joint_light_frame,
    ce_live,
    ce_modes,
    ce_mutual,
    ce_outer,
    ce_pack,
    ce_shells,
    ce_structure,
    ce_survey,
)
from docs.branch_physics import (
    ce_transmit_mode as tm,
)
from docs.branch_physics import (
    ce_transmit_sample as ts,
)


def source():
    files = [Path(x.__file__) for x in (ce_pack, ce_batch_gpu, df_scf)]
    return {
        **ce_df_live.source(),
        **{
            str(p.resolve().relative_to(ce_outer.ROOT)): ce_structure.sha(p)
            for p in [Path(__file__), *files]
        },
    }


def rotate(d, c):
    """The optical drive uses the very same bath as the uncompressed SCF audit."""
    import torch
    from pyscf import lib

    o, v, labels, gaps, active, audit = ce_joint_light_frame.canonical(d.free, c)
    env = d.env
    pol, dh = ce_mutual.induced(env, d.free.make_rdm1())
    error = float(np.linalg.norm(env.h + dh - d.free.get_hcore()))
    if not (
        error < 1e-9
        and abs(pol - d.jr["polarization_Ha"]) < 1e-10
        and len(env.a) == 456
    ):
        raise ArithmeticError("changed reaction field")
    factors = ce_df_live.pyscf_df.from_pyscf_df(d.free.with_df, max_bytes=5 * 2**30)
    fo = np.empty((456, *gaps.shape))
    ft = np.empty((456, 12, 12))

    def field(i):
        sl = slice(i, i + 8)
        b = lib.unpack_tril(env.field[sl])
        fo[sl] = o.T @ b @ v
        ft[sl] = c.T @ b @ c

    with ThreadPoolExecutor(8) as pool:
        tasks = [pool.submit(field, i) for i in range(0, 456, 8)]
        digest = pool.submit(lambda: factors.sha256)
        resident = ce_df_live.rotate(factors, o, v, device="cuda")
        torch.cuda.synchronize()
        for future in tasks:
            future.result()
    mol = d.host.mol
    with mol.with_common_orig(mol.atom_coord(0)):
        mu = -mol.intor_symmetric("int1e_r", comp=3)
    local = (ce_modes._AXES @ mu.reshape(3, -1)).reshape(mu.shape)
    data = dict(
        **resident,
        labels=labels,
        gaps=gaps,
        active=active,
        fo=fo,
        ft=ft,
        hessian=env.a,
        bare=c.T @ local @ c,
        dipole=o.T @ local @ v,
        cell=np.array(d.shape[0]),
        df=dict(
            basis_id=factors.basis_id,
            sha256=digest.result(),
            packed_bytes=factors.nbytes,
        ),
    )
    return data, audit, error, o, v


def project(d, i, atom, ion, meta, folder):
    row, basis = ce_shells.optical(d.gas, d.free, d.ghost, atom)
    m = d.host.mol
    c = basis["host"]
    mu = -m.intor_symmetric("int1e_r", comp=3)
    local = (ce_modes._AXES @ mu.reshape(3, -1)).reshape(mu.shape)
    dip = c.T @ local @ c
    diag = atom[2]
    test = ts.ce_grid128._bands(
        diag[[0, 6, 14, 18]], ce_survey._lift(row["matrix_Ha"]), ce_survey._lift(dip)
    )
    replay = ce_survey._delta(test, row["bands"])
    path = folder / f"c16_{i}.npz"
    ev, u = np.linalg.eigh(np.diag(diag) + ce_survey._lift(row["matrix_Ha"]))
    if not (np.max(abs(ev[::2] - ev[1::2])) < 1e-11 and d.ground["dipoles"] == 152):
        raise ArithmeticError("unpaired spinors or missing bath")
    with path.open("xb") as fp:
        np.savez(fp, c=c, mu=dip, diag=diag, matrix=row["matrix_Ha"])
    point = dict(
        producer="batch",
        geometry=meta,
        cluster=16,
        q_bohr=ts.Q[i],
        ground=d.ground,
        mass_me=float(ts.ce_ct_vib._mass()),
        basis_coords_sha256=hashlib.sha256(m.atom_coords().tobytes()).hexdigest(),
        frame_sha256=ce_structure.sha(path),
        ion_reference=ion["reference"],
        radial_sha=ce_structure.sha(folder / "radial.npz"),
        bands=row["bands"],
        replay=replay,
        attachment_Ha=ev[:18:2].tolist(),
        potential_Ha=float(d.free.e_tot + ev[0]),
    )
    return point, c, ev, u, dip, np.asarray(row["matrix_Ha"])


def mode(frames, overlaps, optical, terms):
    """In-memory two stencils, same parallel transport as ce_transmit_mode."""
    points = [row[0] for row in frames]
    u0 = frames[0][3]
    amp = tm._operators(u0, terms)
    thermal = optical["prediction"]["thermal"]
    nu = np.array(thermal["lines_cm1"])

    def gram(u, v):
        return (nu / (3 * HARTREE_CM1) * (u.conj() * v).real.sum(axis=-1)).tolist()

    f = {k: gram(x, x) for k, x in amp.items()}
    for k, x in f.items():
        np.testing.assert_allclose(x, thermal["models"][k]["f"], atol=1e-11, rtol=0)
    dip = []
    gaps = []
    for row, ov in zip(frames, overlaps, strict=True):
        pt, _, e, v, mu, _ = row
        aligned, pt["cos2"] = tm.align(u0, v, ce_survey._spin_map(ov))
        dip.append(tm.amplitude(aligned, mu))
        gaps.append((e[:18:2] - e[0]) * HARTREE_CM1)
    np.testing.assert_allclose(dip[0], amp["bare"], atol=1e-10, rtol=0)

    def stencil(i):
        j = i + 1
        h = ts.Q[j]
        pot = [x["potential_Ha"] for x in points]
        deriv = (dip[j] - dip[i]) / (2 * h)
        k = (pot[i] + pot[j] - 2 * pot[0]) * HARTREE_CM1 / h**2
        if not k > 0:
            raise ArithmeticError("unstable breathing")
        return dict(
            step_bohr=h,
            force_cm1_bohr2=k,
            gradient_Ha_bohr=(pot[j] - pot[i]) / (2 * h),
            slopes_cm1_bohr=((gaps[j] - gaps[i]) / (2 * h)).tolist(),
            gap_curvatures_cm1_bohr2=(
                (gaps[j] + gaps[i] - 2 * gaps[0]) / h**2
            ).tolist(),
            square=gram(deriv, deriv),
            cross={k: gram(a, deriv) for k, a in amp.items()},
        )

    out = stencil(1)
    mass = points[0]["mass_me"]
    out.update(
        coarse=stencil(3),
        cell_A=points[0]["geometry"]["cell_A"],
        mass_me=mass,
        omega_cm1=float(np.sqrt(out["force_cm1_bohr2"] * HARTREE_CM1 / mass)),
        cluster=16,
        f=f,
        lines_cm1=nu.tolist(),
        points=points,
    )
    return out


def run(db, folder):
    src = ce_live.source()
    cpus = src["affinity"]
    if not (
        len(cpus) == 12
        and set(src["threads"].values()) == {"1"}
        and not any(folder.iterdir())
    ):
        raise ValueError(
            "use a fresh directory and twelve cores with single-thread BLAS"
        )
    extra = source()
    before = ce_structure.sha(db)
    load = [os.getloadavg()[0]]
    t, cpu = perf_counter(), sum(os.times()[:4])

    def radial():
        ce_live.launch(cpus[:3], ce_outer, "prepare", db, folder)
        return perf_counter() - t

    with ThreadPoolExecutor(1) as pool:
        gas = pool.submit(radial)
        import torch
        from pyscf import gto

        shape, meta = ce_outer.structure("film")
        shapes = [ts.ce_ct_vib._shift(shape, q) for q in ts.Q]
        data, profile = ce_pack.solve(shapes)
        ground_s = perf_counter() - t
        load.append(os.getloadavg()[0])
        gas.result()
    atom, ion = ce_outer.restore(folder)
    center = data[0]
    oracle = {}
    for i, d in enumerate(data):
        for name, mf in (("ghost", d.ghost), ("free", d.free)):
            dm = mf.make_rdm1()
            j, k = mf.get_jk(dm=dm)
            oracle[f"{name}_{i}"] = np.stack([dm, j, k])
    with ThreadPoolExecutor(5) as workers:
        frames = list(
            workers.map(
                lambda i: project(data[i], i, atom, ion, meta, folder), range(5)  # noqa: F821
            )
        )
    overlaps = [
        frames[0][1].T
        @ gto.intor_cross("int1e_ovlp", center.host.mol, d.host.mol)
        @ fr[1]
        for d, fr in zip(data, frames, strict=True)
    ]
    with (folder / "transport.npz").open("xb") as fp:
        np.savez(fp, cross=overlaps)
    del data
    probe_s = perf_counter() - t
    print("projected", probe_s, flush=True)
    clamp, _ = ce_shells.optical(center.gas, center.clamp, center.ghost, atom)
    pt, c, _, _, _, inc = frames[0]
    torch.cuda.empty_cache()
    optical_frame, audit, error, o, v = rotate(center, c)
    frame = dict(
        ground=center.ground,
        reference=ion["reference"],
        radial_sha=pt["radial_sha"],
        structure=meta,
        canonical=audit,
        bath_error_Ha=error,
    )
    del center
    transform_s = perf_counter() - t
    load.append(os.getloadavg()[0])
    diag = atom[2]
    w = ce_live.ce_light_run.frequencies(diag, inc, True)

    def store(roots, t):
        for axis, (full, p, q) in enumerate(roots):
            oracle[f"xy_{axis}"] = full
            oracle[f"p_{axis}"] = p
            oracle[f"q_{axis}"] = q

    profile["transform_peak"] = torch.cuda.max_memory_reserved()
    terms, checks = ce_df_live.ce_df_solve.driven(optical_frame, w, observer=store)
    checks["df"] = optical_frame["df"]
    prediction = ce_live.ce_light_run.amplitudes(diag, inc, terms)
    np.testing.assert_allclose(
        prediction["bands_cm1"], pt["bands"]["bands_cm1"][:2], atol=1e-7, rtol=0
    )
    np.testing.assert_allclose(
        prediction["f"]["bare"],
        pt["bands"]["oscillator_strength"][:2],
        atol=1e-10,
        rtol=0,
    )
    optics = dict(
        frame=frame,
        prediction=prediction,
        checks=checks,
        clamped=clamp["bands"],
        ion=ion,
        through_ground_s=ground_s,
        through_transform_s=transform_s,
        through_optics_s=perf_counter() - t,
    )
    load.append(os.getloadavg()[0])
    vibration = mode(frames, overlaps, optics, terms)
    thermal = prediction["thermal"]
    position = ce_live.ce_light_run.score("film", prediction, db)
    film = ce_live.ce_transmit_run.score(thermal, vibration, db)
    temp = ce_live.ce_thermal.predict(thermal, vibration)
    ceramic = ce_live.ce_thermal.evaluate(temp, ce_live.ce_temperature.read(db))
    elapsed = perf_counter() - t
    cost = sum(os.times()[:4]) - cpu
    load.append(os.getloadavg()[0])
    peak = [
        resource.getrusage(k).ru_maxrss
        for k in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)
    ]
    if (
        sum(peak) >= 62 * 2**20
        or max(
            profile["factor_peak"],
            profile["transform_peak"],
            checks["peak_reserved_bytes"],
        )
        >= 34 * 2**30
    ):
        raise MemoryError("joint host or GPU high-water mark")
    if src != ce_live.source() or extra != source() or before != ce_structure.sha(db):
        raise RuntimeError("changed source or database")
    ref = ce_outer.HERE / "ce_joint_light_film.json"
    old = json.loads(ref.read_bytes())
    errors = {
        k: float(np.max(abs(arr - np.asarray(old[k]))))
        for k, arr in (("increment", inc), ("diagonal", diag), ("tensors", terms))
    }
    result = dict(
        source=src,
        resident_source=extra,
        shared_center=True,
        reference_error=errors,
        control_sha256=ce_structure.sha(ref),
        database_sha256=before,
        wall_s=elapsed,
        cpu_s=cost,
        load=load,
        through_gas_s=gas.result(),
        through_probes_s=[probe_s],
        peak_KiB=peak,
        profile=profile,
        optics=optics,
        mode=vibration,
        position=position,
        transport_sha256=ce_structure.sha(folder / "transport.npz"),
        film=film,
        thermal=temp,
        ceramic=ceramic,
    )
    print("complete", elapsed, errors, peak, flush=True)
    # Optional independent PySCF replay is separate from spectrum production.
    with (folder / "oracle.npz").open("xb") as fp:
        np.savez(fp, o=o, v=v, w=w, terms=terms, gaps=optical_frame["gaps"], **oracle)
    result["oracle_sha256"] = ce_structure.sha(folder / "oracle.npz")
    return result


if __name__ == "__main__":
    if sys.argv[4:] != ["--resident"]:
        raise SystemExit("DB NEW_FOLDER OUT --resident")
    ce_structure.dump(sys.argv[3], run(Path(sys.argv[1]), Path(sys.argv[2])))
