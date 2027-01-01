"""Two-sided CeO16 TDHF dipoles in the fixed center Kramers gauge.

Recompute the free and reference hosts, including the exterior dipoles.
Validate against the bare displacement frames before contracting any E1
derivatives. Serial Cartesian sectors limit memory, the full DF residual
checks are parallel. All 14 physical frequencies move with the geometry.
"""

import json
import os
import resource
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from docs.branch_physics import (
    ce_joint_light,
    ce_joint_light_frame,
    ce_joint_light_run,
    ce_light,
    ce_light_run,
    ce_modes,
    ce_mutual,
    ce_outer,
    ce_shells,
    ce_structure,
    ce_survey,
    ce_transmit_mode,
    ce_transmit_sample,
)

HERE = ce_outer.HERE
FILM = HERE / "ce_joint_light_film.json"
MODES = HERE / "ce_transmit_modes.json"


def source():
    s = ce_joint_light_run.identity()
    sha = dict(s["frame"]["sha256"])
    sha.update(s["sha256"], **ce_transmit_sample.source()["sha256"])
    for f in [__file__, ce_transmit_mode.__file__, FILM, MODES]:
        p = Path(f).resolve()
        sha[str(p.relative_to(ce_outer.ROOT))] = ce_structure.sha(p)
    return dict(s["frame"], sha256=sha)


def _driven(data, w):
    lines = [ce_light.Sector(data["labels"], data["gaps"], k) for k in range(4)]
    ids = ce_light.axes(lines, data["dipole"])
    n = max(len(line.gap) for line in lines)
    estimate = (
        sum(x.nbytes for x in data.values())
        + 8 * 12 * (n + len(data["fo"])) ** 2
        + 6 * 2**30
    )
    if estimate > 28 * 2**30:
        raise MemoryError(estimate)

    def gram(line):
        t = line.columns(data["ov"])
        return t.T @ t

    def solve(axis):
        line = lines[ids[axis]]
        plus, minus = ce_light.blocks(line, lines, direct, data["oo"], data["vv"])
        im = ce_light.inverse(minus)
        del minus
        z, m, p, external, report = ce_joint_light.solve(
            plus,
            im,
            line.columns(data["fo"]),
            line.columns(data["dipole"])[axis],
            np.tile(ce_modes._AXES[axis], len(data["fo"]) // 3),
            data["hessian"],
            w,
            ce_light.inverse_mass(float(data["cell"])),
        )
        full = np.zeros((2, len(w), *data["gaps"].shape))
        full.reshape(2, len(w), -1)[:, :, line.indices] = z, m
        return full, p, external, report

    def validate(i):
        k, axis = divmod(i, 3)
        full, p, external, _ = roots[axis]
        return ce_light.check(data, axis, w[k], *full[:, k], p[k], external[k])

    with ThreadPoolExecutor(4) as pool:
        direct = list(pool.map(gram, lines))
        roots = [solve(a) for a in range(3)]
        direct.clear()
        terms, checks = zip(*pool.map(validate, range(3 * len(w))), strict=True)
    return np.array(terms).reshape(len(w), 3, 5, 12, 12).transpose(0, 2, 1, 3, 4), dict(
        estimated_bytes=estimate,
        axes=ids,
        omega_Ha=w.tolist(),
        krylov=[r[3] for r in roots],
        checks=checks,
    )


def packed(a):
    return dict(real=a.real.tolist(), imag=a.imag.tolist())


def point(i, folder):
    from pyscf import gto

    src = source()
    if (
        i not in (1, 2)
        or len(src["affinity"]) != 4
        or set(src["threads"].values()) != {"1"}
    ):
        raise ValueError("require inner stencil, four CPUs and one thread per kernel")
    start, cpu, load = perf_counter(), sum(os.times()[:4]), [os.getloadavg()[0]]
    center = json.loads(FILM.read_bytes())
    atom, ion = ce_outer.restore(folder)
    shape, meta = ce_outer.structure("film")
    shape = ce_transmit_sample.ce_ct_vib._shift(shape, ce_transmit_sample.Q[i])
    r, m, y = ce_transmit_mode._read(folder, 16, i)
    r0, m0, y0 = ce_transmit_mode._read(folder, 16, 0)
    for row, snap in [(r, y), (r0, y0)]:
        if not (
            row["geometry"] == meta
            and row["source"]["sha256"] == ce_transmit_sample.source()["sha256"]
            and row["radial_sha"]
            == center["frame"]["radial_sha"]
            == ce_structure.sha(folder / "radial.npz")
            and row["ion_reference"] == ion["reference"] == center["frame"]["reference"]
            and np.array_equal(snap["diag"], atom[2])
            and np.array_equal(snap["diag"], center["diagonal"])
        ):
            raise ValueError("reference drift")
    np.testing.assert_allclose(y0["matrix"], center["increment"], rtol=0, atol=1e-10)
    gas, ghost, clamp, host, ground = ce_mutual.solve(
        shape,
        "cc-pvdz",
        ce_transmit_sample.BASIS,
        ce_outer.AUX,
        workers=4,
    )
    if not (
        ground["free"]["retained_gradient_Ha"] < 1e-10
        and all(
            abs(ground[k]["energy_Ha"] - r["ground"][k]["energy_Ha"]) < 1e-9
            for k in ("ghost", "free", "gas", "clamped")
        )
        and all(
            ground[k] == r["ground"][k]
            for k in ("geometry_sha256", "basis_sha256", "nao", "naux", "dipoles")
        )
    ):
        raise ArithmeticError("unmatched SCF")
    row, frame = ce_shells.optical(gas, host, ghost, atom)
    inc = np.asarray(row["matrix_Ha"])
    np.testing.assert_allclose(inc, y["matrix"], rtol=0, atol=1e-10)
    np.testing.assert_allclose(frame["host"], y["c"], rtol=0, atol=1e-8)
    print(i, "frame", perf_counter() - start, flush=True)
    data, audit, err = ce_joint_light_frame.transform(host, frame["host"], shape, 4)
    np.testing.assert_allclose(data["bare"], y["mu"], rtol=0, atol=1e-10)
    del host, gas, ghost, clamp
    load.append(os.getloadavg()[0])
    through = perf_counter() - start
    print(i, "transformed", through, flush=True)
    w = ce_light_run.frequencies(atom[2], inc, True)
    terms, checks = _driven(data, w)
    del data
    prediction = ce_light_run.amplitudes(atom[2], inc, terms)
    u = np.linalg.eigh(np.diag(atom[2]) + ce_survey._lift(center["increment"]))[1]
    ev, v = np.linalg.eigh(np.diag(atom[2]) + ce_survey._lift(inc))
    if np.max(abs(ev[::2] - ev[1::2])) >= 1e-11:
        raise ArithmeticError("lost doublet")
    overlap = y0["c"].T @ gto.intor_cross("int1e_ovlp", m0, m) @ frame["host"]
    v, cos2 = ce_transmit_mode.align(u, v, ce_survey._spin_map(overlap))
    amplitudes = ce_transmit_mode._operators(v, terms)
    for label, a in amplitudes.items():
        np.testing.assert_allclose(
            w[1:].reshape(7, 2) * np.sum(abs(a) ** 2, axis=-1) / 3,
            prediction["thermal"]["models"][label]["f"],
            rtol=0,
            atol=1e-11,
        )
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    wall = perf_counter() - start
    print(i, "solved", wall, peak / 2**20, flush=True)
    if src != source() or peak >= 28 * 2**20:
        raise RuntimeError("changed source or resource guard")
    return dict(
        source=src,
        index=i,
        q_bohr=r["q_bohr"],
        frames=[r0["frame_sha256"], r["frame_sha256"]],
        radial_sha=r["radial_sha"],
        ground=ground,
        audit=audit,
        bath_error_Ha=err,
        cos2=cos2,
        response=checks,
        amplitudes={k: packed(a) for k, a in amplitudes.items()},
        through_transform_s=through,
        wall_s=wall,
        peak_KiB=peak,
        load=load + [os.getloadavg()[0]],
        cpu_s=sum(os.times()[:4]) - cpu,
    )


if __name__ == "__main__":
    ce_structure.dump(sys.argv[3], point(int(sys.argv[1]), Path(sys.argv[2])))
