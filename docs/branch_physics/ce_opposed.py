"""Screen the second radial coordinate at the moving transition frequencies.

The initial and final partners are transported as *subspaces*, in the
same q=0 gauge as the breathing probes. No experimental energies enter.
"""

import hashlib
import json
import os
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from docs.branch_physics import (
    ce_dvertex_point as dv,
)
from docs.branch_physics import (
    ce_mforce_sample as ms,
)
from docs.branch_physics import (
    ce_structure,
    ce_survey,
    ce_transmit_mode,
)


def source():
    src = dv.source()
    for path in [Path(__file__), Path(ms.__file__)]:
        src["sha256"][str(path.resolve().relative_to(dv.ce_outer.ROOT))] = (
            ce_structure.sha(path)
        )
    return src


def point(i, gas, probes):
    from pyscf import gto

    src = source()
    if (
        i not in (0, 1)
        or len(src["affinity"]) != 4
        or set(src["threads"].values()) != {"1"}
    ):
        raise ValueError("use the inner opposed pair and four single-threaded cores")
    t, cpu, load = perf_counter(), os.times(), [os.getloadavg()[0]]
    shape, meta = dv.ce_outer.structure("film")
    atom, ion = dv.ce_outer.restore(gas)
    opt = json.loads(dv.FILM.read_bytes())
    r0, m0, y0 = ce_transmit_mode._read(gas, 16, 0)
    path = probes / f"probe{i}.npz"
    r = json.loads(path.with_suffix(".json").read_bytes())
    expected = json.loads(json.dumps(ms.source()))
    expected["affinity"] = r["source"]["affinity"]
    if not (
        len(expected["affinity"]) == 2
        and r["source"] == expected
        and r0["source"]["sha256"] == ms.radial.source()["sha256"]
        and r["geometry"] == r0["geometry"] == meta == opt["frame"]["structure"]
        and r["cluster"] == 16
        and r["peak_KiB"] < 9.5 * 2**20
        and r["radial_sha"]
        == r0["radial_sha"]
        == opt["frame"]["radial_sha"]
        == ce_structure.sha(gas / "radial.npz")
        and r["ion_reference"]
        == r0["ion_reference"]
        == ion["reference"]
        == opt["frame"]["reference"]
        and r["frame_sha256"] == ce_structure.sha(path)
        and (r["q_bohr"], r["s_bohr"]) == ms.STEPS[i]
    ):
        raise ValueError("wrong radial, coordinate or parent identity")
    with np.load(path) as f:
        y = dict(f)
    diag = atom[2]
    for a in [y["diag"], y0["diag"], opt["diagonal"]]:
        np.testing.assert_array_equal(a, diag)
    np.testing.assert_allclose(y0["matrix"], opt["increment"], rtol=0, atol=1e-10)
    shape = ms.shift(shape, *ms.STEPS[i])
    empty, ghost, clamp, host, ground = dv.ce_mutual.solve(
        shape, "cc-pvdz", ms.radial.BASIS, dv.ce_outer.AUX, workers=4
    )
    if not (
        hashlib.sha256(host.mol.atom_coords().tobytes()).hexdigest()
        == r["basis_coords_sha256"]
        and all(
            ground[k] == r["ground"][k]
            for k in ("geometry_sha256", "basis_sha256", "nao", "naux", "dipoles")
        )
        and all(
            abs(ground[k]["energy_Ha"] - r["ground"][k]["energy_Ha"]) < 1e-9
            for k in ("gas", "ghost", "clamped", "free")
        )
        and ground["free"]["retained_gradient_Ha"] < 1e-10
    ):
        raise ArithmeticError("unmatched stationary host")
    row, frame = dv.ce_shells.optical(empty, host, ghost, atom)
    inc = np.array(row["matrix_Ha"])
    np.testing.assert_allclose(inc, y["matrix"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(frame["host"], y["c"], atol=1e-8, rtol=0)
    cross = y0["c"].T @ gto.intor_cross("int1e_ovlp", m0, host.mol) @ frame["host"]
    data, audit, err = dv.ce_joint_light_frame.transform(host, frame["host"], shape, 4)
    np.testing.assert_allclose(data["bare"], y["mu"], atol=1e-10, rtol=0)
    del host, ghost, empty, clamp
    through = perf_counter() - t
    print(i, "transformed", through, flush=True)
    load.append(os.getloadavg()[0])
    w = dv.ce_light_run.frequencies(diag, inc, True)
    terms, checks = dv._driven(data, w)
    del data
    prediction = dv.ce_light_run.amplitudes(diag, inc, terms)
    u = np.linalg.eigh(np.diag(diag) + ce_survey._lift(opt["increment"]))[1]
    e, v = np.linalg.eigh(np.diag(diag) + ce_survey._lift(inc))
    if np.max(abs(e[::2] - e[1::2])) >= 1e-11:
        raise ArithmeticError("split Kramers pair")
    v, cos2 = ce_transmit_mode.align(u, v, ce_survey._spin_map(cross))
    a = ce_transmit_mode._operators(v, terms)
    for label, b in a.items():
        np.testing.assert_allclose(
            w[1:].reshape(7, 2) * np.sum(abs(b) ** 2, axis=-1) / 3,
            prediction["thermal"]["models"][label]["f"],
            rtol=0,
            atol=1e-11,
        )
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    end = perf_counter() - t
    if src != source() or peak >= 28 * 2**20:
        raise ArithmeticError("changed source or peak >28 GiB")
    print(i, "solved", end, peak / 2**20, flush=True)
    return dict(
        source=src,
        index=i,
        s_bohr=r["s_bohr"],
        frames=[r0["frame_sha256"], r["frame_sha256"]],
        radial_sha=r["radial_sha"],
        ground=ground,
        audit=audit,
        bath_error_Ha=err,
        cos2=cos2,
        response=checks,
        amplitudes={k: dv.packed(b) for k, b in a.items()},
        through_transform_s=through,
        wall_s=end,
        peak_KiB=peak,
        load=load + [os.getloadavg()[0]],
        cpu_s=sum(os.times()[:4]) - sum(cpu[:4]),
    )


if __name__ == "__main__":
    ce_structure.dump(
        sys.argv[4], point(int(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
    )
