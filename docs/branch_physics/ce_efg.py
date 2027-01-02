"""Fresh CeO16 displacement response at the nominal EFG composition."""

from __future__ import annotations

import hashlib
import json
import os
import resource
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from atomx.constants import HARTREE_CM1
from docs.branch_physics import (
    ce_mforce_sample as probe,
)
from docs.branch_physics import (
    ce_mutual,
    ce_outer,
    ce_shells,
    ce_structure,
    ce_survey,
)

HERE = ce_outer.HERE
H = probe.H
GRID = (
    (0.0, 0.0),
    (-H, 0.0),
    (H, 0.0),
    (0.0, -H),
    (0.0, H),
    (-H, -H),
    (H, H),
    (-H, H),
    (H, -H),
)
GRID += tuple((2 * q, 2 * s) for q, s in GRID[1:])
ARCHIVE = HERE / "ce_efg_response.json"


def record():
    return json.loads((HERE / "ce_joint_light_paterek.json").read_bytes())


def producer():
    source = probe.source()
    source["producer_sha256"] = ce_structure.sha(Path(__file__))
    return source


def point(i, folder, out):
    src = producer()
    if not (
        len(src["affinity"]) == 2
        and set(src["threads"].values()) == {"1"}
        and 0 <= i < len(GRID)
    ):
        raise ValueError("require two cores with single-threaded kernels")
    # Refuse duplicate submissions before allocating the three-centre tensors.
    if (out / f"{i}.json").exists() or (out / f"{i}.npz").exists():
        raise FileExistsError("already computed")
    (out / f"{i}.started").touch(exist_ok=False)
    t, cpu, load = perf_counter(), process_time(), [os.getloadavg()[0]]
    ref = record()
    atom, ion = ce_outer.restore(folder)
    base, geometry = ce_outer.structure("paterek")
    snap = ref["frame"]
    if not (
        snap["structure"] == geometry
        and snap["reference"] == ion["reference"]
        and snap["radial_sha"] == ce_structure.sha(folder / "radial.npz")
        and ref["diagonal"] == atom[2].tolist()
    ):
        raise ValueError("unmatched geometry or radial atom")
    q, s = GRID[i]
    shape = probe.shift(base, q, s)
    gas, ghost, _, host, ground = ce_mutual.solve(
        shape, "cc-pvdz", probe.radial.BASIS, ce_outer.AUX, workers=2
    )
    load.append(os.getloadavg()[0])
    free = ground["free"]
    if not (
        free["retained_gradient_Ha"] < 1e-10
        and free["dipole_residual"] < 1e-10
        and free["clamped"] == 0
        and abs(free["electrons"] - 186) < 1e-9
        and ground["ghost"]["gradient_Ha"] < 1e-10
        and ground["gas"]["gradient_Ha"] < 1e-10
        and ground["basis_sha256"] == snap["ground"]["basis_sha256"]
        and (host.mol.nelectron, ground["nao"], ground["naux"], ground["dipoles"])
        == (186, 541, 2774, 152)
        and abs(host.e_tot - free["energy_Ha"]) < 1e-9
    ):
        raise ArithmeticError("unconverged or changed SCF")
    row, frame = ce_shells.optical(gas, host, ghost, atom)
    m = host.mol
    c = frame["host"]
    mu = -m.intor_symmetric("int1e_r", comp=3)
    local = (probe.ce_modes._AXES @ mu.reshape(3, -1)).reshape(mu.shape)
    inc = np.asarray(row["matrix_Ha"])
    levels = np.linalg.eigvalsh(np.diag(atom[2]) + ce_survey._lift(inc))
    if np.max(abs(levels[::2] - levels[1::2])) >= 1e-11:
        raise ArithmeticError("unpaired Kramers levels")
    path = out / f"{i}.npz"
    with path.open("xb") as f:
        np.savez(f, c=c, dipole=c.T @ local @ c, matrix=inc)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if peak >= 10 * 2**20 or src != producer():
        raise RuntimeError("source changed or exceeded 10 GiB")
    result = dict(
        source=src,
        geometry=geometry,
        ion_reference=ion["reference"],
        radial_sha=snap["radial_sha"],
        q_bohr=q,
        s_bohr=s,
        ground=ground,
        attachment_Ha=levels[:18:2].tolist(),
        basis_coords_sha256=hashlib.sha256(m.atom_coords().tobytes()).hexdigest(),
        frame_sha256=ce_structure.sha(path),
        peak_KiB=peak,
        wall_s=perf_counter() - t,
        cpu_s=process_time() - cpu,
        load=load + [os.getloadavg()[0]],
    )
    ce_structure.dump(path.with_suffix(".json"), result)
    print("done", i, result["wall_s"], peak / 2**20, flush=True)


def molecule(key, coords):
    from docs.branch_physics import ce_aimp

    shape, _ = ce_outer.structure(key)
    shape = probe.shift(shape, *coords)
    m = ce_mutual._molecule(
        shape, ce_aimp.centers(shape, 8), probe.radial.BASIS, "cc-pvdz", False
    )
    return shape, m


def swaps(m, shape, c, *, check=False):
    """Neutral nearest Y/Al pair in the full unreduced AO basis, at fixed host."""
    from docs.branch_physics import ce_ground, ce_strain

    labels = ce_strain.cations(shape, None)
    xyz = shape[4][8:]

    def projected(names, ids):
        ions = ce_ground._ions([names[j] for j in ids], xyz[list(ids)], False)
        # The ECP-only difference cancels the common Ce ECP.
        matrix = (m + ions).intor(
            "ECPscalar", hermi=1, shls_slice=(0, m.nbas, 0, m.nbas)
        )
        return c.T @ matrix @ c

    result = {}
    for k, j in (("antisite_a", 10), ("antisite_b", 12)):
        names = ce_strain.cations(shape, j)
        ids = (2, j)
        delta = projected(names, ids) - projected(labels, ids)
        if check:
            all_sites = tuple(range(14))
            full = projected(names, all_sites) - projected(labels, all_sites)
            np.testing.assert_allclose(delta, full, rtol=0, atol=1e-11)
        result[k] = delta.tolist()
    return result


def collect(folder, radial, extra):
    """Reduce AO frames once. Keep real 12x12 matrices for public replay."""
    from pyscf import gto

    from docs.branch_physics import ce_mforce as mf
    from docs.branch_physics import ce_transmit_mode as tm

    expected = json.loads(json.dumps(producer()))
    expected.pop("producer_sha256")
    headers = set()
    old = json.loads((HERE / "ce_mforce.json").read_bytes())
    result = {}
    for case in ("film", "paterek"):
        frames = []
        for i, coords in enumerate(GRID):
            dt = {}
            if case == "film":
                j = next(
                    j
                    for j, r in enumerate(old["rows"])
                    if (r["q_bohr"], r["s_bohr"]) == coords
                )
                row, m, arrays = (
                    tm._read(radial, 16, j) if j < 5 else mf._extra(extra, j - 5)
                )
                if row["frame_sha256"] != old["rows"][j]["frame_sha256"]:
                    raise ValueError("changed film displacement frame")
                arrays["dipole"] = arrays["mu"]
                row = dict(old["rows"][j])
            else:
                path = folder / f"{i}.npz"
                row = json.loads(path.with_suffix(".json").read_bytes())
                _, m = molecule(case, coords)
                if ce_structure.sha(path) != row["frame_sha256"]:
                    raise ValueError("changed EFG displacement frame")
                with np.load(path, allow_pickle=False) as f:
                    arrays = dict(f)
                src = row.pop("source")
                row["affinity"] = src["affinity"]
                headers.add(src.pop("producer_sha256"))
                if src != dict(expected, affinity=row["affinity"]):
                    raise ValueError("changed EFG source")
                if i < 5:
                    dt["defect"] = json.loads((folder / f"swap{i}.json").read_bytes())
            if (
                row["basis_coords_sha256"]
                != hashlib.sha256(m.atom_coords().tobytes()).hexdigest()
            ):
                raise ValueError("mixed nuclear coordinates")
            if not i:
                m0, c0 = m, arrays["c"]
            c = arrays["c"]
            np.testing.assert_allclose(
                c.T @ m.intor_symmetric("int1e_ovlp") @ c, np.eye(12), rtol=0, atol=1e-9
            )
            cross = c0.T @ gto.intor_cross("int1e_ovlp", m0, m) @ c
            frames.append(
                dict(
                    point=row
                    if case == "paterek"
                    else dict(frame_sha256=row["frame_sha256"]),
                    overlap=cross.tolist(),
                    matrix=arrays["matrix"].tolist(),
                    dipole=arrays["dipole"].tolist(),
                    **dt,
                )
            )
        result[case] = frames
    if len(headers) != 1:
        raise ValueError("mixed producer tags")
    result["scf_driver_tag"] = headers.pop()
    return result


def quantities(case, frames):
    """Keep the full polar connection and the two time directions."""
    from docs.branch_physics import (
        ce_mforce as mf,
    )
    from docs.branch_physics import (
        ce_modes2 as modes,
    )
    from docs.branch_physics import (
        ce_transmit_mode as tm,
    )

    sample = modes.d.read("joint_light_" + case)
    snap = sample["frame"]
    tensor = np.asarray(sample["tensors"])
    diag = np.asarray(sample["diagonal"])
    _, u = np.linalg.eigh(np.diag(diag) + ce_survey._lift(sample["increment"]))
    old = modes.d.read("mforce")
    rows = []
    amplitudes = {}
    cos = []
    for i, f in enumerate(frames):
        row = f["point"]
        if case == "film":
            row = next(
                r for r in old["rows"] if r["frame_sha256"] == row["frame_sha256"]
            )
        gr = row["ground"]
        coords = GRID[i]
        if not (
            (row["q_bohr"], row["s_bohr"]) == coords
            and row["geometry"] == snap["structure"]
            and row["radial_sha"] == snap["radial_sha"]
            and row["ion_reference"] == snap["reference"]
            and gr["basis_sha256"] == snap["ground"]["basis_sha256"]
            and (gr["nao"], gr["naux"], gr["dipoles"]) == (541, 2774, 152)
            and gr["free"]["retained_gradient_Ha"] < 1e-10
            and gr["free"]["dipole_residual"] < 1e-10
            and gr["ghost"]["gradient_Ha"] < 1e-10
            and gr["gas"]["gradient_Ha"] < 1e-10
            and abs(gr["free"]["electrons"] - 186) < 1e-9
            and gr["free"]["clamped"] == 0
            and len(row["affinity"]) == 2
            and row["peak_KiB"] < 10 * 2**20
        ):
            raise ValueError("mismatched electronic endpoint")
        dip = np.asarray(f["dipole"])
        if not i:
            np.testing.assert_allclose(f["overlap"], np.eye(12), atol=1e-9, rtol=0)
            np.testing.assert_allclose(dip, tensor[0, 0], atol=1e-10, rtol=0)
            np.testing.assert_allclose(
                f["matrix"], sample["increment"], atol=1e-10, rtol=0
            )
            if gr["geometry_sha256"] != snap["ground"]["geometry_sha256"] or any(
                abs(gr[tag]["energy_Ha"] - snap["ground"][tag]["energy_Ha"]) >= 1e-8
                for tag in ("gas", "ghost", "free")
            ):
                raise ValueError("changed center")
        levels, v = np.linalg.eigh(np.diag(diag) + ce_survey._lift(f["matrix"]))
        np.testing.assert_allclose(
            levels[:18:2], row["attachment_Ha"], atol=1e-10, rtol=0
        )
        np.testing.assert_allclose(levels[::2], levels[1::2], atol=1e-11, rtol=0)
        aligned, weights = tm.align(u, v, ce_survey._spin_map(np.asarray(f["overlap"])))
        cos.extend(weights)
        # Freeze the induced matrix at each of this sample's 14 center
        # frequencies in its moving orbital basis. Update bare dipoles exactly.
        terms = tensor.copy()
        terms[:, 0] = dip
        amplitudes[coords] = tm._operators(aligned, terms)
        rows.append(row)

    deriv = {}
    for model in ("bare", "dynamic"):
        deriv[model] = mf._derivative({k: v[model] for k, v in amplitudes.items()}, H)
        np.testing.assert_allclose(
            amplitudes[0, 0][model], tm._operators(u, tensor)[model], atol=1e-9, rtol=0
        )
    coarse = {
        name: mf._derivative({k: v[source] for k, v in amplitudes.items()}, 2 * H)
        for name, source in (("bare", "bare"), ("screened", "dynamic"))
    }
    if case == "film":
        _, _, expected, _ = modes.frames()
        np.testing.assert_allclose(deriv["bare"], expected["bare"], rtol=0, atol=1e-8)
        deriv["complete"] = expected["dynamic"]
    deriv["screened"] = deriv.pop("dynamic")
    return sample, rows, amplitudes[0, 0]["dynamic"], deriv, min(cos), coarse


def axial(rows, h=H):
    """Measure both electronic derivatives and the two diagonal force constants."""
    if h not in (H, 2 * H) or [(r["q_bohr"], r["s_bohr"]) for r in rows] != [
        (q * (h / H), s * (h / H)) for q, s in GRID[:5]
    ]:
        raise ValueError("missing or misordered axial points")
    e = np.array([r["attachment_Ha"] for r in rows])
    zero = np.array([r["ground"]["free"]["energy_Ha"] for r in rows])
    if not (e.shape == (5, 9) and np.isfinite(e).all() and np.isfinite(zero).all()):
        raise ValueError("incomplete energy set")
    gap = (e - e[:, 0:1]) * HARTREE_CM1
    pot = (zero - zero[0]) + (e[:, 0] - e[0, 0])
    return dict(
        slopes_cm1_bohr=((gap[2::2] - gap[1::2]) / (2 * h)).tolist(),
        gradient_Ha_bohr=((pot[2::2] - pot[1::2]) / (2 * h)).tolist(),
        diagonal_cm1_bohr2=((pot[1::2] + pot[2::2]) * HARTREE_CM1 / h**2).tolist(),
    )


def square(rows, h=H):
    """Validate the full local Hessian against the axial and rotated cuts."""
    from docs.branch_physics import ce_mforce

    if [(r["q_bohr"], r["s_bohr"]) for r in rows] != [
        (q * (h / H), s * (h / H)) for q, s in GRID[:9]
    ]:
        raise ValueError("missing or misordered corners")
    raw = axial(rows[:5], h)
    full = ce_mforce.stencil(rows, h)
    for k in ("gradient_Ha_bohr", "slopes_cm1_bohr"):
        np.testing.assert_allclose(raw[k], full[k], rtol=0, atol=1e-7)
    k = np.asarray(full["hessian_cm1_bohr2"])
    np.testing.assert_allclose(raw["diagonal_cm1_bohr2"], np.diag(k), atol=5e-5, rtol=0)
    # Average the two parallel central cuts at transverse offsets ±h.
    energy = np.array([r["attachment_Ha"] for r in rows[5:]])
    shift = (energy - energy[:, :1]) * HARTREE_CM1
    corners = np.array([[-1, 1, -1, 1], [-1, 1, 1, -1]]) @ shift / (4 * h)
    return dict(
        raw,
        step_bohr=h,
        mixed_cm1_bohr2=float(k[0, 1]),
        gap_mixed_cm1_bohr2=full["gap_hessian_cm1_bohr2"][0][1],
        off_axis_minus_axial_cm1_bohr=(corners - raw["slopes_cm1_bohr"]).tolist(),
    )


def bath(raw, sample, mixed):
    """Separate the local modes and the remaining 431-mode spectral density."""
    from docs.branch_physics import ce_modes2 as modes

    k = np.diag(raw["diagonal_cm1_bohr2"])
    k[0, 1] = k[1, 0] = mixed
    mass = float(probe.radial.ce_ct_vib._mass())
    a = dict(
        slopes_cm1_bohr=raw["slopes_cm1_bohr"],
        hessian_cm1_bohr2=k.tolist(),
        gap_hessian_cm1_bohr2=np.zeros((2, 2, 9)),
    )
    s = modes.ce_mforce.surface(a, mass, 0.0)
    g = modes.ce_pair.gram(a, mass, "transfer")
    local = -0.5 * s["g"] @ s["minima"].T
    residual = modes.ce_pair.endpoints(sample, g - local)
    p = dict(
        mass=mass,
        raw=a,
        w=s["omega"][0],
        rotation=s["axes"][0],
        residual_factor=np.array(residual["factors"]),
        local_gram_cm1=local,
        minima=s["minima"] @ s["axes"][0],
    )
    return p, modes.ce_pair.endpoints(sample, g)


def score(peaks, reference):
    diff = np.subtract(peaks, reference)
    relative = diff / np.array(reference)
    return dict(
        peaks_cm1=list(peaks),
        relative=relative.tolist(),
        spacing_error_cm1=float(diff[1] - diff[0]),
        both=bool(np.max(abs(relative)) <= 0.01),
    )


def spectrum(sample, mu, raw, derivatives, mixed, observed):
    from docs.branch_physics import ce_modes2 as modes

    p, endpoint = bath(raw, sample, mixed)
    state = (sample, endpoint, mu)
    scores = {}
    for key, deriv in derivatives.items():
        peaks = [
            modes.d.peaks(modes.solve(p, state, deriv, 295, cuts)[0], size)
            for cuts, size in zip(modes.CUTS, (64, 128), strict=True)
        ]
        np.testing.assert_allclose(*peaks, atol=1e-3, rtol=0)
        scores[key] = score(peaks[1], observed)
    return dict(
        omega_cm1=p["w"].tolist(),
        scores=scores,
        local_cm1=np.diag(p["local_gram_cm1"])[7:].tolist(),
    )


def thermal_check(sample, mu, raw, b, mixed):
    from docs.branch_physics import ce_modes2 as modes

    p, state = bath(raw, sample, mixed)
    frame = (sample, state, mu)
    y = {}
    for key in sorted(b.keys() - {"bare"}):
        r = modes.thermal_response(p, frame, b[key], modes.CUTS[-1])
        q = modes.thermal_response(p, frame, b[key], modes.CUTS[0])
        total = np.asarray(r["absorption_cm_1"]["count"]["total"])
        np.testing.assert_allclose(
            total, q["absorption_cm_1"]["count"]["total"], rtol=1e-9, atol=0
        )
        if key == "complete":
            archive = modes.d.read("modes2")["prediction"]["dynamic"]
            np.testing.assert_allclose(
                total, archive["absorption_cm_1"]["count"]["total"], rtol=1e-8, atol=0
            )
        y[key] = dict(
            total_cm_1=total.tolist(),
            ratio=(total[:, 0] / total[:, 1]).tolist(),
            oscillator=r["oscillator"],
        )
    return y


def split_ions(data):
    """Static neutral pair swaps. Diagonalize before testing the sign of each shift."""
    from docs.branch_physics import ce_light_run
    from docs.branch_physics import ce_transmit_mode as tm

    sample = record()
    diag = np.asarray(sample["diagonal"])
    base = np.asarray(sample["increment"])
    tensor = np.asarray(sample["tensors"])
    case = data["swaps"]
    if set(case) != {"antisite_a", "antisite_b"}:
        raise ValueError("incomplete Y/Al swaps")
    e0, u0 = np.linalg.eigh(np.diag(diag) + ce_survey._lift(base))
    result = {}
    for name, change in case.items():
        v = ce_survey._lift(change)
        e, u = np.linalg.eigh(np.diag(diag) + ce_survey._lift(base) + v)
        np.testing.assert_allclose(e[::2], e[1::2], atol=1e-11, rtol=0)
        weight = np.sum(abs(u[14:]) ** 2, axis=0)
        if not (weight[:14].max() < 0.5 and weight[14:].min() > 0.5):
            raise ArithmeticError("different 4f or 5d root")
        center = ce_light_run.amplitudes(diag, base + change, tensor)
        a = tm._operators(u, tensor)["dynamic"]
        gaps = e[None, 14:18:2] - e[:14:2, None]
        np.testing.assert_allclose(
            gaps * np.sum(abs(a) ** 2, axis=2) / 3,
            center["thermal"]["models"]["dynamic"]["f"],
            atol=1e-11,
            rtol=0,
        )
        bands = (e[14:18:2] - e[0]) * HARTREE_CM1
        np.testing.assert_allclose(bands, center["bands_cm1"], atol=1e-7, rtol=0)
        projection = np.diag(u0.conj().T @ v @ u0).real.reshape(12, 2)
        np.testing.assert_allclose(
            projection[:, 0], projection[:, 1], rtol=0, atol=1e-11
        )
        linear = (projection[7:9, 0] - projection[0, 0]) * HARTREE_CM1
        result[name] = dict(
            vertical_cm1=bands.tolist(),
            linear_change_cm1=linear.tolist(),
            change_cm1=(bands - (e0[14:18:2] - e0[0]) * HARTREE_CM1).tolist(),
            oscillator_f=center["f"]["dynamic"],
            min_d_weight=float(weight[14:].min()),
        )
    return result


def defect(folder, i):
    """Evaluate each difference in the pristine moving active space."""
    if i not in range(5):
        raise ValueError("expected an axial frame")
    start, cpu, load = perf_counter(), process_time(), os.getloadavg()[0]
    shape, m = molecule("paterek", GRID[i])
    path = folder / f"{i}.npz"
    row = json.loads(path.with_suffix(".json").read_bytes())
    if (
        row["frame_sha256"] != ce_structure.sha(path)
        or hashlib.sha256(m.atom_coords().tobytes()).hexdigest()
        != row["basis_coords_sha256"]
    ):
        raise ValueError("crossed EFG frames")
    with np.load(path, allow_pickle=False) as f:
        swap = swaps(m, shape, f["c"], check=(i == 0))
    output = dict(
        swaps=swap,
        frame_sha256=row["frame_sha256"],
        wall_s=perf_counter() - start,
        cpu_s=process_time() - cpu,
        load=[load, os.getloadavg()[0]],
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    ce_structure.dump(folder / f"swap{i}.json", output)


def displaced_site(frames, tag):
    """Displace the pristine host and repeat a static swap at each position.

    Only the attached electron sees the changed core. The host density,
    its occupied complement and its optical screening remain pristine.
    """
    from docs.branch_physics import ce_light_run, ce_mforce
    from docs.branch_physics import ce_transmit_mode as tm

    pristine = record()
    diag = np.array(pristine["diagonal"])
    rows = []
    a = {}
    cos = []
    for f in frames:
        point = f["point"]
        delta = np.asarray(f["defect"]["swaps"][tag])
        matrix = np.asarray(f["matrix"]) + delta
        e, v = np.linalg.eigh(np.diag(diag) + ce_survey._lift(matrix))
        np.testing.assert_allclose(e[::2], e[1::2], rtol=0, atol=1e-11)
        if (
            np.min(np.linalg.norm(v[14:, 14:], axis=0) ** 2) < 0.5
            or np.max(np.linalg.norm(v[14:, :14], axis=0) ** 2) >= 0.5
        ):
            raise ArithmeticError("changed defect manifold")
        tensor = np.array(pristine["tensors"])
        tensor[:, 0] = f["dipole"]
        if not rows:
            u = v
            pred = ce_light_run.amplitudes(diag, matrix, tensor)
            center = dict(prediction=pred, frame=pristine["frame"])
        v, w = tm.align(u, v, ce_survey._spin_map(np.array(f["overlap"])))
        cos.extend(w)
        a[point["q_bohr"], point["s_bohr"]] = tm._operators(v, tensor)["dynamic"]
        rows.append(dict(point, attachment_Ha=e[:18:2].tolist()))
    return center, rows, a[0, 0], dict(screened=ce_mforce._derivative(a, H)), min(cos)


def hashes():
    from docs.branch_physics import (
        ce_light_run,
        ce_mforce,
        ce_mforce_check,
        ce_modes2,
        ce_pair,
        ce_strain,
        ce_transmit_mode,
    )

    files = [
        Path(__file__),
        *(
            Path(module.__file__)
            for module in (
                ce_modes2,
                ce_strain,
                ce_light_run,
                ce_mforce,
                ce_mforce_check,
                ce_pair,
                ce_transmit_mode,
                ce_modes2.d,
                ce_modes2.chain,
                ce_modes2.ce_moment,
                ce_modes2.ce_thermal,
            )
        ),
    ]
    files.extend(
        HERE / f"ce_{x}.json"
        for x in (
            "joint_light_film",
            "joint_light_paterek",
            "mforce",
            "modes2",
            "dvertex",
            "force_chain",
            "pair",
            "transmit_modes",
            "cold",
        )
    )
    return ce_modes2.source() | {
        str(p.resolve().relative_to(ce_outer.ROOT)): ce_structure.sha(p) for p in files
    }


def boundary_check(rows):
    """Resolve the earlier long-bond Y local quadrature diagnostic on this EFG."""
    from docs.branch_physics import ce_aimp
    from docs.branch_physics import ce_mforce_check as check

    by_coord = {(r["q_bohr"], r["s_bohr"]): r for r in rows}
    oxygen, yttrium = check.OXYGEN, check.YTTRIUM
    energy = []
    distances = []
    pds = []
    for q in check.Q:
        shape, m = molecule("paterek", (q, -q))
        if (
            hashlib.sha256(m.atom_coords().tobytes()).hexdigest()
            != by_coord[q, -q]["basis_coords_sha256"]
        ):
            raise ValueError("unmatched EFG long-bond coordinates")
        names, pos = ce_mutual.boundary(shape, ce_aimp.centers(shape, 8))
        ions = ce_mutual.ce_ground._ions(names, pos, False)
        mol = m + ions
        sh = m.aoslice_by_atom()[oxygen, 0]
        label = mol.atom_symbol(yttrium)
        if label != "Y1" or mol.atom_symbol(oxygen) != "O1" or mol.bas_angular(sh) != 0:
            raise ValueError("changed O or Y identity")
        d = np.linalg.norm(mol.atom_coord(oxygen) - mol.atom_coord(yttrium))
        a = mol.bas_exp(sh)
        c = mol.bas_ctr_coeff(sh)
        powers = dict(mol._ecp[label][1])[-1]

        # The temporary molecule contains all boundary shells. Restrict
        # its ECP table only for the second matrix element.
        def element(mol, sh=sh):
            return mol.intor("ECPscalar", hermi=1, shls_slice=(sh, sh + 1, sh, sh + 1))[
                0, 0
            ]

        full = element(mol)
        b = mol._ecpbas
        mol._ecpbas = b[(b[:, 0] == yttrium) & (b[:, 1] == -1) & (b[:, 3] == 2)]
        numerical = element(mol)
        analytic = check.gaussian(d, a, c, powers)[0, 0]
        quad = check.local_pair(d, a, c[:, 0], [[], [], powers[2]], 96).sum()
        np.testing.assert_allclose(quad, analytic, rtol=0, atol=1e-13)
        energy.append([full, numerical, analytic, full - numerical + analytic])
        distances.append(float(d))
        values = (a[:, None] + a) * d**2
        pds.append(float(values.ravel()[np.argmin(abs(values - 460))]))
    return dict(
        q_bohr=check.Q.tolist(),
        distance_bohr=distances,
        pD2=pds,
        columns=["full", "numerical", "analytic", "replaced"],
        energy_Ha=np.array(energy).tolist(),
        fourth_difference_cm1=(check.FOURTH @ np.array(energy) * HARTREE_CM1).tolist(),
    )


def fingerprint(data):
    encoded = json.dumps(
        [data[k] for k in ("film", "paterek", "scf_driver_tag")],
        allow_nan=False,
        sort_keys=True,
    )
    return hashlib.sha256(encoded.encode()).hexdigest()


def consistency(rows, sample, mu, b, coarse, refs, raw):
    """Step doubling at fixed geometry, basis, preparation and bath model."""
    other = square(rows[:1] + rows[9:], 2 * H)
    spec = spectrum(sample, mu, other, coarse, other["mixed_cm1_bohr2"], refs)
    v = np.asarray(raw["slopes_cm1_bohr"])
    d = coarse["screened"] - b["screened"]

    def curvature(rec):
        k = np.diag(rec["diagonal_cm1_bohr2"])
        k[0, 1] = k[1, 0] = rec["mixed_cm1_bohr2"]
        return k

    k = curvature(raw)
    # This is the unscaled difference. It must not be interpreted as a
    # fourth derivative when the Y radial quadrature may be discontinuous.
    long = {
        r["q_bohr"]: r["ground"]["free"]["energy_Ha"]
        for r in rows
        if r["q_bohr"] == -r["s_bohr"]
    }
    fd4 = sum(
        c * (long[i * H] - long[0])
        for i, c in zip(range(-2, 3), (1, -4, 6, -4, 1), strict=True)
    )
    return dict(
        hessian_relative_change=float(
            np.linalg.norm(curvature(other) - k) / np.linalg.norm(k)
        ),
        host_long_fourth_difference_cm1=float(fd4 * HARTREE_CM1),
        raw=other,
        **spec,
        gradient_relative_change=float(
            np.linalg.norm(other["slopes_cm1_bohr"] - v) / np.linalg.norm(v)
        ),
        dipole_relative_change=float(np.linalg.norm(d) / np.linalg.norm(b["screened"])),
    )


def summary(data):
    """Replay both nine-point measurements and their step-doubled controls."""
    from docs.branch_physics import ce_modes2 as modes

    if (
        data["sha256"] != hashes()
        or data["source"]["producer_sha256"] != ce_structure.sha(__file__)
        or data["source"]["sha256"] != producer()["sha256"]
    ):
        raise ValueError("changed input record")
    old = modes.d.read("mforce")
    prev = modes.d.read("modes2")["validation"]["dynamic"]
    observed = prev["positions"]
    if data["database_sha256"] != prev["database_sha256"]:
        raise ValueError("changed sample database")
    if fingerprint(data) != data["frame_set_sha256"]:
        raise ValueError("altered reduced frames")
    result = {}
    for key in ("film", "paterek"):
        frames = data[key]
        if len(frames) != 17 or len({f["point"]["frame_sha256"] for f in frames}) != 17:
            raise ValueError("need seventeen distinct electronic frames")
        sample, rows, mu, b, cos, coarse = quantities(key, frames)
        raw = square(rows[:9])
        mixed = raw["mixed_cm1_bohr2"]
        refs = observed[key]["observed_cm1"]
        result[key] = dict(
            scan=observed[key]["scan"],
            observed_cm1=refs,
            raw=raw,
            cos2_min=cos,
            axial=spectrum(sample, mu, raw, b, 0.0, refs),
            independent=spectrum(sample, mu, raw, b, mixed, refs),
            previous=observed[key]["errors"]["count"],
            coarse=consistency(rows, sample, mu, b, coarse, refs, raw),
            derivative_norm={
                tag: np.linalg.norm(x.reshape(2, -1), axis=1).tolist()
                for tag, x in b.items()
            },
        )
        if key == "film":
            np.testing.assert_allclose(
                raw["slopes_cm1_bohr"], old["raw"]["slopes_cm1_bohr"], rtol=0, atol=1e-7
            )
            np.testing.assert_allclose(
                raw["diagonal_cm1_bohr2"],
                np.diag(old["raw"]["hessian_cm1_bohr2"]),
                atol=5e-5,
                rtol=0,
            )
            np.testing.assert_allclose(
                mixed, old["raw"]["hessian_cm1_bohr2"][0][1], atol=1e-7, rtol=0
            )
            thermal = thermal_check(sample, mu, raw, b, mixed)
            replay = result[key]["independent"]["scores"]["complete"]
            np.testing.assert_allclose(
                replay["relative"],
                observed[key]["errors"]["count"]["relative"],
                rtol=0,
                atol=1e-8,
            )
        else:
            thermal[key] = thermal_check(sample, mu, raw, b, mixed)["screened"]
    frames = data["paterek"]
    for f in frames[:5]:
        if f["defect"]["frame_sha256"] != f["point"]["frame_sha256"] or set(
            f["defect"]["swaps"]
        ) != {"antisite_a", "antisite_b"}:
            raise ValueError("unmatched antisite orbit")
    defects = split_ions(frames[0]["defect"])
    for tag, r in defects.items():
        site, rows, mu, b, cos = displaced_site(frames[:5], tag)
        raw = axial(rows)
        # Same pristine host curvature in both defect controls. No claim
        # of a stationary defect Hessian or relaxed antisite abundance.
        raw["diagonal_cm1_bohr2"] = result["paterek"]["raw"]["diagonal_cm1_bohr2"]
        mixed = result["paterek"]["raw"]["mixed_cm1_bohr2"]
        thermal[tag] = thermal_check(site, mu, raw, b, mixed)["screened"]
        r.update(
            cos2_min=cos,
            slopes_cm1_bohr=raw["slopes_cm1_bohr"],
            independent=spectrum(
                site, mu, raw, b, mixed, result["paterek"]["observed_cm1"]
            ),
        )
    gr = np.array([result[k]["raw"]["slopes_cm1_bohr"] for k in ("film", "paterek")])
    thermal["observed"] = prev["observed"]["endpoint_340_460"]
    thermal["temperature_K"] = list(modes.ce_thermal.T)
    thermal["scan"] = prev["observed"]["scan"]
    clock = {
        k: [f["point"][k] for f in frames]
        for k in ("wall_s", "cpu_s", "load", "peak_KiB")
    }
    clock["defect_s"] = [f["defect"]["wall_s"] for f in frames[:5]]
    clock["load_ok"] = bool(np.max(clock["load"]) < 16)
    if not all(
        r["cpu_s"] > 0 and r["wall_s"] > 0 and len(r["load"]) == 3
        for r in (f["point"] for f in frames)
    ):
        raise ValueError("invalid electronic costs")
    return dict(
        samples=result,
        defects=defects,
        clock=clock,
        thermal=thermal,
        gradient_relative_change=float(
            np.linalg.norm(gr[1] - gr[0]) / np.linalg.norm(gr[0])
        ),
    )


def build(folder, radial, extra, db):
    from docs.branch_physics import ce_modes2 as modes

    t, cpu = perf_counter(), process_time()
    before = hashes()
    frames = collect(folder, radial, extra)
    # Read the experimental records only after obtaining both electronic stencils.
    archive = modes.d.read("modes2")
    previous = modes.validate(archive["prediction"], db)
    if json.loads(json.dumps(previous)) != archive["validation"]:
        raise ValueError("previous experimental comparison changed")
    data = dict(
        sha256=before,
        source=producer(),
        database_sha256=ce_structure.sha(db),
        frame_set_sha256=fingerprint(frames),
        **frames,
    )
    data["report"] = summary(data)
    data["boundary_check"] = boundary_check([f["point"] for f in data["paterek"]])
    y = modes.ce_thermal.obs.read(db)
    thermal = data["report"]["thermal"]
    data["thermal_scores"] = {
        k: modes.ce_thermal.contrast(y, entry["total_cm_1"])
        for k, entry in thermal.items()
        if isinstance(entry, dict)
    }
    old = previous["dynamic"]["comparison"]["count"]["scores"]["total"]
    for a, b in zip(
        data["thermal_scores"]["complete"]["channels"], old["channels"], strict=True
    ):
        np.testing.assert_allclose(a["mae"], b["mae"], atol=1e-9, rtol=0)
    if hashes() != before:
        raise ValueError("source changed")
    data["reduction"] = dict(
        wall_s=perf_counter() - t,
        cpu_s=process_time() - cpu,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    return data


def main():
    import sys

    args = sys.argv[1:]
    if not args:
        data = json.loads(ARCHIVE.read_bytes())
        report = summary(data)
        if report != data["report"]:
            raise ValueError("archive mismatch")
        print(json.dumps(report, indent=2))
    elif args[0] == "point" and len(args) == 4:
        point(int(args[1]), Path(args[2]), Path(args[3]))
    elif args[0] == "swap" and len(args) == 3:
        defect(Path(args[2]), int(args[1]))
    elif args[0] == "build" and len(args) == 6:
        ce_structure.dump(args[-1], build(*map(Path, args[1:-1])))
    else:
        raise SystemExit(
            "point INDEX GAS_DIR OUTPUT_DIR | swap INDEX OUTPUT_DIR | build OUTPUT_DIR FILM_RADIAL FILM_EXTRA DB FILE"
        )


if __name__ == "__main__":
    main()
