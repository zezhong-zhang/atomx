"""Cross-sample CeO16 Hessians with analytic local Y Gaussians at every point."""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import sys
from pathlib import Path

import numpy as np

from docs.branch_physics import ce_efg as e
from docs.branch_physics import ce_ygauss as y

sha = e.ce_structure.sha


def point(i, folder, out):
    """Run one independent SCF, preserving ce_efg point checks and frame schema."""
    from pyscf import lib

    if __name__ != "__main__":
        raise RuntimeError("run one point per interpreter")
    driver = hashlib.sha256(inspect.getsource(point).encode()).hexdigest()
    provider = sha(Path(y.__file__))
    original = e.ce_mutual._static
    info = {}

    def corrected(m, trial, outer, frame):
        h, nuc = original(m, trial, outer, frame)
        delta = y.delta(m, trial, outer)
        c, sc, g = frame
        a = c.T @ delta @ c
        off = g[:, None] != g
        info.update(
            max_delta_Ha=float(abs(delta).max()),
            off_block=float(np.linalg.norm(a[off])),
        )
        if not info["off_block"] < 1e-8:
            raise ArithmeticError("changed D2 symmetry")
        a[off] = 0
        return h + sc @ a @ sc.T, nuc

    with lib.temporary_env(e.ce_mutual, _static=corrected):
        e.point(i, folder, out)
    if not (
        info
        and e.ce_mutual._static is original
        and sha(Path(y.__file__)) == provider
        and hashlib.sha256(inspect.getsource(point).encode()).hexdigest() == driver
    ):
        raise RuntimeError("unverified analytic Y provider")
    e.ce_structure.dump(
        out / f"{i}.analytic.json",
        dict(
            correction=info,
            driver_sha256=driver,
            provider_sha256=provider,
            electronic_sha256=sha(out / f"{i}.json"),
        ),
    )


ARCHIVE = e.HERE / "ce_ygrid.json"
FILM = e.HERE / "ce_ygauss.json"
CASES = ("film", "paterek")


def sources():
    """Pin the two parent archives and their recorded dependency closures."""
    from atomx import constants

    previous = json.loads(e.ARCHIVE.read_bytes())
    film = json.loads(FILM.read_bytes())
    refs = previous["sha256"] | previous["source"]["sha256"] | film["source"]["sha256"]
    if (
        any(sha(e.ce_outer.ROOT / k) != v for k, v in refs.items())
        or sha(constants.__file__) != refs["src/atomx/constants.py"]
    ):
        raise ValueError("changed source or parent data")
    return {
        Path(f).name: sha(f)
        for f in (FILM, e.ARCHIVE, __file__, e.__file__, y.__file__)
    }


def fingerprint(frames):
    return hashlib.sha256(
        json.dumps(frames, allow_nan=False, sort_keys=True).encode()
    ).hexdigest()


def collect(folder, case, reference):
    """Archive only matrix elements and metric cross overlaps, checking raw files."""
    from pyscf import gto

    prior = json.loads(FILM.read_bytes())
    previous = json.loads(e.ARCHIVE.read_bytes())
    # The archived film reducer adds its own script and stencil to the job tag.
    film_source = prior["source"]
    for module in ("ce_ycheck.py", "ce_mforce.py"):
        del film_source["sha256"]["docs/branch_physics/" + module]
    frames = []
    for i, coords in enumerate(e.GRID):
        j = y.GRID.index(coords) if case == "film" else i
        path = folder / f"{j}.npz"
        row = json.loads(path.with_suffix(".json").read_bytes())
        if sha(path) != row["frame_sha256"] or (row["q_bohr"], row["s_bohr"]) != coords:
            raise ValueError("changed displacement frame")
        src = row.pop("source")
        row["affinity"] = src["affinity"]
        if case == "film":
            archived = next(
                r for r in prior["rows"] if (r["q_bohr"], r["s_bohr"]) == coords
            )
            if not (
                src == dict(film_source, affinity=src["affinity"])
                and all(
                    row[k] == archived[k]
                    for k in (
                        "frame_sha256",
                        "attachment_Ha",
                        "correction",
                        "radial_sha",
                    )
                )
                and all(
                    row["ground"][k] == archived["ground"][k]
                    for k in ("geometry_sha256", "basis_sha256")
                )
                and all(
                    row["ground"][k]["energy_Ha"] == archived["ground"][k]["energy_Ha"]
                    for k in ("gas", "ghost", "free")
                )
            ):
                raise ValueError("unexpected analytic film frame")
            row = {"frame_sha256": row["frame_sha256"]}
        else:
            check = json.loads((folder / f"{i}.analytic.json").read_bytes())
            if not (
                check["provider_sha256"] == sha(y.__file__)
                and check["electronic_sha256"] == sha(path.with_suffix(".json"))
                and src == dict(previous["source"], affinity=src["affinity"])
            ):
                raise ValueError("changed EFG producer")
            row["analytic"] = check
        _, m = e.molecule(case, coords)
        with np.load(path, allow_pickle=False) as arrays:
            c, inc = arrays["c"], arrays["matrix"]
            if case == "film":
                np.testing.assert_array_equal(arrays["diag"], e.record()["diagonal"])
        if not i:
            c0, m0 = c, m
            if sha(reference) != previous[case][0]["point"]["frame_sha256"]:
                raise ValueError("old active subspace from another optical center")
            with np.load(reference, allow_pickle=False) as ref:
                link = ref["c"].T @ m.intor_symmetric("int1e_ovlp") @ c0
        np.testing.assert_allclose(
            c.T @ m.intor_symmetric("int1e_ovlp") @ c, np.eye(12), rtol=0, atol=1e-9
        )
        overlap = c0.T @ gto.intor_cross("int1e_ovlp", m0, m) @ c
        mu = -m.intor_symmetric("int1e_r", comp=3)
        dip = c.T @ (e.probe.ce_modes._AXES @ mu.reshape(3, -1)).reshape(mu.shape) @ c
        if case == "paterek":
            with np.load(path, allow_pickle=False) as arrays:
                np.testing.assert_allclose(dip, arrays["dipole"], rtol=0, atol=1e-11)
        frames.append(
            dict(
                point=row,
                matrix=inc.tolist(),
                overlap=overlap.tolist(),
                dipole=dip.tolist(),
                coords_sha256=hashlib.sha256(m.atom_coords().tobytes()).hexdigest(),
            )
        )
    frames[0]["parent_overlap"] = link.tolist()
    frames[0]["parent_frame_sha256"] = sha(reference)
    return frames


def rows_for(case, frames):
    """Hold basis, coordinates, preparation and isolated solutions fixed."""
    if (
        case not in CASES
        or len(frames) != len(e.GRID)
        or len({f["point"]["frame_sha256"] for f in frames}) != len(e.GRID)
    ):
        raise ValueError("need two complete squares at one center")
    old_frames = json.loads(e.ARCHIVE.read_bytes())[case]
    if frames[0]["parent_frame_sha256"] != old_frames[0]["point"]["frame_sha256"]:
        raise ValueError("unmatched optical center")
    if case == "film":
        archive = json.loads(FILM.read_bytes())
        by_hash = {r["frame_sha256"]: r for r in archive["rows"]}
        rows = [by_hash[f["point"]["frame_sha256"]] for f in frames]
        old = json.loads((e.HERE / "ce_mforce.json").read_bytes())["rows"]
    else:
        rows = [f["point"] for f in frames]
        old = [f["point"] for f in old_frames]
    by_coord = {(r["q_bohr"], r["s_bohr"]): r for r in old}
    for coords, f, r in zip(e.GRID, frames, rows, strict=True):
        parent = by_coord[coords]
        g = r["ground"]
        correction = r["correction"] if case == "film" else r["analytic"]["correction"]
        if case == "paterek" and not (
            r["geometry"] == parent["geometry"]
            and r["ion_reference"] == parent["ion_reference"]
            and r["basis_coords_sha256"] == f["coords_sha256"]
            and r["analytic"]["provider_sha256"] == sha(y.__file__)
        ):
            raise ValueError("unmatched analytic EFG identity")
        if not (
            (r["q_bohr"], r["s_bohr"]) == coords
            and r["radial_sha"] == parent["radial_sha"]
            and f["coords_sha256"] == parent["basis_coords_sha256"]
            and all(
                g[k] == parent["ground"][k]
                for k in ("geometry_sha256", "basis_sha256", "nao", "naux", "dipoles")
            )
            and all(
                abs(g[k]["energy_Ha"] - parent["ground"][k]["energy_Ha"]) < 1e-9
                and g[k]["gradient_Ha"] < 1e-10
                for k in ("gas", "ghost")
            )
            and all(
                g[tag]["retained_gradient_Ha"] < 1e-10
                and g[tag]["dipole_residual"] < 1e-10
                and abs(g[tag]["electrons"] - 186) < 1e-9
                for tag in ("clamped", "free")
            )
            and g["clamped"]["clamped"] == 40
            and g["Y"] == 12
            and g["free"]["clamped"] == 0
            and 0 <= correction["off_block"] < 1e-8
            and correction["max_delta_Ha"] > 0
            and len(r["affinity"]) == 2
            and r["cpu_s"] > 0
            and r["wall_s"] > 0
            and len(r["load"]) == (2 if case == "film" else 3)
        ):
            raise ValueError("mismatched displacement, basis or residual")
    return rows


def local_counts(sf, mass, i, j, gap, mu, b, temperatures, ni, nf):
    """Three unnormalized moments at each signed count, plus the diagonal lines.

    Sum complete final shells before the batched thermal trace. The shift here
    excludes the local ZPL, defined independently of the initial temperature.
    """
    from docs.branch_physics import ce_modes2 as modes

    if not (
        0 < ni <= nf and len(temperatures) and np.all(np.asarray(temperatures) > 0)
    ):
        raise ValueError("final shells must include the initial diagonal")
    e0 = gap + sf["zpl"][j] - sf["zpl"][i]
    energy, strength, _, _ = modes.ce_sideband.sticks(
        sf, mass, i, j, gap, mu, b, ni, nf
    )
    x = energy - e0
    n = modes.ce_sideband._shells(ni)[0]
    y = modes.ce_sideband._shells(nf)[0]
    np.testing.assert_array_equal(y[: len(n)], n)
    beta = -sf["omega"][i] / (modes.ce_transmit.KT * np.asarray(temperatures)[:, None])
    p = np.prod(-np.expm1(beta), axis=1)[:, None] * np.exp(beta @ n.T)
    poles = p * np.diag(strength)
    # Same occupation numbers need not have zero energy change on two surfaces.
    np.fill_diagonal(strength, 0)
    starts = np.arange(nf + 1)
    starts = starts * (starts + 1) // 2
    index = (nf + np.arange(nf + 1) - n.sum(axis=1, keepdims=True)).ravel()
    out = []
    for _ in range(3):
        reduced = np.add.reduceat(strength, starts, axis=1)
        out.append(
            [
                np.bincount(index, (q[:, None] * reduced).ravel(), minlength=2 * nf + 1)
                for q in p
            ]
        )
        strength *= x
    return np.array(out).transpose(1, 0, 2), np.diag(x).copy(), poles


def convolve(local, shift, poles, bath, factor, count):
    """Keep occupation-preserving poles separate only when the bath is elastic."""
    from docs.branch_physics import ce_modes2 as modes

    if not (
        local.ndim == 2
        and local.shape[0] == 3
        and local.shape[1] % 2 == 1
        and count >= local.shape[1] // 2
        and shift.shape == poles.shape
        and shift.ndim == 1
        and factor > 0
        and np.isfinite(factor)
        and np.all(poles >= 0)
        and np.all(local[::2] >= 0)
        and all(np.isfinite(x).all() for x in (local, shift, poles))
    ):
        raise ValueError("unmatched signed moments, poles or bath")
    width = local.shape[1] // 2
    w, p, q = bath
    z, a, m, r = modes.d.conditional(w, p * factor, q * factor, count + width)
    # Reinsert all occupation-preserving local events for *inelastic* bath paths.
    l0, l1, l2 = local.copy()
    for degree, values in enumerate((l0, l1, l2)):
        values[width] += poles @ shift**degree
    first = a * m
    second = a * (m * m + r * r)
    smooth = np.array(
        [
            np.convolve(l0, a, "valid"),
            np.convolve(l1, a, "valid") + np.convolve(l0, first, "valid"),
            np.convolve(l2, a, "valid")
            + 2 * np.convolve(l1, first, "valid")
            + np.convolve(l0, second, "valid"),
        ]
    )
    # Bath elastic with off-diagonal local transitions, including net count 0.
    smooth[:, count - width : count + width + 1] += z * local
    y, c, d = smooth
    if not np.all(y > 0):
        raise ArithmeticError("invalid count mass")
    center = c / y
    var = d / y - center**2
    if not np.all(var > 0):
        raise ArithmeticError("invalid count width")
    return y, center, np.sqrt(var), z * poles


def variable(sample, mu, b, raw, cut):
    """Independent quadratic surfaces, holding the residual bath fixed."""
    from scipy.special import ndtr

    from docs.branch_physics import ce_modes2 as modes

    ni, nf = modes.ce_sideband.CUTOFFS[cut]
    count = modes.CUTS[cut][0]
    bath, _ = e.bath(
        dict(raw, diagonal_cm1_bohr2=np.diag(raw["hessian_cm1_bohr2"])),
        sample,
        raw["hessian_cm1_bohr2"][0][1],
    )
    mass = bath["mass"]
    thermal = sample["prediction"]["thermal"]
    gap = np.array(thermal["lines_cm1"])
    sf = modes.ce_mforce.surface(raw, mass, 0)
    transfer = modes.ce_pair.gram(raw, mass, "transfer")
    outside = np.diag(transfer - bath["local_gram_cm1"])
    initial = np.array(thermal["initial_cm1"]) - outside[:7]
    origin = gap + outside[:7, None] - outside[7:] + sf["zpl"][7:] - sf["zpl"][:7, None]
    temperatures = (*modes.ce_thermal.T, 295)
    i, j = np.indices((7, 2)).reshape(2, -1)
    local = [
        local_counts(
            sf, mass, a, c + 7, gap[a, c], mu[a, c], b[:, a, c], temperatures, ni, nf
        )
        for a, c in zip(i, j, strict=True)
    ]
    signals = []
    oscillator = []
    resid = []
    for it, t in enumerate(temperatures):
        s = modes.ce_mforce.surface(raw, mass, t)
        pop = modes.ce_transmit._boltzmann(initial + s["free"][:7], t)
        jumps = modes.d.jumps(t)
        w, p, q = jumps
        factor = bath["residual_factor"].ravel()
        reference = modes.ce_moment.moments(
            gap.ravel(), mu[i, j], b[:, i, j].transpose(1, 0, 2), s, mass, i, j + 7
        )
        packets = [
            convolve(grid[it], energy, weight[it], jumps, k, count)
            for (grid, energy, weight), k in zip(local, factor, strict=True)
        ]
        area, delta, width, discrete = map(np.array, zip(*packets, strict=True))
        offset = np.array([x[1] for x in local])
        strength = area.sum(1) + discrete.sum(1)
        mean = ((area * delta).sum(1) + (discrete * offset).sum(1)) / strength
        second = (
            (area * (width**2 + delta**2)).sum(1) + (discrete * offset**2).sum(1)
        ) / strength
        spread = np.sqrt(second - mean**2)
        center = (
            reference[1]
            - gap.ravel()
            - s["zpl"][j + 7]
            + s["zpl"][i]
            + factor * ((p - q) @ w)
        )
        sigma = np.sqrt(reference[2] ** 2 + factor * ((p + q) @ w**2))
        resid.append(
            [
                max(abs(strength / reference[0] - 1)),
                max(abs(mean - center)),
                max(abs(spread - sigma)),
            ]
        )
        np.testing.assert_allclose(strength, reference[0], rtol=1e-10, atol=0)
        np.testing.assert_allclose(mean, center, rtol=0, atol=1e-6)
        np.testing.assert_allclose(spread, sigma, rtol=0, atol=1e-6)
        scale = pop[i] / (3 * e.HARTREE_CM1)
        lines = tuple(
            x.ravel()
            for x in (
                origin.reshape(-1, 1) + delta,
                area * scale[:, None],
                width,
                origin.reshape(-1, 1) + offset,
                discrete * scale[:, None],
            )
        )
        if not (
            np.all(lines[3] > 0)
            and np.all(
                (ndtr(-(origin.reshape(-1, 1) + delta) / width) * area).sum(1)
                < 1e-12 * strength
            )
        ):
            raise ArithmeticError("negative frequency tail")
        if it < len(temperatures) - 1:
            signals.append(modes.d.response(lines, 1e7 / modes.ce_thermal.NM))
            oscillator.append(
                (strength * scale * (origin.ravel() + mean))
                .reshape(7, 2)
                .sum(0)
                .tolist()
            )
    total = np.array(
        modes.d.ce_cold.absorption(
            np.array(signals), sample["frame"]["structure"]["cell_A"]
        )["total"]
    )
    return dict(
        peaks_cm1=modes.d.peaks(lines, (64, 128)[cut]),
        total_cm_1=total.tolist(),
        ratio=(total[:, 0] / total[:, 1]).tolist(),
        oscillator=oscillator,
        moment_max=np.max(resid, axis=0).tolist(),
        omega_cm1=sf["omega"].tolist(),
    )


def transport_induced(tensor, overlap):
    """Express the old induced terms in the new center gauge via polar transport."""
    overlap = np.asarray(overlap)
    if overlap.shape != (12, 12) or not np.isfinite(overlap).all():
        raise ValueError("invalid center overlap")
    left, weights, right = np.linalg.svd(overlap)
    if not (weights[-1] ** 2 > 0.5 and weights[0] < 1 + 1e-10):
        raise ValueError("changed active space")
    rot = left @ right
    terms = np.array(tensor)
    if (
        terms.shape != (15, 5, 3, 12, 12)
        or not np.issubdtype(terms.dtype, np.floating)
        or not np.isfinite(terms).all()
    ):
        raise ValueError("unmatched induced operators")
    terms[:, 1:] = rot.T @ terms[:, 1:] @ rot
    return terms, float(weights[-1] ** 2)


def checked_trace(sample, mu, b, raw, refs):
    """Require agreement of two basis and frequency truncations before scoring."""
    coarse_trace, trace = (variable(sample, mu, b, raw, cut) for cut in (0, 1))
    for key in ("oscillator", "total_cm_1"):
        np.testing.assert_allclose(coarse_trace[key], trace[key], atol=0, rtol=1e-9)
    np.testing.assert_allclose(
        coarse_trace["peaks_cm1"], trace["peaks_cm1"], atol=1e-3, rtol=0
    )
    trace["score"] = e.score(trace.pop("peaks_cm1"), refs)
    trace["coarse_moment_max"] = coarse_trace["moment_max"]
    trace["peak_cutoff_delta_cm1"] = np.subtract(
        coarse_trace["peaks_cm1"], trace["score"]["peaks_cm1"]
    ).tolist()
    return trace


def evaluate(case, frames, observed):
    """Refresh both electronic endpoints. Freeze only the four induced terms."""
    from docs.branch_physics import ce_light_run, ce_mforce
    from docs.branch_physics import ce_modes2 as modes

    old = modes.d.read("joint_light_" + case)
    rows = rows_for(case, frames)
    terms, parent_cos2 = transport_induced(old["tensors"], frames[0]["parent_overlap"])
    diag = np.array(old["diagonal"])
    values = {}
    cos = []
    for i, (f, row) in enumerate(zip(frames, rows, strict=True)):
        matrix = np.asarray(f["matrix"])
        dip = np.asarray(f["dipole"])
        np.testing.assert_allclose(dip, dip.transpose(0, 2, 1), rtol=0, atol=1e-10)
        terms[:, 0] = dip
        levels, v = np.linalg.eigh(np.diag(diag) + e.ce_survey._lift(matrix))
        np.testing.assert_allclose(levels[::2], levels[1::2], rtol=0, atol=1e-11)
        np.testing.assert_allclose(
            levels[:18:2], row["attachment_Ha"], rtol=0, atol=1e-10
        )
        if not i:
            np.testing.assert_allclose(f["overlap"], np.eye(12), rtol=0, atol=1e-9)
            u = v
            pred = ce_light_run.amplitudes(diag, matrix, terms)
            sample = dict(prediction=pred, frame=old["frame"])
        aligned, weight = y.ce_transmit_mode.align(
            u, v, e.ce_survey._spin_map(np.asarray(f["overlap"]))
        )
        cos.extend(weight)
        values[e.GRID[i]] = y.ce_transmit_mode._operators(aligned, terms)["dynamic"]
    mu = values[0, 0]
    np.testing.assert_allclose(
        np.asarray(pred["thermal"]["lines_cm1"])
        / e.HARTREE_CM1
        * np.sum(abs(mu) ** 2, axis=2)
        / 3,
        pred["thermal"]["models"]["dynamic"]["f"],
        rtol=0,
        atol=1e-11,
    )
    b, coarse = (
        dict(screened=ce_mforce._derivative(values, h)) for h in (e.H, 2 * e.H)
    )
    raw = e.square(rows[:9])
    mixed = raw["mixed_cm1_bohr2"]
    refs = observed["observed_cm1"]
    check = e.consistency(rows, sample, mu, b, coarse, refs, raw)
    small, large = (ce_mforce.stencil(rows, h) for h in (e.H, 2 * e.H))
    gap = np.asarray(small["gap_hessian_cm1_bohr2"])
    check["gap_hessian_relative_change"] = float(
        np.linalg.norm(gap - large["gap_hessian_cm1_bohr2"]) / np.linalg.norm(gap)
    )
    thermal = e.thermal_check(sample, mu, raw, b, mixed)["screened"]
    thermal2 = e.thermal_check(
        sample, mu, check["raw"], coarse, check["raw"]["mixed_cm1_bohr2"]
    )["screened"]
    trace = checked_trace(sample, mu, b["screened"], small, refs)
    check["variable"] = checked_trace(sample, mu, coarse["screened"], large, refs)
    return dict(
        variable=trace,
        observed_cm1=refs,
        scan=observed["scan"],
        cos2_min=min(cos),
        parent_cos2_min=parent_cos2,
        vertical_cm1=pred["bands_cm1"],
        vertical_f=pred["f"]["dynamic"],
        max_gradient_Ha=max(r["ground"]["free"]["retained_gradient_Ha"] for r in rows),
        max_dipole_residual=max(r["ground"]["free"]["dipole_residual"] for r in rows),
        raw=raw,
        independent=e.spectrum(sample, mu, raw, b, mixed, refs),
        coarse=check,
        thermal=thermal,
        coarse_thermal=thermal2,
    )


def summary(data):
    """Offline scores from public matrices, without restricted raw temperatures."""
    from docs.branch_physics import ce_modes2 as modes

    # The first run preceded formatting of point(). Preserve its exact bytes,
    # verify them against every job, and compare executable syntax to the replay.
    driver = data["driver"]
    if ast.dump(ast.parse(driver)) != ast.dump(ast.parse(inspect.getsource(point))) or {
        f["point"]["analytic"]["driver_sha256"] for f in data["frames"]["paterek"]
    } != {hashlib.sha256(driver.encode()).hexdigest()}:
        raise ValueError("changed analytic driver")
    if data["sha256"] != sources():
        raise ValueError("changed input")
    if data["frame_set_sha256"] != fingerprint(data["frames"]):
        raise ValueError("changed displacement frames")
    obs = modes.d.read("modes2")["validation"]["dynamic"]
    if data["database_sha256"] != obs["database_sha256"]:
        raise ValueError("changed sample database")
    samples = {k: evaluate(k, data["frames"][k], obs["positions"][k]) for k in CASES}
    previous = json.loads(e.ARCHIVE.read_bytes())["report"]
    for k, r in samples.items():
        old = previous["samples"][k]
        ref = old["independent"]["scores"]["screened"]["peaks_cm1"]
        now = r["independent"]["scores"]["screened"]["peaks_cm1"]
        r["delta_peaks_cm1"] = np.subtract(now, ref).tolist()
        r["coarse_delta_cm1"] = np.subtract(
            r["coarse"]["scores"]["screened"]["peaks_cm1"], now
        ).tolist()
        r["previous_hessian_change"] = old["coarse"]["hessian_relative_change"]
        r["previous_fourth_cm1"] = old["coarse"]["host_long_fourth_difference_cm1"]
    rows = [f["point"] for f in data["frames"]["paterek"]]
    load = np.array([r["load"] for r in rows])
    clock = dict(
        sum_wall_s=sum(r["wall_s"] for r in rows),
        sum_cpu_s=sum(r["cpu_s"] for r in rows),
        peak_KiB=max(r["peak_KiB"] for r in rows),
        load_range=[float(load.min()), float(load.max())],
        load_ok=bool(load.max() < 16),
    )
    shift = [
        r["independent"]["scores"]["screened"]["peaks_cm1"][0] for r in samples.values()
    ]
    target = [r["observed_cm1"][0] for r in samples.values()]
    return dict(
        samples=samples,
        clock=clock,
        temperature_K=list(modes.ce_thermal.T),
        thermal_scan=obs["observed"]["scan"],
        observed_ratio=obs["observed"]["endpoint_340_460"],
        first_shift_cm1=shift[1] - shift[0],
        observed_shift_cm1=target[1] - target[0],
    )


def build(efg, film, old_efg, old_film, db, driver=None):
    import resource
    from time import perf_counter, process_time

    from docs.branch_physics import ce_modes2 as modes

    t, cpu = perf_counter(), process_time()
    before = sources()
    frames = dict(
        film=collect(film, "film", old_film), paterek=collect(efg, "paterek", old_efg)
    )
    prev = modes.d.read("modes2")
    if (
        json.loads(json.dumps(modes.validate(prev["prediction"], db)))
        != prev["validation"]
    ):
        raise ValueError("changed independent observations")
    data = dict(
        sha256=before,
        driver=inspect.getsource(point) if driver is None else driver.read_text(),
        frames=frames,
        frame_set_sha256=fingerprint(frames),
        database_sha256=sha(db),
    )
    report = data["report"] = summary(data)
    obs = modes.ce_thermal.obs.read(db)
    data["thermal_scores"] = {
        k: {
            tag: modes.ce_thermal.contrast(obs, r[tag]["total_cm_1"])
            for tag in ("thermal", "variable")
        }
        for k, r in report["samples"].items()
    }
    if before != sources():
        raise ValueError("changed code during reduction")
    data["reduction"] = dict(
        wall_s=perf_counter() - t,
        cpu_s=process_time() - cpu,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    return data


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        data = json.loads(ARCHIVE.read_bytes())
        r = summary(data)
        if r != data["report"]:
            raise ValueError("changed report")
        print(json.dumps(r, indent=2))
    elif args[0] == "point" and len(args) == 4:
        point(int(args[1]), Path(args[2]), Path(args[3]))
    elif args[0] == "build" and len(args) in (7, 8):
        e.ce_structure.dump(args[-1], build(*map(Path, args[1:-1])))
    else:
        raise SystemExit(
            "point INDEX GAS OUT | build EFG FILM OLD_EFG_NPZ OLD_FILM_NPZ DB [POINT_SOURCE] FILE"
        )
