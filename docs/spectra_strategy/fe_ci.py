"""Fe XVII. Exchange full DC integrals, separately check signed CI and E1."""

import argparse
import hashlib
import json
import os
import resource
import time
from collections import Counter
from pathlib import Path

import numpy as np

from atomx.angular.csf_hamiltonian import CSFSignature, csf_signature
from atomx.angular.mscheme import subshell_j_counts_mscheme
from atomx.angular.one_body_tensor import one_body_tensor_matrix
from atomx.angular.recoupling import twoj_of_kappa
from atomx.constants import HARTREE_EV
from atomx.numerics.radial_workspace import make_grid_workspace
from atomx.numerics.shooting.quadrature import slag6_weights
from atomx.physics.csf.integrals import StaticCIIntegrals
from docs.spectra_atlas import fe_balance as fe
from docs.spectra_atlas import fe_double as sd
from docs.spectra_atlas import reference_set as ref

ORBITALS = tuple((n, k) for n in range(1, 5) for k in range(-n, n) if k)
SYM = ((0, 1), (2, -1))
DIMS = (238, 554)
MAX_DET = 2815
TOL = 1e-11


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path, checksum, orbitals_hash):
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != checksum:
        raise ValueError("changed integral snapshot")
    entries = []
    for row in source.decode("ascii").splitlines():
        tag, *fields, x = row.split()
        indices = tuple(map(int, fields))
        if tag not in ("H", "R") or len(indices) != (2 if tag == "H" else 5):
            raise ValueError("unexpected integral record")
        if min(indices) < 0 or max(indices[:4]) >= len(ORBITALS):
            raise ValueError("invalid integral label")
        if tag == "H":
            a, c = (ORBITALS[i] for i in indices)
            if a[1] != c[1]:
                raise ValueError("one-body kappa mismatch")
            key = ("h", a[0], a[1], c[0])
        else:
            a, b, c, d = (ORBITALS[i] for i in indices[:4])
            key = ("r", indices[4], a, c, b, d)
        entries.append((key, float(x)))
    t = StaticCIIntegrals(entries, source=f"Fe XVII DC {orbitals_hash} {checksum}")
    if len(t) != 3911:
        raise ValueError("incomplete h and R table")
    return t


def signatures(rows, j, local):
    """FAC orders outer to inner. Atomx successively couples inner to outer."""
    result = []
    for row in rows:
        shells = row[row[:, 0] > 0][::-1]
        pattern, tree = [], []
        for n, k, q, j2, cum, _, _ in shells:
            if (
                subshell_j_counts_mscheme(twoj_of_kappa(int(k)), int(q)).get(int(j2))
                != 1
            ):
                raise ValueError("missing or ambiguous subshell parentage")
            pattern.append((n, k, q))
            tree.append((cum, j2, 0))
        result.append(CSFSignature(pattern, j, tuple(tree)))
    if Counter(s.pattern for s in local) != Counter(s.pattern for s in result):
        raise ValueError("FAC and atomx occupations or multiplicities differ")
    return result


def gauge(a, b):
    """Compare real symmetric matrices in fixed order modulo CSF signs.

    Construct one deterministic maximum spanning tree using |a| alone.
    Each matrix chooses its own CSF phases by making the tree positive.
    Check every matrix entry including each independent cycle-closing edge.
    """
    if a.shape != b.shape or a.ndim != 2 or len(a) != a.shape[1] or not len(a):
        raise ValueError("matrix dimensions differ")
    for m in (a, b):
        if (
            not np.isrealobj(m)
            or not np.isfinite(m).all()
            or not np.array_equal(m, m.T)
        ):
            raise ValueError("real symmetric Hamiltonian required")
    size = len(a)
    signs = np.ones((2, size))
    parent = np.zeros(size, dtype=int)
    picked = np.zeros(size, dtype=bool)
    best = np.abs(a[0]).copy()
    picked[0] = True
    best[0] = -1
    smallest = np.inf
    for _ in range(1, size):
        j = int(np.argmax(best))
        i = parent[j]
        if best[j] <= TOL or abs(b[i, j]) <= TOL:
            raise ValueError("no resolved common phase tree")
        signs[:, j] = signs[:, i] * np.sign([a[i, j], b[i, j]])
        smallest = min(smallest, best[j], abs(b[i, j]))
        picked[j] = True
        update = (~picked) & (abs(a[j]) > best)
        parent[update] = j
        best[update] = abs(a[j, update])
        best[j] = -1
    d = signs[0] * signs[1]
    diff = a - d[:, None] * b * d[None, :]
    off = abs(diff[np.tril_indices(size, -1)])
    return dict(
        sign_changes=int(np.count_nonzero(d < 0)),
        weakest_edge_Ha=float(smallest) if size > 1 else None,
        raw_max_Ha=float(abs(a - b).max()),
        diagonal_Ha=float(abs(np.diag(diff)).max()),
        offdiagonal_Ha=float(off.max(initial=0)),
        max_Ha=float(abs(diff).max()),
    )


def maximum(a, b):
    if np.shape(a) != np.shape(b):
        raise ValueError("unequal comparison dimensions")
    error = float(np.max(np.abs(np.subtract(a, b))))
    if not np.isfinite(error):
        raise ValueError("nonfinite comparison")
    return error


def compare(native, orbitals, live, late, j):
    suffix = str(j)
    h = native["H" + suffix]
    fac = native["roots" + suffix]
    if len(h) != DIMS[j]:
        raise ValueError("incomplete Fe sector")
    ordered = signatures(native["shells" + suffix], 2 * j, orbitals)
    signed = live.block(ordered, max_determinants=MAX_DET)
    comparison = gauge(signed, h)
    roots = np.linalg.eigvalsh(signed)
    # Check the native atomx order as well. Optical coefficients below use
    # that order throughout, without converting or orienting FAC vectors.
    own = live.block(orbitals, max_determinants=MAX_DET)
    e, v = np.linalg.eigh(own)
    wrong = np.linalg.eigvalsh(late.block(orbitals, max_determinants=MAX_DET))
    diff = dict(
        native_Ha=maximum(np.linalg.eigvalsh(h), fac),
        exchanged_Ha=maximum(roots, fac),
        standard_Ha=maximum(e, fac),
        residual_Ha=maximum(own @ v, v * e),
    )
    return (e, v), dict(
        matrix=comparison,
        roots=diff,
        late_max_Ha=maximum(wrong, fac),
        dim=len(h),
        passed=bool(max(*diff.values(), comparison["max_Ha"]) <= TOL),
    )


def transition_tensor(low, high):
    tensor = sd.operator(high, low)
    keys, idx, channels, weights = tensor
    probe = np.random.default_rng(764).normal(size=len(keys))
    direct = one_body_tensor_matrix(high, low, 1, dict(zip(keys, probe, strict=True)))
    action = np.zeros_like(direct)
    np.add.at(action, tuple(idx), weights * probe[channels])
    np.testing.assert_allclose(action, direct, atol=TOL, rtol=0)
    return tensor


def raw_orbitals(path, digest):
    if sha(path) != digest:
        raise ValueError("wrong orbital identity")
    r, j, charge, *wave = np.fromfile(path, dtype="<f8").reshape(35, 1500)
    orbitals = dict(zip(ORBITALS, np.asarray(wave).reshape(16, 2, -1), strict=True))
    return r, j, charge, orbitals


def optical(csfs, tensor, blocks, orbitals, grid):
    """E1 in atomx order at each transition frequency. Preserve all P/Q terms."""
    (e0, v0), (e, u) = blocks
    pu, pl = sd.DIMS["s"][2], sd.DIMS["s"][1]
    singles = np.sum(u[:pu] ** 2, axis=0)
    chosen = np.flatnonzero(singles > 0.5)
    if len(chosen) != pu or np.any(singles == 0.5):
        raise ValueError("ambiguous single excitation")
    coeff = sd.project(tensor, u[:, chosen], v0[:, 0], pu, pl)
    lines = []
    for root, w in zip(chosen, coeff, strict=True):
        weights = {}
        for i, c in enumerate(csfs[:pu]):
            (shell,) = [s for s in c.subshells if s.n > 2 and s.occupation]
            tag = str(shell.n) + "spdf"[shell.l]
            weights[tag] = weights.get(tag, 0.0) + float(u[i, root] ** 2)
        weights["external"] = float(u[pu:, root] @ u[pu:, root])
        omega = e[root] - e0[0]
        parts = sd.amplitude(omega, tensor[0], w, orbitals, grid)
        a, b = [float(np.sum(parts[k])) for k in ("length", "velocity")]
        lines.append(
            dict(
                upper=int(root),
                energy=float(omega * HARTREE_EV),
                weights=weights,
                amplitude=a,
                f=float(2 * omega * a * a / 3),
                velocity_over_length=(b / a) ** 2,
                **parts,
            )
        )
    selected = ref.select(lines, 4, False)
    return dict(
        ground_Ha=float(e0[0]),
        lines=lines,
        selected=[q["upper"] for q in selected],
        score=sd.score(selected),
        ratio_v=selected[3]["f"]
        * selected[3]["velocity_over_length"]
        / (selected[2]["f"] * selected[2]["velocity_over_length"]),
    )


def transfer(source, points):
    """Finite nucleus only. Regrid the supported spinors and sampled rV."""
    from scipy.interpolate import make_interp_spline

    from atomx.numerics.shooting.grid import sgrid
    from atomx.physics.csf.matrix import GridCIWorkspace

    r0, _, charge, orbitals = source
    ends = {
        k: int(np.flatnonzero((v != 0).any(axis=0))[-1]) + 1
        for k, v in orbitals.items()
    }
    radius = r0[max(ends.values()) - 1]
    r, j, n = sgrid(radius, 1e-8, 2 * radius / points, points)
    x = np.r_[0.0, r0]
    rv = make_interp_spline(x, np.r_[0.0, -charge], k=5)(r)
    u = []
    for k in ORBITALS:
        end = ends[k]
        valid = r <= r0[end - 1]
        y = np.zeros((2, n))
        pv = np.column_stack((np.zeros(2), orbitals[k][:, :end]))
        y[:, valid] = make_interp_spline(x[: end + 1], pv.T, k=5)(r[valid]).T
        u.append(y)
    u = np.stack(u)
    weights = slag6_weights(n) * j
    defects = []
    for kappa in sorted({k for _, k in ORBITALS}):
        idx = [i for i, (_, k) in enumerate(ORBITALS) if k == kappa]
        v = u[idx]
        gram = np.einsum("acx,bcx,x->ab", v, v, weights)
        defect = maximum(gram, np.eye(len(v)))
        if not defect < 1e-5:
            raise ArithmeticError("unresolved interpolated orbital metric")
        defects.append(defect)
    # The public CI builder rechecks all same-kappa overlaps independently.
    return dict(zip(ORBITALS, u, strict=True)), GridCIWorkspace(r, j, rv), max(defects)


def radial_ci(waves, ws, csfs, tensor):
    from atomx.config.csf import get_shared_orbital_basis
    from atomx.physics.csf.matrix import build_ci_matrix

    blocks = []
    for group in csfs:
        h = build_ci_matrix(
            group,
            waves,
            get_shared_orbital_basis(group),
            ws,
            26,
            ws.n,
            max_determinants=MAX_DET,
        )
        blocks.append(np.linalg.eigh(h))
    grid = make_grid_workspace(ws.r[1:], (slag6_weights(ws.n) * ws.difr)[1:])
    pairs = {k: v[:, 1:] for k, v in waves.items()}
    return optical(csfs[1], tensor, blocks, pairs, grid)


def atomx_solve(space):
    """Exactly the field and DC settings in fe_balance.run('dc')."""
    solver = sd.MCDHFSolver(
        Z=26,
        csfs=space,
        ns=113,
        ks=9,
        include_breit=False,
        include_qed=False,
        qed_se_method="auto",
        radial_optimization="fac_frozen",
        exchange_contraction="orbital",
        max_determinants=MAX_DET,
    )
    result = solver.solve(max_iter=40, scf_tol=1e-5)
    if (
        not result.converged
        or not result.solver_diagnostics["_inner_converged"]
        or result.solver_diagnostics.get("_breit_mode") is not None
        or set(result.orbitals_dict) != set(ORBITALS)
    ):
        raise ValueError("unexpected DC solve or orbital basis")
    return result


def sample(solution, r):
    from atomx.numerics.bspline.evaluate import eval_P, eval_Q

    data = solution.bsp_data
    return {
        k: np.stack((eval_P(a, data, r), eval_Q(b, data, r)))
        for k, (a, b) in solution.orbitals_dict.items()
    }


def orthogonal_complement(occupied, virtual, weights):
    """Leave the occupied subspace fixed. Change metric only within kappa."""

    def gram(u, v):
        return np.einsum("acx,bcx,x->ab", u, v, weights)

    def normalize(u):
        val, vec = np.linalg.eigh(gram(u, u))
        if not np.all(np.isfinite(val)) or val.min() < 0.5:
            raise ValueError("unresolved or rank-deficient orbital transfer")
        return np.einsum("ab,bcx->acx", (vec / np.sqrt(val)) @ vec.T, u), float(
            min(val)
        )

    radial = {}
    strength = 0.0
    minimum = 1.0
    pre_defect = 0.0
    for kappa in sorted({k for _, k in ORBITALS}):
        a = [q for q in ORBITALS if q[1] == kappa and q[0] <= 2]
        b = [q for q in ORBITALS if q[1] == kappa and q[0] > 2]
        v = np.stack([virtual[q] for q in b])
        if a:
            u = np.stack([occupied[q] for q in a])
            pre_defect = max(pre_defect, maximum(gram(u, u), np.eye(len(u))))
            core, _ = normalize(u)
            cross = gram(v, core)
            strength = max(strength, float(abs(cross).max()))
            v = v - np.einsum("ab,bcx->acx", cross, core)
            radial.update(zip(a, core, strict=True))
        val, lowest = normalize(v)
        minimum = min(minimum, lowest)
        radial.update(zip(b, val, strict=True))
    return radial, dict(
        max_projection=strength,
        min_virtual_gram=minimum,
        occupied_metric_before=pre_defect,
    )


def sweep(source, n, sol, csfs, tensor):
    f, ws, defect = transfer(source, n)
    a = sample(sol, ws.r)
    result = dict(points=n, fac_metric_before=defect, models={})
    for c, v in (("A", "A"), ("A", "F"), ("F", "A"), ("F", "F")):
        fields = dict(F=f, A=a)
        orbitals, metric = orthogonal_complement(
            fields[c], fields[v], ws.difr * slag6_weights(ws.n)
        )
        t = time.perf_counter()
        row = radial_ci(orbitals, ws, csfs, tensor)
        row.update(metric=metric, wall_s=time.perf_counter() - t)
        result["models"][c + v] = row
    return result


def fac_velocity(exe, reference, selected):
    """Change only the FAC gauge. Match the complete text level record."""
    import subprocess
    from tempfile import TemporaryDirectory

    if sha(exe) != ref.fac_pair.BINARY:
        raise ValueError("FAC binary mismatch")
    text = fe.deck("dc")
    if text.count("SetTransitionOptions(2,0)") != 1:
        raise ValueError("unexpected FAC gauge")
    text = text.replace("SetTransitionOptions(2,0)", "SetTransitionOptions(1,0)")
    with TemporaryDirectory() as work:
        p = Path(work)
        (p / "run.sf").write_text(text)
        proc = subprocess.run(
            [exe.resolve(), "run.sf"],
            cwd=p,
            capture_output=True,
            check=True,
            timeout=180,
        )
        if (proc.stdout + proc.stderr).strip():
            raise ValueError("unexpected FAC messages")

        def rows(path):
            return [
                s.split()
                for s in path.read_text().splitlines()
                if s.split() and s.split()[0].isdigit()
            ]

        levels = rows(p / "lev")
        if len(levels) != 5627 or levels != rows(reference / "lev"):
            raise ValueError("changed FAC levels")
        tr = rows(p / "tr")
        if len(tr) != 554 or "GAUGE = 1" not in " ".join(
            (p / "tr").read_text().split()
        ):
            raise ValueError("incomplete FAC velocity data")
        values = {int(r[0]): float(r[5]) for r in tr if r[1:4] == ["2", "0", "0"]}
        if len(values) != 554:
            raise ValueError("unidentified upper states")
        f = [values[r["upper"]] for r in selected]
        return dict(
            f=f, ratio=f[3] / f[2], deck=hashlib.sha256(text.encode()).hexdigest()
        )


def baseline(space, data):
    start = time.perf_counter()
    cpu = time.process_time()
    loads = [os.getloadavg()[0]]
    sol = atomx_solve(space)
    structure = time.perf_counter() - start
    row = sd.optical(sol, "dc")
    for item in row["lines"]:
        item["weights"]["external"] = item["weights"].pop("doubles")
    row["clock"] = dict(
        structure=structure,
        wall=time.perf_counter() - start,
        cpu=time.process_time() - cpu,
        load=loads + [os.getloadavg()[0]],
        affinity=sorted(os.sched_getaffinity(0)),
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    original = data["runs"]["dc"]
    observed = fe.selected(row, "dc")
    frozen = fe.selected(original, "dc")
    for key in ("energy", "length", "velocity"):
        np.testing.assert_allclose(
            [a[key] for a in observed], [a[key] for a in frozen], atol=1e-9, rtol=0
        )
    return sol, dict(
        score=sd.score(observed),
        radial=row["radial"],
        ground_Ha=float(row["ground_Ha"]),
        residual=float(row["inner_residual"]),
        iterations=row["iterations"],
        clock=row["clock"],
    )


def provenance():
    import atomx
    from docs.spectra_strategy import fe_native

    root = Path(atomx.__file__).parent
    h = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        h.update(path.relative_to(root).as_posix().encode() + b"\0")
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return dict(
        atomx=h.hexdigest(),
        numpy=np.__version__,
        experimental_input=sha(sd.HERE / "fe_balance.json"),
        scripts={
            Path(mod).name: sha(Path(mod))
            for mod in (
                __file__,
                fe_native.__file__,
                fe.__file__,
                sd.__file__,
                ref.__file__,
            )
        },
    )


def run(folder, exe):
    from docs.spectra_strategy import fe_native

    start = time.perf_counter()
    cpu = time.process_time()
    report = dict(
        source=provenance(),
        cases={},
        threshold_Ha=TOL,
        labels=ref.IDS,
        experimental_eV=ref.EXP,
        grid={},
    )
    space = fe.space("dc")
    data = json.loads((sd.HERE / "fe_balance.json").read_bytes())
    sol, report["atomx"] = baseline(space, data)
    csfs = [[x for x in space if (x.total_J2, x.parity) == s] for s in SYM]
    signatures = [[csf_signature(c) for c in group] for group in csfs]
    tensor = transition_tensor(*signatures)
    for name in ("default", "noyk"):
        t = time.perf_counter()
        p = folder / name
        expected = fe_native.SNAPSHOTS[name == "noyk"]
        snap = fe_native.load(p / "ci.npz", disable_yk=name == "noyk")
        live = table(p / "lib/values", expected.values, fe_native.RAW)
        late = table(p / "lib/values_post", expected.values_post, fe_native.RAW)
        source = raw_orbitals(p / "lib/raw_ci", fe_native.RAW)
        pairs, checks = zip(
            *(
                compare(snap, block, live, late, j)
                for j, block in enumerate(signatures)
            ),
            strict=True,
        )
        r, jac, _, waves = source
        result = optical(
            csfs[1],
            tensor,
            pairs,
            waves,
            make_grid_workspace(r, jac * slag6_weights(len(r))),
        )
        zero = pairs[0][0][0]
        ids = result["selected"]
        intervals = snap["roots1"][ids] - snap["roots0"][0]
        result.update(
            blocks=checks,
            live_table=live.digest,
            late_table=late.digest,
            native_transitions_Ha=intervals.tolist(),
            gap_error_Ha=maximum(intervals, pairs[1][0][ids] - zero),
            wall_s=time.perf_counter() - t,
        )
        if result["gap_error_Ha"] > TOL or not all(b["passed"] for b in checks):
            raise ArithmeticError(
                "signed Hamiltonian, eigenvalue or residual gate failed"
            )
        report["cases"][name] = result
    default = report["cases"]["default"]
    lines = fe.fac_lines("dc", data["fac"]["dc"])
    velocity = fac_velocity(exe, folder / "default/ref", lines)
    report["fac"] = dict(length=sd.score(lines), velocity=velocity)
    selected = [q for q in default["lines"] if q["upper"] in default["selected"]]
    for a, b in zip(selected, lines, strict=True):
        if (
            max(a["weights"], key=a["weights"].get) != b["shell"]
            or abs(a["energy"] - b["energy"]) > 1e-4
        ):
            raise ValueError("FAC upper assignment or printed energy mismatch")
    for n in (4000, 8000):
        report["grid"][str(n)] = sweep(source, n, sol, csfs, tensor)
    if report["source"] != provenance():
        raise ValueError("source changed")
    report["wall_s"] = time.perf_counter() - start
    report["cpu_s"] = time.process_time() - cpu
    report["peak_KiB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--sfac", required=True, type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            run(args.folder, args.sfac), indent=2, sort_keys=True, allow_nan=False
        )
    )
