"""Closed-core V^N controls for Fe XVII. Separate archive replay and live solves."""

from __future__ import annotations

import hashlib
import json
import os
import resource
import time
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy import linalg

from atomx.methods.dirac_fock import DFSolver
from atomx.numerics.bspline.dirac_assembly import (
    _get_keep_grid,
    build_dirac_matrices,
    solve_dirac,
)
from docs.spectra_atlas import fe_balance as kb
from docs.spectra_atlas import fe_double as sd

CORE = {(1, -1): 2, (2, -1): 2, (2, 1): 2, (2, -2): 4}


def weights(q):
    """Occupied targets use pair counts, unoccupied targets a test electron."""
    q = np.asarray(q, dtype=float)
    if q.ndim != 1 or np.any(q < 0) or not np.isfinite(q).all():
        raise ValueError("invalid occupations")
    norm = np.where(q == 0, 1.0, q)
    return norm[:, None] * q[None, :] - np.diag(q), norm


def complement(h, s, core, kappa, bd, targets):
    """Solve all requested virtuals at once, orthogonal to the occupied space."""
    nsp, nsq = bd["nsp"], bd["nsq"]
    ns = max(nsp, nsq)
    roots = solve_dirac(h, s, ns, kappa, nsp=nsp, nsq=nsq, orthogonal_to=core)
    keep, grid = _get_keep_grid(ns, nsp, nsq, 1, 2)
    hr, sr = h[grid], s[grid]
    lower = linalg.cholesky(sr, lower=True)
    out = []
    residuals = []
    for sh in targets:
        index = sh.n - sh.l - 1 - core.shape[1]
        if not 0 <= index < roots.n_bound:
            raise ArithmeticError("missing positive-branch virtual")
        p, x, e = roots.get_orbital(index, tolerance=1e-12)
        v = np.r_[p, x][keep]
        residual = hr @ v - e * (sr @ v)
        occupied = core[keep, :]
        residual -= sr @ occupied @ (occupied.T @ residual)
        residuals.append(
            float(linalg.norm(linalg.solve_triangular(lower, residual, lower=True)))
        )
        out.append((p, x, float(e)))
    all_vectors = np.column_stack([core] + [np.r_[p, x] for p, x, _ in out])
    gram = float(
        np.max(abs(all_vectors.T @ s @ all_vectors - np.eye(all_vectors.shape[1])))
    )
    if not gram < 1e-10 or not max(residuals) < 1e-7:
        raise ArithmeticError(f"virtual Gram {gram}, S-dual residuals {residuals}")
    return out, gram, residuals


class ReferenceField(DFSolver):
    """Solve the chosen core, then diagonalize the virtual complement.

    The parent solver receives a temporary orbital carrier. Its original
    SCF energy is never used for a transition. In the fixed control it
    still refers to the legacy fractional-occupation field.
    """

    def __init__(self, *, records, saved, fixed, **kwargs):
        shells = kwargs.pop("subshells")
        virtual = kwargs.pop("virtual_orbital_keys")

        def key(sh):
            return sh.n, sh.kappa

        core = [sh for sh in shells if key(sh) not in virtual]
        if (
            {key(sh): sh.occupation for sh in core} != CORE
            or kwargs["Z"] != 26
            or kwargs["exchange"] != "hf"
            or kwargs["jj_configs"] is not None
            or kwargs["mean_field_coeffs"] is not None
            or kwargs["mean_field_normalization"] is not None
        ):
            raise ValueError("Fe XVII closed-shell control only")
        self.saved = saved
        self.fixed = fixed
        if fixed:
            super().__init__(subshells=shells, virtual_orbital_keys=virtual, **kwargs)
        else:
            super().__init__(subshells=core, **kwargs)
        self.records = records
        all_shells = [
            replace(sh, occupation=float(CORE.get(key(sh), 0))) for sh in shells
        ]
        q = [sh.occupation for sh in all_shells]
        c, norm = weights(q)
        kwargs.update(mean_field_coeffs=c, mean_field_normalization=norm)
        self.probe = DFSolver(
            subshells=all_shells, virtual_orbital_keys=virtual, **kwargs
        )

    def install_physics_grid(self, **kwargs):
        self.probe.install_physics_grid(**kwargs)
        return super().install_physics_grid(**kwargs)

    def solve(self, **kwargs):
        if self.fixed:
            if self.saved:
                self.seed_orbitals = self.saved[-1]
        elif getattr(self, "seed_orbitals", None) is not None:
            self.seed_orbitals = {
                k: [v for v in rows if v[2] > 0]
                for k, rows in self.seed_orbitals.items()
                if any(v[2] > 0 for v in rows)
            }
        result = super().solve(**kwargs)
        if not result.converged:
            raise ArithmeticError("unconverged occupied field")
        f = self.probe
        if self.fixed:
            self.saved[:] = [result.orbitals_raw]
        if (
            f.N_electrons != 10
            or not np.isclose(
                self.N_electrons, 10.012 if self.fixed else 10.0, rtol=0, atol=1e-12
            )
            or not np.array_equal(f.t, self.t)
        ):
            raise ArithmeticError("field or grid drift")
        f._precompute_angular_coefficients(None)
        bd = f.bsp_data
        ns = bd["ns"]
        occupied = {}
        for key, (p, x, occ) in result.orbitals_by_subshell().items():
            if key in CORE:
                occupied.setdefault(key[1], []).append((p, x, occ))
        raw = {k: list(rows) for k, rows in occupied.items()}
        orbital_energies = dict(result.orbital_energies)
        log = {}
        for k in sorted({sh.kappa for sh in f.subshells}):
            idx = [
                i
                for i, sh in enumerate(f.subshells)
                if sh.kappa == k and sh.occupation == 0
            ]
            targets = [f.subshells[i] for i in idx]
            h, s = build_dirac_matrices(ns, k, f.Z, bd, f._nuclear_potential)
            pp, qq, pq, qp = f._build_hf_matrix_dbsr(idx[0], occupied)
            h += np.block([[pp, pq], [qp, qq]])
            cols = [np.r_[p, q] for p, q, _ in raw.get(k, ())]
            core = np.column_stack(cols) if cols else np.empty((2 * ns, 0))
            orbitals, gram, residuals = complement(h, s, core, k, bd, targets)
            for sh, (p, q, e) in zip(targets, orbitals, strict=True):
                orbital_energies[sh.label] = e
                raw.setdefault(k, []).append((p, q, 0.0))
            log[str(k)] = dict(
                gram=gram, residuals=residuals, roots=[sh.n for sh in targets]
            )
        record = dict(
            iterations=result.iterations,
            residual=result.residual,
            channels=log,
            orbital_Ha=orbital_energies,
        )
        if self.fixed:
            # The legacy occupation-product SCF energy is not a 10e CI energy.
            record.update(
                scf_Ha=result.total_energy,
                optimized_electrons=self.N_electrons,
                reference_radial=digest(result),
            )
        else:
            record.update(core_Ha=result.total_energy)
        self.records.append(record)
        return replace(
            result,
            subshells=f.subshells,
            orbital_energies=orbital_energies,
            orbitals_raw=raw,
        )


def digest(result):
    from atomx.numerics.bspline.dirac_assembly import canonicalize_radial_phase
    from atomx.numerics.radial_workspace import workspace_arrays

    h = hashlib.sha256()
    for a in workspace_arrays(result._bsp_data):
        h.update(np.asarray(a, dtype="<f8").tobytes())
    for nk, (p, q, _) in sorted(result.orbitals_by_subshell().items()):
        h.update(repr(nk).encode())
        h.update(np.array(canonicalize_radial_phase(p, q), dtype="<f8").tobytes())
    return h.hexdigest()


def run(name):
    """Retain the pinned entry point. Historical solves also need the old runner."""
    kb.verify_solver()
    return run_live(name)


def run_live(name):
    """Compute with the loaded solver. Never label this as an archived run."""
    if name not in MODELS:
        raise ValueError("unknown model")
    if not hasattr(sd.MCDHFSolver, "_make_df_initializer"):
        raise RuntimeError("historical solver requires the matching runner from 3fd7850b")
    fixed = name.startswith("fixed_")
    name = name.removeprefix("fixed_")
    records = []
    saved = []

    class FieldSolver(sd.MCDHFSolver):
        def _make_df_initializer(self, **options):
            return ReferenceField(records=records, saved=saved, fixed=fixed, **options)

    load = os.getloadavg()[0]
    start = time.perf_counter()
    cpu = time.process_time()
    solver = FieldSolver(
        Z=26,
        csfs=sd.space(name),
        ns=113,
        ks=9,
        include_breit=True,
        include_qed=True,
        qed_se_method="auto",
        radial_optimization="fac_frozen",
        exchange_contraction="orbital",
        max_determinants=3000,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        r = solver.solve(max_iter=40, scf_tol=1e-5)
    if not (
        r.converged
        and r.solver_diagnostics["_inner_converged"]
        and r.solver_diagnostics["_breit_mode"] == "operator"
        and r.state_J2[0] == 0
        and r.state_parity[0] == 1
        and np.all(np.diff(r.state_energies) >= 0)
    ):
        raise ArithmeticError("Fe XVII CI did not converge")
    elapsed = time.perf_counter() - start
    result = sd.optical(r, name)
    if name == "s":
        result["oracle"] = attachment_oracle(r, fixed)
    result.update(
        records=records,
        clock=dict(
            structure=elapsed,
            wall=time.perf_counter() - start,
            cpu=time.process_time() - cpu,
            load=[load, os.getloadavg()[0]],
            affinity=sorted(os.sched_getaffinity(0)),
            peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
        warnings=sorted(set(str(x.message) for x in caught)),
    )
    return result


def attachment_oracle(result, fixed):
    """Check the core and all 12 attached-electron states by Slater-Condon action."""
    from atomx.physics.csf.matrix import build_ci_matrix

    def matrix(csfs):
        return build_ci_matrix(
            csfs,
            result.orbitals_dict,
            None,
            result.bsp_data,
            26,
            result.bsp_data["ns"],
            nuclear_potential=result._nuclear_potential,
            include_breit=False,
            angular_storage="streamed",
        )

    neutral = [c for c in result.csfs if (c.total_J2, c.parity) == (0, 1)]
    block = matrix(neutral)
    if len(neutral) != 7 or (not fixed and np.max(abs(block[1:, 0])) > 1e-7):
        raise ArithmeticError(f"nonstationary core singles {block[1:, 0]}")
    cfg = sd.ref.configs(4)[0]
    attached = [c for v in kb.VIRTUAL for c in sd.enumerate_jj_csfs(f"{cfg} {v}1")]
    labels = []
    for c in attached:
        (sh,) = [s for s in c.subshells if s.n > 2 and s.occupation == 1]
        labels.append(sh.label)
    h = matrix(attached) - np.eye(len(labels)) * block[0, 0]
    target = np.diag([result.orbital_energies[label] for label in labels])
    np.testing.assert_allclose(h, target, atol=1e-8, rtol=0)
    return dict(
        labels=labels,
        core_Ha=float(block[0, 0]),
        singles_Ha=block[1:, 0].tolist(),
        operator_Ha=h.tolist(),
    )


def metrics(case, name, reference):
    selected = sd.select(case, name)
    score = sd.score(selected)
    velocity_f = [q["f"] * q["velocity_over_length"] for q in selected]
    dg = float((case["ground_Ha"] - reference["ground_Ha"]) * sd.HARTREE_EV)

    # Match by principal shell, parity, J and energy rank within that shell.
    # Global row numbers can and do change near crossings of different symmetries.
    def labels(raw):
        shells = {}
        ids = {}
        for row in sorted(raw["lines"], key=lambda x: x["energy"]):
            shell = max(row["weights"], key=row["weights"].get)
            shells[shell] = shells.get(shell, 0) + 1
            ids[row["upper"]] = f"{shell}.{shells[shell]}"
        return ids

    old = labels(reference)
    new = labels(case)
    prev = sd.select(reference, name)
    if [old[r["upper"]] for r in prev] != [new[r["upper"]] for r in selected] or sorted(
        old.values()
    ) != sorted(new.values()):
        raise ValueError("changed shell or doublet identity")
    changes = [r["energy"] - q["energy"] for r, q in zip(selected, prev, strict=True)]
    return dict(
        score,
        velocity_f=velocity_f,
        velocity_ratio=velocity_f[3] / velocity_f[2],
        wall=case["clock"]["wall"],
        ground_shift=dg,
        upper_shift=(dg + np.array(changes)).tolist(),
        roots=list(new.values()),
    )


def field_checks(case, fixed):
    records = case["records"]
    if (
        len(records) != case["iterations"]
        or records[-1]["residual"] != case["inner_residual"]
    ):
        raise ValueError("incomplete reference sweeps")
    roots = {str(k): [] for k in (-4, -3, -2, -1, 1, 2, 3)}
    for v in kb.VIRTUAL:
        n, l = int(v[0]), "spdf".index(v[1])
        roots[str(-1 - l)].append(n)
        if l:
            roots[str(l)].append(n)
    for r in records:
        if not (
            np.isfinite(r["scf_Ha" if fixed else "core_Ha"])
            and 0 <= r["residual"] < 1e-5
            and len(r["orbital_Ha"]) == 16
            and all(-np.inf < x < 0 for x in r["orbital_Ha"].values())
            and set(r["channels"]) == set(roots)
        ):
            raise ValueError("reference SCF")
        for k, info in r["channels"].items():
            if not (
                0 <= info["gram"] < 1e-10
                and info["roots"] == roots[k]
                and len(info["residuals"]) == len(roots[k])
                and all(0 <= x < 1e-7 for x in info["residuals"])
            ):
                raise ValueError("constrained orbital identity")


MODELS = ("s", "d4", "fixed_s", "fixed_d4")


def validate_oracle(case, fixed):
    check = case["oracle"]
    ref = case["records"][-1]
    singles = np.array(check["singles_Ha"])
    expected = [
        shell.label
        for v in kb.VIRTUAL
        for c in sd.enumerate_jj_csfs(f"{sd.ref.configs(4)[0]} {v}1")
        for shell in c.subshells
        if shell.n > 2 and shell.occupation == 1
    ]
    if (
        check["labels"] != expected
        or len(check["labels"]) != 12
        or len(set(check["labels"])) != 12
        or singles.shape != (6,)
        or not np.isfinite(singles).all()
        or not np.isfinite(check["core_Ha"])
    ):
        raise ValueError("closed-core reference")
    if not fixed:
        if np.max(abs(singles)) >= 1e-7:
            raise ValueError("core stationarity")
        np.testing.assert_allclose(check["core_Ha"], ref["core_Ha"], atol=1e-8, rtol=0)
    energies = [ref["orbital_Ha"][label] for label in check["labels"]]
    np.testing.assert_allclose(
        check["operator_Ha"], np.diag(energies), atol=1e-8, rtol=0
    )


def summary(data):
    raw = (sd.HERE / "fe_double.json").read_bytes()
    reference = (sd.HERE / "fe_balance.json").read_bytes()
    if (
        data["base"] != kb.BASE
        or data["solver_sha256"] != kb.SOLVER_DIGEST
        or data["previous"] != sd.ref.fac_pair.sha(raw)
        or data["legacy_control"] != sd.ref.fac_pair.sha(reference)
        or data["source"] != sd.ref.source_values()
        or set(data["runs"]) != set(MODELS)
    ):
        raise ValueError("solver or experimental identity")
    previous = json.loads(raw)["runs"]
    control = json.loads(reference)["runs"]["d4"]
    if data["runs"]["s"]["radial"] == data["runs"]["fixed_s"]["radial"]:
        raise ValueError("indistinguishable occupied and virtual snapshots")
    results = {}
    for key, case in data["runs"].items():
        fixed = key.startswith("fixed_")
        name = key.removeprefix("fixed_")
        field_checks(case, fixed)
        if fixed and (
            case["records"][-1]["reference_radial"] != control["radial"]
            or any(
                not abs(r["optimized_electrons"] - 10.012) <= 1e-12
                for r in case["records"]
            )
        ):
            raise ValueError("changed old occupied orbitals")
        orig = previous[name]
        shared = data["runs"]["fixed_s" if fixed else "s"]
        if (
            case["radial"] != shared["radial"]
            or case["records"] != shared["records"]
            or case["warnings"] != orig["warnings"]
        ):
            raise ValueError("changed orbital snapshot")
        if name == "s":
            validate_oracle(case, fixed)
        results["old_" + name] = metrics(orig, name, orig)
        results[key] = metrics(case, name, orig)
    return results


def assemble(folder):
    kb.verify_solver()
    data = dict(
        previous=sd.ref.fac_pair.sha((sd.HERE / "fe_double.json").read_bytes()),
        legacy_control=sd.ref.fac_pair.sha((sd.HERE / "fe_balance.json").read_bytes()),
        source=sd.ref.source_values(),
        base=kb.BASE,
        solver_sha256=kb.SOLVER_DIGEST,
        runs={
            name: json.loads((folder / (name + ".json")).read_bytes())
            for name in MODELS
        },
    )
    return dict(data, report=summary(data))


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", choices=MODELS, help="historical solver and runner only")
    p.add_argument("--live", choices=MODELS, help="compute with current solver on stdout")
    p.add_argument("--folder", type=Path)
    p.add_argument("--combine", type=Path)
    args = p.parse_args()
    if args.live:
        if args.folder or args.run or args.combine:
            p.error("--live cannot write to the historical run folder")
        from atomx.methods.csf import solver

        sources = {
            module.__name__: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
            for module in (solver, sd, kb)
        }
        sources["fe_virtual"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        data = dict(live=args.live, sources=sources, result=run_live(args.live))
        print(json.dumps(data, allow_nan=False, indent=2))
    elif args.folder:
        if bool(args.run) == bool(args.combine):
            p.error("choose either --run or --combine")
        if args.run:
            result = run(args.run)
            target = args.folder / (args.run + ".json")
        else:
            result = assemble(args.folder)
            target = args.combine
        target.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    elif args.run or args.combine:
        p.error("a run folder is required")
    else:
        data = json.loads((sd.HERE / "fe_virtual.json").read_bytes())
        report = summary(data)
        if report != data["report"]:
            raise ValueError("changed metrics")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
