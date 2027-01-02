"""NiO d8 control. Statistical free-ion configuration centres and form factors.

Use the same explicit-method route as ct.dirac_fock_ion. Atom._solve_method
sets the statistical jj ensemble. DiracFock.basis_order (9) sets the actual
spline order even though the legacy caller requested Basis(ks=11).
Ni3+ energies supply only approximate charge-sector origins. No material
relaxation, absolute crystal binding energies or instrument response.
"""

import hashlib
import json
import os
import resource
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.special import spherical_jn

from atomx import Atom, Basis
from atomx.embedding import charge_transfer_multiplet as ct
from atomx.methods.dirac_fock import DiracFock
from atomx.numerics.radial_workspace import eval_orbital_pair, workspace_arrays
from atomx.properties.transitions.multipole import radial_eL
from atomx.types import NuclearModel
from docs.spectra_strategy import check_thermal as base

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).with_suffix(".json")
INPUT_SHA = "ea1dff72ce7a477d2feef0d0835ec12f5925affa512e440e63b123391b032a69"
Q = (1e-4, 1.0, 3.0)
# name -> nominal d count, 2p count, determinant dimension
SECTORS = {
    "initial": (8, 6, 45),
    "core": (8, 5, 60),
    "hole": (7, 5, 270),
    "valence": (7, 6, 120),
}


def sources():
    paths = [
        Path(__file__),
        base.INPUT,
        Path(base.__file__),
        Path(ct.__file__),
        *(
            ROOT / "src/atomx" / name
            for name in (
                "atom.py",
                "methods/dirac_fock.py",
                "config/jj_coupling.py",
                "numerics/bspline/dirac_assembly.py",
                "numerics/radial_workspace.py",
                "properties/transitions/multipole.py",
            )
        ),
    ]
    if base.sha(base.INPUT) != INPUT_SHA:
        raise ValueError("changed NiO cluster input")
    return {p.resolve().relative_to(ROOT).as_posix(): base.sha(p) for p in paths}


def solve(n, p):
    d = n + 6 - p
    cfg = f"1s2 2s2 2p{p} 3s2 3p6 3d{d}"
    ion = Atom(
        28,
        config=cfg,
        charge=10 - n,
        engine="bspline",
        basis=Basis(ns=120, ks=11, r_max=60.0),
    )
    method = DiracFock(
        nuclear=NuclearModel.POINT, basis_order=9, breit=False, qed=False
    )
    result = ion.solve(method, tol=1e-5, max_iter=120).result
    state = result.radial_state
    ws = state.correction_workspace()
    if (
        not result.converged
        or result.residual > 1e-5
        or ws["ks"] != 9
        or ws["ns"] != 120
        or not np.isclose(sum(o.occupation for o in result.subshells), 18 + n)
    ):
        raise ValueError(f"wrong basis or unconverged ion {cfg}")
    digest = hashlib.sha256()
    for key, waves in sorted(state.orbitals.items()):
        digest.update(repr(key).encode())
        for wave in waves:
            digest.update(np.asarray(wave, dtype="<f8").tobytes())
    row = dict(
        config=cfg,
        charge=10 - n,
        energy_Ha=result.total_energy,
        iterations=result.iterations,
        residual=result.residual,
        orbital_sha256=digest.hexdigest(),
        overlap_error=result.energy_components["max_same_kappa_overlap"],
    )
    return state, row


def form_factors(state):
    """LS reduction of four signed Dirac pair densities before any squaring.

    The degeneracies specify an average radial function, not allowed jj
    transitions. The downstream LS tensor imposes angular selection rules.
    """
    ws = state.correction_workspace()
    r, w = workspace_arrays(ws)
    pairs = []
    for kp in (1, -2):
        for kd in (2, -3):
            u, v = state.orbitals[(2, kp)], state.orbitals[(3, kd)]
            if any(a[0][np.argmax(abs(a[0]))] <= 0 for a in (u, v)):
                raise ValueError("unexpected spinor phase")
            p, s = eval_orbital_pair(*u, ws)
            d, t = eval_orbital_pair(*v, ws)
            rho = w * (p * d + s * t)
            # Do not take an absolute value at finite q.
            moments = [radial_eL(*u, *v, ws, L=L) for L in (1, 3)]
            j = [
                [float(np.sum(rho * spherical_jn(L, q * r))) for L in (1, 3)] for q in Q
            ]
            pairs.append(
                dict(
                    kappa_p=kp,
                    kappa_d=kd,
                    weight=4 * abs(kp * kd),
                    moments=moments,
                    form_factors=j,
                )
            )

    def average(key):
        return np.average(
            [a[key] for a in pairs], axis=0, weights=[a["weight"] for a in pairs]
        )

    j = average("form_factors")
    m1, m3 = average("moments")
    ref = json.loads(base.INPUT.read_bytes())["final"]["r_dp_a0"]
    np.testing.assert_allclose(m1, ref, rtol=0, atol=1e-9)
    np.testing.assert_allclose(
        j[0], [Q[0] * m1 / 3, Q[0] ** 3 * m3 / 105], rtol=2e-9, atol=0
    )
    return dict(
        points=[
            dict(q_bohr_inv=q, radial_l1=a, radial_l3=b)
            for q, (a, b) in zip(Q, j, strict=True)
        ],
        pairs=pairs,
        r_dp_a0=m1,
        r3_dp_a0_cubed=m3,
        archived_r_dp_a0=ref,
    )


def centres():
    initial, final, _ = base.blocks()
    result = {}
    for key, (n, p, dim) in SECTORS.items():
        masks = ct.ras_states(n, p, 0, False)
        h = ct.build_block(masks, initial if p == 6 else final)
        trace = h.diagonal().sum()
        if h.shape != (dim, dim) or abs(trace.imag) > 1e-10:
            raise ValueError("wrong NiO multiplet block")
        result[key] = float(trace.real / dim)
    return result


def offsets(ions, traces):
    """Replace each trace centre once, preserving all within-sector splittings."""
    zero = ions["initial"]["energy_Ha"]
    relative = {key: (ions[key]["energy_Ha"] - zero) * ct.HARTREE_EV for key in SECTORS}
    shift = {key: relative[key] - (traces[key] - traces["initial"]) for key in SECTORS}
    return dict(
        relative_DF_eV=relative,
        cluster_trace_eV=traces,
        sector_shift_eV=shift,
        delta_scf_eV=relative["core"],
        core_offset_eV=shift["core"],
        xps_offset_eV=shift["hole"],
        xes_offset_eV=shift["hole"] - shift["valence"],
    )


def run():
    start, cpu = time.perf_counter(), time.process_time()
    d = dict(
        sources=sources(),
        ions={},
        load_before=os.getloadavg()[0],
        basis=dict(
            ns=120,
            ks=9,
            r_max_a0=60,
            explicit_method=True,
            nuclear="point",
            averaging="statistical",
            breit=False,
            qed=False,
        ),
        numpy=np.__version__,
        scipy=scipy.__version__,
    )
    for key, (n, p, _) in SECTORS.items():
        state, d["ions"][key] = solve(n, p)
        if key == "core":
            d.update(form_factors(state))
    d.update(offsets(d["ions"], centres()))
    if d["sources"] != sources():
        raise ValueError("source drift")
    d.update(
        wall_s=time.perf_counter() - start,
        cpu_s=time.process_time() - cpu,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        load_after=os.getloadavg()[0],
    )
    return d


def load():
    """Read the archived control paired with this script and NiO inputs."""
    row = json.loads(OUTPUT.read_bytes())
    if row["sources"] != sources():
        raise ValueError("radial input, solver or replay script changed")
    return row


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, indent=2, allow_nan=False))
