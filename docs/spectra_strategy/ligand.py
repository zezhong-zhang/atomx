"""NiO L23 with a fixed ligand shell. Compare full and projected core amplitudes."""

import argparse
import json
import os
import resource
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from atomx.embedding import charge_transfer_multiplet as ct
from atomx.embedding import core_spectra as cs
from docs.spectra_strategy import check_thermal as base
from scripts import fp_xas_atomx as api

INPUT = Path(__file__).with_name("ligand_inputs.json")
MODEL = "FP-B-JU-ci"
TOL = 1e-9


def inputs():
    params = json.loads(INPUT.read_bytes())
    if base.sha(base.INPUT) != params["common_sha256"]:
        raise ValueError("inconsistent common NiO input")
    common = json.loads(base.INPUT.read_bytes())
    return params, common


def model(params, common):
    def matrix(key):
        a, b = np.asarray(params[key])
        return a + 1j * b

    return ct.mlft_setup(
        8,
        matrix("pd_h_d"),
        matrix("pd_h_L"),
        matrix("pd_V_dL"),
        ct.ConfigIntegrals(**common["initial"]),
        ct.ConfigIntegrals(**common["final"]),
        U_dd=params["U_dd"],
        U_pd=params["U_pd"],
        n_d_target=params["nd"],
        kappa=common["kappa"],
        kappa_pd=params["kappa_pd"],
        double_counting="delta",
        delta_target=params["delta"],
    )


def spectra(setup, zeta, field):
    """Use the same optimized state for three absorption scans and the final-state sum."""
    bi, bf = [replace(b, spin_field=field) for b in (setup.initial, setup.final)]
    p = ct.prepare_l23(8, bi, bf, with_ligands=True, n_ground=190)
    if p.dims != (190, 120):
        raise ValueError("unexpected ligand RAS")
    axis = np.arange(-150.0, 150.0, 0.05)

    def xas(axis, cut=1e9):
        return p.l23_spectrum(
            omega_eV=axis, gamma_l3_eV=0.30, gamma_l2_eV=0.60, l3_l2_split_eV=cut
        )

    y = xas(axis).spectrum
    onset = float(axis[np.argmax(y >= 0.05 * y.max())])
    axis = np.arange(onset - 8, onset + 1.5 * zeta + 25, 0.02)
    cut = api.split_point(axis, xas(axis).spectrum, onset, zeta)
    x = xas(axis, cut)
    incident = axis[axis < cut][np.argmax(x.spectrum[axis < cut])]
    r = p.rixs_map(
        omega_in_eV=np.array([incident]),
        loss_eV=base.LOSS,
        gamma_core_eV=0.30,
        loss_fwhm_eV=0.10,
        n_final=p.dims[0],
    )
    return p, x, r, cut


def error(observed, expected):
    np.testing.assert_allclose(observed, expected, atol=TOL, rtol=0)
    return float(np.max(np.abs(observed - expected)))


def check(p, x, r, split):
    """Use an independent one-body lift, core inverse and explicit Q optical paths."""
    from atomx.embedding.ligand_response import LigandResponse

    n_valence = p.dims[0]
    h = p._Hf.toarray()
    keep = np.flatnonzero(ct.d_number_diagonal(p._st_f) == 9)
    if len(keep) != 60:
        raise ValueError("expected d9 p5 core sector")
    projection = LigandResponse(h, keep)
    # Keep the same valence eigenframe, including the gauge within multiplets.
    dipoles = np.stack(
        [
            cs._one_body_sparse(
                p._st_i,
                p._st_f,
                [(d, a, v) for (d, a, k), v in ct.dipole_cubic().items() if k == q],
            )
            @ p._Vi
            for q in (-1, 0, 1)
        ],
        axis=2,
    )
    out = dipoles.reshape(len(h), -1)
    exact = np.zeros_like(x.spectrum)
    folded, stripped = exact.copy(), exact.copy()
    all_z = x.omega_eV + 1j * np.where(x.omega_eV < split, 0.15, 0.30)
    loss = np.zeros_like(r.loss_eV)
    sigma = 0.10 / np.sqrt(8 * np.log(2))
    poles, states = np.linalg.eigh(h)
    line_sum, weight_q, max_diff = 0.0, 0.0, 0.0
    totals = dict(full=0.0, no_background=0.0, bare_vertices=0.0)
    direct_q = interference = 0.0
    for g, prob in enumerate(p.ground_weights):
        src = dipoles[:, g, :]
        weight = np.abs(states.conj().T @ src) ** 2
        line_sum += prob * weight.sum()
        weight_q += prob * (weight.sum() - np.linalg.norm(src[keep]) ** 2)
        z = all_z + p._Ei[g]
        exact -= prob / np.pi * ((1 / (z[:, None] - poles)) @ weight.sum(axis=1)).imag
        for i, zz in enumerate(z):
            mat, right, left, bg = projection.fold(zz, src, src)
            both = np.linalg.solve(mat, np.hstack((right, src[keep])))
            folded[i] -= prob / np.pi * np.trace(left @ both[:, :3] + bg).imag
            stripped[i] -= (
                prob / np.pi * np.trace(src[keep].conj().T @ both[:, 3:]).imag
            )

        zz = r.omega_in_eV[0] + p._Ei[g] + 0.15j
        direct = out.conj().T @ np.linalg.solve(zz * np.eye(len(h)) - h, src)
        amp = projection.response(zz, src, out)
        max_diff = max(max_diff, error(amp, direct))
        mat, right, left, bg = projection.fold(zz, src, out)
        bare = out[keep].conj().T @ np.linalg.solve(mat, src[keep])
        for label, a in zip(totals, (amp, amp - bg, bare), strict=True):
            totals[label] += float(prob * np.linalg.norm(a) ** 2)
        direct_q += float(prob * np.linalg.norm(bg) ** 2)
        interference += float(2 * prob * np.vdot(amp - bg, bg).real)
        w = prob * (np.abs(amp.reshape(n_valence, 3, 3)) ** 2).sum(axis=(1, 2))
        residual = r.loss_eV[:, None] - (p._Ei - p._Ei[g])
        loss += (
            np.exp(-0.5 * (residual / sigma) ** 2) @ w / (np.sqrt(2 * np.pi) * sigma)
        )

    error(totals["full"], totals["no_background"] + direct_q + interference)
    return dict(
        direct_q_strength=direct_q,
        q_interference=interference,
        core_retained=len(keep),
        core_eliminated=len(h) - len(keep),
        check_amplitudes=len(p.ground_weights) * 9 * n_valence,
        max_amplitude_error=max_diff,
        xas_points=len(exact),
        max_xas_full_error=error(exact, x.spectrum),
        max_xas_fold_error=error(folded, exact),
        max_rixs_error=error(loss, r.map[0]),
        total_error=error(totals["full"], r.final_weights.sum()),
        osc_error=error(line_sum, x.sum_rule),
        direct_source_q_fraction=float(weight_q / line_sum),
        bare_xas_relative_l2=float(
            np.linalg.norm(stripped - exact) / np.linalg.norm(exact)
        ),
        strength_at_l3=totals,
    )


def experiment():
    """Require the same raw scan before applying the original shape protocol."""
    from scripts.experimental_sources import soft

    path = base.fp.ROOT / base.SCAN
    rec, e, mu = next(iter(soft._nims(path, base.fp.ROOT.parent, "NiO")))
    if (rec["channel"], rec["sha256"], rec["license"]) != (
        "PEY",
        base.RAW,
        "CC-BY-4.0",
    ):
        raise ValueError("wrong BL-11 acquisition")
    w = base.fp.WINDOWS["NiO"]
    meas = base.xray.normalise_l23(
        e,
        mu,
        pre_edge=w["pre"],
        post_edge=w["post"],
        l3_window=w["l3"],
        l2_window=w["l2"],
        step_width_eV=1.0,
    )
    return (meas.energy_eV, meas.mu, w), dict(
        raw=base.RAW,
        data=base.numeric(e, mu),
        points=len(e),
        scan=base.SCAN,
        channel=rec["channel"],
        license=rec["license"],
    )


def verify_archive(folder, params, common, setup):
    if base.export(folder) != common:
        raise ValueError("common NiO sources changed")
    for path, digest in params["source_sha256"].items():
        if base.sha(folder / path) != digest:
            raise ValueError("ligand inputs changed")
    if folder != api.OUT:
        raise ValueError("run this check only with the matching archive directory")
    n, m, zeta, shells, extra = api.mlft_blocks("NiO", MODEL)
    if (n, zeta, shells) != (8, common["final"]["zeta_p"], 1):
        raise ValueError("different L23 source")
    for nc, key in ((6, "initial"), (5, "final")):
        st = ct.ras_states(n, nc, 2, shells)
        lhs, rhs = (ct.build_block(st, getattr(b, key)) for b in (m, setup))
        np.testing.assert_array_equal(lhs.toarray(), rhs.toarray())
    error(extra["Delta_eV"], params["delta"])


def plot(curves, path):
    import matplotlib.pyplot as plt

    fig, (absorb, loss) = plt.subplots(1, 2, figsize=(11, 4.4))
    fig.subplots_adjust(left=0.075, right=0.98, top=0.78, bottom=0.21, wspace=0.25)
    fig.text(
        0.075,
        0.92,
        "NiO    /    Explicit ligand holes and exchange",
        fontsize=16,
        weight="bold",
    )
    fig.text(0.075, 0.85, "Same d–p basis and thermal protocol at 300 K", fontsize=10)
    grid, measured, _ = curves[0][0]
    absorb.plot(grid, measured, color="#202834", lw=1.7, label="BL-11 PEY")
    for i, ((grid, _, y), r) in enumerate(curves):
        style = dict(
            color=("#bf681a", "#007173")[i], label=("No field", "6J₂ field")[i], lw=1.7
        )
        absorb.plot(grid, y, ls=("-", "--")[i], **style)
        win = (r.loss_eV > 0.5) & (r.loss_eV < 3.5)
        loss.plot(r.loss_eV, r.map[0] / r.map[0, win].max(), **style)
    for center in base.DD:
        loss.axvspan(center - 0.15, center + 0.15, color="#98a9bb", alpha=0.22)
    absorb.set(
        xlim=(848, 880),
        xlabel="Aligned photon energy (eV)",
        ylabel="Area-normalized absorption",
    )
    loss.set(
        xlim=(0.5, 3.5),
        ylim=(0, 1.09),
        xlabel="Energy loss (eV)",
        ylabel="Normalized d–d intensity",
    )
    absorb.set_title("A    L₂,₃ absorption", loc="left", weight="bold")
    loss.set_title("B    RIXS at each model’s L₃ maximum", loc="left", weight="bold")
    for ax in (absorb, loss):
        ax.spines[["right", "top"]].set_visible(False)
        ax.legend(frameon=False, fontsize=9)
    fig.text(
        0.075,
        0.041,
        "A   NIMS BL11_Ni-L_001, CC BY 4.0, aligned shapes only.      B   Shading marks the ±0.15 eV test windows.",
        fontsize=9,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--plot", type=Path)
    parser.add_argument("--experiment", action="store_true")
    args = parser.parse_args()
    if args.plot and not args.experiment:
        parser.error("a plot requires the experimental reference")
    from atomx.embedding import ligand_response

    src = [
        __file__,
        ct.__file__,
        cs.__file__,
        ligand_response.__file__,
        api.__file__,
        base.__file__,
        base.fp.__file__,
    ]

    def hashes():
        return {Path(f).name: base.sha(Path(f)) for f in src}

    report = dict(
        sources=hashes(),
        input_sha256=base.sha(INPUT),
        runs={},
        cpu=sorted(os.sched_getaffinity(0)),
        numpy=np.__version__,
        tolerance=TOL,
    )
    if args.experiment:
        ref, report["observation"] = experiment()
    params, common = inputs()
    curves = []
    for label, field in (("zero", 0.0), ("exchange", 6 * common["J2_eV"])):
        before = os.getloadavg()[0]
        tic, cpu = time.perf_counter(), time.process_time()
        setup = model(params, common)
        p, x, r, split = spectra(setup, common["final"]["zeta_p"], field)
        row = dict(
            wall_s=time.perf_counter() - tic,
            cpu_s=time.process_time() - cpu,
            loads=[before, os.getloadavg()[0]],
            field_eV=field,
            split_eV=split,
            digest=base.numeric(*base.arrays(x, r)),
            features=base.features(x, r),
        )
        if not field and args.archive:
            api.OUT = args.archive.resolve()
            verify_archive(api.OUT, params, common, setup)
            report["verified_archive"] = True
        tic = time.perf_counter()
        row["validation"] = check(p, x, r, split)
        row["validation_s"] = time.perf_counter() - tic
        if args.experiment:
            score = base.fp.score_scan("NiO", x.omega_eV, x.spectrum, *ref)
            curves.append((score.pop("_curves"), r))
            row["score"] = score
        report["runs"][label] = row
    if hashes() != report["sources"]:
        raise ValueError("source changed during measurement")
    report["peak_KiB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if args.plot:
        plot(curves, args.plot)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
