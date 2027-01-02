"""NiO PBE d+p+s. Rebuild the full matrix hybridization and fold the empty shell."""

import argparse
import json
import os
import re
import resource
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import scipy
from scipy import sparse

from atomx.embedding import abacus_hr as ah
from atomx.embedding import charge_transfer_multiplet as ct
from atomx.embedding import core_spectra as cs
from atomx.embedding import particle_response
from atomx.embedding import wannier_l23 as wl
from docs.spectra_strategy import check_thermal as base
from docs.spectra_strategy import ligand

OUTPUT = Path(__file__).with_suffix(".json")
TOL = 1e-9


def adj(x):
    return x.conj().swapaxes(-1, -2)


def shell(e, v):
    """First full block of a bath with columns of V labelled by host mode."""
    if (
        e.ndim != 1
        or not np.all(np.isfinite(e))
        or not np.all(np.isfinite(v))
        or v.shape != (5, len(e))
        or not (np.all(e < 0) or np.all(e > 0))
    ):
        raise ValueError("separate the positive and negative bath poles")
    q, t, s = wl._polar_shell(adj(v))
    if len(s) != 5 or s.min() < 1e-10:
        raise ValueError("rank deficient bath")
    b = adj(q) @ (e[:, None] * q)
    poles, u = np.linalg.eigh((b + adj(b)) / 2)
    v0 = adj(t) @ u
    errors = [
        np.linalg.norm((v * e**j) @ adj(v) - (v0 * poles**j) @ adj(v0))
        for j in range(3)
    ]
    if max(errors[:2]) > 1e-10:
        raise ValueError("hybridization moment mismatch")
    # A fixed imaginary-axis diagnostic, independent of all spectroscopic fits.
    direct = (v / (0.15j - e)) @ adj(v)
    compressed = (v0 / (0.15j - poles)) @ adj(v0)
    return (
        np.diag(poles),
        v0,
        dict(
            modes=len(e),
            range_eV=[e.min(), e.max()],
            V2_eV2=np.sum(abs(v) ** 2, axis=1).tolist(),
            near_EF_V2_eV2=float(np.sum(abs(v[:, abs(e) < 0.5]) ** 2)),
            above_8_V2_eV2=float(np.sum(abs(v[:, e > 8]) ** 2)),
            moment_errors=errors,
            relative_error_at_015i=np.linalg.norm(direct - compressed)
            / np.linalg.norm(direct),
            sites_eV=poles.tolist(),
        ),
    )


def trials(rho, layout, atom, ell):
    cols = []
    for m in range(2 * ell + 1):
        idx = [
            i
            for i, (a, _, l, _, mm) in enumerate(layout.labels)
            if (a, l, mm) == (atom, ell, m)
        ]
        u = np.linalg.eigh(rho[np.ix_(idx, idx)])[1][:, -1]
        col = np.zeros(len(rho), complex)
        col[idx] = u
        cols.append(col)
    return np.column_stack(cols)


def encode(a):
    return [a.real.tolist(), a.imag.tolist()]


def extract(run):
    """Use the original 8³ grid, no Fourier interpolation or broadened Gamma."""
    out = run / "OUT.NiO_PM"
    orbital_dir = Path(
        re.search(r"^orbital_dir\s+(\S+)", (run / "INPUT").read_text(), re.M)[1]
    )
    orbs = [
        orbital_dir / f
        for f in re.findall(r"^(\S+\.orb)$", (run / "STRU").read_text(), re.M)
    ]
    hr, sr = ah.hr_sr_paths(out)
    files = [
        run / "INPUT",
        run / "KPT",
        run / "STRU",
        out / "running_scf.log",
        hr,
        sr,
        *orbs,
    ]
    hashes = {f.name: base.sha(f) for f in files}
    layout = ah.parse_layout(run / "STRU", orbital_dir)
    if [s for s, _ in layout.atoms] != ["Ni", "O"]:
        raise ValueError("expected NiO primitive cell")
    ks = wl.mp_grid((8,) * 3)
    h, sm = ah.lowdin_hk(ah.read_csr(hr), ah.read_csr(sr), ks)
    e, u = np.linalg.eigh(h)
    n = wl._n_occupied(out, layout)
    mu = ah.fermi_level(e, 2 * n)
    occ = e < mu
    if n != 12 or occ.sum() != n * len(ks):
        raise ValueError("ambiguous filling")

    def density(mask):
        vec = u * mask[:, None, :]
        return (vec @ adj(vec)).mean(axis=0)

    full = density(occ)
    d = ah.natural_d_from_density(full, layout, 0)[0]
    pd = np.column_stack((trials(full, layout, 1, 1), d))
    weight = (abs(adj(u) @ pd) ** 2).sum(2).mean(0)
    lo = int(np.argmax(np.convolve(weight, np.ones(8), mode="valid")))
    empty = density((e > mu) & (e < mu + 16.0))
    g = np.column_stack((pd, trials(empty, layout, 0, 0), trials(empty, layout, 0, 1)))
    bands = slice(lo, lo + 16)
    left, sv, right = np.linalg.svd(adj(u[:, :, bands]) @ g, full_matrices=False)
    if sv.min() < 1e-6:
        raise ValueError("rank deficient projector")
    w = left @ right
    np.testing.assert_allclose(adj(w) @ w - np.eye(12), 0, atol=1e-12)
    hk = (adj(w) * (e[:, bands] - mu)[:, None, :]) @ w
    hk = (hk + adj(hk)) / 2
    ix = np.r_[0:3, 8:12]
    hd = hk[:, 3:8, 3:8].mean(axis=0)
    eps, b = np.linalg.eigh(hk[:, ix][:, :, ix])
    v = (hk[:, 3:8, ix] @ b).transpose(1, 0, 2).reshape(5, -1) / np.sqrt(len(ks))
    eps = eps.ravel()
    if np.any(abs(eps) < 1e-9):
        raise ValueError("ambiguous host occupation")
    fermi = re.findall(r"EFERMI\s*=\s*([\d.]+)", (out / "running_scf.log").read_text())
    info = dict(
        source_sha256=hashes,
        fermi_scf_eV=float(fermi[-1]),
        mu_eV=mu,
        ks_gap_eV=e[:, n].min() - e[:, n - 1].max(),
        ks_non_twelve_filled_k=int(np.count_nonzero(occ.sum(1) != n)),
        n_occ_bands=n,
        ks_electrons=float(2 * occ.sum() / len(ks)),
        min_overlap=1.0 / np.linalg.eigvalsh(sm).max() ** 2,
        min_singular=sv.min(),
        n_k=len(ks),
        window=[lo, lo + 16],
        n_d=float(2 * (abs(w[:, :, 3:8]) ** 2 * occ[:, bands, None]).sum() / len(ks)),
        host_non_three_filled_k=int(
            np.count_nonzero((eps.reshape(-1, 7) < 0).sum(1) != 3)
        ),
        ten_Dq_eV=float(
            hd.diagonal()[[0, 3]].mean().real - hd.diagonal()[[1, 2, 4]].mean().real
        ),
    )
    mats = {"pd_h_d": encode(hd)}
    for name, mask in (("hole", eps < 0), ("particle", eps > 0)):
        block, hop, info[name] = shell(eps[mask], v[:, mask])
        if name == "hole":
            mats.update(pd_h_L=encode(block), pd_V_dL=encode(hop))
        else:
            mats.update(h_empty=encode(block), v_empty=encode(hop))
    if hashes != {f.name: base.sha(f) for f in files}:
        raise ValueError("input drift")
    return dict(projection=info, matrices=mats)


def prepare(data, add_particle):
    params, common = ligand.inputs()
    mats = data["matrices"]
    config = {**params, **mats, "nd": data["projection"]["n_d"]}
    setup = ligand.model(config, common)

    def decode(name):
        x, y = np.asarray(mats[name])
        return x + 1j * y

    particle = [(decode("h_empty"), decode("v_empty"))] if add_particle else None
    field = 6 * common["J2_eV"]
    pair = [
        replace(b, spin_field=field, particle_chain=particle)
        for b in (setup.initial, setup.final)
    ]
    si, sf = [
        ct.ras_states_ph(
            8, nc, 2, 1, int(add_particle), max_particles=int(add_particle)
        )
        for nc in (6, 5)
    ]
    if (len(si), len(sf)) != ((5890, 8820) if add_particle else (190, 120)):
        raise ValueError("wrong particle RAS")
    return ct.prepare_l23_blocks(
        si, sf, *pair, n_ground=len(si), initial_solver="dense"
    )


def absorption(p):
    def scan(axis, cut=1e9):
        return p.l23_spectrum(
            omega_eV=axis,
            gamma_l3_eV=0.30,
            gamma_l2_eV=0.60,
            l3_l2_split_eV=cut,
            n_lanczos=1600,
        )

    axis = np.arange(-150.0, 150.0, 0.05)
    y = scan(axis).spectrum
    onset = axis[np.argmax(y >= 0.05 * y.max())]
    zeta = ligand.inputs()[1]["final"]["zeta_p"]
    axis = np.arange(onset - 8, onset + 1.5 * zeta + 25, 0.02)
    split = ligand.api.split_point(axis, scan(axis).spectrum, onset, zeta)
    return scan(axis, split), split


def compare(p, x, split, sites):
    """Check all complex final channels at L3 and a fixed set of absorption points."""
    h = p._Hf
    keep = 120
    axis = x.omega_eV
    l3 = np.argmax(x.spectrum * (axis < split))
    l2 = np.argmax(x.spectrum * (axis >= split))
    indices = np.unique(np.r_[np.arange(0, len(axis), 150), l3, l2, len(axis) - 1])
    dyn = np.zeros(len(indices))
    fold = particle_response.ParticleResponse(h, keep, sites)
    dipoles = [
        cs._one_body_sparse(
            p._st_i,
            p._st_f,
            [(d, c, v) for (d, c, j), v in ct.dipole_cubic().items() if j == k],
        )
        for k in (-1, 0, 1)
    ]

    def emit(psi):
        return p._Vi.conj().T @ np.hstack([d.conj().T @ psi for d in dipoles])

    order = np.r_[keep : h.shape[0], :keep]
    ordered = h[order][:, order].tocsc()
    losses, weights = [], []
    err_amp = err_res = direct_q = interference = src_q = 0.0
    for g, w in enumerate(p.ground_weights):
        a = np.column_stack([d @ p._Vi[:, g] for d in dipoles])
        ligand.error(a, np.column_stack(p._incoming[g]))
        src_q += w * np.linalg.norm(a[keep:]) ** 2
        for j, i in enumerate(indices):
            z = p._Ei[g] + axis[i] + (0.15j if axis[i] < split else 0.30j)
            psi, bg, res = fold(z, a)
            dyn[j] -= w * np.vdot(a, psi).imag / np.pi
            err_res = max(err_res, res)
            if i != l3:
                continue
            mat = z * sparse.eye(len(order), format="csc") - ordered
            direct = np.empty_like(a)
            direct[order] = sparse.linalg.spsolve(mat, a[order], permc_spec="NATURAL")
            err_res = max(err_res, ligand.error(z * direct - h @ direct, a))
            amp, b = emit(psi), emit(bg)
            explicit = emit(direct)
            err_amp = max(err_amp, ligand.error(amp, explicit))
            direct_q += w * np.linalg.norm(b) ** 2
            interference += 2 * w * np.vdot(amp - b, b).real
            weights.append(w * (abs(explicit) ** 2).sum(1))
            losses.append(p._Ei - p._Ei[g])
    y = sum(
        ct._loss_kernel(base.LOSS, e, 0.1 / np.sqrt(8 * np.log(2))) @ w
        for e, w in zip(losses, weights, strict=True)
    )
    loss = np.concatenate(losses)
    idx = np.argsort(loss, kind="stable")
    r = ct.RIXSResult(
        np.array([axis[l3]]),
        base.LOSS,
        y[None, :],
        loss[idx],
        np.concatenate(weights)[None, idx],
    )
    return r, dict(
        max_complex_error=err_amp,
        residual=err_res,
        amplitudes=len(loss) * 9,
        xas_indices=indices.tolist(),
        xas_error=ligand.error(dyn, x.spectrum[indices]),
        direct_q=direct_q,
        interference=interference,
        source_q_fraction=src_q / x.sum_rule,
    )


def measurement():
    (e, y, _), record = ligand.experiment()
    rel = e - e[np.argmax(y)]
    peaks = base.find_peaks(y * ((rel > 14) & (rel < 21)), prominence=0.005 * y.max())[
        0
    ]
    a, b = sorted(sorted(peaks, key=lambda i: -y[i])[:2])
    record.update(
        split_eV=e[b] - e[a],
        ratio=y[b] / y[a],
        peaks_eV=e[[a, b]].tolist(),
        steps_between_eV=np.diff(e[a : b + 1]).tolist(),
    )
    return record


def run(data):
    small = prepare(data, False)
    x, split = absorption(small)
    i = np.argmax(x.spectrum * (x.omega_eV < split))
    r = small.rixs_map(
        omega_in_eV=x.omega_eV[[i]],
        loss_eV=base.LOSS,
        gamma_core_eV=0.30,
        loss_fwhm_eV=0.10,
        n_final=small.dims[0],
    )

    def summarize(p, x, r):
        weighted = abs(p._Vi[:, : len(p.ground_weights)]) ** 2 @ p.ground_weights
        return dict(
            features=base.features(x, r),
            digest=base.numeric(*base.arrays(x, r)),
            n_d=float(weighted @ ct.d_number_diagonal(p._st_i)),
            particle_occupation=weighted[190:].sum(),
        )

    baseline = summarize(small, x, r)
    large = prepare(data, True)
    for k in ("_st_i", "_st_f"):
        states = getattr(small, k)
        if getattr(large, k)[: len(states)] != states:
            raise ValueError("different determinant order")
    delta_h = {}
    for k in ("_Hi", "_Hf"):
        h = getattr(small, k)
        n = h.shape[0]
        delta_h[k] = ligand.error(getattr(large, k)[:n, :n].toarray(), h.toarray())
    x, split = absorption(large)
    sites = np.repeat(data["projection"]["particle"]["sites_eV"], 2)
    r, checks = compare(large, x, split, sites)
    checks["retained_block_error_eV"] = delta_h
    error = 0.0
    for i in range(0, large.dims[0], 100):
        vec = large._Vi[:, i : i + 100]
        residual = large._Hi @ vec - vec * large._Ei[i : i + 100]
        error = max(error, float(np.linalg.norm(residual, axis=0).max()))
    if error > TOL:
        raise ArithmeticError("valence root residual")
    checks["max_root_l2_eV"] = error
    return dict(removed=baseline, explicit=summarize(large, x, r), check=checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", type=Path, help="Rebuild PBE projection from local NiO_PM"
    )
    parser.add_argument("--experiment", action="store_true")
    args = parser.parse_args()

    def sources():
        files = [
            __file__,
            ct.__file__,
            cs.__file__,
            particle_response.__file__,
            wl.__file__,
            ah.__file__,
            base.__file__,
            ligand.__file__,
            ligand.INPUT,
            base.INPUT,
            ligand.api.__file__,
            base.fp.__file__,
        ]
        return {Path(f).name: base.sha(Path(f)) for f in files}

    before = sources()
    t, c = time.perf_counter(), time.process_time()
    if args.run:
        data = extract(args.run)
    else:
        stored = json.loads(OUTPUT.read_bytes())
        data = {k: stored[k] for k in ("matrices", "projection")}
    result = dict(
        data,
        sources=before,
        numpy=np.__version__,
        scipy=scipy.__version__,
        cpu=sorted(os.sched_getaffinity(0)),
        tol=TOL,
        load_before=os.getloadavg()[0],
    )
    if args.experiment:
        result["observation"] = measurement()
    result.update(run(data))
    if before != sources():
        raise ValueError("source drift")
    result.update(
        load_after=os.getloadavg()[0],
        wall_s=time.perf_counter() - t,
        cpu_s=time.process_time() - c,
        peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
