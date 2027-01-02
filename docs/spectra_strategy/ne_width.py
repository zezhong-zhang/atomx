"""Ne+ KLL threshold discrimination on the fixed Ne_K continuum. See ne_width.md."""

import json
from pathlib import Path

import numpy as np

from atomx.angular.clebsch import clebsch_gordan
from atomx.angular.csf_hamiltonian import (
    csf_signature,
    nonorthogonal_tensor_terms,
    two_body_angular,
)
from atomx.config.csf import enumerate_jj_csfs
from atomx.constants import AU_RATE_PER_S, HARTREE_EV
from atomx.methods.dirac_fock import _orbital_overlap
from atomx.physics.csf.matrix import build_ci_matrix
from atomx.properties.transitions.angular import angular_eL
from atomx.properties.transitions.fluorescence import fluorescence_rates
from atomx.properties.transitions.multipole import radial_eL, radial_eL_velocity
from atomx.properties.transitions.rates import einstein_A_eL
from docs.nist_next import aug
from docs.nist_p0.aug import LABELS, PAIRS, K, L, digest, label, solve

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = {
    "docs/nist_next/aug.json": "fd3b7bfe968e1f423499ab9c950c9f14bbded94ce3a309371fcb21b476b8efc1",
    "docs/non_xas/xfel.json": "e2d2d9151bbe684bd4061119bc551e680841efd64f1c264d32eac4b4ea0fc35e",
}


def levels(ion, pair):
    """One optimized jj configuration, with one CSF per allowed J."""
    config = ("1s2 2s2 2p4", "1s2 2s1 2p5", "1s2 2p6")[pair.count((2, -1))]
    csfs = [c for c in enumerate_jj_csfs(config) if c.subshells == ion.subshells]
    orbitals = {k: (p, q) for k, (p, q, _) in ion.orbitals_by_subshell().items()}
    h = build_ci_matrix(
        csfs,
        orbitals,
        tuple(orbitals),
        ion._bsp_data,
        10,
        120,
        nuclear_potential=ion._nuclear_potential,
    )
    js = [c.total_J2 // 2 for c in csfs]
    a, b = (2 * abs(k) for _, k in pair)
    size = a * b if pair[0] != pair[1] else a * (a - 1) // 2
    weights = [2 * j + 1 for j in js]
    if (
        len(set(js)) != len(js)
        or sum(weights) != size
        or np.any(h != np.diag(h.diagonal()))
    ):
        raise ValueError("incomplete or mixed two-hole space")
    mean = float(np.average(h.diagonal(), weights=weights))
    if not abs(mean - ion.total_energy) < 1e-9:
        raise ValueError("DC and DF configuration centroids disagree")
    return dict(
        df_Ha=ion.total_energy,
        centroid_Ha=mean,
        energies_Ha=dict(zip(js, h.diagonal(), strict=True)),
    )


def coupled(pair, ke, js):
    """Signed rows for each final J, ordered by twice m_K then twice m_e."""
    (_, ka), (_, kb) = pair
    ja, jb, je = [2 * abs(k) - 1 for k in (ka, kb, ke)]  # twice j
    out = {j: np.zeros((2 * (je + 1), 2)) for j in js}
    # Coupling the removed electrons gives the conjugate hole representation.
    # The common time-reversal phase cancels in a single-J norm.
    for i, (mh, me) in enumerate(
        (h, e) for h in (-1, 1) for e in range(-je, je + 1, 2)
    ):
        for ma in range(-ja, ja + 1, 2):
            mb = mh + me - ma
            if abs(mb) > jb or (ka == kb and ma >= mb):
                continue
            direct = sum(v for _, v in two_body_angular(-1, mh, ke, me, ka, ma, kb, mb))
            exchange = sum(
                v for _, v in two_body_angular(-1, mh, ke, me, kb, mb, ka, ma)
            )
            # sqrt(2) from an unordered identical pair cancels the K-hole average.
            row = np.array([direct, -exchange]) / (1 if ka == kb else np.sqrt(2))
            for j in js:
                out[j][i] += clebsch_gordan(ja, ma, jb, mb, 2 * j, ma + mb) * row
    return out


def width(rows, radial):
    return float(2 * np.pi * HARTREE_EV * np.sum(abs(rows @ radial) ** 2))


def panel(state, splits, relaxed, frozen, archive):
    radius, step = archive["radius"], archive["max_step"]
    ws = aug.mesh(radius, step)
    cache = aug.ConvolCache(ws)
    rep = aug.representation(state, ws)
    checks = {
        "residual": 0.0,
        "matching": 0.0,
        "overlap": 0.0,
        "gram": 0.0,
        "replay_eV": 0.0,
    }
    results = {}
    try:
        for pair in PAIRS:
            name = label(pair)
            old = archive["models"]["exchange"]["channels"][name]
            ref = relaxed["ionization"] - relaxed["doubles"][name]
            first = frozen["ionization"] - frozen["doubles"][name]
            split = splits[name]
            energies = split["energies_Ha"]
            kinetic = [ref - (e - split["centroid_Ha"]) for e in energies.values()]
            grid = np.array([first, ref, *kinetic])
            if not (
                np.all(grid > 0) and abs(ref * HARTREE_EV - old["kinetic_eV"]) < 1e-9
            ):
                raise ValueError("invalid open-channel energy")
            channels = {}
            widths = {j: np.zeros(3) for j in energies}
            for ke, raw in aug.kll_angular(pair[0][1], pair[1][1]).items():
                rows = coupled(pair, ke, energies)
                error = np.max(abs(raw.T @ raw - sum(c.T @ c for c in rows.values())))
                if not error < 1e-12:
                    raise ValueError("magnetic trace does not close")
                checks["gram"] = max(checks["gram"], error)
                waves, diag = aug.radial_block(
                    ws, cache, rep, ke, pair, grid, full=False
                )
                for key, value in diag["exchange"].items():
                    checks[key] = max(checks[key], value)
                radial = rep[3][pair].T @ waves["exchange"]
                channels[ke] = dict(
                    radial=radial.T.tolist(),
                    rows={j: c.tolist() for j, c in rows.items()},
                )
                for i, (j, c) in enumerate(rows.items()):
                    widths[j] += [width(c, radial[:, col]) for col in (0, 1, 2 + i)]
            total = sum(widths.values())
            checks["replay_eV"] = max(
                checks["replay_eV"], abs(total[1] - old["sigma"]["width_eV"])
            )
            results[name] = dict(
                kinetic_eV=(grid * HARTREE_EV).tolist(),
                channels=channels,
                by_J_eV={j: v.tolist() for j, v in widths.items()},
                widths_eV=total.tolist(),
            )
    finally:
        cache.release_shared_banks()
    if not (
        checks["residual"] < 1e-6
        and checks["overlap"] < 1e-8
        and checks["matching"] < 1e-8
        and checks["replay_eV"] < 1e-9
    ):
        raise ValueError(checks)
    total = np.sum([d["widths_eV"] for d in results.values()], axis=0)
    return dict(
        radius=radius,
        max_step=step,
        ns=ws["ns"],
        projection=rep[-1],
        checks=checks,
        groups=results,
        widths_eV=total.tolist(),
        splitting_effect_eV=total[2] - total[1],
    )


def dipole(source, dest, a, b, workspace, energy):
    args = (*source[a][:2], *dest[b][:2], workspace)
    options = dict(kappa_i=a[1], kappa_f=b[1], omega=-energy)
    return dict(
        static_length=radial_eL(*args),
        length=radial_eL(*args, **options),
        velocity=radial_eL_velocity(*args, **options),
    )


def cofactor_e1(bra, ket, source, dest, workspace, energy):
    """Exact single-CSF tensor at fixed photon energy, including spectator minors."""

    def overlap(b, a):
        return _orbital_overlap(*dest[b][:2], *source[a][:2], workspace)

    terms = {}
    for b, a, c in nonorthogonal_tensor_terms(bra, ket, 1, overlap):
        angular = angular_eL(a[1], b[1], 1)
        if angular:
            values = dipole(source, dest, a, b, workspace, energy)
            terms[LABELS[a] + "->" + LABELS[b]] = {
                k: c * angular * r for k, r in values.items()
            }
    rates = {
        k: einstein_A_eL(energy, sum(v[k] for v in terms.values()) ** 2, 1, 1)
        for k in ("static_length", "length", "velocity")
    }
    return dict(amplitudes=terms, rates_per_s=rates)


def radiation(state):
    """The two Ne+ K-alpha branches on the very same nine-electron source."""
    orbitals = state.orbitals_by_subshell()
    lines = {}
    (parent,) = enumerate_jj_csfs("1s1 2s2 2p6")
    if parent.subshells != state.subshells:
        raise ValueError("different K-hole reference")
    for a in L[1:]:
        daughter, final = solve("Ne", 120, (a,))
        (child,) = [
            c
            for c in enumerate_jj_csfs("1s2 2s2 2p5")
            if c.subshells == daughter.subshells
        ]
        if any(
            not np.array_equal(state._bsp_data[key], daughter._bsp_data[key])
            for key in ("gr", "grw", "bsp_p", "bsp_q")
        ):
            raise ValueError("different radial bases")
        energy = state.total_energy - final["energy_Ha"]
        rate = fluorescence_rates(
            state, (1, 0), photon_energies_eV={(2, 1): energy * HARTREE_EV}
        )
        # The shell API applies this frequency to both channels. Take only
        # the jj branch whose own delta-SCF energy was supplied.
        (line,) = [x for x in rate["lines"] if x["source"] == LABELS[a]]
        radial = dipole(orbitals, orbitals, a, K, state._bsp_data, energy)
        # Closed donor shell and one 1s vacancy leave 2J_i+1 = 2.
        angular = angular_eL(a[1], K[1], 1)
        rates = {
            k: einstein_A_eL(energy, (angular * r) ** 2, 1, 1)
            for k, r in radial.items()
        }
        if not (
            rate["vacancies"] == 1
            and min(rates.values()) > 0
            and abs(rates["static_length"] / line["per_vacancy_per_s"] - 1) < 1e-11
        ):
            raise ValueError("inconsistent one-vacancy E1 rate")
        args = (csf_signature(child), csf_signature(parent), orbitals)
        check = cofactor_e1(*args, orbitals, state._bsp_data, energy)
        if max(abs(check["rates_per_s"][k] / v - 1) for k, v in rates.items()) > 1e-8:
            raise ValueError("E1 overlap minors fail common-basis limit")
        distinct = cofactor_e1(
            *args, daughter.orbitals_by_subshell(), state._bsp_data, energy
        )
        lines[LABELS[a]] = dict(
            distinct=distinct,
            final=final,
            photon_eV=line["photon_eV"],
            radial=radial,
            angular=angular,
            rates_per_s=rates,
        )
    widths = {
        k: sum(v["rates_per_s"][k] for v in lines.values()) * HARTREE_EV / AU_RATE_PER_S
        for k in ("static_length", "length", "velocity")
    }
    distinct = {
        k: sum(v["distinct"]["rates_per_s"][k] for v in lines.values())
        * HARTREE_EV
        / AU_RATE_PER_S
        for k in widths
    }
    return dict(lines=lines, widths_eV=widths, distinct_widths_eV=distinct)


def score(experiment, kll, e1, neutral_k):
    values = {
        "auger_eV": kll,
        "radiative_eV": e1,
        "total_eV": kll + e1,
        "yield": e1 / (kll + e1),
        "neutral_K_eV": neutral_k,
    }
    checks = {}
    for key, v in values.items():
        ref = experiment["observables"][key]
        error = v - ref["experiment"]
        checks[key] = dict(
            model=v,
            experiment=ref["experiment"],
            uncertainty=ref["uncertainty"],
            error=error,
            within=bool(abs(error) <= ref["uncertainty"]),
        )
    return checks


def run():
    if any(digest(ROOT / p) != h for p, h in REFERENCE.items()):
        raise ValueError("archive changed")
    archive = json.loads((ROOT / "docs/nist_next/aug.json").read_bytes())
    experiment = json.loads((ROOT / "docs/non_xas/xfel.json").read_bytes())[
        "experimental_anchors"
    ]
    # Request the daughter snapshots for their DC energies only. The scattering
    # field and all bound sources in panel() remain those of Ne_K.
    state, relaxed, bound, ions = aug.inputs("Ne_daughter")
    frozen = aug.read("aug.json")["cases"]["Ne"]["120"]["thresholds_Ha"]["frozen"]
    splits = {label(p): levels(ions[p], p) for p in PAIRS}
    e1 = radiation(state)
    main, fine = [
        panel(state, splits, relaxed, frozen, archive["cases"]["Ne_K"][key])
        for key in ("primary", "radial")
    ]
    drift = max(
        np.max(abs(np.array(g["by_J_eV"][j]) - fine["groups"][name]["by_J_eV"][j]))
        for name, g in main["groups"].items()
        for j in g["by_J_eV"]
    )
    drift = max(
        drift,
        np.max(abs(np.array(main["widths_eV"]) - fine["widths_eV"])),
        abs(main["splitting_effect_eV"] - fine["splitting_effect_eV"]),
    )
    if not drift < 0.001:
        raise ValueError("unresolved continuum grid")
    sources = [
        *archive["sources"],
        *REFERENCE,
        "docs/spectra_strategy/ne_width.py",
        "src/atomx/physics/csf/matrix.py",
        "src/atomx/config/csf.py",
        "src/atomx/angular/clebsch.py",
        "src/atomx/angular/wigner.py",
        "src/atomx/properties/transitions/angular.py",
        "src/atomx/properties/transitions/fluorescence.py",
        "src/atomx/properties/transitions/multipole.py",
        "src/atomx/properties/transitions/rates.py",
        "src/atomx/scattering/xray.py",
        "src/atomx/numerics/radial_workspace.py",
    ]
    return dict(
        sources={p: digest(ROOT / p) for p in sources},
        bound=bound,
        frozen_Ha=frozen,
        daughters=splits,
        columns=["neutral_orbital", "relaxed_centroid", "relaxed_J"],
        primary=main,
        radial=fine,
        max_grid_drift_eV=drift,
        splitting_at_least_1_meV=bool(abs(main["splitting_effect_eV"]) >= 0.001),
        radiation=e1,
        doi=experiment["doi"],
        scores=score(
            experiment,
            main["widths_eV"][2],
            e1["widths_eV"]["static_length"],
            relaxed["ionization"] * HARTREE_EV,
        ),
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
