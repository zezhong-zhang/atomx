"""Ne K-hole thresholds, independent N -> N-1 magnetic traces and width ledger."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from atomx.angular.csf_hamiltonian import (
    continuum_hamiltonian_terms,
    csf_magnetic_vector,
    csf_signature,
)
from atomx.config.csf import enumerate_jj_csfs
from atomx.constants import ALPHA, AU_RATE_PER_S, HARTREE_EV
from docs.spectra_strategy import ne_width as ne


@pytest.fixture(scope="module")
def saved():
    return json.loads(Path(ne.__file__).with_suffix(".json").read_bytes())


def test_coupled_holes_against_full_nine_to_eight_electron_determinants():
    keys = tuple(sorted((ne.K, *ne.L)))
    spinors = [(n, k, m) for n, k in keys for m in range(1 - 2 * abs(k), 2 * abs(k), 2)]
    (parent,) = enumerate_jj_csfs("1s1 2s2 2p6")
    initial = {
        m: dict(csf_magnetic_vector(csf_signature(parent), m, keys)) for m in (-1, 1)
    }
    seen = set()
    for config in ("1s2 2p6", "1s2 2s1 2p5", "1s2 2s2 2p4"):
        for csf in enumerate_jj_csfs(config):
            occ = {(s.n, s.kappa): s.occupation for s in csf.subshells}
            pair = tuple(k for k in ne.L for _ in range(2 * abs(k[1]) - occ.get(k, 0)))
            j = csf.total_J2 // 2
            seen.add((pair, j))
            # Deliberately unequal complex radial products unless both are
            # the same integral. A direct/exchange sign error changes the norm.
            radial = np.array(
                [1 + 0.2j, 1 + 0.2j if pair[0] == pair[1] else -0.63 + 0.16j]
            )
            final = {
                m: dict(csf_magnetic_vector(csf_signature(csf), m, keys))
                for m in range(-2 * j, 2 * j + 1, 2)
            }
            for ke in ne.aug.KAPPAS:
                norm = 0.0
                for mi, vec_i in initial.items():
                    for mf, vec_f in final.items():
                        me = mi - mf
                        if abs(me) >= 2 * abs(ke):
                            continue
                        amp = 0j
                        for term, coef in continuum_hamiltonian_terms(
                            vec_f, vec_i, spinors, ke, me
                        ):
                            kind, rank, h, a, e, b = term
                            assert (kind, h, e) == ("r", ne.K, (-1, ke))
                            assert (a, b) in (pair, pair[::-1])
                            assert rank == (a != (2, -1))
                            amp += coef * radial[pair.index(a)]
                        norm += abs(amp) ** 2 / 2
                actual = ne.coupled(pair, ke, [j])[j] @ radial
                assert abs(np.vdot(actual, actual) - norm) < 1e-13
                if not abs(2 * j - 1) <= 2 * abs(ke) - 1 <= 2 * j + 1:
                    assert norm < 1e-28
    assert len(seen) == 10 and sum(2 * j + 1 for _, j in seen) == 28


def test_pinned_reference_and_script_identity(saved):
    for path in (*ne.REFERENCE, "docs/spectra_strategy/ne_width.py"):
        assert saved["sources"][path] == ne.digest(ne.ROOT / path)


def test_centroid_and_every_signed_radial_contraction(saved):
    assert (
        saved["bound"]
        == json.loads((ne.ROOT / "docs/nist_next/aug.json").read_bytes())["cases"][
            "Ne_K"
        ]["bound"]
    )
    core = saved["bound"]["core"]["energy_Ha"]
    assert saved["columns"] == ["neutral_orbital", "relaxed_centroid", "relaxed_J"]
    assert saved["max_grid_drift_eV"] < 1e-8
    assert not saved["splitting_at_least_1_meV"]
    for case in ("primary", "radial"):
        panel = saved[case]
        total = np.zeros(3)
        assert len(panel["groups"]) == 6
        for name, group in panel["groups"].items():
            d = saved["daughters"][name]
            energies = d["energies_Ha"]
            mean = np.average(
                list(energies.values()), weights=[2 * int(j) + 1 for j in energies]
            )
            assert abs(mean - d["df_Ha"]) < 1e-9
            # This independent absolute threshold catches a second subtraction.
            np.testing.assert_allclose(
                group["kinetic_eV"][1:],
                (core - np.array([mean, *energies.values()])) * HARTREE_EV,
                atol=1e-8,
                rtol=0,
            )
            group_sum = np.zeros(3)
            for i, j in enumerate(energies):
                norm = np.zeros(3)
                for channel in group["channels"].values():
                    rows = np.array(channel["rows"][j])
                    radial = np.array(channel["radial"])[[0, 1, i + 2]]
                    norm += np.sum((radial @ rows.T) ** 2, axis=1)
                widths = norm * (2 * np.pi * HARTREE_EV)
                np.testing.assert_allclose(
                    widths, group["by_J_eV"][j], atol=1e-14, rtol=0
                )
                group_sum += widths
            np.testing.assert_allclose(
                group_sum, group["widths_eV"], atol=1e-14, rtol=0
            )
            total += group_sum
        np.testing.assert_allclose(total, panel["widths_eV"], atol=1e-14, rtol=0)
        assert 0 < total[2] - total[1] < 0.001
        assert total[1] - total[0] > 0.01


def test_same_parent_e1_and_correlated_observables(saved):
    initial = saved["bound"]["core"]["energy_Ha"]
    lines = saved["radiation"]["lines"]
    assert set(lines) == {"2p1/2", "2p3/2"}
    for gauge, width in saved["radiation"]["widths_eV"].items():
        total = 0.0
        for name, line in lines.items():
            omega = initial - line["final"]["energy_Ha"]
            assert abs(line["photon_eV"] - omega * HARTREE_EV) < 1e-9
            # Closed donor j and an unpolarized K vacancy give the 1:2
            # angular weights. No extra hole degeneracy factor is allowed.
            strength = line["radial"][gauge] ** 2 * (1 if name == "2p1/2" else 2) / 3
            rate = 4 / 3 * (ALPHA * omega) ** 3 * strength * AU_RATE_PER_S
            assert rate == pytest.approx(line["rates_per_s"][gauge], rel=1e-12)
            total += rate
        assert width == pytest.approx(total * HARTREE_EV / AU_RATE_PER_S, rel=1e-12)
    checks = saved["scores"]
    gamma = saved["primary"]["widths_eV"][-1]
    photon = saved["radiation"]["widths_eV"]["static_length"]
    assert checks["total_eV"]["model"] == gamma + photon
    assert checks["yield"]["model"] == photon / (gamma + photon)
    original = json.loads((ne.ROOT / "docs/non_xas/xfel.json").read_bytes())[
        "experimental_anchors"
    ]
    assert saved["doi"] == original["doi"]
    for name, ref in original["observables"].items():
        result = checks[name]
        assert result["experiment"] == ref["experiment"]
        assert result["uncertainty"] == ref["uncertainty"]
        assert result["within"] == (
            abs(result["model"] - ref["experiment"]) <= ref["uncertainty"]
        )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="KLL and E1 on the same Ne+ vacancy still miss the measured width and branch gates",
)
def test_same_vacancy_experimental_gates(saved):
    failures = {
        k: v["error"]
        for k, v in saved["scores"].items()
        if abs(v["model"] - v["experiment"]) > v["uncertainty"]
    }
    assert not failures


def test_distinct_basis_spectator_minors_interfere(saved):
    radiation = saved["radiation"]
    for gauge, width in radiation["distinct_widths_eV"].items():
        total = 0.0
        for name, line in radiation["lines"].items():
            terms = line["distinct"]["amplitudes"]
            assert set(terms) == {name + "->1s1/2", name + "->2s1/2"}
            omega = line["photon_eV"] / HARTREE_EV
            amplitudes = np.array([v[gauge] for v in terms.values()])
            rate = 2 / 3 * (ALPHA * omega) ** 3 * sum(amplitudes) ** 2 * AU_RATE_PER_S
            assert rate == pytest.approx(
                line["distinct"]["rates_per_s"][gauge], rel=1e-12
            )
            if gauge == "static_length":
                assert sum(amplitudes) ** 2 > 1.05 * np.dot(amplitudes, amplitudes)
            total += rate
        assert width == pytest.approx(total * HARTREE_EV / AU_RATE_PER_S, rel=1e-12)


@pytest.mark.slow
def test_live_both_grids_against_saved_channel_widths(saved):
    # Match the archived single-thread SCF arithmetic without changing the
    # test runner's BLAS state.
    replay = subprocess.run(
        [sys.executable, "-m", "docs.spectra_strategy.ne_width"],
        cwd=ne.ROOT,
        check=True,
        capture_output=True,
        env=dict(
            os.environ,
            PYTHONPATH="src:.",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            NUMBA_NUM_THREADS="1",
        ),
    )
    actual = json.loads(replay.stdout)
    for case in ("primary", "radial"):
        for name, group in saved[case]["groups"].items():
            for j, widths in group["by_J_eV"].items():
                new = actual[case]["groups"][name]["by_J_eV"][j]
                np.testing.assert_allclose(new, widths, atol=1e-9, rtol=0)
    for treatment in ("widths_eV", "distinct_widths_eV"):
        for gauge, v in saved["radiation"][treatment].items():
            assert actual["radiation"][treatment][gauge] == pytest.approx(v, abs=1e-11)
    for key, result in saved["scores"].items():
        assert actual["scores"][key]["model"] == pytest.approx(
            result["model"], abs=1e-9
        )
