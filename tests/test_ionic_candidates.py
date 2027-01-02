"""Charge admission, finite-space identity and common-orbital ion replays."""

from types import SimpleNamespace

import numpy as np
import pytest

from atomx import Atom, CILevel
from atomx.config import ground_state_config
from atomx.config.csf import enumerate_jj_csfs_many
from atomx.config.ionic import IonCandidates, reference_candidates


@pytest.mark.parametrize("z,q", [
    (True, 0), (2.0, 1), (2, False), (2, 0.5), (2, np.bool_(True)),
    (0, 0), (119, 1), (3, -1), (4, 4), (2, 3),
])
def test_reject_invalid_ions(z, q):
    with pytest.raises((ValueError, TypeError)):
        IonCandidates(z, q, ("1s",), "test")
    with pytest.raises((ValueError, TypeError)):
        reference_candidates(z, q)


@pytest.mark.parametrize("configs,reason", [
    ((), "nonempty"),
    ("1s2", "ordered"),
    ((None,), "string"),
    ((" ",), "string"),
    (("1s2", "1s"), "Z - charge"),
    (("1s 1s",), "duplicate shell"),
    (("1s2 2s0",), "empty shell"),
    (("1s3",), "capacity"),
    (("1p2",), "invalid shell"),
    (("junk",), "invalid shell"),
    (("1s 2s", "2s1 1s1"), "duplicate candidate"),
])
def test_reject_invalid_and_repeated_candidates(configs, reason):
    with pytest.raises(ValueError, match=reason):
        IonCandidates(3, 1, configs, "test")


def test_no_implicit_neutral_fallback_and_owned_inputs():
    with pytest.raises(ValueError, match="no reference"):
        reference_candidates(3, 1)
    with pytest.raises(ValueError, match="source"):
        IonCandidates(3, 1, ("1s2",), " ")
    configs = [" 2s   1s ", "1s2"]
    space = IonCandidates(np.int64(3), np.int64(1), configs, "trial")
    configs.clear()
    assert space.configurations == ("2s1 1s1", "1s2")
    assert space.electrons == 2
    assert space.magnetic_states == 5
    for z, q, shells in [(58, 3, ["4f1", "5d1", "6s1"]), (50, 13, ["4d1", "5s1"])]:
        space = reference_candidates(z, q)
        assert [config.split()[-1] for config in space.configurations] == shells
        assert space.configurations[-1] == ground_state_config(z - q)


def test_reject_oversize_space_before_any_atom_construction(monkeypatch):
    space = IonCandidates(64, 3, (ground_state_config(54) + " 4f7",), "trial")
    assert space.magnetic_states == 3432
    monkeypatch.setattr(Atom, "__init__", lambda *a, **kw: pytest.fail("too late"))
    with pytest.raises(ValueError, match="3432 magnetic states"):
        space.solve()
    for invalid in (False, 0, np.nan, 0.5):
        with pytest.raises(ValueError, match="positive integer"):
            space.solve(magnetic_state_cap=invalid)


def _controlled_ci(monkeypatch, configs, energies, mixing):
    space = IonCandidates(2, 1, configs, "analytic matrix")
    diag = dict(orbital_residual=1e-8, orbital_tolerance=1e-6)
    result = SimpleNamespace(
        converged=True,
        state_energies=np.array(energies),
        mixing_coefficients=np.array(mixing),
        csfs=enumerate_jj_csfs_many(space.configurations),
        orbital_optimization=diag,
    )
    monkeypatch.setattr(Atom, "solve", lambda self, **kw: SimpleNamespace(result=result))
    return space, result


def test_mixed_character_follows_coefficients_even_with_reordered_columns(monkeypatch):
    c, s = np.sqrt(0.75), 0.5
    space, _ = _controlled_ci(monkeypatch, ("1s", "2s"), [-1, -2], [[c, -s], [s, c]])
    spectrum = space.solve()
    assert spectrum.lowest_configuration == "2s1"
    assert spectrum.lowest[0].selectors == (CILevel(1, 1, 0),)
    assert spectrum.lowest[0].configuration_weights == pytest.approx((0.25, 0.75))


@pytest.mark.parametrize("angle", [0, 0.13, np.pi / 4])
def test_complete_degenerate_subspace_is_rotation_invariant(monkeypatch, angle):
    c, s = np.cos(angle), np.sin(angle)
    space, _ = _controlled_ci(monkeypatch, ("1s", "2s"), [-2, -2], [[c, -s], [s, c]])
    spectrum = space.solve()
    assert spectrum.lowest_configuration is None
    assert spectrum.lowest[0].selectors == (CILevel(1, 1, 0), CILevel(1, 1, 1))
    assert spectrum.lowest[0].configuration_weights == pytest.approx((0.5, 0.5))


def test_equal_mixture_and_tied_symmetries_remain_unassigned(monkeypatch):
    mixing = np.array([[1, -1], [1, 1]]) / np.sqrt(2)
    space, _ = _controlled_ci(monkeypatch, ("1s", "2s"), [-2, -1], mixing)
    assert space.solve().lowest_configuration is None
    space, _ = _controlled_ci(monkeypatch, ("2s", "2p"), [-2, -1, -2], np.eye(3))
    spectrum = space.solve()
    assert len(spectrum.lowest) == 2
    assert spectrum.lowest_configuration is None


def test_reject_wrong_symmetry_even_with_matching_dimension(monkeypatch):
    space, result = _controlled_ci(monkeypatch, ("1s",), [-2], [[1]])
    result.csfs[0].parity = -1
    with pytest.raises(ValueError, match="symmetry sectors"):
        space.solve()


def test_failed_solve_and_bad_residual_cannot_assign_a_root(monkeypatch):
    space, result = _controlled_ci(monkeypatch, ("1s",), [-2], [[1]])
    result.converged = False
    with pytest.raises(RuntimeError, match="converge"):
        space.solve()
    result.converged = True
    result.orbital_optimization["orbital_residual"] = np.nan
    with pytest.raises(RuntimeError, match="residual"):
        space.solve()


@pytest.mark.parametrize("z,q,expected", [
    (10, 0, [(0, 1, 0)]),
    (26, 16, [(0, 1, 0)]),
    pytest.param(50, 13, [(3, 1, 0), (5, 1, 0), (1, 1, 1)], marks=pytest.mark.slow),
    pytest.param(58, 3, [(5, -1, 0), (7, -1, 0), (3, 1, 1), (5, 1, 1), (1, 1, 2)],
                 marks=pytest.mark.slow),
])
def test_live_common_orbital_symmetries_and_configuration_projections(z, q, expected):
    # A single open electron on a closed core gives j=l±1/2, parity (-1)^l.
    # The J/parity sectors here are distinct. Their ordering is a model regression.
    space = reference_candidates(z, q)
    spectrum = space.solve()
    result = spectrum.atom.result
    assert result.converged and spectrum.orbital_residual <= 1e-6
    assert result.calculation_spec.physics["nuclear"] == "fermi"
    assert result.calculation_spec.state["ci_state_average"]["statistical"] is False
    assert sum(result.occupations.values()) == pytest.approx(space.electrons)
    assert len(spectrum.levels) == len(expected)
    assert spectrum.lowest_configuration == space.configurations[0]
    energies = []
    for level, (j2, parity, index) in zip(spectrum.levels, expected, strict=True):
        assert level.selectors == (CILevel(j2, parity, 0),)
        column = level.selectors[0].resolve(result.csfs, result)
        assert level.energies_hartree == (result.state_energies[column],)
        assert level.configuration_weights == pytest.approx(np.eye(len(space.configurations))[index])
        energies.append(level.energies_hartree[0])
    assert np.all(np.diff(energies) > 0)
