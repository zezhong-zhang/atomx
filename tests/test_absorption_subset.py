"""Ground-state CSF absorption preserves signed interference and degenerate levels."""

from types import SimpleNamespace

import numpy as np
import pytest

from atomx import Atom, Correlation
from atomx.properties.transitions.calculator import (
    TransitionCalculator,
    compute_transitions,
)


def probe(energies):
    basis = [
        SimpleNamespace(label="s [J=0/2]", total_J2=0, parity=1),
        SimpleNamespace(label="p [J=2/2]", total_J2=2, parity=-1),
        SimpleNamespace(label="s' [J=0/2]", total_J2=0, parity=1),
    ]
    eps = 5.0e-13
    result = SimpleNamespace(
        csfs=basis,
        state_energies=np.array(energies),
        bsp_data=None,
        mixing_coefficients=np.array(
            [[1.0, 0.0, eps], [0.0, 1.0, 0.0], [-eps, 0.0, 1.0]]
        ),
        orbitals_dict={},
    )
    calc = TransitionCalculator(
        SimpleNamespace(converged=True, Z=2, _csf_result=result)
    )
    calc._csf_transition_me = lambda r, s, *args, **kwargs: (
        1.0 if s is basis[0] else 2.0
    )
    return calc


def test_order_and_interference():
    calc = probe([0.0, 1.0, -1.0])
    all_lines = calc.compute_all(gauge="both")
    assert len(all_lines) == 2
    (row,) = calc.compute_all(gauge="both", ground_only=True)
    assert row.initial_state_index == 2
    assert row == next(r for r in all_lines if r.initial_state_index == 2)
    assert row.reduced_matrix_element_au == 2.0 + 5.0e-13
    other = next(r for r in all_lines if r.initial_state_index == 0)
    assert other.reduced_matrix_element_au == 1.0 - 1.0e-12


def test_ties_and_failure_modes():
    calc = probe([-1.0, 1.0, -1.0])
    assert {t.initial_state_index for t in calc.compute_all(ground_only=True)} == {0, 2}
    with pytest.raises(TypeError, match="bool"):
        calc.compute_all(ground_only=1)
    with pytest.raises(ValueError, match="finite"):
        probe([0.0, 1.0, np.nan]).compute_all(ground_only=True)
    with pytest.raises(ValueError, match="solved"):
        calc.compute_all(ground_only=True, ci_reference=object(), line_resolution="ci")
    calc.atom._csf_result.csfs[0].label = "unresolved"
    with pytest.raises(ValueError, match="resolved"):
        calc.compute_all(ground_only=True)
    calc.atom._csf_result = None
    with pytest.raises(ValueError, match="solved"):
        calc.compute_all(ground_only=True, fallback="uta")


def test_helium_public_call():
    atom = Atom(
        2,
        config=["1s2", "1s1 2s1", "1s1 2p1"],
        correlation=Correlation(j_resolved_csfs=True, radial_optimization="fac_frozen"),
        corrections="none",
    )
    atom.solve()
    assert atom.converged
    gs = np.argmin(atom._result.state_energies)
    all_lines = atom.transitions(["E1", "M1"], gauge="both")
    selected = atom.transitions(["E1", "M1"], gauge="both", ground_only=True)
    assert selected == compute_transitions(
        atom, ["E1", "M1"], gauge="both", ground_only=True
    )
    assert 0 < len(selected) < len(all_lines)
    assert selected == [t for t in all_lines if t.initial_state_index == gs]
