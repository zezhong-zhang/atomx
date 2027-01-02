"""Observable level and population views of a retained real CI Hamiltonian."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from types import MappingProxyType

import numpy as np

from atomx.physics.csf.effective_one_body import CIEffectiveOneBody
from atomx.physics.csf.hamiltonian_snapshot import CIHamiltonianSnapshot
from atomx.physics.csf.levels import CILevel, CILevelPopulation
from atomx.physics.csf.matrix import _group_csf_indices
from atomx.physics.csf.radial_density import CIRadialDensity

__all__ = ["AtomicStateView"]


def _owned(values, shape):
    array = np.asarray(values)
    if array.shape != shape or array.dtype != np.float64:
        raise ValueError("state views require the complete real float64 CI spectrum")
    return np.frombuffer(array.tobytes(), dtype=np.float64).reshape(shape)


@dataclass(frozen=True)
class _Spectrum:
    state_energies: np.ndarray
    mixing_coefficients: np.ndarray


def _check_eigenpairs(csfs, h, spectrum, weights):
    """Check every root, including unobserved ones, in the original full H."""
    largest = 0.0
    for _, rows in _group_csf_indices(csfs):
        part = spectrum.mixing_coefficients[rows]
        columns = np.flatnonzero(part.any(axis=0))
        # The retained builder has exact cross-sector zeros. A complete
        # orthonormal basis must have exactly as many columns as rows per block.
        if len(columns) != len(rows):
            raise ValueError("CI mixing has cross-symmetry leakage")
        # The shared resolver has a small absolute population tolerance.
        # Here even a tiny isolated signal can be gauge dependent. Require
        # identical weights across every adjacent degenerate pair.
        order = columns[np.argsort(spectrum.state_energies[columns])]
        adjacent = np.diff(spectrum.state_energies[order]) < 1e-10
        if np.any(adjacent & (np.diff(weights[order]) != 0)):
            raise ValueError("unequal CI weights at a same-symmetry degeneracy")
        vectors = part[:, columns]
        residual = h[np.ix_(rows, rows)] @ vectors - vectors * spectrum.state_energies[columns]
        defect = float(np.max(np.linalg.norm(residual, axis=0)))
        if not math.isfinite(defect) or defect > 1e-10:
            raise ValueError("CI eigenpair residual exceeds 1e-10 Ha against the retained H")
        largest = max(largest, defect)
    return largest


def _radial_weights(csfs, cap, mixing, weights):
    density = CIRadialDensity(csfs, max_determinants=cap)
    total = {}
    # The ensemble convenience path has a legacy magnitude cutoff. Contract
    # each full signed bilinear without it, keeping only one temporary map.
    for column in np.flatnonzero(weights):
        vector = mixing[:, column]
        for key, value in density.contract_bilinear(vector, vector).items():
            total[key] = total.get(key, 0.0) + float(weights[column]) * value
    return MappingProxyType(total)


@dataclass(frozen=True, init=False, eq=False)
class AtomicStateView:
    """One real unpolarized CI level or an incoherent mixture at fixed N.

    Use :meth:`from_ci` with a complete B-spline CI result produced with
    ``retain_hamiltonian=True``. The immutable H is shared. Eigenpairs and
    normalized level weights are owned, in the supplied column order. Energy
    uses the retained H's absolute electronic reference in Hartree.

    ``dc_radial_weights`` contains the unfiltered one-body and Coulomb radial
    coefficients for this state's signed CSF bilinears. With transverse
    exchange in H these still project **only** the Dirac-Coulomb terms.
    No orbital optimization, time evolution or magnetic preparation occurs.
    """

    selection: CILevel | CILevelPopulation
    selected_columns: tuple[int, ...]
    energy_Ha: float
    max_residual_Ha: float
    state_sha256: str
    hamiltonian_snapshot: CIHamiltonianSnapshot = field(repr=False)
    dc_radial_weights: Mapping = field(repr=False)
    occupations: Mapping = field(repr=False)
    _spectrum: _Spectrum = field(repr=False)
    _weights: np.ndarray = field(repr=False)

    def __init__(self, *args, **kwargs):
        raise TypeError("use AtomicStateView.from_ci with a retained Hamiltonian")

    @classmethod
    def from_ci(cls, result, selection, csfs, orbitals, orbital_basis, workspace, Z, ns, *,
                nuclear_potential=None, max_determinants=None,
                include_breit=False, breit_orbital_energies=None):
        """Bind a physical selector using the original CI inputs and operator options.

        The selector resolves by energy within (2J, parity). A column number,
        orbital objective, partial spectrum or unequal population of a
        same-symmetry degeneracy is insufficient. Keep inputs fixed during
        construction. Later changes to the caller's eigenpairs have no effect.
        """
        if isinstance(selection, CILevel):
            population = CILevelPopulation(((selection, 1.0),))
        elif isinstance(selection, CILevelPopulation):
            population = selection
        else:
            raise TypeError("observable selection requires CILevel or CILevelPopulation")
        owner = getattr(result, "hamiltonian_snapshot", None)
        if not isinstance(owner, CIHamiltonianSnapshot):
            raise ValueError("state views require a retained CIHamiltonianSnapshot")
        csfs = tuple(csfs)
        h = owner.matrix_for(csfs, orbitals, orbital_basis, workspace, Z, ns,
                             nuclear_potential=nuclear_potential, max_determinants=max_determinants,
                             include_breit=include_breit, breit_orbital_energies=breit_orbital_energies)
        electrons = {c.n_electrons for c in csfs}
        if len(electrons) != 1:
            raise ValueError("state views require a single electron number")
        occupied = {(sh.n, sh.kappa) for c in csfs for sh in c.subshells if sh.occupation}
        if not occupied <= set(owner.orbital_basis_keys) <= set(owner.orbital_keys):
            raise ValueError("CI orbital basis must cover the CSFs and match available orbitals")

        n = len(csfs)
        spectrum = _Spectrum(_owned(result.state_energies, (n,)),
                             _owned(result.mixing_coefficients, (n, n)))
        # The shared population resolver checks finite values, Gram matrix,
        # symmetry, root existence and the complete degeneracy subspace.
        weights = _owned(population.weights(csfs, spectrum), (n,))
        columns = tuple(map(int, np.flatnonzero(weights)))
        if len(columns) != len(population.levels):
            raise ValueError("physical CI population weight underflow")
        residual = _check_eigenpairs(csfs, h, spectrum, weights)
        radial = _radial_weights(csfs, owner.max_determinants, spectrum.mixing_coefficients, weights)
        occupations = {(a, k): radial.get(("h", a, k, a), 0.0) for a, k in owner.orbital_keys}
        if not math.isclose(math.fsum(occupations.values()), electrons.pop(), abs_tol=1e-8, rel_tol=0):
            raise ValueError("CI radial density failed the electron number check")

        header = ("atomic-state-real-ci-v1", owner.input_sha256, owner.matrix_sha256,
                  n, weights.dtype.str, asdict(selection))
        digest = hashlib.sha256(json.dumps(header, sort_keys=True, separators=(",", ":")).encode())
        for array in (spectrum.state_energies, spectrum.mixing_coefficients, weights):
            digest.update(array)
        view = object.__new__(cls)
        values = dict(selection=selection, selected_columns=columns,
                      energy_Ha=float(weights @ spectrum.state_energies),
                      max_residual_Ha=residual, state_sha256=digest.hexdigest(),
                      hamiltonian_snapshot=owner, dc_radial_weights=radial,
                      occupations=MappingProxyType(occupations), _spectrum=spectrum, _weights=weights)
        for name, value in values.items():
            object.__setattr__(view, name, value)
        return view

    @property
    def state_energies(self):
        """Complete owned electronic energy spectrum in Hartree."""
        return self._spectrum.state_energies.view()

    @property
    def mixing_coefficients(self):
        """Complete signed orthonormal columns in the bound CSF row order."""
        return self._spectrum.mixing_coefficients.view()

    @property
    def level_weights(self):
        """Total level populations, normalized without an extra (2J+1) factor."""
        return self._weights.view()

    def one_body_expectation_Ha(self, operator):
        """Contract a bound all-electron real scalar with the signed density.

        The external producer owns the meaning of this probe. The result is
        an expectation only and does not add the operator to the Hamiltonian.
        """
        if not isinstance(operator, CIEffectiveOneBody):
            raise TypeError("a bound CIEffectiveOneBody probe is required")
        owner = self.hamiltonian_snapshot
        if operator.correlated_core or set(operator.orbital_keys) != set(owner.orbital_keys):
            raise ValueError("complete all-electron scalar coverage required")
        # Reorder spinor identities by their keys, never by matrix position.
        reference = owner.radial_binding
        by_key = dict(zip(owner.orbital_keys, reference.external, strict=True))
        ordered = tuple(by_key[k] for k in operator.orbital_keys)
        if operator.binding != replace(reference, external=ordered):
            raise ValueError("scalar operator radial or nuclear binding mismatch")
        index = {k: i for i, k in enumerate(operator.orbital_keys)}

        def element(key):
            _, a, kappa, b = key
            return operator.matrix_Ha[index[a, kappa], index[b, kappa]]

        return math.fsum(value * element(key) for key, value in self.dc_radial_weights.items()
                         if key[0] == "h")
