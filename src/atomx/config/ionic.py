"""Opt-in, fixed-charge CI comparisons in a declared candidate space.

No neutral-table fallback or experimental state assignment. A label refers to
the solved common-orbital basis only. See docs/spectra_strategy/ions.md.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import comb, prod
from numbers import Integral
from typing import TYPE_CHECKING

import numpy as np

from atomx.config import ground_state_config
from atomx.config.parsing import parse_nr_shells
from atomx.config.subshell import L_LETTERS

if TYPE_CHECKING:
    from atomx import Atom, CILevel


def _ion(Z, charge):
    if any(isinstance(x, bool) or not isinstance(x, Integral) for x in (Z, charge)):
        raise TypeError("Z and charge must be integers")
    if not 1 <= Z <= 118 or not 0 <= charge < Z:
        raise ValueError("require 1 <= Z <= 118 and 0 <= charge < Z")
    return int(Z), int(charge)


@dataclass(frozen=True)
class IonCandidates:
    """Explicit nonrelativistic configurations with one electron number.

    Supply expanded shells in coupling order. Equivalent permutations or
    spellings cannot enter the expansion twice. Validation alone never solves.
    """

    Z: int
    charge: int
    configurations: tuple[str, ...]
    source: str

    def __post_init__(self):
        z, q = _ion(self.Z, self.charge)
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("candidate source required")
        configs = self.configurations
        if not isinstance(configs, (list, tuple)) or not configs:
            raise ValueError("provide a nonempty ordered list or tuple of candidates")
        canonical = []
        seen = set()
        for config in configs:
            if not isinstance(config, str) or not config.strip():
                raise ValueError("nonempty configuration string required")
            shells = parse_nr_shells(config)
            if len({(n, l) for n, l, _ in shells}) != len(shells):
                raise ValueError(f"duplicate shell in {config!r}")
            if any(count == 0 for _, _, count in shells):
                raise ValueError("omit empty shells from a candidate configuration")
            if sum(count for _, _, count in shells) != z - q:
                raise ValueError(f"{config!r} must contain Z - charge = {z - q} electrons")
            key = tuple(sorted(shells))
            if key in seen:
                raise ValueError(f"duplicate candidate {config!r}")
            seen.add(key)
            canonical.append(" ".join(f"{n}{L_LETTERS[l]}{c}" for n, l, c in shells))
        object.__setattr__(self, "Z", z)
        object.__setattr__(self, "charge", q)
        object.__setattr__(self, "configurations", tuple(canonical))

    @property
    def electrons(self) -> int:
        return self.Z - self.charge

    @property
    def magnetic_states(self) -> int:
        """Exact magnetic dimension before any jj enumeration or allocation."""
        return sum(
            prod(comb(4 * l + 2, c) for _, l, c in parse_nr_shells(config))
            for config in self.configurations
        )

    def solve(self, *, magnetic_state_cap: int = 512) -> IonSpectrum:
        """Run a common-orbital, equal-level Dirac–Coulomb MCDHF comparison.

        The fixed numerical protocol is a replayable screen for small spaces.
        The cap rejects an oversized space as a whole before CSF enumeration.
        """
        if (isinstance(magnetic_state_cap, bool)
                or not isinstance(magnetic_state_cap, Integral) or magnetic_state_cap < 1):
            raise ValueError("positive integer magnetic_state_cap required")
        dimension = self.magnetic_states
        if dimension > magnetic_state_cap:
            raise ValueError(f"{dimension} magnetic states exceed cap={magnetic_state_cap}")

        from atomx import Atom, Basis, CIStateAverage, Correlation

        atom = Atom(
            self.Z, charge=self.charge, config=list(self.configurations),
            engine="bspline", nuclear="fermi", corrections="none",
            basis=Basis(ns=90, ks=9, r_max=60.0),
            correlation=Correlation(state_average=CIStateAverage()),
        ).solve(tol=1e-6, max_iter=100)
        result = atom.result
        if not result.converged:
            raise RuntimeError("candidate solve did not converge")
        diag = result.orbital_optimization
        residual = float(diag["orbital_residual"])
        if not 0 <= residual <= diag["orbital_tolerance"] <= 1e-6:
            raise RuntimeError("candidate orbital residual failed")
        return IonSpectrum(self, atom, _levels(self, result), residual)


def reference_candidates(Z: int, charge: int) -> IonCandidates:
    """Small, versioned comparison spaces. No extrapolation to other ions."""
    z, q = _ion(Z, charge)
    if (z, q) == (58, 3):
        configs = tuple(f"{ground_state_config(54)} {shell}" for shell in ("4f", "5d", "6s"))
    elif (z, q) == (50, 13):
        configs = tuple(f"{ground_state_config(36)} {shell}" for shell in ("4d", "5s"))
    elif (z, q) in ((10, 0), (26, 16)):
        configs = (ground_state_config(10),)
    else:
        raise ValueError(f"no reference candidates for Z={z}, charge={q}")
    return IonCandidates(z, q, configs, "docs/spectra_strategy/ions.md#p0-v1")


# Same exact-degeneracy convention as physics/csf/levels.py (in Hartree).
_DEGENERACY = 1e-10


@dataclass(frozen=True)
class IonLevel:
    """A complete same-symmetry cluster in a single spectrum.

    Configuration weights are normalized projector traces in input order.
    They are not transition amplitudes or prepared populations.
    """

    selectors: tuple[CILevel, ...]
    energies_hartree: tuple[float, ...]
    configuration_weights: tuple[float, ...]


@dataclass(frozen=True)
class IonSpectrum:
    """Retain the actual solved Atom, including phases, orbitals and spec."""

    candidates: IonCandidates
    atom: Atom
    levels: tuple[IonLevel, ...]
    orbital_residual: float

    @property
    def lowest(self) -> tuple[IonLevel, ...]:
        """All symmetry sectors tied at the retained-space minimum."""
        minimum = self.levels[0].energies_hartree[0]
        return tuple(level for level in self.levels
                     if level.energies_hartree[0] - minimum < _DEGENERACY)

    @property
    def lowest_configuration(self) -> str | None:
        """Majority character only for an isolated level. Ambiguity stays open."""
        lowest = self.lowest
        if len(lowest) != 1 or len(lowest[0].selectors) != 1:
            return None
        weights = lowest[0].configuration_weights
        if max(weights) <= 0.5 + 1e-9:
            return None
        return self.candidates.configurations[int(np.argmax(weights))]


def _levels(candidates, result):
    from atomx.config.csf import count_j_resolved_csfs
    from atomx.physics.csf.breit_ci import configuration_string_of
    from atomx.physics.csf.levels import CILevel, ci_level_blocks

    energies, blocks = ci_level_blocks(result.csfs, result, require_full=True)
    # Recover row ownership from actual integer occupations, never CI column order.
    indices = {config: i for i, config in enumerate(candidates.configurations)}
    expected = {}
    for config in candidates.configurations:
        parity = (-1) ** sum(l * count for _, l, count in parse_nr_shells(config))
        for j2, count in count_j_resolved_csfs(config).items():
            expected[config, j2, parity] = count
    sectors = [(configuration_string_of(c.subshells), c.total_J2, c.parity)
               for c in result.csfs]
    if (Counter(sectors) != expected
            or sum(c.total_J2 + 1 for c in result.csfs) != candidates.magnetic_states):
        raise ValueError("incomplete or inconsistent candidate symmetry sectors")
    rows = [indices[config] for config, _, _ in sectors]
    levels = []
    for (j2, parity), columns in blocks.items():
        # Adjacent ties are closed transitively so no selected cluster splits
        # a pair that the public CILevelPopulation resolver treats as degenerate.
        cuts = np.flatnonzero(np.diff(energies[columns]) >= _DEGENERACY) + 1
        first = 0
        for group in np.split(columns, cuts):
            if not len(group):
                continue
            selectors = tuple(CILevel(j2, parity, first + i) for i in range(len(group)))
            first += len(group)
            probabilities = np.mean(result.mixing_coefficients[:, group] ** 2, axis=1)
            weights = np.bincount(rows, weights=probabilities, minlength=len(indices))
            levels.append(IonLevel(selectors, tuple(map(float, energies[group])),
                                   tuple(map(float, weights))))
    return tuple(sorted(levels, key=lambda level: level.energies_hartree[0]))
