"""Sudden core ionization and nonresonant emission of an isolated 3d shell.

Both probes start with the prepared neutral L-edge thermal ensemble. Removing a
2p electron changes the electron number. The resulting core ion is shared by
XPS and XES and is distinct from the neutral core excitation used for XAS.
"""

from dataclasses import dataclass, field

import numpy as np

from atomx.embedding import charge_transfer_multiplet as ct
from atomx.embedding.core_spectra import NC, _one_body_sparse, _readonly
from atomx.embedding.ed_dmft import ND, NS, _apply_c

__all__ = ["IonizedL23", "prepare_ionization"]


def _solve(states, parameters):
    if not isinstance(parameters, ct.BlockParameters):
        raise TypeError("explicit charged-sector BlockParameters required")
    for key in (
        "h_L",
        "V_dL",
        "h_L2",
        "V_LL2",
        "h_L3",
        "V_L2L3",
        "bath_chain",
        "particle_chain",
    ):
        if getattr(parameters, key) is not None:
            raise ValueError("charged sectors require an isolated d shell")
    d = np.asarray(parameters.h_d)
    if (
        d.shape != (5, 5)
        or d.dtype.kind not in "iufc"
        or not np.isfinite(d).all()
        or not np.allclose(d, d.conj().T, rtol=0, atol=1e-12)
    ):
        raise ValueError("expected finite Hermitian crystal field")
    values = [
        parameters.F0dd,
        parameters.F2dd,
        parameters.F4dd,
        parameters.zeta_d,
        parameters.eps_p,
        parameters.zeta_p,
        parameters.spin_field,
    ]
    if parameters.pd is not None:
        if set(parameters.pd) != {"F0pd", "F2pd", "G1pd", "G3pd"}:
            raise ValueError("incomplete 2p-3d interaction")
        values.extend(parameters.pd.values())
    if any(
        np.ndim(x) or np.asarray(x).dtype.kind not in "iuf" or not np.isfinite(x)
        for x in values
    ):
        raise ValueError("expected finite real block parameters")
    h = ct.build_block(states, parameters).toarray()
    if not np.isfinite(h).all():
        raise ValueError("nonfinite charged Hamiltonian")
    return np.linalg.eigh(h)


def _multiplets(e):
    """Resolve degeneracy at the eigensolver scale, independent of linewidth."""
    tol = 128 * np.finfo(float).eps * max(1.0, np.max(abs(e)))
    starts = np.r_[0, np.flatnonzero(np.diff(e) > tol) + 1, len(e)]
    blocks = tuple(slice(a, b) for a, b in zip(starts[:-1], starts[1:], strict=True))
    if any(e[s.stop - 1] - e[s.start] > tol for s in blocks):
        raise ArithmeticError("ambiguous ionic degeneracy")
    return blocks


def _removal(parent, states, v):
    """Return sqrt(w_g/6) <j|c_p|g> in the core-ion basis."""
    rows = {s: j for j, s in enumerate(states)}
    w = parent.ground_weights
    vi = parent._Vi[:, : len(w)]
    source = np.empty((len(v), len(w), NC), complex)
    for p in range(NC):
        # Include the frozen occupied ligand bits of the original RAS.
        target, sign = zip(*(_apply_c(s, NS + p) for s in parent._st_i), strict=True)
        idx = [rows[t] for t in target]
        source[:, :, p] = v[idx].conj().T @ (np.asarray(sign)[:, None] * vi)
    # Check each core orbital and each thermal root before weighting, so
    # small occupations cannot hide a broken removal channel.
    if not np.allclose(np.sum(abs(source) ** 2, axis=0), 1.0, atol=1e-11, rtol=0):
        raise ArithmeticError("incomplete 2p removal closure")
    source *= (np.sqrt(w) / np.sqrt(NC))[None, :, None]
    return source


@dataclass(frozen=True, eq=False, slots=True)
class IonizedL23:
    """Fixed N-1 core ion and a factored thermal density from prepare_ionization.

    The photoelectron direction and spin are unobserved. The sudden approximation
    weights the six 2p spin orbitals equally and incoherently. Energies are
    raw differences of the specified configuration Hamiltonians, in eV. A
    common energy reference across configurations is the caller's input.
    Without it only relative positions within each spectrum are meaningful.
    """

    n_d: int
    parent_eV: np.ndarray
    hole_eV: np.ndarray
    _states: tuple[int, ...] = field(repr=False)
    _vectors: np.ndarray = field(repr=False)
    _source: np.ndarray = field(repr=False)
    _blocks: tuple[slice, ...] = field(repr=False)

    def xps_sticks(self):
        """Return signed E_h(N-1) - E_g(N) and sudden removal weights.

        Flattened order is (thermal root, ionic root). Weights sum to six.
        Only the sum inside a degenerate ionic subspace is basis independent.
        """
        gaps = self.hole_eV[None, :] - self.parent_eV[:, None]
        strength = NC * (abs(self._source) ** 2).sum(axis=2).T
        return gaps.ravel(), strength.ravel()

    def xes_sticks(self, valence):
        """Return E_h(N-1) - E_f(N-1) and reduced 3d to 2p emission weights.

        valence supplies the 2p6 d^(n-1) ionic Hamiltonian. Sum over all
        three dipoles with unit radial integral, per ionization. No photon
        frequency factor, detector, lifetime or instrumental kernel is applied.
        Dephase between distinct ionic energies, coherently projecting each
        degenerate group before squaring. Flattened order is (group, final
        root). The valence sector is diagonalized only when this is called.
        """
        states = ct.ras_states(self.n_d - 1, 6, 0, False)
        ef, vf = _solve(states, valence)
        eb = np.array([self.hole_eV[s].mean() for s in self._blocks])
        strength = np.zeros((len(eb), len(ef)))
        t = ct.dipole_cubic()
        source = self._source.reshape(len(self.hole_eV), -1)
        # Nondegenerate roots need just their populations. Keep full amplitude
        # vectors in every degenerate space, including nominally dark states.
        single = np.array([s.stop - s.start == 1 for s in self._blocks])
        indices = [s.start for s in self._blocks if s.stop - s.start == 1]
        population = (abs(source[indices]) ** 2).sum(axis=1)
        for q in (-1, 0, 1):
            terms = [(d, p, x) for (d, p, k), x in t.items() if k == q]
            dipole = _one_body_sparse(states, self._states, terms)
            emit = (dipole @ vf).conj().T @ self._vectors
            strength[single] += (abs(emit[:, indices].T) ** 2) * population[:, None]
            for j in np.flatnonzero(~single):
                s = self._blocks[j]
                strength[j] += (abs(emit[:, s] @ source[s]) ** 2).sum(axis=1)
        return (eb[:, None] - ef).ravel(), strength.ravel()


def prepare_ionization(parent, n_d, hole):
    """Project a PreparedL23 parent onto the complete 2p5 d^n core ion.

    Supply the N-1 hole BlockParameters explicitly. The full determinant
    bases of an isolated 3d shell are required on both neutral sectors.
    There are 6 * binomial(10,n_d) charged roots (at most 1512). No active
    ligand, shake-off electron or continuum matrix element is included.
    The parent thermal selection and its normalization are preserved.
    """
    if not isinstance(parent, ct.PreparedL23):
        raise TypeError("expected PreparedL23")
    if (
        isinstance(n_d, bool)
        or not isinstance(n_d, (int, np.integer))
        or not 1 <= n_d < ND
    ):
        raise ValueError("n_d must be an integer from 1 to 9")
    n_d = int(n_d)
    if parent._st_i != tuple(ct.ras_states(n_d, 6, 0, False)) or parent._st_f != tuple(
        ct.ras_states(n_d, 5, 0, False)
    ):
        raise ValueError("expected matching isolated d-shell parent sectors")
    w = parent.ground_weights
    if (
        w.ndim != 1
        or not len(w)
        or not np.isfinite(w).all()
        or np.any(w < 0)
        or not np.isclose(w.sum(), 1.0, atol=1e-12, rtol=0)
        or parent.ground_energies_eV.shape != w.shape
        or not np.isfinite(parent.ground_energies_eV).all()
        or parent._Vi.shape != (len(parent._st_i), len(parent._Ei))
    ):
        raise ValueError("invalid parent thermal preparation")
    states = tuple(ct.ras_states(n_d - 1, 5, 0, False))
    e, v = _solve(states, hole)
    source = _removal(parent, states, v)
    return IonizedL23(
        n_d,
        parent.ground_energies_eV,
        _readonly(e),
        states,
        _readonly(v),
        _readonly(source),
        _multiplets(e),
    )
