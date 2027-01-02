"""Reusable L-edge spectroscopy from one prepared thermal cluster.

The N-electron neutral excited space and the ionized N-1 space both have a
2p hole but different valence charges. Only the former propagates the
resonant photon and the neutral density operators. No process-global cache.
"""

from dataclasses import dataclass
from functools import cached_property
from types import MappingProxyType

import numpy as np

from atomx.embedding import charge_transfer_multiplet as ct
from atomx.embedding import core_spectra as cs


def _scalar(value):
    x = np.asarray(value)
    if x.ndim or x.dtype.kind not in "fiu" or not np.isfinite(x):
        raise ValueError("a finite real scalar energy in eV is required")
    return float(x)


@dataclass(frozen=True, eq=False, kw_only=True)
class L23Workflow:
    """Branch from an existing prepare_l23[_blocks] result, without a new CI.

    core_offset_eV adds one constant to the *neutral core excitation*
    energies of this model. Pass zero explicitly for the original cluster
    reference. Both photon axes and the EELS poles use the same reference.
    Valence losses, XPS and nonresonant XES do not inherit that offset.

    The optical path uses all final roots of a dense initial solution and
    exact intermediate poles. The parent retains its original preparation
    and population cuts. max_bytes limits estimated dense work per neutral
    call, excluding caller-owned inputs and already prepared ground states.
    The ionized branch has its own determinant-space contract.
    """

    parent: ct.PreparedL23
    core_offset_eV: float
    max_bytes: int = 2**30

    def __post_init__(self):
        if not isinstance(self.parent, ct.PreparedL23):
            raise TypeError("expected a prepared L23 parent")
        if (
            not isinstance(self.max_bytes, (int, np.integer))
            or isinstance(self.max_bytes, bool)
            or self.max_bytes < 1
        ):
            raise ValueError("max_bytes must be a positive integer")
        object.__setattr__(self, "max_bytes", int(self.max_bytes))
        object.__setattr__(self, "core_offset_eV", _scalar(self.core_offset_eV))

    def _budget(self, extra):
        i, n = self.parent.dims
        # Complex-equivalent arrays, including diagonalization workspace,
        # intermediate states, the three operators, sparse lifts and temporaries.
        estimate = 16 * (10 * n * n + 12 * i * n + 48 * i + int(extra))
        if estimate > self.max_bytes:
            raise MemoryError(f"estimated optical work {estimate} exceeds max_bytes")

    @cached_property
    def optical(self) -> cs.CoreKH:
        """Common signed E1 tensor and full neutral poles for XAS and RIXS."""
        p = self.parent
        if p.initial_solver != "dense":
            raise ValueError("full optical tensor needs a dense initial solve")
        self._budget(0)
        en, vn = p._core_eigenpairs
        weights = np.zeros(len(p._Ei))
        weights[: len(p.ground_weights)] = p.ground_weights
        t = ct.dipole_cubic()
        transforms = {}
        for index, q in enumerate((-1, 0, 1)):
            terms = [(d, c, v) for (d, c, k), v in t.items() if k == q]
            # Use the parent's cubic convention on BOTH ends of the KH sum.
            lift = cs._one_body_sparse(p._st_i, p._st_f, terms)
            # Reuse the exact thermal sources also consumed by the density
            # response and by the original continued-fraction XAS.
            incoming = np.column_stack([v[index] for v in p._incoming])
            rest = lift @ p._Vi[:, len(p.ground_weights) :]
            transforms[q] = cs._readonly(vn.conj().T @ np.hstack((incoming, rest)))
        poles = en + self.core_offset_eV
        if not np.isfinite(poles).all():
            raise ValueError("nonfinite intermediate energy")
        return cs.CoreKH(
            p._Ei,
            cs._readonly(poles),
            cs._readonly(weights),
            MappingProxyType(transforms),
        )

    def xas(self, omega_eV, *, gamma_l3_eV, gamma_l2_eV, l3_l2_split_eV):
        """Isotropic absorption, unit radial dipole. Both widths are FWHM."""
        axis = cs._energy_axis(omega_eV, gamma_l3_eV)
        split = _scalar(l3_l2_split_eV)
        cs._energy_axis(axis, gamma_l2_eV)
        self._budget(5 * len(axis) + 4 * min(256, len(axis)) * self.parent.dims[1])
        p, kh = self.parent, self.optical
        widths = np.where(axis < split, gamma_l3_eV, gamma_l2_eV) / 2
        spectrum = np.zeros_like(axis)
        total = 0.0
        for g in np.flatnonzero(kh.weights):
            strength = kh.weights[g] * sum(
                abs(t[:, g]) ** 2 for t in kh.transitions.values()
            )
            total += float(strength.sum())
            gap = kh.intermediate_eV - kh.initial_eV[g]
            for part in cs._blocks(len(axis), 256):
                dx = axis[part, None] - gap
                half = widths[part, None]
                spectrum[part] += (half / np.pi / (dx**2 + half**2)) @ strength
        return ct.L23Result(
            axis, spectrum, p.ground_energies_eV, p.ground_weights, p.dims, total
        )

    def rixs(self, omega_in_eV, loss_eV, *, gamma_core_eV, loss_fwhm_eV):
        """Isotropic scattering to every neutral final state, both widths FWHM.

        Each incident energy is in the same reference as xas. Signed loss
        is E_final - E_initial for each member of the thermal ensemble.
        """
        axis = cs._energy_axis(omega_in_eV, gamma_core_eV)
        loss = cs._energy_axis(loss_eV, loss_fwhm_eV)
        p = self.parent
        i, n = p.dims
        origins, groups = np.unique(p.ground_energies_eV, return_inverse=True)
        cols = len(origins) * i
        self._budget(
            4 * len(axis) * (cols + len(loss))
            + 5 * cols
            + 5 * min(64, len(axis)) * (i + n)
            + 5 * min(256, len(loss)) * i
        )
        kh = self.optical
        sticks = np.zeros((len(axis), len(origins), i))
        for incoming in kh.transitions:
            for outgoing in kh.transitions:
                for g, part, amp in kh.amplitudes(
                    axis, incoming, outgoing, gamma=gamma_core_eV / 2
                ):
                    sticks[part, groups[g]] += kh.weights[g] * abs(amp) ** 2
        gaps = kh.initial_eV[None, :] - origins[:, None]
        out = np.zeros((len(axis), len(loss)))
        sigma = loss_fwhm_eV / np.sqrt(8 * np.log(2))
        for part in cs._blocks(len(loss), 256):
            for j, poles in enumerate(gaps):
                out[:, part] += (
                    sticks[:, j] @ ct._loss_kernel(loss[part], poles, sigma).T
                )
        order = np.argsort(gaps.ravel(), kind="stable")
        return ct.RIXSResult(
            axis,
            loss,
            out,
            gaps.ravel()[order],
            sticks.reshape(len(axis), -1)[:, order],
        )

    def density(self, *, q_bohr_inv, radial_l1, radial_l3):
        """Prepare a directed density vertex once for core EELS, chi and W."""
        from atomx.embedding.l23_loss import prepare_loss

        return prepare_loss(
            self.parent,
            q_bohr_inv=q_bohr_inv,
            radial_l1=radial_l1,
            radial_l3=radial_l3,
            core_offset_eV=self.core_offset_eV,
            max_bytes=self.max_bytes,
        )

    def ionize(self, n_d, *, hole):
        """Prepare a sudden 2p ionization once for XPS and nonresonant XES.

        Explicitly supply N-1 hole parameters. Keep the returned object to
        use the same ionized ensemble for both spectra. Its valence sector
        is prepared only when xes_sticks(valence) is requested.
        """
        from atomx.embedding.l23_ionization import prepare_ionization

        return prepare_ionization(self.parent, n_d, hole)
