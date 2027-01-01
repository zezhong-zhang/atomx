"""Quantum thermal dipole moments of two coupled quadratic surfaces.

The optical amplitude is linear in the *common* displacement coordinates.
Integration is exact for these moments, not a vibrational linewidth model.
For real nuclear Hamiltonians the initial diagonal thermal kernel is a
Gaussian. Its one-sided derivative on the diagonal is half the derivative
of that Gaussian. With L A = H_f A - A H_i and D = hbar^2 / mass,
L A = deltaV A - D grad A . grad. Evaluate <A^* L A> and ||(L-mean)A||²
including the kinetic terms. Coordinates in bohr, energies in cm^-1.
"""

from __future__ import annotations

import numpy as np

from atomx.constants import HARTREE_CM1
from docs.branch_physics import ce_mforce, ce_transmit

# Four nodes per dimension integrate all mixed terms through degree 7.
_X, _W = np.polynomial.hermite_e.hermegauss(4)
NODES = np.stack(np.meshgrid(_X, _X), -1).reshape(-1, 2)
WEIGHTS = np.outer(_W, _W).ravel() / (2 * np.pi)


def moments(gap, mu, slope, surfaces, mass, initial, final):
    """One or many branches, all Cartesian components and partners retained."""
    i, j = map(np.asarray, (initial, final))
    gap, mu, b = map(np.asarray, (gap, mu, slope))
    n = gap.size
    if not (
        gap.shape == i.shape == j.shape == (n,)
        and mu.ndim == 2
        and mu.shape[0] == n
        and b.shape == (n, 2, mu.shape[1])
        and np.issubdtype(i.dtype, np.integer)
        and np.issubdtype(j.dtype, np.integer)
        and (i >= 0).all()
        and (i < 7).all()
        and (j >= 7).all()
        and (j < 9).all()
        and n
        and np.all(gap > 0)
        and mass > 0
        and np.isfinite(mass)
        and all(np.isfinite(v).all() for v in (gap, mu, b))
    ):
        raise ValueError("invalid branch, amplitude or mass")
    s = surfaces
    d = HARTREE_CM1 / mass
    k, cov = s["k"][i], s["cov"][i]
    dk = s["k"][j] - k
    dg = s["g"][j] - s["g"][i]
    q = s["minima"][i, None] + NODES @ np.linalg.cholesky(cov).swapaxes(-1, -2)
    grad = q @ dk + dg[:, None]
    change = 0.5 * np.sum(q * (grad + dg[:, None]), axis=2)
    a = mu[:, None] + q @ b
    strength = np.sum(abs(a) ** 2, axis=-1)
    norm = strength @ WEIGHTS
    if not np.all(norm > 0):
        raise ArithmeticError("zero branch strength")
    b2 = np.sum(abs(b) ** 2, axis=(1, 2))
    shift = ((change * strength) @ WEIGHTS + 0.5 * d * b2) / norm
    centered = change - shift[:, None]
    mixed = np.sum((grad @ b * a.conj()).real, axis=-1)
    momentum = d * np.sum(((k @ cov) @ b * b.conj()).real, axis=(1, 2))
    second = (
        strength * centered**2 + d * (mixed + centered * b2[:, None])
    ) @ WEIGHTS + momentum
    mean = gap + shift
    if not (np.all(second > 0) and np.all(mean > 9 * np.sqrt(second / norm))):
        raise ArithmeticError("invalid second moment or unsupported envelope")
    return norm, mean, np.sqrt(second / norm)


def resolved(thermal, mode, raw, temperature, mu, derivative, *, distinct):
    """The gap / 3Ha factor cancels in the area of the causal susceptibility."""
    gap = np.asarray(thermal["lines_cm1"])
    e = np.asarray(thermal["initial_cm1"])
    mu = np.asarray(mu)
    b = np.asarray(derivative)
    if not (
        mode["cluster"] == 16
        and gap.shape == (7, 2)
        and e.shape == (7,)
        and mu.shape == (7, 2, 12)
        and b.shape == (2, 7, 2, 12)
        and np.allclose(gap, mode["lines_cm1"], atol=1e-7, rtol=0)
        and np.allclose(e[:, None] + gap, gap[0], atol=1e-6, rtol=0)
        and np.allclose(
            gap * np.sum(abs(mu) ** 2, axis=2) / (3 * HARTREE_CM1),
            thermal["models"]["dynamic"]["f"],
            atol=1e-11,
            rtol=0,
        )
    ):
        raise ValueError("unmatched CeO16 optical frame")
    if not distinct:
        raw = dict(raw, gap_hessian_cm1_bohr2=np.zeros((2, 2, 9)))
    mass = mode["mass_me"]
    s = ce_mforce.surface(raw, mass, temperature)
    p = ce_transmit._boltzmann(e + s["free"][:7], temperature)
    i, j = np.indices((7, 2)).reshape(2, -1)
    z, center, width = moments(
        gap.ravel(), mu[i, j], b[:, i, j].transpose(1, 0, 2), s, mass, i, j + 7
    )
    return [
        dict(
            i=int(ii),
            j=int(jj),
            population=float(p[ii]),
            area=float(z[n] / (3 * HARTREE_CM1)),
            center=float(center[n]),
            sigma=float(width[n]),
        )
        for n, (ii, jj) in enumerate(zip(i, j, strict=True))
    ]
