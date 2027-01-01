"""Independent radial control of the Coulomb and ECP terms, without SCF.

Use the first contracted s function of the first long-bond oxygen. A
single boundary Y ion contributes nearly all of the fourth difference.
Integrate only its local ECP independently. The nonlocal channels and
other centers are left intact. This does not correct an SCF total energy.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import roots_legendre

from docs.branch_physics import ce_mforce as mf

OXYGEN = 5
YTTRIUM = 28
Q = np.arange(-2, 3) * mf.sample.H
FOURTH = np.array([1, -4, 6, -4, 1])


def local_pair(distance, a, coeff, powers, n):
    """Element of the local ECP between coincident normalized contracted s orbitals.

    The angular integral divided by 4 pi is exp(-p(r-D)^2) times
    (1-exp(-4 p r D))/(4 p r D), p = a_i+a_j. ECP power index includes
    the radial Jacobian. Return the full primitive pair decomposition, Ha.
    """
    a, coeff = np.asarray(a), np.asarray(coeff)
    if not (
        a.shape == coeff.shape
        and a.ndim == 1
        and np.all(a > 0)
        and distance > 0
        and np.isfinite(distance)
        and n >= 16
    ):
        raise ValueError("invalid displaced s-pair")
    x, w = roots_legendre(n)
    # Split at all primitive widths and close at 12 diffuse lengths.
    p = a[:, None] + a
    c = coeff * (2 * a / np.pi) ** 0.75
    offsets = 1 / np.sqrt(2 * a)
    cuts = np.unique(
        np.r_[
            0.0,
            distance,
            distance - offsets,
            distance + offsets,
            distance + 12 * max(offsets),
        ]
    )
    cuts = cuts[cuts >= 0]
    left, right = cuts[:-1, None], cuts[1:, None]
    r = ((left + right + (right - left) * x) * 0.5).ravel()
    weights = ((right - left) * w * 0.5).ravel()
    return _integrate(distance, r, weights, p, c, powers)


def _integrate(distance, r, weights, p, c, powers, cut=False):
    u = sum(
        r**k * term[1] * np.exp(-term[0] * r**2)
        for k, row in enumerate(powers)
        for term in row
    )
    t = 4 * p[:, :, None] * r * distance
    integrand = np.exp(-p[:, :, None] * (r - distance) ** 2) * (-np.expm1(-t)) / t
    if cut:
        integrand[p[:, :, None] * (distance**2 - (r - distance) ** 2) > 460] = 0
    return 4 * np.pi * np.outer(c, c) * (integrand @ (weights * u))


def gaussian(distance, a, c, powers):
    """Analytic n=2 contribution, including off-diagonal s contractions."""
    p = a[:, None] + a
    normalized = c * (2 * a[:, None] / np.pi) ** 0.75
    v = sum(
        term[1]
        * (np.pi / (p + term[0])) ** 1.5
        * np.exp(-(distance**2) * term[0] * p / (p + term[0]))
        for term in powers[2]
    )
    return normalized.T @ v @ normalized


def check():
    from importlib.metadata import version

    from pyscf import lib
    from pyscf.dft.radi import gauss_chebyshev

    t = perf_counter()
    path = mf.HERE / "ce_mforce.json"
    refs = json.loads(path.read_bytes())
    points = {(r["q_bohr"], r["s_bohr"]): r for r in refs["rows"]}
    shape, _ = mf.ce_outer.structure("film")
    outer = mf.ce_aimp.centers(shape, 8)
    cell, xyz, charge, old, new, _ = shape
    omitted = np.vstack([np.zeros(3), old[:8], outer])
    field = mf.ce_mutual.ewald(
        [cell] * 3, xyz, charge, omitted, *mf.ce_mutual.ce_environment._EWALD
    )
    labels, coords = mf.ce_mutual.boundary(shape, outer)
    ions = mf.ce_mutual.ce_ground._ions(labels, coords, False)
    rows = []
    for q in Q:
        row = points[q, -q]
        moved = mf.sample.shift(shape, q, -q)
        sites = mf.ce_aimp.centers(moved, 8)
        tags, positions = mf.ce_mutual.boundary(moved, sites)
        mol = mf.ce_mutual._molecule(
            moved, sites, mf.sample.radial.BASIS, "cc-pvdz", False
        )
        pos, nuc = mol.atom_coords(), mol.atom_charges()
        if not (
            tags == labels
            and np.array_equal(coords, positions)
            and np.array_equal(outer, sites)
            and hashlib.sha256(pos.tobytes()).hexdigest() == row["basis_coords_sha256"]
        ):
            raise ValueError("site ordering changed")
        whole = mol + ions
        sh = mol.aoslice_by_atom()[OXYGEN, 0]
        label = whole.atom_symbol(YTTRIUM)
        if not (
            label == "Y1"
            and whole.bas_angular(sh) == 0
            and whole.atom_symbol(OXYGEN) == "O1"
        ):
            raise ValueError("changed ion or shell label")
        a = whole.bas_exp(sh)
        c = whole.bas_ctr_coeff(sh)[:, 0]
        d = np.linalg.norm(whole.atom_coord(OXYGEN) - whole.atom_coord(YTTRIUM))
        powers = dict(whole._ecp[label][1])[-1]

        def integral(m, sh=sh):
            return float(
                m.intor("ECPscalar", hermi=1, shls_slice=(sh, sh + 1, sh, sh + 1))[0, 0]
            )

        full = integral(whole)
        # Diagnostic restriction of a freshly built molecule to one ionic channel.
        b = whole._ecpbas
        whole._ecpbas = b[(b[:, 0] == YTTRIUM) & (b[:, 1] == -1)]
        local = integral(whole)
        # Retain all non-Gaussian powers exactly as supplied to PySCF.
        whole._ecpbas = whole._ecpbas[whole._ecpbas[:, 3] == 2]
        clipped2 = integral(whole)
        gaussian2 = gaussian(d, a, whole.bas_ctr_coeff(sh), powers)
        r, w = gauss_chebyshev(2047)
        c0 = c * (2 * a / np.pi) ** 0.75
        clipped = _integrate(d, r, w, a[:, None] + a, c0, powers, True)
        pairs = local_pair(d, a, c, powers, 96)
        error = np.max(abs(pairs - local_pair(d, a, c, powers, 48)))
        check2 = local_pair(d, a, c, [[], [], powers[2]], 96).sum()
        if not abs(check2 - gaussian2[0, 0]) < 1e-13:
            raise ArithmeticError("local Gaussian mismatch")
        if not error < 1e-13:
            raise ArithmeticError("quadrature not converged")
        near = (a[:, None] + a) * d**2
        i, j = np.unravel_index(np.argmin(abs(near - 460)), near.shape)
        g = row["ground"]
        terms = dict(
            coulomb=mol.energy_nuc(),
            field=nuc @ field.at(pos),
            moved_cations=nuc
            @ (3 * (1 / cdist(pos, new[8:]) - 1 / cdist(pos, old[8:])).sum(axis=1)),
            pol=g["free"]["polarization_Ha"],
            free=g["free"]["energy_Ha"],
            clamped=g["clamped"]["energy_Ha"],
            initial=g["clamped"]["initial_Ha"],
            ecp=full,
            local=local,
            independent=pairs.sum(),
            replaced=full - local + pairs.sum(),
            pair=2 * pairs[i, j],
            clipped=clipped.sum(),
            local2=clipped2,
            gaussian2=gaussian2[0, 0],
            corrected_ecp=full - clipped2 + gaussian2[0, 0],
        )
        rows.append(
            dict(
                q_bohr=q,
                distance_bohr=float(d),
                exponents=[a[i], a[j]],
                pD2=float(near[i, j]),
                gaussian2_Ha=gaussian2.tolist(),
                error_Ha=float(error),
                energy_Ha=terms,
            )
        )
    fourth = {
        key: float(
            FOURTH @ np.array([r["energy_Ha"][key] for r in rows]) * mf.HARTREE_CM1
        )
        for key in rows[0]["energy_Ha"]
    }
    source = Path(lib.__file__).parent / "gto" / "nr_ecp.c"
    return dict(
        sha256={
            str(f.resolve().relative_to(mf.ce_outer.ROOT)): mf.ce_structure.sha(f)
            for f in [Path(__file__), Path(mf.__file__), path]
        },
        pyscf=version("pyscf"),
        nr_ecp_c=mf.ce_structure.sha(source),
        nr_ecp_h=mf.ce_structure.sha(source.with_suffix(".h")),
        exponents=a.tolist(),
        coefficients=c.tolist(),
        powers=powers,
        rows=rows,
        fourth_cm1=fourth,
        wall_s=perf_counter() - t,
    )


if __name__ == "__main__":
    mf.ce_structure.dump(sys.argv[1], check())
