"""Complete static CI for the shared frozen B-spline field."""

import numpy as np

from atomx.methods.ci import CIResult, _centered_dense_eigh
from atomx.physics.csf.static_blocks import static_blocks


def solve_static(
    csfs,
    orbitals,
    workspace,
    Z,
    ns,
    *,
    nuclear_potential,
    max_determinants,
    convol_cache,
    include_breit=True,
):
    """Apply the same centered EVD per symmetry block as complete dense CI."""
    n = len(csfs)
    energies = np.empty(n)
    vectors = np.zeros((n, n))
    start = 0
    for idx, block in static_blocks(
        csfs,
        orbitals,
        workspace,
        Z,
        ns,
        nuclear_potential=nuclear_potential,
        max_determinants=max_determinants,
        convol_cache=convol_cache,
        include_breit=include_breit,
    ):
        end = start + len(idx)
        w, v, _ = _centered_dense_eigh(block, driver="evd")
        energies[start:end] = w
        vectors[idx, start:end] = v
        start = end
    if start != n:
        raise ArithmeticError("incomplete static block assembly")
    order = np.argsort(energies, kind="stable")
    return CIResult(
        energies[order],
        vectors[:, order],
        provenance={
            "solver": "dense-frozen-blocks",
            "breit": "static-breit-gaunt-retardation-in-blocks"
            if include_breit
            else "none",
        },
    )
