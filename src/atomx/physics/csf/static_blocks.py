"""Build complete real B-spline static Breit CI blocks on frozen spinors."""

from functools import lru_cache

import numpy as np

from atomx.angular.csf_hamiltonian import (
    MAX_BLOCK_DETERMINANTS,
    csf_signature,
)
from atomx.numerics.radial_workspace import eval_orbital_pair, workspace_arrays
from atomx.numerics.yk import compute_yk
from atomx.physics.csf import matrix
from atomx.physics.csf.paired_angular import block_matrices


def static_evaluator(orbitals_dict, bsp_data):
    """Resolve the two Gaunt pair densities once, preserving Dirac components."""
    if isinstance(bsp_data, matrix.GridCIWorkspace):
        raise ValueError("static pair reuse requires B-splines")
    from atomx.physics.csf.retardation import radial_evaluator

    evaluate_retardation = radial_evaluator(orbitals_dict, bsp_data)
    gr, grw = workspace_arrays(bsp_data)

    # The caches live for one CI build, never across changed spinors.
    # P and Q use different spline spaces, including on mixed pairs.
    @lru_cache(maxsize=128)
    def wave(n, kappa):
        pq = matrix._get_orb((n, kappa), orbitals_dict)
        return eval_orbital_pair(*pq, bsp_data)

    def component(label):
        part, n, kappa = label
        if part not in ("P", "Q"):
            raise ValueError("Gaunt components must be P or Q")
        return wave(n, kappa)[0 if part == "P" else 1]

    @lru_cache(maxsize=512)
    def density(pair):
        return component(pair[0]) * component(pair[1])

    @lru_cache(maxsize=512)
    def potential(rank, pair):
        return compute_yk(density(pair), gr, grw, *gr.shape, rank)

    @lru_cache(maxsize=8192)
    def gaunt(rank, left, right):
        # Retain both orderings of the within-cell partial integrals.
        return float(
            0.5
            * np.sum(
                grw
                * (
                    density(left) * potential(rank, right)
                    + density(right) * potential(rank, left)
                )
            )
        )

    def evaluate(key):
        if key[0] == "t":
            return evaluate_retardation(key)
        if key[0] != "g":
            raise ValueError("expected a static Breit key")
        _, rank, a, c, b, d = key
        left = tuple(sorted((a, c)))
        right = tuple(sorted((b, d)))
        if right < left:
            left, right = right, left
        return gaunt(rank, left, right)

    return evaluate


def static_blocks(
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
    """Yield one dense block at a time, without allocating a global Hamiltonian.

    Keep both orientations of the ordinary Coulomb and one-body quadratures.
    The supplied cell cache may be used only on its native grid.
    """
    if isinstance(workspace, matrix.GridCIWorkspace):
        raise ValueError("frozen blocks require B-splines")
    matrix._check_orbitals_present(csfs, orbitals)
    matrix._reset_memo_for_ci_build(workspace, nuclear_potential)
    if convol_cache is not None and convol_cache.same_grid(workspace):
        matrix._SLATER_MEMO["_convol_cache"] = convol_cache
    matrix._SLATER_MEMO["_nuclear_potential"] = nuclear_potential
    matrix._check_orbital_metric(csfs, orbitals, workspace, Z, ns)
    dc = matrix._radial_evaluator(
        orbitals, workspace, Z, ns, nuclear_potential=nuclear_potential
    )
    breit = static_evaluator(orbitals, workspace) if include_breit else None
    cap = MAX_BLOCK_DETERMINANTS if max_determinants is None else max_determinants
    groups = [idx for _, idx in matrix._group_csf_indices(csfs)]
    blocks = [[csf_signature(csfs[i]) for i in idx] for idx in groups]
    yield from zip(
        groups,
        block_matrices(blocks, dc, max_determinants=cap, breit_evaluator=breit),
        strict=True,
    )
