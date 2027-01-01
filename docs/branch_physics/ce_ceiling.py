"""Width-independent upper bound on the total alpha(340) / alpha(460).

Fix the first band, host, occupations, and the area and center of each
second-band Gaussian. Allow even a different arbitrary positive width for
each branch at each temperature. Preserve both poles of the susceptibility.
The bound does not cover a changed assignment, asymmetric lines, additional
replicas, inhomogeneous sites, additional loss channels or a new first band.
"""

import numpy as np

from atomx.constants import ALPHA, BOHR_RADIUS_M
from docs.branch_physics import ce_thermal, ce_transmit


def bound(lines, cell_A, ce_per_formula=0.003):
    """Enclose the complex dielectric response before taking its square root."""
    if not (
        [(u["i"], u["j"]) for u in lines] == list(np.ndindex(7, 2))
        and np.isfinite(cell_A)
        and cell_A > 0
        and 0 < ce_per_formula <= 3
        and all(
            np.isfinite([u["center"], u["area"], u["population"], u["sigma"]]).all()
            and min(u["center"], u["area"], u["sigma"]) > 0
            and 0 <= u["population"] <= 1
            for u in lines
        )
    ):
        raise ValueError("invalid envelope inputs")
    density = 8 * ce_per_formula / (cell_A * 1e-10) ** 3
    prefactor = density * ALPHA**2 * BOHR_RADIUS_M / (np.pi * 1e4)
    x = 1e7 / ce_thermal.NM
    eps = ce_transmit.index(ce_thermal.NM) ** 2 + ce_transmit.susceptibility(
        lines[::2], x, density
    )
    dispersion = np.zeros_like(x)
    loss = np.zeros_like(x)
    for row in lines[1::2]:
        w = prefactor * row["area"] * row["population"]
        if not w:
            continue
        center = row["center"]
        detune = abs(x - center)
        if np.min(detune) == 0:
            raise ValueError("no finite on-resonance width bound")
        # |Dawson(t)| <= 1/|t| from its real integral. For the loss,
        # exp(-d²/(2 sigma²))/sigma <= exp(-1/2)/|d|.
        dispersion += w * (1 / detune + 1 / (x + center))
        loss += w * np.sqrt(np.pi / (8 * np.e)) / detune
    lo = eps.real - dispersion
    hi = eps.real + dispersion
    if not (np.all(lo > 0) and np.all(eps.imag > 0)):
        raise ArithmeticError("nonpositive lower bound")
    re_min = np.sqrt(lo)
    re_max = np.sqrt((np.hypot(hi, eps.imag + loss) + hi) / 2)
    lower = 2 * np.pi * x * eps.imag / re_max
    upper = 2 * np.pi * x * (eps.imag + loss) / re_min
    return dict(
        min_alpha_cm_1=lower.tolist(),
        max_alpha_cm_1=upper.tolist(),
        max_ratio=float(upper[0] / lower[1]),
    )
