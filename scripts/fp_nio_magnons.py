"""NiO AFM-II magnon dispersion from linear spin-wave theory with the first-principles J1, J2.

Two-sublattice collinear LSWT, H = sum_pairs J_ij S_i.S_j (J > 0 antiferromagnetic), S = 1,
isotropic exchange only (the 0.1 meV-scale anisotropies give the low-q gaps, irrelevant here):
    hbar w(q) = S sqrt[(J_A(0) - J_P(0) + J_P(q))^2 - J_A(q)^2],
J_A/J_P = sum over antiparallel/parallel neighbours of J_d exp(i q.d).
Reference: the same expression with the neutron fit of Hutchings & Samuelsen, PRB 6, 3447 (1972),
J1 = -1.37 meV (ferromagnetic in this convention), J2 = 19.01 meV.  Comparison is with the
fitted model, i.e. with the measured dispersion as they parametrised it.
"""
import itertools
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "output" / "fp_xas"
A = 1.0                                   # cubic lattice constant (units cancel in q.d)


def neighbours():
    nn = [np.array(v) * A / 2 for v in itertools.product((-1, 0, 1), repeat=3)
          if sorted(map(abs, v)) == [0, 1, 1]]
    nnn = [np.array(v) * A for v in itertools.product((-1, 0, 1), repeat=3) if sorted(map(abs, v)) == [0, 0, 1]]
    def par(d):                                               # AFM-II: (111) plane index (x+y+z)/a
        return round(d.sum() / A) % 2 == 0

    return [(d, "J1", par(d)) for d in nn] + [(d, "J2", par(d)) for d in nnn]


NB = neighbours()


def omega(q, J1, J2, S=1.0):
    J = {"J1": J1, "J2": J2}
    def jsum(qq, parallel):
        return sum(J[k] * np.cos(qq @ d) for d, k, p in NB if p == parallel)

    def jp(qq):
        return jsum(qq, True)

    def ja(qq):
        return jsum(qq, False)

    z = np.zeros(3)
    return S * np.sqrt(np.maximum((ja(z) - jp(z) + jp(q)) ** 2 - ja(q) ** 2, 0.0))


def path():
    """Gamma -> X -> W -> L -> Gamma of the cubic (chemical) fcc zone, 2 pi / a units."""
    pts = {"G": (0, 0, 0), "X": (1, 0, 0), "W": (1, 0.5, 0), "L": (0.5, 0.5, 0.5)}
    seq = ["G", "X", "W", "L", "G"]
    qs, lab = [], []
    for a, b in zip(seq[:-1], seq[1:], strict=True):
        for t in np.linspace(0, 1, 40, endpoint=False):
            qs.append((1 - t) * np.array(pts[a]) + t * np.array(pts[b]))
        lab.append(a)
    qs.append(np.array(pts["G"]))
    return 2 * np.pi / A * np.array(qs), seq


if __name__ == "__main__":
    j = json.loads((OUT / "nio_j2.json").read_text())
    models = {"PBE+U_LR": (j["J1_eV"], j["J2_eV"]), "Hutchings1972": (-0.00137, 0.01901)}
    if "J1_eV" not in j:
        raise SystemExit("run scripts/fp_nio_exchange.py first (needs J1)")
    qs, seq = path()
    rng = np.random.default_rng(0)
    qrand = 2 * np.pi / A * rng.uniform(-1, 1, (4000, 3))
    res = {}
    for name, (J1, J2) in models.items():
        w = np.array([omega(q, J1, J2) for q in qs])
        res[name] = {"J1_meV": J1 * 1e3, "J2_meV": J2 * 1e3,
                     "max_eV": float(max(w.max(), max(omega(q, J1, J2) for q in qrand))),
                     "path_eV": np.round(w, 5).tolist()}
    ref = np.array(res["Hutchings1972"]["path_eV"])
    fp = np.array(res["PBE+U_LR"]["path_eV"])
    res["rms_vs_fit_meV"] = float(np.sqrt(np.mean((fp - ref) ** 2)) * 1e3)
    res["path"] = seq
    (OUT / "nio_magnons.json").write_text(json.dumps(res, indent=1))
    for n in models:
        print(n, {k: v for k, v in res[n].items() if k != "path_eV"})
    print("rms(FP - neutron fit) along G-X-W-L-G:", round(res["rms_vs_fit_meV"], 2), "meV")


def local_spin_flip_spectrum(J1, J2, n_q=40, fwhm=0.01, grid=None):
    """Local (q-integrated) ΔS_z = 1 spectrum: magnon DOS of the LSWT dispersion over the full
    zone, Gaussian-broadened.  In the local approximation the single-ion spin-flip RIXS weight
    is distributed over the magnon band in proportion to the DOS (Haverkort PRL 105, 167404 (2010)
    gives the q-resolved version).  Two-magnon (ΔS_z = 2) = self-convolution of the DOS."""
    grid = np.arange(0, 0.4, 0.001) if grid is None else grid
    ks = (np.arange(n_q) + 0.5) / n_q * 2 - 1
    w = np.array([omega(2 * np.pi / A * np.array([a, b, c]), J1, J2) for a in ks for b in ks for c in ks])
    s = fwhm / 2.3548
    dos = np.exp(-0.5 * ((grid[:, None] - w[None, :]) / s) ** 2).sum(1)
    dos /= np.trapezoid(dos, grid)
    two = np.convolve(dos, dos)[:len(grid)] * (grid[1] - grid[0])
    return grid, dos, two
