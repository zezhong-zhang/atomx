"""MP2: K pre-edge XAS/RIXS of tetrahedral Ni2+ with the full photon operator.

Many-body 1s/3d/4p cluster (embedding.core_multipole_cluster) with one-body
photon amplitudes from embedding.retarded_photon (Thomas-Fermi Ni2+ orbitals,
photon at the Ni K edge 8333 eV). For a 1s core, 1s->3d is pure E2 and
1s->4p pure E1 to all orders, so the channel split is exact.

Questions:
  1. how much pre-edge intensity the T_d p-d mixing "borrows" as E1 (vs v);
  2. E1-E2 interference in pre-edge RIXS: single crystal vs powder;
  3. full operator vs leading-order (E1 k^0 + E2 k^1) operator;
  4. order-consistent intensity truncation of the pre-edge XAS: sign.

Output: output/rixs_mp2/report.json, mp2.png
"""
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

from atomx.embedding import core_multipole_cluster as cm
from atomx.embedding import retarded_photon as rp
from atomx.potentials.thomas_fermi import thomas_fermi_potential

OUT = Path(__file__).resolve().parents[1] / "output" / "rixs_mp2"
OUT.mkdir(parents=True, exist_ok=True)
E_EDGE = 8333.0
GAMMA_1S = 1.44     # Ni K core-hole FWHM [eV]
ETA_F = 0.08        # final-state HWHM for display
TWO_THETA = math.radians(90.0)


def orbitals():
    grid = rp.log_grid(1e-7, 60.0, 12000)
    V = thomas_fermi_potential(28, 26.0, grid.r)
    s = rp.solve_central(V, grid, 0, 1)[0]
    d = rp.solve_central(V, grid, 2, 1)[0]
    p = rp.solve_central(V, grid, 1, 3)[2]
    return s, d, p


def cluster(v, sym="Td"):
    if sym == "Oh":
        return cm.KEdgeCluster(n_d=8, tendq=-1.1, v_pd=0.0, symmetry="Oh")
    return cm.KEdgeCluster(n_d=8, tendq=0.35, v_pd=v, symmetry="Td")


def rotation(a, b, g):
    def rz(t):
        c, s = math.cos(t), math.sin(t)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])

    def ry(t):
        c, s = math.cos(t), math.sin(t)
        return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])
    return rz(a) @ ry(b) @ rz(g)


def so3_quadrature(n):
    x, w = leggauss(n)
    pts = []
    for i in range(n):
        for j in range(n):
            for kk in range(n):
                pts.append((rotation(2 * np.pi * i / n, math.acos(x[j]), 2 * np.pi * kk / n), w[j]))
    W = np.array([p[1] for p in pts])
    return [p[0] for p in pts], W / W.sum()


def lab_geometry(k, pol_in="pi"):
    """Horizontal scattering plane x-z, 2theta = 90 deg; returns lab vectors."""
    kin = k * np.array([0.0, 0, 1])
    kout = k * np.array([math.sin(TWO_THETA), 0, math.cos(TWO_THETA)])
    e_in = np.array([1.0, 0, 0]) if pol_in == "pi" else np.array([0, 1.0, 0])
    kh = kout / k
    e_out = [np.array([0, 1.0, 0]), np.cross([0, 1.0, 0], kh)]
    return kin, e_in, kout, e_out


class Channels:
    """Per-geometry many-body transition matrices by channel and order."""

    def __init__(self, c, orbs):
        self.c, self.orbs = c, orbs

    def T(self, kv, eps, mode):
        s, d, p = self.orbs
        out = {}
        for lab, sh in (("E2", ("d",)), ("E1", ("p",))):
            t_ex, t_n = cm.photon_one_body(d, p, s, kv, eps, 3, shells=sh)
            if mode == "exact":
                t = t_ex
            elif mode == "leading":
                t = t_n[0] if lab == "E1" else t_n[1]
            else:
                raise ValueError(mode)
            out[lab] = self.c.transition(t)
        return out


def xas_preedge(ch, kv, eps, n_pre=20):
    c = ch.c
    T = ch.T(kv, eps, "exact")
    g = c.ground_manifold()
    _, Ei, _ = c.hamiltonian(True)
    _, Eg, _ = c.hamiltonian(False)
    I1 = (np.abs(T["E1"][:, g]) ** 2).mean(1)
    I2 = (np.abs(T["E2"][:, g]) ** 2).mean(1)
    It = (np.abs(T["E1"][:, g] + T["E2"][:, g]) ** 2).mean(1)
    return Ei - Eg[0], I1, I2, It, slice(0, n_pre)


def rixs_parts(ch, R, mode, omega_in, k):
    """Final-state intensities: total, pure (E1E1+E2E2), mixed-parity interference."""
    c = ch.c
    kin, e_in, kout, e_outs = lab_geometry(k)
    Rt = R.T  # lab -> crystal
    Tin = ch.T(Rt @ kin, Rt @ e_in, mode)
    g = c.ground_manifold()
    _, Eg, _ = c.hamiltonian(False)
    tot = np.zeros(len(Eg))
    odd = np.zeros(len(Eg))
    for eo in e_outs:
        Tout = ch.T(Rt @ kout, Rt @ eo, mode)
        for gi in g:
            A = {(a, b): cm.kh_amplitudes(c, Tin[a], Tout[b], omega_in, GAMMA_1S, gi)
                 for a in ("E1", "E2") for b in ("E1", "E2")}
            pure = A[("E1", "E1")] + A[("E2", "E2")]
            mixed = A[("E1", "E2")] + A[("E2", "E1")]
            tot += np.abs(pure + mixed) ** 2 / len(g)
            odd += 2 * np.real(np.conj(pure) * mixed) / len(g)
    return Eg - Eg[0], tot, odd


def lorentz(grid, x, w, eta=ETA_F):
    return (w[None, :] * (eta / np.pi) / ((grid[:, None] - x[None, :]) ** 2 + eta**2)).sum(1)


def main():
    orbs = orbitals()
    k = rp.photon_wavenumber_au(E_EDGE)
    rots, wts = so3_quadrature(6)
    report = {"ion": "Ni2+ (TF orbitals), K edge 8333 eV", "Gamma_1s_FWHM": GAMMA_1S}

    # 1. dipole borrowing vs v (powder-averaged pre-edge XAS)
    borrow = []
    for v in (0.0, 0.25, 0.5, 0.75, 1.0):
        ch = Channels(cluster(v), orbs)
        I1s = I2s = Its = 0.0
        for R, w in zip(rots, wts, strict=True):
            kv = R.T @ np.array([0, 0, k])
            for e in (R.T @ np.array([1.0, 0, 0]), R.T @ np.array([0, 1.0, 0])):
                _, I1, I2, It, pre = xas_preedge(ch, kv, e)
                I1s += w * I1[pre].sum()
                I2s += w * I2[pre].sum()
                Its += w * It[pre].sum()
        borrow.append({"v_pd": v, "E1": I1s, "E2": I2s, "total": Its,
                       "E1_fraction": I1s / Its, "cross_rel": (Its - I1s - I2s) / Its})
        print(f"v={v:4.2f}  pre-edge E1 fraction={I1s/Its:.3f}  E2={I2s:.3e} E1={I1s:.3e} "
              f"cross/total={(Its-I1s-I2s)/Its:.1e}")
    oh = Channels(cluster(0.0, "Oh"), orbs)
    _, I1o, I2o, Ito, pre = xas_preedge(oh, np.array([0, 0, k]), np.array([1.0, 0, 0]))
    report["dipole_borrowing"] = borrow
    report["Oh_preedge_E1"] = float(I1o[pre].sum())

    # 2./3. RIXS at the strongest pre-edge resonance (v = 0.5)
    ch = Channels(cluster(0.5), orbs)
    E_I, I1, I2, It, pre = xas_preedge(ch, np.array([0, 0, k]), np.array([1.0, 0, 0]))
    w_in = float(E_I[pre][np.argmax(It[pre])])
    grid = np.linspace(-0.5, 5.0, 2201)
    # single crystal: sample rotation about the vertical (y) axis
    scan = []
    for phi in np.linspace(0, 2 * np.pi, 25):
        R = rotation(0, phi, 0) @ rotation(0.3, 0.6, 0.0)
        loss, tot, odd = rixs_parts(ch, R, "exact", w_in, k)
        scan.append({"phi": float(phi), "total": float(tot.sum()), "odd": float(odd.sum()),
                     "odd_max_rel": float(np.max(np.abs(odd)) / np.max(tot))})
    R0 = rotation(0, scan[int(np.argmax([abs(s_['odd']) for s_ in scan]))]["phi"], 0) @ rotation(0.3, 0.6, 0.0)
    loss, tot_ex, odd_ex = rixs_parts(ch, R0, "exact", w_in, k)
    _, tot_ld, odd_ld = rixs_parts(ch, R0, "leading", w_in, k)
    # powder
    P_tot = P_odd = 0.0
    P_tot_f = np.zeros_like(tot_ex)
    P_odd_f = np.zeros_like(tot_ex)
    for R, w in zip(rots, wts, strict=True):
        _, t_, o_ = rixs_parts(ch, R, "exact", w_in, k)
        P_tot_f += w * t_
        P_odd_f += w * o_
    P_tot, P_odd = P_tot_f.sum(), P_odd_f.sum()
    print(f"RIXS at w_in={w_in:.3f}: single-crystal max |odd|/peak = {max(s_['odd_max_rel'] for s_ in scan):.3e}; "
          f"powder sum odd/total = {P_odd/P_tot:.2e}, max_f |odd_f|/max tot = {np.abs(P_odd_f).max()/P_tot_f.max():.2e}")
    trunc = {"rel_change_total_sum": float(tot_ld.sum() / tot_ex.sum() - 1),
             "max_rel_change_per_final": float(np.max(np.abs(tot_ld - tot_ex)) / tot_ex.max())}
    print("leading-order operator vs exact:", trunc)

    # 4. order-consistent intensity truncation of the pre-edge XAS (single crystal)
    s, d, p = orbs
    kv, eps = R0.T @ np.array([0, 0, k]), R0.T @ np.array([1.0, 0, 0])
    _, tn = cm.photon_one_body(d, p, s, kv, eps, 3)
    t_ex, _ = cm.photon_one_body(d, p, s, kv, eps, 3)
    An = [ch.c.transition(t) for t in tn]
    Aex = ch.c.transition(t_ex)
    g = ch.c.ground_manifold()
    exact = (np.abs(Aex[:, g]) ** 2).mean(1)
    consistent = {}
    for N in (0, 1, 2, 3):
        val = np.zeros(len(exact))
        for n in range(4):
            for m in range(4):
                if n + m <= N:
                    val += np.real(np.conj(An[n][:, g]) * An[m][:, g]).mean(1)
        consistent[N] = val
    pre_sl = slice(0, 20)
    # observable lines = sums over exactly degenerate intermediate groups
    _, Ei_all, _ = ch.c.hamiltonian(True)
    groups, cur = [], [0]
    for i in range(1, len(Ei_all)):
        if Ei_all[i] - Ei_all[cur[-1]] < 1e-8:
            cur.append(i)
        else:
            groups.append(cur)
            cur = [i]
    groups.append(cur)

    def neg_lines(val):
        return int(sum(val[G].sum() < -1e-12 * exact.max() for G in groups))
    trunc_x = {f"k^{N}": {"preedge_rel_err": float(consistent[N][pre_sl].sum() / exact[pre_sl].sum() - 1),
                          "n_negative_lines": neg_lines(consistent[N]),
                          "n_negative_single_states": int(np.sum(consistent[N] < -1e-12 * exact.max()))}
               for N in consistent}
    print("XAS order-consistent truncation:", trunc_x)

    gates = {
        "G_mp2_Oh_no_preedge_E1": report["Oh_preedge_E1"] < 1e-20,
        "G_mp2_borrowing_monotone": all(b2["E1"] > b1["E1"] for b1, b2 in zip(borrow, borrow[1:], strict=False)),
        "G_mp2_xas_cross_zero": all(abs(b["cross_rel"]) < 1e-10 for b in borrow),
        "G_mp2_single_crystal_interference": max(s_["odd_max_rel"] for s_ in scan) > 1e-3,
        "G_mp2_powder_interference_zero": np.abs(P_odd_f).max() < 1e-8 * P_tot_f.max(),
    }
    gates = {k_: bool(v_) for k_, v_ in gates.items()}
    print("gates:", gates)
    report.update({"omega_in_rel_eV": w_in, "orientation_scan": scan,
                   "powder": {"odd_over_total": float(P_odd / P_tot)},
                   "leading_vs_exact": trunc, "xas_order_consistent": trunc_x, "gates": gates})
    (OUT / "report.json").write_text(json.dumps(report, indent=2))
    plot(borrow, E_I[pre], I1[pre], I2[pre], It[pre], grid, loss, tot_ex, odd_ex, tot_ld, P_tot_f, scan)
    assert all(gates.values()), gates


def plot(borrow, E_I, I1, I2, It, grid, loss, tot_ex, odd_ex, tot_ld, P_tot_f, scan):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    xg = np.linspace(E_I.min() - 2, E_I.max() + 2, 1500)
    for y, lab in ((I2, "E2 (1s->3d)"), (I1, "E1 (1s->4p, via p-d mixing)"), (It, "total")):
        ax[0].plot(xg, lorentz(xg, E_I, y, GAMMA_1S / 2), label=lab)
    ax[0].set_xlabel("absorption energy - E_g (eV, 1s binding removed)")
    ax[0].set_title("Td Ni2+ K pre-edge (lowest 20 core-hole states), v=0.5 eV")
    ax[0].legend(fontsize=8)
    ax[1].plot(grid, lorentz(grid, loss, tot_ex), "k", label="exact operator")
    ax[1].plot(grid, lorentz(grid, loss, tot_ld), "C1--", label="leading E1+E2")
    ax[1].plot(grid, lorentz(grid, loss, odd_ex), "C3", label="E1-E2 interference (odd)")
    ax[1].plot(grid, lorentz(grid, loss, P_tot_f) * tot_ex.sum() / P_tot_f.sum(), "C2:", label="powder (scaled)")
    ax[1].set_xlabel("energy loss (eV)")
    ax[1].set_title("pre-edge RIXS (dd excitations)")
    ax[1].legend(fontsize=8)
    phi = [s_["phi"] for s_ in scan]
    ax[2].plot(np.degrees(phi), [s_["odd"] / s_["total"] for s_ in scan], "o-")
    ax[2].axhline(0, color="gray", lw=.5)
    ax[2].set_xlabel("sample rotation (deg)")
    ax[2].set_ylabel("integrated interference / total")
    ax[2].set_title("E1-E2 interference vs orientation (powder -> 0)")
    fig.tight_layout()
    fig.savefig(OUT / "mp2.png", dpi=130)


if __name__ == "__main__":
    main()
