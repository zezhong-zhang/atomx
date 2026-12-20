"""SFC2: finite-pulse, delay-resolved L3 RIXS of the pumped Hubbard dimer.

Real-time second-order amplitudes (embedding.td_cluster_rixs) for the
HubbardDimerL3 model of SFC1, pump entering as the Peierls phase
phi(t) = a(t) sin(W t):

 A. flat-top pump (a = 1.6, W = 1.5 eV): the magnon centroid of the
    time-domain spectrum converges to the Floquet exchange J_F(a) of
    embedding.floquet_cluster as the probe lengthens (cross-anchor);
 B. Gaussian pump, delay scan: magnon centroid J(tau) vs the probe-weighted
    adiabatic Floquet prediction  int |e(t)|^2 J_F(a(t)) dt / int |e|^2.

Output: output/rixs_sfc2/report.json, sfc2.png
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d

from atomx.embedding import floquet_cluster as fc
from atomx.embedding import td_cluster_rixs as td

OUT = Path(__file__).resolve().parents[1] / "output" / "rixs_sfc2"
OUT.mkdir(parents=True, exist_ok=True)
M = fc.HubbardDimerL3(t=0.4, U=4.0, Uc=3.0)
OMEGA, GAMMA, A0 = 1.5, 0.6, 1.6
FS_PER_INV_EV = 0.6582119569
H0g, Kg, H0I, KI = M.time_parts()
DIN = M.dipole(np.array([1.0, 0, 0]), (1.0, -1.0))          # q.d = pi
DOUTS = [M.dipole(np.array([0, 1.0, 0])), M.dipole(np.array([0, 0, 1.0]))]
E0g, V0g = np.linalg.eigh(td.peierls_hamiltonian(H0g, Kg, M.t, 0.0))
TRIPLET = np.where(np.abs(E0g) < 1e-12)[0]


def j_floquet(a):
    Hg, _ = M.harmonics(a, OMEGA, None, 12)
    ns, eps, U = fc.floquet_states(Hg, OMEGA, (-14, 14))
    g = fc._connected_state(U, Hg[0].shape[0], ns, V0g[:, 0])
    return float(-eps[g])


def l3_resonance():
    EI, VI = np.linalg.eigh(td.peierls_hamiltonian(H0I, KI, M.t, 0.0))
    w = np.abs(VI.conj().T @ (DIN @ V0g[:, 0])) ** 2
    lo = np.median(EI) > EI
    return float(EI[lo][np.argmax(w[lo])] - E0g[0])


def spectrum(envelope, tau, sigma, t_end, w_in, loss, dt=0.02):
    phi = lambda t: envelope(np.atleast_1d(t))[0] * math.sin(OMEGA * t)  # noqa: E731
    Hg = lambda t: td.peierls_hamiltonian(H0g, Kg, M.t, phi(t))  # noqa: E731
    HI = lambda t: td.peierls_hamiltonian(H0I, KI, M.t, phi(t))  # noqa: E731
    tg = np.arange(0.0, t_end + 0.5 * dt, dt)
    w_out = w_in - loss
    S = np.zeros((len(E0g), len(loss)))
    for Dout in DOUTS:
        A = td.trrixs_amplitudes(Hg, HI, DIN, Dout, V0g[:, 0], V0g, tg,
                                 td.gaussian_probe(tau, sigma), w_in, GAMMA, w_out)
        S += np.abs(A) ** 2
    return S


def centroid(loss, s, lo=0.0, hi=0.45):
    sel = (loss > lo) & (loss < hi)
    return float(np.sum(loss[sel] * s[sel]) / np.sum(s[sel]))


def main():
    w_in = l3_resonance()
    loss = np.linspace(-0.3, 0.7, 501)
    J0, JF = j_floquet(0.0), j_floquet(A0)
    print(f"J(0) = {J0*1e3:.2f} meV, Floquet J(a={A0}) = {JF*1e3:.2f} meV")

    # A. flat-top convergence
    flat = []
    for sigma in (15.0, 30.0, 45.0):
        ramp, ft = 40.0, 14 * sigma
        env = td.flat_top_envelope(5.0, ramp, ft)
        f = lambda t, e=env: A0 * e(t)  # noqa: E731
        tau = 5.0 + ramp + 0.5 * ft
        S = spectrum(f, tau, sigma, 5.0 + 2 * ramp + ft + 60.0, w_in, loss)
        st = S[TRIPLET].sum(0)
        c = centroid(loss, st)
        flat.append({"sigma_probe_fs": sigma * FS_PER_INV_EV, "centroid_meV": c * 1e3,
                     "err_vs_floquet_meV": (c - JF) * 1e3})
        print(f"flat-top sigma={sigma:5.1f} ({sigma*FS_PER_INV_EV:.1f} fs): magnon centroid "
              f"{c*1e3:.2f} meV (Floquet {JF*1e3:.2f}, diff {(c-JF)*1e3:+.2f})")
    # dt check on the longest probe
    env = td.flat_top_envelope(5.0, 40.0, 14 * 15.0)
    S_fine = spectrum(lambda t: A0 * env(t), 5.0 + 40 + 7 * 15.0, 15.0, 5.0 + 80 + 14 * 15 + 60, w_in, loss, dt=0.01)
    dt_shift = (centroid(loss, S_fine[TRIPLET].sum(0)) * 1e3 - flat[0]["centroid_meV"])
    print(f"dt 0.02 -> 0.01 centroid change: {dt_shift:+.3f} meV")

    # B. Gaussian pump, delay scan
    sp, tp, sig_pr = 40.0, 200.0, 15.0
    a_env = lambda t: A0 * np.exp(-0.5 * ((np.asarray(t) - tp) / sp) ** 2)  # noqa: E731
    ta = np.linspace(0, 400, 801)
    a_grid = np.linspace(0, A0, 33)
    JF_of_a = interp1d(a_grid, [j_floquet(a) for a in a_grid], kind="cubic")
    scan, maps = [], []
    for d in np.arange(-120.0, 121.0, 20.0):
        tau = tp + d
        S = spectrum(a_env, tau, sig_pr, tau + 8 * sig_pr + 60.0, w_in, loss)
        st = S[TRIPLET].sum(0)
        wt = np.exp(-((ta - tau) / sig_pr) ** 2)
        pred = float(np.sum(wt * JF_of_a(a_env(ta))) / np.sum(wt))
        c = centroid(loss, st)
        scan.append({"delay_fs": d * FS_PER_INV_EV, "centroid_meV": c * 1e3,
                     "adiabatic_pred_meV": pred * 1e3, "deviation_meV": (c - pred) * 1e3,
                     "magnon_weight": float(st.sum())})
        maps.append(st.tolist())
        print(f"delay {d*FS_PER_INV_EV:+7.1f} fs: J={c*1e3:7.2f} meV  adiabatic={pred*1e3:7.2f}  "
              f"dev={(c-pred)*1e3:+.2f}  weight={st.sum():.3e}")

    gates = {
        "G_sfc2_flat_top_converges_to_floquet": abs(flat[-1]["err_vs_floquet_meV"]) < 2.0
        and abs(flat[-1]["err_vs_floquet_meV"]) <= abs(flat[0]["err_vs_floquet_meV"]) + 0.2,
        "G_sfc2_dt_converged": abs(dt_shift) < 0.5,
        "G_sfc2_far_delays_unpumped": abs(scan[0]["centroid_meV"] - J0 * 1e3) < 1.0
        and abs(scan[-1]["centroid_meV"] - J0 * 1e3) < 1.0,
    }
    gates = {k: bool(v) for k, v in gates.items()}
    print("gates:", gates)
    report = {"model": {"t": M.t, "U": M.U, "Uc": M.Uc, "Omega": OMEGA, "Gamma": GAMMA, "a0": A0},
              "J0_meV": J0 * 1e3, "JF_meV": JF * 1e3, "flat_top": flat, "dt_shift_meV": dt_shift,
              "delay_scan": scan, "gates": gates}
    (OUT / "report.json").write_text(json.dumps(report, indent=2))
    plot(loss, scan, maps, J0, JF)
    assert all(gates.values()), gates


def plot(loss, scan, maps, J0, JF):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    d = [s["delay_fs"] for s in scan]
    img = np.array(maps)
    ax[0].imshow(img.T / img.max(), origin="lower", aspect="auto",
                 extent=[d[0], d[-1], loss[0], loss[-1]], cmap="magma")
    ax[0].plot(d, [s["centroid_meV"] / 1e3 for s in scan], "c.-", label="centroid")
    ax[0].plot(d, [s["adiabatic_pred_meV"] / 1e3 for s in scan], "w--", label="adiabatic Floquet")
    ax[0].set_ylim(0, 0.4)
    ax[0].set_xlabel("probe delay (fs)")
    ax[0].set_ylabel("energy loss (eV)")
    ax[0].set_title("trRIXS magnon (q.d = pi), Gaussian pump a0=1.6")
    ax[0].legend(fontsize=8)
    ax[1].plot(d, [s["deviation_meV"] for s in scan], "o-")
    ax[1].axhline(0, color="gray", lw=.5)
    ax[1].set_xlabel("probe delay (fs)")
    ax[1].set_ylabel("centroid - adiabatic (meV)")
    ax[1].set_title(f"non-adiabatic deviation (J0={J0*1e3:.1f}, J_F={JF*1e3:.1f} meV)")
    fig.tight_layout()
    fig.savefig(OUT / "sfc2.png", dpi=130)


if __name__ == "__main__":
    main()
