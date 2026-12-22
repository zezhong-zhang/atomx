"""Hybrid-consistent aspherical d double counting for the HSE06 single-frame NiO model.

The d levels of an HSE06 calculation contain the aspherical part of the HSE06 potential of the HSE
d density: Hartree + semilocal HSE06 xc (0.75 PBE short-range exchange + PBE long-range exchange +
PBE correlation) + 0.25 x the short-range (erfc(omega r12)/r12, omega = 0.11 bohr^-1) Fock exchange.
The cluster adds the full d-d interaction again, so the double counting subtracted from h_d is

    M_HSE(rho) = M_H(rho) + M_xc^{HSE06-semilocal}(rho) + 0.25 K_SR(rho),

traceless (the spherical part is the scalar DC fixed by Delta*).  K_SR is the exchange mean field of
the d shell with short-range Slater integrals F0_SR, F2_SR, F4_SR, INCLUDING k = 0: the occupation-
dependent self-interaction correction that splits a partially filled eg from a full t2g.  For the PBE
frame the same construction without Fock exchange is M_PBE = M_H + M_xc^PBE (fp_nio_pbe_aspherical).

Radial function, core density and the Hartree multipole field are those of fp_nio_pbe_aspherical
(atomic Ni2+ Dirac-Fock 3d, bare DF F2/F4); rho is the per-spin d density matrix of the d Wannier
functions of the SAME frame (fp_nio_dps_frame npz).

Declared before computing (2026-12-22): the prediction is E(3T2) of the HSE frame with h_d -> h_d -
M_HSE(rho_HSE), nb = 14/16/18, everything else as fp_nio_dps_frame (Delta* 4.669, U, kappa);
acceptance 1.1 +- 0.15 eV.  The PBE frame with M_PBE(rho_PBE) is reported as the control.
Anchors: F^k_erf -> F^k_bare for large omega; M_PBE with the p-d model density reproduces
nio_pbe_aspherical_dc.json.

Usage: fp_nio_hse_aspherical.py [HSE_TAG] [PBE_TAG]   (defaults _hse311 _pbe311)
Writes output/fp_xas/nio_hse_aspherical_dc{HSE_TAG}.json.
"""
import json
import sys

import fp_nio_dps_frame as M
import fp_nio_pbe_aspherical as P
import fp_xas_atomx as F
import numpy as np

from atomx.embedding import charge_transfer_multiplet as ai
from atomx.embedding import cluster_auger as CA
from atomx.embedding.ed_dmft import coulomb_cubic

OMEGA = 0.11          # bohr^-1, HSE06 (libxc / ABACUS exx_erfc_omega)
ALPHA_SR = 0.25       # short-range Fock fraction (exx_erfc_alpha)
EG, T2 = [0, 3], [1, 2, 4]


def slater_integrals(omega: float, kmax: int = 4, n_leg: int = 128):
    """Bare and erf-kernel Slater integrals F^k (eV) of the atomic 3d radial density.

    bare:  F^k = int int u(r1) u(r2) r<^k / r>^(k+1)
    erf:   F^k_erf = int int u u c_k(r1, r2),  c_k = (2k+1)/2 int_-1^1 erf(omega r12)/r12 P_k(x) dx
    (the Legendre coefficient of the kernel, the same normalisation that turns 1/r12 into
    r<^k/r>^(k+1)); short range F^k_SR = F^k - F^k_erf."""
    from scipy.special import erf, eval_legendre

    r, ud2, _ = P.radial()
    keep = (r > 1e-4) & (r < 12.0)
    r, ud2 = r[keep], ud2[keep]
    wr = np.gradient(r)
    u = ud2 * wr
    x, wx = np.polynomial.legendre.leggauss(n_leg)
    r1, r2 = r[:, None], r[None, :]
    rl, rg = np.minimum(r1, r2), np.maximum(r1, r2)
    out = {}
    for k in range(0, kmax + 1, 2):
        bare = float(u @ (rl ** k / rg ** (k + 1)) @ u)
        ck = np.zeros((len(r), len(r)))
        pk = eval_legendre(k, x)
        for xi, wi, pi in zip(x, wx, pk, strict=True):
            r12 = np.sqrt(np.maximum(r1 ** 2 + r2 ** 2 - 2 * r1 * r2 * xi, 1e-30))
            ker = np.where(r12 > 1e-8, erf(omega * r12) / r12, 2 * omega / np.sqrt(np.pi))
            ck += wi * pi * ker
        ck *= (2 * k + 1) / 2
        e = float(u @ ck @ u)
        out[k] = {"bare_eV": bare * CA.HA, "erf_eV": e * CA.HA, "sr_eV": (bare - e) * CA.HA}
    return out


def exchange_field(rho5, F0: float, F2: float, F4: float) -> np.ndarray:
    """Traceless spin-averaged exchange (Fock) mean field -sum V_ijlk rho_lj of the d shell,
    k = 0 included (cf. charge_transfer_multiplet.multipole_mean_field, which omits F0)."""
    V = coulomb_cubic({"F0": F0, "F2": F2, "F4": F4})
    r = np.kron(np.asarray(rho5, complex), np.eye(2))
    h = -np.einsum("ijlk,lj->ik", V, r)
    h5 = 0.5 * (h[0::2, 0::2] + h[1::2, 1::2])
    h5 = np.real(0.5 * (h5 + h5.conj().T))
    return h5 - np.trace(h5) / 5 * np.eye(5)


def split(Mx) -> float:
    d = np.diag(np.asarray(Mx))
    return float(d[EG].mean() - d[T2].mean())


def dc_matrices(rho5, sk):
    ini, _ = F.ion_integrals("Ni2+")
    MH = np.real(ai.multipole_mean_field(rho5, ini.F2dd, ini.F4dd, exchange=False))
    Mx_pbe = P.xc_matrix(rho5, "PBE,PBE", 590)[0]
    Mx_hse = P.xc_matrix(rho5, "HSE06", 590)[0]
    K_sr = exchange_field(rho5, sk[0]["sr_eV"], sk[2]["sr_eV"], sk[4]["sr_eV"])
    K_sr_multipole = exchange_field(rho5, 0.0, sk[2]["sr_eV"], sk[4]["sr_eV"])
    return {"H": MH, "xc_PBE": Mx_pbe, "xc_HSE06_semilocal": Mx_hse, "K_SR": K_sr,
            "K_SR_without_F0": K_sr_multipole,
            "PBE": MH + Mx_pbe, "HSE": MH + Mx_hse + ALPHA_SR * K_sr}


def main(hse_tag="_hse311", pbe_tag="_pbe311"):
    sk = slater_integrals(OMEGA)
    big = slater_integrals(50.0)
    ini, _ = F.ion_integrals("Ni2+")
    res = {"omega_bohr_inv": OMEGA, "alpha_sr": ALPHA_SR, "slater_eV": {str(k): v for k, v in sk.items()},
           "anchor_large_omega_erf_over_bare": {str(k): v["erf_eV"] / v["bare_eV"] for k, v in big.items()},
           "DF_ion_F2_F4_eV": [ini.F2dd, ini.F4dd]}
    # anchor 2: M_PBE with the p-d model density = committed PBE-aDC
    w = F.wannier_inputs("NiO")
    res["anchor_PBE_aDC_pd_rho"] = split(dc_matrices(np.real(np.asarray(w["pd_rho"])), sk)["PBE"])
    frames = {}
    for tag, key in ((pbe_tag, "PBE"), (hse_tag, "HSE")):
        for nb in (14, 16, 18):
            z = np.load(F.OUT / f"nio_dps_hybridization{tag}_nb{nb}.npz")
            rho = z["rho_d"]
            D = dc_matrices(rho, sk)
            hd = z["h_d"] - D[key]
            e3 = M.t2(z["om"], z["gam"], hd, 8, 4, 2)[0]
            frames[f"{tag}_nb{nb}"] = {
                "dc": key, "rho_diag": np.diag(rho).tolist(), "tenDq_hd_raw": split(z["h_d"]),
                "eg_minus_t2g": {k: split(v) for k, v in D.items()},
                "tenDq_hd_after_dc": split(hd), "E_3T2_after_dc": e3,
                "E_3T2_after_dc_without_F0_SIC": (M.t2(z["om"], z["gam"], z["h_d"] - (
                    D["H"] + D["xc_HSE06_semilocal"] + ALPHA_SR * D["K_SR_without_F0"]), 8, 4, 2)[0]
                    if key == "HSE" else None)}
            print(tag, nb, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in frames[f"{tag}_nb{nb}"].items()
                                       if k != "rho_diag"}), flush=True)
    res["frames"] = frames
    (F.OUT / f"nio_hse_aspherical_dc{hse_tag}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("slater_eV", "anchor_large_omega_erf_over_bare", "DF_ion_F2_F4_eV",
                                          "anchor_PBE_aDC_pd_rho")}, indent=1))
    return res


if __name__ == "__main__":
    main(*sys.argv[1:3])
