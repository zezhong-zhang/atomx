"""The aspherical d potential a (non-magnetic) PBE calculation actually contains, as a d-level
double counting for the charge-transfer cluster.

The cluster adds the multipole (F2, F4) d-d interaction; the PBE d levels already contain the
aspherical part of the PBE Kohn-Sham potential of the PBE d density.  Subtracting the
Hartree-Fock multipole field (aDC, charge_transfer_multiplet.multipole_mean_field) assumes exact exchange;
here the subtracted field is what PBE contains:
    M_mm' = <d_m| v_H^asph + v_xc^PBE,asph |d_m'>,   v^asph = v - (angular average of v),
with the atomic Ni2+ Dirac-Fock 3d radial function and core density (atomx), the PBE d density
matrix of the Wannier p-d model (per spin, non-magnetic), PBE from libxc (pyscf) on a Lebedev x
radial grid; GGA matrix elements in the variational form  vrho phi_a phi_b + 2 vsigma grad n . grad(phi_a phi_b).
The Hartree part is evaluated with the same radial function (multipole_mean_field, exchange=False,
bare atomic F2/F4 from this radial function).  Writes output/fp_xas/nio_pbe_aspherical_dc.json.
"""
import json

import fp_xas_atomx as F
import numpy as np
from pyscf.dft import gen_grid, libxc

from atomx.embedding import charge_transfer_multiplet as ai
from atomx.embedding import cluster_auger as CA

C_Z2, C_XZ, C_X2Y2 = np.sqrt(5 / (16 * np.pi)), np.sqrt(15 / (4 * np.pi)), np.sqrt(15 / (16 * np.pi))


def harmonics(u):
    """Cubic real d harmonics (order z2, xz, yz, x2-y2, xy) and their Cartesian gradients on the unit
    sphere for directions u (n, 3); returns Y (5, n) and the homogeneous polynomials' gradients
    dP (5, n, 3) for Y_m(r) = P_m(r)/r^2 with P quadratic."""
    x, y, z = u.T
    P = np.array([C_Z2 * (3 * z * z - 1), C_XZ * x * z, C_XZ * y * z, C_X2Y2 * (x * x - y * y), C_XZ * x * y])
    dP = np.stack([
        C_Z2 * np.stack([-2 * x, -2 * y, 4 * z], -1),           # grad of 3z^2 - r^2
        C_XZ * np.stack([z, 0 * z, x], -1),
        C_XZ * np.stack([0 * z, z, y], -1),
        C_X2Y2 * np.stack([2 * x, -2 * y, 0 * z], -1),
        C_XZ * np.stack([y, x, 0 * z], -1)])
    return P, dP


def radial():
    at = CA.atomic_setup(120, 60.0, 28, "1s2 2s2 2p6 3s2 3p6 3d8", 2)
    r = at["gr"]
    Pd, Qd = at["orb"]["3d"]
    ud2 = Pd ** 2 + Qd ** 2                      # radial density of one 3d electron, int ud2 dr = 1
    rho_core = at["rho"] - 8.0 * ud2             # spherical radial density of the core (per dr)
    return r, ud2, rho_core


def xc_matrix(rho5, xc="PBE,PBE", n_ang=590):
    """Traceless <d_m| v_xc^asph |d_m'> (eV) of the semilocal functional ``xc`` (libxc via pyscf; for a
    range-separated hybrid such as "HSE06" this is its semilocal part only) for the per-spin d density
    matrix rho5 on the atomic Ni2+ 3d radial function + core density."""
    rho5 = np.real(np.asarray(rho5))
    r, ud2, rho_core = radial()
    keep = (r > 1e-4) & (r < 12.0)
    r, ud2, rho_core = r[keep], ud2[keep], rho_core[keep]
    wr = np.gradient(r)                           # trapezoid-like radial weights on the B-spline grid
    ang = gen_grid.MakeAngularGrid(n_ang)
    u, wa = ang[:, :3], ang[:, 3] * 4 * np.pi      # pyscf Lebedev weights sum to 1; dOmega sums to 4 pi
    P, dP = harmonics(u)                          # Y_m on the unit sphere = P_m(u)
    # radial factors: phi_m = R(r) Y_m, R = sqrt(ud2)/r ; density n = n_core(r) + 2 sum rho_mm' R^2 Y_m Y_m'
    R2 = ud2 / r ** 2
    dR2 = np.gradient(R2, r)
    ncore = rho_core / (4 * np.pi * r ** 2)
    dncore = np.gradient(ncore, r)
    A = 2 * np.einsum("mn,mk,nk->k", rho5, P, P)              # angular part of the d density
    # gradient of Y_m Y_n R^2 in Cartesian: Y = P(u)/1 with P homogeneous degree 2 in r-hat ...
    # Y_m(r_vec) = P_m(r_vec)/r^2 -> grad Y_m = dP_m(u)/r - 2 P_m(u) u / r
    gradA_ang = 2 * (np.einsum("mn,mkc,nk->kc", rho5, dP, P) + np.einsum("mn,mk,nkc->kc", rho5, P, dP)) - 4 * A[:, None] * u
    Mxc = np.zeros((5, 5))
    for i in range(len(r)):
        n = ncore[i] + R2[i] * A
        grad = (dncore[i] + dR2[i] * A)[:, None] * u + R2[i] * gradA_ang / r[i]
        sigma = (grad ** 2).sum(1)
        exc, vxc, _, _ = libxc.eval_xc(xc, np.vstack([n, grad.T]), spin=0, deriv=1)
        vrho, vsig = vxc[0], vxc[1]
        vbar = (wa * vrho).sum() / wa.sum()
        for a in range(5):
            for b in range(a, 5):
                f = R2[i] * P[a] * P[b]                                   # phi_a phi_b
                gf = (dR2[i] * P[a] * P[b])[:, None] * u + R2[i] * (
                    dP[a] * P[b][:, None] + P[a][:, None] * dP[b] - 4 * (P[a] * P[b])[:, None] * u) / r[i]
                val = ((vrho - vbar) * f + 2 * vsig * (grad * gf).sum(1)) * wa
                Mxc[a, b] += val.sum() * r[i] ** 2 * wr[i]
                Mxc[b, a] = Mxc[a, b]
        del sigma, exc
    # the angular-average subtraction removes the spherical vrho; the vsigma term of a spherical
    # potential has no l=2,4 structure in the d block -> remove the trace (spherical part) as well
    Mxc = Mxc * CA.HA                              # libxc works in hartree
    return Mxc - np.trace(Mxc) / 5 * np.eye(5), (ud2 * wr).sum(), (wa * P[0] ** 2).sum()


def compute(n_ang=590):
    w = F.wannier_inputs("NiO")
    rho5 = np.real(np.asarray(w["pd_rho"]))      # per spin
    Mxc, norm_ud2, y0y0 = xc_matrix(rho5, "PBE,PBE", n_ang)
    ini, _ = F.ion_integrals("Ni2+")
    MH = np.real(ai.multipole_mean_field(rho5, ini.F2dd, ini.F4dd, exchange=False))
    MHF = np.real(ai.multipole_mean_field(rho5, ini.F2dd, ini.F4dd, exchange=True))
    kdd, _ = F.fpb_kappas("FP-B-JU-ci", "NiO")
    MHFk = np.real(ai.multipole_mean_field(rho5, kdd * ini.F2dd, kdd * ini.F4dd, exchange=True))

    def tenDq(M):
        d = np.diag(M)
        return float(d[[0, 3]].mean() - d[[1, 2, 4]].mean())

    out = {"n_ang": n_ang, "norm_check_int_ud2": float(norm_ud2),
           "angular_check_Y0Y0": float(y0y0),
           "M_xc_PBE": Mxc.tolist(), "M_H": MH.tolist(), "M_PBE": (MH + Mxc).tolist(),
           "eg_minus_t2g_eV": {"xc_PBE": tenDq(Mxc), "Hartree": tenDq(MH), "PBE = H + xc": tenDq(MH + Mxc),
                               "HF (bare F)": tenDq(MHF), "HF (kappa F, aDC used before)": tenDq(MHFk)}}
    (F.OUT / "nio_pbe_aspherical_dc.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["eg_minus_t2g_eV"], indent=1), "norm", out["norm_check_int_ud2"], "Y0Y0", out["angular_check_Y0Y0"])
    return out


if __name__ == "__main__":
    compute(302)
    compute(590)
