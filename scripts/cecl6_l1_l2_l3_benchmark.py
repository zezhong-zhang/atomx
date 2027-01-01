"""Compare ideal octahedral CeCl6^3- fields at two fixed bond lengths.

L1 uses six charges and the split radial potential without the monopole.
L2 imports a cubic 5d splitting and 5d-4f centroid gap from embedded PySCF
RHF virtuals. L3 rescales the lowest 5d lifetime by a scalar Ce 5d weight.
The molecular and host distances are geometry probes. Neither includes
excited-state relaxation, a solvent local field or an explicit ligand bath.
See docs/CRYSTAL_FIELD_SPEC.md for assumptions and the ORCA file interface.
"""

from __future__ import annotations

import numpy as np
from pyscf import gto, qmmm, scf

from atomx.constants import BOHR_RADIUS_M, HARTREE_CM1
from atomx.methods.csf.crystal_field import point_charge_matrix
from atomx.methods.dirac_fock import DFSolver, Subshell
from atomx.properties.transitions.chiroptical import (
    compute_chiroptical_transitions,
    dipole_matrices_jj,
    radiative_lifetimes,
)
from atomx.providers.orca_adapter import ligand_field_to_jj, spherical_to_jj_transform

ANG_TO_BOHR = 1.0 / (BOHR_RADIUS_M * 1e10)


def solve_ce3_free_ion():
    """Atomx 4-component Dirac-Fock Delta-SCF for free Ce3+ (4f^1 / 5d^1)."""
    core = [
        Subshell(1, -1, 2.0),
        Subshell(2, -1, 2.0),
        Subshell(2, 1, 2.0),
        Subshell(2, -2, 4.0),
        Subshell(3, -1, 2.0),
        Subshell(3, 1, 2.0),
        Subshell(3, -2, 4.0),
        Subshell(3, 2, 4.0),
        Subshell(3, -3, 6.0),
        Subshell(4, -1, 2.0),
        Subshell(4, 1, 2.0),
        Subshell(4, -2, 4.0),
        Subshell(4, 2, 4.0),
        Subshell(4, -3, 6.0),
        Subshell(5, -1, 2.0),
        Subshell(5, 1, 2.0),
        Subshell(5, -2, 4.0),
    ]
    val_keys = [(4, 3), (4, -4), (5, 2), (5, -3)]
    val_orbs, val_energies = {}, {}
    bsp = None
    for key in val_keys:
        dhf = DFSolver(
            Z=58,
            subshells=core + [Subshell(key[0], key[1], 1.0)],
            ns=50,
            ks=9,
            starting_potential="tfda",
        )
        res = dhf.solve()
        if not res.converged:
            raise RuntimeError(f"Ce3+ DF did not converge for {key}")
        orbs_all = {k: (P, Q) for k, (P, Q, _) in res.orbitals_by_subshell().items()}
        val_orbs[key] = orbs_all[key]
        val_energies[key] = float(res.total_energy)
        if bsp is None:
            bsp = dhf.bsp_data
        elif any(
            not np.array_equal(bsp.get(k), dhf.bsp_data.get(k))
            for k in ("t", "tp", "gr", "grw")
        ):
            raise RuntimeError("Inconsistent radial grids across Ce3+ states")
    e0 = min(val_energies.values())
    val_energies = {k: e - e0 for k, e in val_energies.items()}
    spinors = [
        (n, k, m2)
        for n, l in ((4, 3), (5, 2))
        for k, m2 in spherical_to_jj_transform(l)[1]
    ]
    return val_orbs, val_energies, spinors, bsp


def run_l1_point_charge(val_orbs, val_energies, spinors, bsp, r_ce_cl_ang=2.75):
    """L1: pure static O_h point-charge crystal field (q_Cl = -1)."""
    R_bohr = r_ce_cl_ang * ANG_TO_BOHR
    octa = [
        (-1.0, (R_bohr, 0.0, 0.0)),
        (-1.0, (-R_bohr, 0.0, 0.0)),
        (-1.0, (0.0, R_bohr, 0.0)),
        (-1.0, (0.0, -R_bohr, 0.0)),
        (-1.0, (0.0, 0.0, R_bohr)),
        (-1.0, (0.0, 0.0, -R_bohr)),
    ]
    # Include radial penetration. As in the original angular-only model,
    # omit the monopole and do not interpret the centroid as a solvent shift.
    field = point_charge_matrix(
        val_orbs, bsp, spinors, octa, (0.0, 0.0, 0.0), kmax=6, include_monopole=False
    )
    d_levels = np.linalg.eigvalsh(field[14:, 14:]) * HARTREE_CM1
    H = np.diag([val_energies[(n, k)] for (n, k, _) in spinors]) + field
    evals, evecs = np.linalg.eigh(H)
    if np.linalg.norm(evecs[:14, 14:]) > 1e-8:
        raise ValueError("Expected separate 4f and 5d manifolds in ascending order")
    mu_xyz, m_xyz = dipole_matrices_jj(val_orbs, bsp, spinors)
    lines = compute_chiroptical_transitions(
        evals,
        evecs,
        mu_xyz,
        m_xyz,
        lower_indices=range(14),
        upper_indices=range(14, 24),
    )
    taus = radiative_lifetimes(lines, upper_indices=range(14, 24))
    e_cm1 = (evals - evals[0]) * HARTREE_CM1
    # 5d splits into t2g (6 spinors: 14..19) and eg (4 spinors: 20..23)
    t2g_bar = float(np.mean(e_cm1[14:20]))
    eg_bar = float(np.mean(e_cm1[20:24]))
    return {
        "e_t2g_min_cm1": float(e_cm1[14]),
        "e_t2g_bar_cm1": t2g_bar,
        "e_eg_bar_cm1": eg_bar,
        "d_gap_no_added_soc_cm1": float(d_levels[6:].mean() - d_levels[:6].mean()),
        "soc_band_gap_cm1": eg_bar - t2g_bar,
        "f_split_cm1": float(e_cm1[5] - e_cm1[0]),
        "tau_t2g_ns": float(taus[14] * 1e9),
    }


def extract_pyscf_cecl6_blocks(r_ce_cl_ang=2.75):
    """Closed-shell V^{N-1} [CeCl6]^2- (Ce4+ + 6 Cl-) RHF cluster.

    Use eight fractional charges to stabilize the dianion. Report the
    cluster virtual-orbital gap relative to the NIST free-ion reference.
    """
    R = r_ce_cl_ang
    atoms = (
        f"Ce 0 0 0; "
        f"Cl {R} 0 0; Cl {-R} 0 0; "
        f"Cl 0 {R} 0; Cl 0 {-R} 0; "
        f"Cl 0 0 {R}; Cl 0 0 {-R}"
    )
    mol = gto.M(
        atom=atoms,
        basis={"Ce": "crenbl", "Cl": "def2-svp"},
        ecp={"Ce": "crenbl"},
        charge=-2,  # Ce4+ + 6 Cl- = [CeCl6]^2- (closed-shell V^{N-1})
        spin=0,
        verbose=0,
    )
    # Stabilize the [CeCl6]^2- dianion with the 8 nearest Cs+ counter-ions at
    # (+-a/4, +-a/4, +-a/4) (Evjen charge +0.25 each => neutral embedded cluster)
    a_half = 10.7396 * 0.25
    cs_coords = np.array(
        [
            [sx * a_half, sy * a_half, sz * a_half]
            for sx in (-1, 1)
            for sy in (-1, 1)
            for sz in (-1, 1)
        ]
    )
    cs_charges = np.full(8, 0.25)
    mf = qmmm.mm_charge(scf.RHF(mol), cs_coords, cs_charges, unit="Angstrom")
    mf.init_guess = "1e"
    mf.level_shift = 0.2
    mf.max_cycle = 100
    mf.conv_tol = 1e-9
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("PySCF [CeCl6]^2- RHF failed to converge")

    # Use Lowdin symmetric orthogonalization (S^{1/2} C) so orbital weights
    # are strictly nonnegative in [0, 1] and never blow up on high-energy virtuals.
    def lowdin_weights_by_shell(m, C):
        S = m.intor("int1e_ovlp")
        eigvals, eigvecs = np.linalg.eigh(S)
        if eigvals.min() <= 0:
            raise ValueError("Non-positive AO overlap eigenvalue")
        s_half = (eigvecs * np.sqrt(eigvals)) @ eigvecs.T
        C_low = s_half @ C
        W = np.abs(C_low) ** 2
        labels = m.ao_labels(fmt=False)
        f_idx = [
            i for i, (_, sym, sh, _) in enumerate(labels) if sym == "Ce" and "f" in sh
        ]
        d_idx = [
            i for i, (_, sym, sh, _) in enumerate(labels) if sym == "Ce" and "d" in sh
        ]
        cl_p_idx = [
            i for i, (_, sym, sh, _) in enumerate(labels) if sym == "Cl" and "p" in sh
        ]
        wf = np.sum(W[f_idx, :], axis=0)
        wd = np.sum(W[d_idx, :], axis=0)
        wcl = np.sum(W[cl_p_idx, :], axis=0) if cl_p_idx else np.zeros(C.shape[1])
        return wf, wd, wcl

    wf, wd, wcl = lowdin_weights_by_shell(mol, mf.mo_coeff)
    nocc = mol.nelectron // 2
    virt = np.arange(nocc, mol.nao_nr())
    f_virt = np.array([i for i in virt if wf[i] > 0.5][:7], dtype=int)
    # For these geometries, select Ce 5d* (3 t2g* + 2 eg*) by Cl p
    # weight (wcl > 0.05) to exclude diffuse Rydberg candidates.
    d_virt = np.array(
        [i for i in virt if wd[i] > 0.25 and wcl[i] > 0.05][:5], dtype=int
    )
    if len(f_virt) != 7 or len(d_virt) != 5:
        raise RuntimeError(
            f"expected 7 f and 5 valence d* virtuals, got {len(f_virt)} and {len(d_virt)}"
        )
    f_e = np.sort(mf.mo_energy[f_virt])
    d_order = d_virt[np.argsort(mf.mo_energy[d_virt])]
    d_e = mf.mo_energy[d_order]

    # The ideal octahedron requires complete triplet and doublet groups.
    if (
        max(np.ptp(d_e[:3]), np.ptp(d_e[3:])) * HARTREE_CM1 > 1.0
        or (d_e[3] - d_e[2]) * HARTREE_CM1 <= 1.0
    ):
        raise ValueError("Selected d orbitals do not form a cubic triplet and doublet")
    e_t2g = float(np.mean(d_e[:3]))
    e_eg = float(np.mean(d_e[3:]))
    e_f_bar = float(np.mean(f_e))
    e_d_bar = float(np.mean(d_e))

    # Covalent dilution Z_5d = Ce 5d weight in t2g* and eg* antibonding MOs
    z_t2g = float(np.mean(wd[d_order[:3]]))
    z_eg = float(np.mean(wd[d_order[3:]]))
    cl_t2g = float(np.mean(wcl[d_order[:3]]))
    cl_eg = float(np.mean(wcl[d_order[3:]]))

    nist_free_bar_cm1 = (4 * 49737 + 6 * 52226) / 10 - 8 * 2253 / 14
    cluster_bar_cm1 = (e_d_bar - e_f_bar) * HARTREE_CM1
    centroid_shift_cm1 = nist_free_bar_cm1 - cluster_bar_cm1
    ten_dq_cm1 = (e_eg - e_t2g) * HARTREE_CM1

    return {
        "cluster_bar_cm1": cluster_bar_cm1,
        "e_t2g_rel_f_cm1": (e_t2g - e_f_bar) * HARTREE_CM1,
        "e_eg_rel_f_cm1": (e_eg - e_f_bar) * HARTREE_CM1,
        "centroid_shift_cm1": centroid_shift_cm1,
        "ten_dq_cm1": ten_dq_cm1,
        "f_split_cm1": float((f_e[-1] - f_e[0]) * HARTREE_CM1),
        "z_5d_t2g": z_t2g,
        "z_5d_eg": z_eg,
        "cl_p_in_t2g": cl_t2g,
        "cl_p_in_eg": cl_eg,
    }


def run_l2_l3_atomx(val_orbs, val_energies, spinors, bsp, rhf_info):
    """Feed embedded-cluster effective 5d ligand field into atomx jj solver.

    L2: downfolded effective 5d ligand field (10Dq + cluster 5d-4f barycenter)
        + atomx 4-component SOC and E1 dipole operator.
    L3: additionally accounts for covalent 5d-Cl 3p wavefunction dilution
        Z_5d = |<5d | psi_{t2g}>|^2 on the transition dipole (A ~ Z_5d * A_atom).
    """
    dq10_ha = rhf_info["ten_dq_cm1"] / HARTREE_CM1
    h_d_real = np.diag(
        [+0.6 * dq10_ha, -0.4 * dq10_ha, -0.4 * dq10_ha, +0.6 * dq10_ha, -0.4 * dq10_ha]
    )
    h_d_jj, labels = ligand_field_to_jj(
        h_d_real, l=2, input_basis="orca_real", unit="hartree"
    )

    H = np.diag([val_energies[(n, k)] for (n, k, _) in spinors]).astype(np.complex128)
    if list(spinors[14:]) != [(5, k, m2) for k, m2 in labels]:
        raise ValueError("5d spinor order differs from the imported ligand field")
    # Set the 5d-4f barycenter to the embedded-cluster RHF value while keeping
    # atomx's 4-component relativistic 4f and 5d SOC splittings.
    df_f_bar = (6 * val_energies[(4, 3)] + 8 * val_energies[(4, -4)]) / 14.0
    df_d_bar = (4 * val_energies[(5, 2)] + 6 * val_energies[(5, -3)]) / 10.0
    shift = (rhf_info["cluster_bar_cm1"] / HARTREE_CM1) - (df_d_bar - df_f_bar)
    for i in range(14, 24):
        H[i, i] += shift
    H[14:24, 14:24] += h_d_jj

    evals, evecs = np.linalg.eigh(H)
    if np.linalg.norm(evecs[:14, 14:]) > 1e-8:
        raise ValueError("Expected separate 4f and 5d manifolds in ascending order")
    mu_xyz, m_xyz = dipole_matrices_jj(val_orbs, bsp, spinors)
    lines = compute_chiroptical_transitions(
        evals,
        evecs,
        mu_xyz,
        m_xyz,
        lower_indices=range(14),
        upper_indices=range(14, 24),
    )
    taus = radiative_lifetimes(lines, upper_indices=range(14, 24))
    e_cm1 = (evals - evals[0]) * HARTREE_CM1
    tau_l2_ns = float(taus[14] * 1e9)
    tau_l3_ns = tau_l2_ns / rhf_info["z_5d_t2g"]
    return {
        "e_t2g_min_cm1": float(e_cm1[14]),
        "e_eg_bar_cm1": float(np.mean(e_cm1[20:24])),
        "ten_dq_cm1": rhf_info["ten_dq_cm1"],
        "soc_band_gap_cm1": float(np.mean(e_cm1[20:24]) - np.mean(e_cm1[14:20])),
        "tau_l2_ns": tau_l2_ns,
        "tau_l3_ns": tau_l3_ns,
    }


def main():
    val_orbs, val_energies, spinors, bsp = solve_ce3_free_ion()
    soc_4f = (val_energies[(4, -4)] - val_energies[(4, 3)]) * HARTREE_CM1
    soc_5d = (val_energies[(5, -3)] - val_energies[(5, 2)]) * HARTREE_CM1
    gap_df = (val_energies[(5, 2)] - val_energies[(4, 3)]) * HARTREE_CM1
    print("=== Free-ion Ce3+ (atomx 4-component DF Delta-SCF) ===")
    print(f"4f SOC      : {soc_4f:8.1f} cm^-1  (NIST:  2253.0)")
    print(f"5d SOC      : {soc_5d:8.1f} cm^-1  (NIST:  2489.0)")
    print(f"5d3/2-4f5/2 : {gap_df:8.1f} cm^-1  (NIST: 49737.0)")

    for R_ang, label in [
        (2.7780, "Ce-Cl = 2.7780 A (ORCA 7.0 PBE0/CPCM(MeCN) Opt)"),
        (2.6194, "Y-Cl = 2.6194 A (Cs2NaYCl6.cif unrelaxed host)"),
    ]:
        print(f"\n=== [CeCl6]^3- O_h Benchmark @ {label} ===")
        l1 = run_l1_point_charge(val_orbs, val_energies, spinors, bsp, R_ang)
        rhf_info = extract_pyscf_cecl6_blocks(R_ang)
        l2 = run_l2_l3_atomx(val_orbs, val_energies, spinors, bsp, rhf_info)
        print(
            f"PySCF RHF covalent weights: Z_5d(t2g*)={rhf_info['z_5d_t2g']:.3f} "
            f"(Cl p={rhf_info['cl_p_in_t2g']:.3f}), "
            f"Z_5d(eg*)={rhf_info['z_5d_eg']:.3f} "
            f"(Cl p={rhf_info['cl_p_in_eg']:.3f})"
        )
        print(
            f"PySCF RHF 5d-4f barycenter: {rhf_info['cluster_bar_cm1']:8.1f} cm^-1 "
            f"(eps_c vs NIST free ion = {rhf_info['centroid_shift_cm1']:7.1f} cm^-1)"
        )
        print(
            f"L1 (point charge)         : 5d gap before adding SOC={l1['d_gap_no_added_soc_cm1']:7.1f}, "
            f"SOC band gap={l1['soc_band_gap_cm1']:7.1f}, "
            f"t2g min={l1['e_t2g_min_cm1']:7.1f} cm^-1 ({1e7 / l1['e_t2g_min_cm1']:.0f} nm), "
            f"eg mean={l1['e_eg_bar_cm1']:7.1f} cm^-1, tau={l1['tau_t2g_ns']:.1f} ns (vacuum)"
        )
        print(
            f"L2/L3 (RHF LF -> atomx)   : spin-free 10Dq={l2['ten_dq_cm1']:7.1f}, "
            f"SOC band gap={l2['soc_band_gap_cm1']:7.1f}, "
            f"t2g min={l2['e_t2g_min_cm1']:7.1f} cm^-1 ({1e7 / l2['e_t2g_min_cm1']:.0f} nm), "
            f"eg mean={l2['e_eg_bar_cm1']:7.1f} cm^-1, "
            f"tau_L2={l2['tau_l2_ns']:.1f} ns, tau_L3(Z_5d)={l2['tau_l3_ns']:.1f} ns (vacuum)"
        )


if __name__ == "__main__":
    main()
