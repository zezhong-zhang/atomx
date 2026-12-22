"""Embedded NiO6 cluster: SA-CASSCF(8,5) + SC-NEVPT2 d-d excitations of NiO (no DFT, no double counting).

Model (declared 2026-12-22; approximations stated):
  * rock salt, a = 7.884 bohr (the ABACUS cell), r0 = a/2 = 2.086 A; cluster [NiO6]10- with all-electron
    basis on Ni and the 6 O.
  * the 18 cations around the O ligands: total-ion potentials = Mg LANL2DZ 10-electron ECP (Zeff +2) with
    no valence basis (one s function of exponent 1e6 is carried because pyscf needs a basis; its
    occupation is ~1e-7).  Mg2+ for Ni2+ is an approximation (same structure, ionic radii 0.72/0.69 A).
  * everything else within an Evjen cube of half edge N r0: point charges +-2 (1/2, 1/4, 1/8 on faces,
    edges, corners).
  * active space: the 5 orbitals of largest Ni 3d (MINAO) projection, 8 electrons; state average over
    the 10 d8 triplets (the whole M_S = 1 sector of CAS(8,5)); CASCI with the SA orbitals, SC-NEVPT2 per root.
  * Oh roots: 3A2g (1), 3T2g (3), 3T1g(F) (3), 3T1g(P) (3), assigned by energy order (degeneracy checked).

Anchors: (madelung) the embedding potential at Ni and O equals the bulk value -+2*1.747565/r0 and
converges with N; (freeion) bare Ni2+ CAS(8,5): E(3P) - E(3F) = 15 B within 0.1 eV of atomx's
Dirac-Fock F2/F4.  Criterion: NEVPT2 E(3T2) = 1.1 +- 0.15 eV (experiment; not tuned).

Usage: fp_nio_embedded_cluster.py madelung | freeion [basis] | cluster [basis] [N]   [--active d|dd|ddL]
  (dd = CAS(8,10) with the 3d' correlating shell; ddL = CAS(12,12) adding the eg-sigma ligand pair)
Writes output/fp_xas/nio_embedded_cluster_<basis>_N<N>.json (cluster), nio_embedded_freeion_<basis>.json.
"""
import json
import sys
import time

import numpy as np
from pyscf import gto, lib, mcscf, mrpt, qmmm, scf

HARTREE = 27.211386245988
BOHR = 0.529177210903
A_BOHR = 7.884
R0 = A_BOHR / 2 * BOHR                         # Angstrom
ALPHA_NACL = 1.747564594633
OUT = __import__("pathlib").Path(__file__).resolve().parents[1] / "output" / "fp_xas"


def lattice(N):
    """Rock-salt sites (i, j, k) in units of r0 within the Evjen cube |i|,|j|,|k| <= N, with Evjen weights."""
    g = np.arange(-N, N + 1)
    ijk = np.array(np.meshgrid(g, g, g, indexing="ij")).reshape(3, -1).T
    q = np.where(ijk.sum(1) % 2 == 0, 2.0, -2.0)
    w = np.prod(np.where(np.abs(ijk) == N, 0.5, 1.0), axis=1)
    return ijk, q * w


def partition(N):
    ijk, q = lattice(N)
    d2 = (ijk ** 2).sum(1)
    cluster_O = d2 == 1
    centre = d2 == 0
    # cations adjacent to any ligand O (other than the centre)
    tip = np.zeros(len(ijk), bool)
    for o in ijk[cluster_O]:
        tip |= ((ijk - o) ** 2).sum(1) == 1
    tip &= (q > 0) & ~centre
    pc = ~(centre | cluster_O | tip)
    return ijk, q, centre, cluster_O, tip, pc


def madelung():
    exact = 2 * ALPHA_NACL / (R0 / BOHR)
    rows = []
    for N in (4, 6, 8, 10):
        ijk, q, centre, cO, tip, pc = partition(N)
        r = ijk * R0 / BOHR
        for site, ref in (((0, 0, 0), -exact), ((1, 0, 0), +exact)):
            d = np.linalg.norm(r - np.array(site) * R0 / BOHR, axis=1)
            m = d > 1e-9
            V = float((q[m] / d[m]).sum())
            rows.append({"N": N, "site": site, "V_au": V, "bulk_au": ref, "err_meV": 1e3 * HARTREE * (V - ref),
                         "n_pc": int(pc.sum()), "n_tip": int(tip.sum())})
            print(rows[-1], flush=True)
    return rows


def build_mol(basis, N, embed=True):
    ijk, q, centre, cO, tip, pc = partition(N)
    atoms = [["Ni", (0.0, 0.0, 0.0)]] + [["O", tuple(R0 * x for x in s)] for s in ijk[cO]]
    if embed:
        atoms += [["Mg@1", tuple(R0 * x for x in s)] for s in ijk[tip]]
    n_tip = int(tip.sum()) if embed else 0
    # electrons: Ni2+ 26 + 6 O2- (10 each) = 86; effective nuclear charge Ni 28 + O 48 + TIP 2 each
    charge = (28 + 48 + 2 * n_tip) - 86
    b_ni, b_o = (basis.split("/") + [basis])[:2]          # "ni_basis/o_basis" or one basis for both
    mol = gto.M(atom=atoms, basis={"Ni": b_ni, "O": b_o, "Mg@1": [[0, [1.0e6, 1.0]]]},
                ecp={"Mg@1": "lanl2dz"}, charge=charge, spin=2, verbose=3, max_memory=60000)
    return mol, ijk[pc] * R0, q[pc]


def d_weights(mol, mo):
    """Projection of each MO on the Ni 3d MINAO span (Ni at the origin, atom 0)."""
    ref = gto.M(atom=[["Ni", (0, 0, 0)]], basis="minao", spin=0, verbose=0)
    idx = ref.search_ao_label("Ni 3d")
    S12 = gto.intor_cross("int1e_ovlp", mol, ref)[:, idx]
    S22 = ref.intor("int1e_ovlp")[np.ix_(idx, idx)]
    P = S12 @ np.linalg.solve(S22, S12.T)
    return np.einsum("pi,pq,qi->i", mo, P, mo)


def eg_weights(mol, mo):
    """Projection of each MO on the Ni 3d eg (z^2, x^2-y^2) MINAO functions."""
    ref = gto.M(atom=[["Ni", (0, 0, 0)]], basis="minao", spin=0, verbose=0)
    idx = [i for i, lab in enumerate(ref.ao_labels()) if "3dz^2" in lab or "3dx2-y2" in lab]
    S12 = gto.intor_cross("int1e_ovlp", mol, ref)[:, idx]
    P = S12 @ np.linalg.solve(ref.intor("int1e_ovlp")[np.ix_(idx, idx)], S12.T)
    return np.einsum("pi,pq,qi->i", mo, P, mo)


def dprime_weights(mol, mo):
    """Weight of each MO on all Ni d-type functions of the orbital basis (for the 3d' correlating shell)."""
    idx = [i for i, lab in enumerate(mol.ao_labels()) if lab.split()[1] == "Ni" and "d" in lab.split()[2]]
    S = mol.intor("int1e_ovlp")
    Sd = S[:, idx]
    P = Sd @ np.linalg.solve(S[np.ix_(idx, idx)], Sd.T)
    return np.einsum("pi,pq,qi->i", mo, P, mo)


def cas_spectrum(mf, mol, label, active="d"):
    """active: "d" = CAS(8,5) 3d; "dd" = CAS(8,10) 3d + the 5 most Ni-d-like virtuals (3d' shell);
    "ddL" = CAS(12,12): "dd" + the 2 doubly occupied orbitals of largest Ni eg (MINAO) weight, the
    eg-sigma bonding ligand pair (ligand-to-metal charge transfer in the reference).  For ncas > 10 the
    NEVPT2 correction is computed for one representative root per Oh group (A2, T2, T1F, T1P) and
    applied to the group (per-root spread was <= 0.012 eV where all roots were computed)."""
    w = d_weights(mol, mf.mo_coeff)
    act = np.sort(np.argsort(-w)[:5])
    print(label, "active MOs", act.tolist(), "3d weights", np.round(w[act], 3).tolist(), "next", round(float(np.sort(w)[-6]), 3))
    ncas = 5
    nel = (5, 3)
    if active in ("dd", "ddL"):
        nocc = int((mf.mo_occ > 0).sum())
        wv = dprime_weights(mol, mf.mo_coeff)
        virt = [i for i in np.argsort(-wv) if i >= nocc and i not in act][:5]
        print(label, "3d' MOs", sorted(virt), "Ni-d weights", np.round(wv[sorted(virt)], 3).tolist(), flush=True)
        act = np.sort(np.r_[act, virt])
        ncas = 10
    if active == "ddL":
        we = eg_weights(mol, mf.mo_coeff)
        docc = [i for i in np.argsort(-we) if mf.mo_occ[i] > 1.5 and i not in act][:2]
        print(label, "eg-sigma ligand MOs", sorted(docc), "Ni eg weights", np.round(we[sorted(docc)], 3).tolist(),
              "next", round(float(sorted((we[i] for i in range(nocc) if mf.mo_occ[i] > 1.5 and i not in act and i not in docc), reverse=True)[0]), 3), flush=True)
        act = np.sort(np.r_[act, docc])
        ncas, nel = 12, (7, 5)
    mc = mcscf.CASSCF(mf, ncas, nel).state_average_([0.1] * 10)
    mc.conv_tol = 1e-9
    mc.max_cycle_macro = 200
    mo = mc.sort_mo(act, base=0)
    mc.kernel(mo)
    ci = mcscf.CASCI(mf, ncas, nel)
    ci.fcisolver.nroots = 10
    ci.kernel(mc.mo_coeff)
    e_cas = np.array(ci.e_tot)
    if ncas <= 10:
        e_pt = [float(mrpt.NEVPT(ci, root=r).kernel()) for r in range(10)]
    else:
        o = np.argsort(e_cas)
        sizes = (1, 3, 3, 3) if label == "cluster" else (7, 3)
        e_pt = [0.0] * 10
        i = 0
        for sz in sizes:
            c = float(mrpt.NEVPT(ci, root=int(o[i])).kernel())
            for j in o[i:i + sz]:
                e_pt[int(j)] = c
            i += sz
    e_tot = e_cas + np.array(e_pt)
    wd = d_weights(mol, ci.mo_coeff)[ci.ncore:ci.ncore + ncas]
    # Loewdin population of each final active orbital: Ni by l, O total, TIP
    S = mol.intor("int1e_ovlp")
    e, U = np.linalg.eigh(S)
    C = (U * np.sqrt(e)) @ U.T @ ci.mo_coeff[:, ci.ncore:ci.ncore + ncas]
    labs = [lab.split() for lab in mol.ao_labels()]
    pops = []
    for k in range(ncas):
        c2 = C[:, k] ** 2
        d = {}
        for (_, at, sh, *_), x in zip(labs, c2, strict=True):
            key = f"Ni_{sh.lstrip('0123456789')[0]}" if at == "Ni" else at
            d[key] = d.get(key, 0.0) + float(x)
        pops.append({k2: round(v, 3) for k2, v in d.items() if v > 0.005})
    print(label, "active populations", pops, flush=True)
    return {"active": active, "casscf_converged": bool(mc.converged), "active_populations": pops, "E_CASSCF_eV": ((e_cas - e_cas[0]) * HARTREE).tolist(), "E_NEVPT2_eV": ((e_tot - e_tot[np.argmin(e_tot)]) * HARTREE).tolist(),
            "e_corr_Ha": e_pt, "active_3d_weight": wd.tolist()}


def suffix(active):
    return "" if active == "d" else f"_{active}"


def groups(E, sizes):
    o = np.argsort(E)
    out, i = [], 0
    for s in sizes:
        g = np.asarray(E)[o[i:i + s]]
        out.append((float(g.mean()), float(g.max() - g.min())))
        i += s
    return out


def freeion(basis, active="d"):
    from fp_xas_atomx import SYSTEMS, ion_integrals
    ini, _ = ion_integrals(SYSTEMS["NiO"]["ion"])
    B = ini.F2dd / 49 - 5 * ini.F4dd / 441
    mol = gto.M(atom="Ni 0 0 0", basis=basis, charge=2, spin=2, verbose=3, max_memory=60000)
    mf = scf.ROHF(mol).run()
    r = cas_spectrum(mf, mol, "freeion", active)
    res = {"basis": basis, "active": active}
    for k in ("E_CASSCF_eV", "E_NEVPT2_eV"):
        (eF, sF), (eP, sP) = groups(r[k], (7, 3))
        res[k] = {"P_minus_F": eP - eF, "spread_F": sF, "spread_P": sP}
    res.update(atomx_DF={"F2": ini.F2dd, "F4": ini.F4dd, "15B": 15 * B}, raw=r,
               anchor_err_eV=res["E_CASSCF_eV"]["P_minus_F"] - 15 * B)
    print(json.dumps({k: v for k, v in res.items() if k != "raw"}, indent=1))
    (OUT / f"nio_embedded_freeion_{basis}{suffix(active)}.json").write_text(json.dumps(res, indent=1))


def cluster(basis, N, active="d"):
    t = time.time()
    mol, xyz, q = build_mol(basis, N)
    print("nao", mol.nao, "nelec", mol.nelectron, "n_pc", len(q), "sum q_pc", q.sum(), flush=True)
    mf = qmmm.mm_charge(scf.ROHF(mol), xyz, q)
    mf.conv_tol = 1e-10
    mf.max_cycle = 200
    mf.kernel()
    if not mf.converged:
        mf = mf.newton().run()
    print("ROHF", mf.e_tot, mf.converged, f"[{time.time() - t:.0f}s]", flush=True)
    r = cas_spectrum(mf, mol, "cluster", active)
    res = {"basis": basis, "N": N, "active": active, "nao": mol.nao, "n_tip": len([a for a in mol._atom if a[0].startswith("Mg")]),
           "n_pc": len(q), "rohf_converged": bool(mf.converged), "time_s": time.time() - t}
    for k in ("E_CASSCF_eV", "E_NEVPT2_eV"):
        g = groups(r[k], (1, 3, 3, 3))
        res[k] = {"3T2": g[1][0] - g[0][0], "3T1F": g[2][0] - g[0][0], "3T1P": g[3][0] - g[0][0],
                  "degeneracy_spread": max(x[1] for x in g)}
    res["raw"] = r
    print(json.dumps({k: v for k, v in res.items() if k != "raw"}, indent=1), flush=True)
    (OUT / f"nio_embedded_cluster_{basis.replace('/', '+')}_N{N}{suffix(active)}.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    lib.num_threads(int(__import__("os").environ.get("OMP_NUM_THREADS", 16)))
    cmd = sys.argv[1]
    act = sys.argv[sys.argv.index("--active") + 1] if "--active" in sys.argv else "d"
    pos = [a for a in sys.argv[2:] if not a.startswith("--") and a != act]
    if cmd == "madelung":
        madelung()
    elif cmd == "freeion":
        freeion(pos[0] if pos else "def2-svp", act)
    else:
        cluster(pos[0] if pos else "def2-svp", int(pos[1]) if len(pos) > 1 else 6, act)
