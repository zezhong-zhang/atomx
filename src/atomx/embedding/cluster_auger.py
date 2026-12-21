"""Auger and Coster-Kronig decay of core-hole states in many-body cluster models.

Moved from ``scripts/fp_xas_auger_widths.py`` (FP-XAS L2,3 campaign, docs/FP_XAS_L23_zh.md).

* Radial part: bound orbitals from atomx Dirac-Fock (``atomic_setup``); continua by Dirac shooting
  in the final-ion field, Gram-Schmidt orthogonalised to occupied same-l orbitals
  (``channel_integrals``).  ``final_state_orbitals=True`` with a Delta-SCF kinetic energy is the
  relaxed scheme validated on Ar L23-M23M23 (0.117 eV vs exp 0.118).
* Angular / many-body part: A = sum_{ordered a,b} V[p; a, b] c+_p c_b c_a acting on cluster
  determinants (2p core bits from ``core_spectra.core_index``, cubic d bits, explicit closed 3p
  bits at ``P3_OFFSET``); ordered pairs give direct and exchange terms.  ``gamma_channel`` returns
  Gamma = 2 pi A^+ A (closure over final states); ``amplitude_channel`` returns A itself for
  energy-resolved (non-closure) widths, e.g. Coster-Kronig with the 2p shell as hole filler.
* ``relaxed_gammas_ion``: all L-MM channels per final-ion configuration; ``n_scr`` screened final
  states (3d^(n-2) -> 3d^(n-1), the cluster's own charge-transfer screening).
* ``pv_operator``: partial-wave-resolved real part of the Auger self-energy.

``P3_OFFSET`` is a module-level setting: move it past any bath bits of the cluster in use.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from atomx import Atom, Basis
from atomx.embedding import ab_initio_l23 as ai
from atomx.embedding.core_spectra import core_index
from atomx.methods.dirac_fock import DiracFock
from atomx.types import NuclearModel

HA = 27.211386245988

# ---------------------------------------------------------------------------------------------
# All L-MM channels: M45M45, M23M45 (direct + exchange through ordered pairs) and M23M23.  The
# closed 3p shell is carried as six explicit bits (P3_OFFSET..+5, spherical m) set in every
# cluster state, so A = sum_{a,b} V[p,a,b] c+_p c_b c_a over ordered pairs gives direct and exchange
# terms automatically.  Each channel has its own Koopmans kinetic energy and continua in its own
# final-ion field; channels add incoherently.
P3_OFFSET = 40


SHELLS = {"2p": [((2, 1), 2), ((2, -2), 4)], "3p": [((3, 1), 2), ((3, -2), 4)], "3d": [((3, 2), 4), ((3, -3), 6)]}


LQ = {"2p": 1, "3p": 1, "3d": 2}


def atomic_setup(ns=120, r_max=60.0, Z=28, config="1s2 2s2 2p5 3s2 3p6 3d9", charge=2):
    from atomx.numerics.bspline.evaluate import eval_P, eval_Q
    atom = Atom(Z, config=config, charge=charge, engine="bspline", basis=Basis(ns=ns, ks=11, r_max=r_max))
    res = atom.solve(DiracFock(nuclear=NuclearModel.POINT), max_iter=60).result
    by, bsp, e = res.orbitals_by_subshell(), res._bsp_data, res.orbital_energies
    gr = bsp["gr"].ravel()
    ev = {key: (eval_P(by[key][0], bsp).ravel(), eval_Q(by[key][1], bsp).ravel()) for key in by}
    occ = {(sh.n, sh.kappa): float(sh.occupation) for sh in res.subshells}
    from atomx.numerics.quadrature import yk_on_grid
    rho = sum(o * (ev[k][0] ** 2 + ev[k][1] ** 2) for k, o in occ.items())
    orb, eps = {}, {}
    lab = {(2, 1): "2p1/2", (2, -2): "2p3/2", (3, 1): "3p1/2", (3, -2): "3p3/2", (3, 2): "3d3/2", (3, -3): "3d5/2"}
    for name, kw in SHELLS.items():
        if any(k not in ev for k, _ in kw):
            continue
        W = sum(w for _, w in kw)
        orb[name] = (sum(w * ev[k][0] for k, w in kw) / W, sum(w * ev[k][1] for k, w in kw) / W)
        eps[name] = sum(w * e[lab[k]] for k, w in kw) / W
    for n in (1, 2, 3):
        orb[f"{n}s"] = ev[(n, -1)]
    return dict(gr=gr, rho=rho, orb=orb, eps=eps, t_max=float(bsp["t"][-1]), Y0=yk_on_grid, Z=float(Z))


def channel_integrals(at, A, B, orthogonalise=True, final_state_orbitals=False, E_kin=None):
    """final_state_orbitals: `at` was solved in the final-ion configuration, so its density is
    already the final-state field (no hole correction); E_kin (Hartree) overrides Koopmans."""
    """R^k_l = R^k(2p, eps l; A, B) for every allowed (l, k); E_kin (Koopmans, Hartree)."""
    from atomx.numerics.quadrature import grid_slater_rk, make_fine_grid
    from atomx.numerics.shooting.dirac_continuum import solve_dirac_continuum_shooting
    gr, orb = at["gr"], at["orb"]
    E = abs(at["eps"]["2p"]) - abs(at["eps"][A]) - abs(at["eps"][B])
    dens = lambda s: orb[s][0] ** 2 + orb[s][1] ** 2                         # noqa: E731
    if E_kin is not None:
        E = E_kin
    corr = 0.0 if final_state_orbitals else at["Y0"](dens(A) + dens(B) - dens("2p"), gr, 0)
    V0 = -at["Z"] / gr + at["Y0"](at["rho"], gr, 0) - corr
    fg = make_fine_grid(at["t_max"], np.sqrt(2 * E), z_inner=at["Z"])
    on = lambda s: (np.interp(fg, gr, orb[s][0]), np.interp(fg, gr, orb[s][1]))  # noqa: E731
    lA, lB = LQ[A], LQ[B]
    R = {}
    for l in range(0, 7):
        ks = [k for k in range(0, 7) if abs(1 - lA) <= k <= 1 + lA and (1 + k + lA) % 2 == 0
              and abs(l - lB) <= k <= l + lB and (l + k + lB) % 2 == 0]
        if not ks:
            continue
        r_c, Pc, Qc, _ = solve_dirac_continuum_shooting(E, -(l + 1), lambda r: np.interp(r, gr, V0), r_max=at["t_max"],
                                                        n_grid=4000, Z_residual=at["Z"], match_phase=False)
        ce = [np.interp(fg, r_c, Pc), np.interp(fg, r_c, Qc)]
        if orthogonalise:
            # Gram-Schmidt against the occupied same-l bound orbitals (the shooting continuum in
            # the final-ion field is not orthogonal to them; the overlap feeds the k=0 monopole)
            names = {0: ["1s", "2s", "3s"], 1: ["2p", "3p"], 2: ["3d"]}.get(l, [])
            wq = np.gradient(fg)
            basis = []
            for nm in names:
                b = list(on(nm))
                for c in basis:
                    ov = np.sum((b[0] * c[0] + b[1] * c[1]) * wq)
                    b = [b[0] - ov * c[0], b[1] - ov * c[1]]
                nb = np.sqrt(np.sum((b[0] ** 2 + b[1] ** 2) * wq))
                basis.append([b[0] / nb, b[1] / nb])
            for c in basis:
                ov = np.sum((ce[0] * c[0] + ce[1] * c[1]) * wq)
                ce = [ce[0] - ov * c[0], ce[1] - ov * c[1]]
        for k in ks:
            R[(l, k)] = grid_slater_rk(*on("2p"), *ce, *on(A), *on(B), fg, k)
    return R, E * HA


def _orbitals(shell):
    """(bit, l, coefficient vector over spherical m, spin) for one shell; d uses cubic labels."""
    if shell == "3d":
        T = ai._T()
        return [(2 * a + s, 2, T[a, :], s) for a in range(5) for s in (0, 1)]   # c_m = sum_a T[a,m] c_a
    if shell == "2p":               # core bits: Coster-Kronig (the 2p hole moves, a d electron leaves)
        return [(core_index(m, s), 1, np.eye(3)[m + 1], s) for m in (-1, 0, 1) for s in (0, 1)]
    return [(P3_OFFSET + 2 * (m + 1) + s, 1, np.eye(3)[m + 1], s) for m in (-1, 0, 1) for s in (0, 1)]


def amplitude_channel(R, pairs, st_f):
    """Like gamma_channel, but returns the amplitude matrices (one per continuum l, m, s) and
    the final-determinant list, for energy-resolved (non-closure) widths."""
    idx, mats = {}, []
    ls = sorted({lk[0] for AB in pairs for lk in R[AB]})
    for l in ls:
        for m in range(-l, l + 1):
            for s in (0, 1):
                rows, cols, vals = [], [], []
                for A, B in pairs:
                    oa, ob = _orbitals(A), _orbitals(B)
                    lA, lB = LQ[A], LQ[B]
                    for mpv in (-1, 0, 1):
                        for sp_ in (0, 1):
                            pbit = core_index(mpv, sp_)
                            for bit_a, _, ca, sa in oa:
                                if sa != sp_:
                                    continue
                                for bit_b, _, cb, sb in ob:
                                    if sb != s or bit_a == bit_b:
                                        continue
                                    v = 0.0
                                    for (ll, k), Rk in R[(A, B)].items():
                                        if ll != l:
                                            continue
                                        for i1, m1 in enumerate(range(-lA, lA + 1)):
                                            if ca[i1] == 0:
                                                continue
                                            m2 = mpv + m - m1
                                            if abs(m2) > lB or cb[m2 + lB] == 0:
                                                continue
                                            v += Rk * ai.gaunt(1, mpv, k, lA, m1) * ai.gaunt(l, m, k, lB, m2) * ca[i1] * cb[m2 + lB]
                                    if abs(v) < 1e-14:
                                        continue
                                    for n, st in enumerate(st_f):
                                        s1, g1 = ai._apply_c(int(st), bit_a)
                                        if s1 is None:
                                            continue
                                        s2, g2 = ai._apply_c(s1, bit_b)
                                        if s2 is None:
                                            continue
                                        s3, g3 = ai._apply_cdag(s2, pbit)
                                        if s3 is None:
                                            continue
                                        rows.append(idx.setdefault(s3, len(idx)))
                                        cols.append(n)
                                        vals.append(v * g1 * g2 * g3)
                mats.append((rows, cols, vals))
    dets = sorted(idx, key=idx.get)
    out = [sp.csr_matrix((v, (r, c)), shape=(len(dets), len(st_f))) for r, c, v in mats if v]
    return out, dets


def gamma_channel(R, pairs, st_f):
    """Gamma (eV) on st_f (3p bits already set) for one final-ion channel; pairs = [(A, B), ...]
    ordered shell pairs sharing that channel, R[(A, B)] their integrals."""
    G = np.zeros((len(st_f), len(st_f)), complex)
    ls = sorted({lk[0] for AB in pairs for lk in R[AB]})
    mp_list = (-1, 0, 1)
    for l in ls:
        for m in range(-l, l + 1):
            for s in (0, 1):
                idx, rows, cols, vals = {}, [], [], []
                for AB in pairs:
                    A, B = AB
                    oa, ob = _orbitals(A), _orbitals(B)
                    lA, lB = LQ[A], LQ[B]
                    for mpv in mp_list:
                        for sp_ in (0, 1):
                            pbit = core_index(mpv, sp_)
                            for bit_a, _, ca, sa in oa:
                                if sa != sp_:
                                    continue
                                for bit_b, _, cb, sb in ob:
                                    if sb != s or bit_a == bit_b:
                                        continue
                                    v = 0.0
                                    for (ll, k), Rk in R[AB].items():
                                        if ll != l:
                                            continue
                                        for i1, m1 in enumerate(range(-lA, lA + 1)):
                                            if ca[i1] == 0:
                                                continue
                                            m2 = mpv + m - m1
                                            if abs(m2) > lB or cb[m2 + lB] == 0:
                                                continue
                                            v += Rk * ai.gaunt(1, mpv, k, lA, m1) * ai.gaunt(l, m, k, lB, m2) * ca[i1] * cb[m2 + lB]
                                    if abs(v) < 1e-14:
                                        continue
                                    for n, st in enumerate(st_f):
                                        s1, g1 = ai._apply_c(int(st), bit_a)
                                        if s1 is None:
                                            continue
                                        s2, g2 = ai._apply_c(s1, bit_b)
                                        if s2 is None:
                                            continue
                                        s3, g3 = ai._apply_cdag(s2, pbit)
                                        if s3 is None:
                                            continue
                                        rows.append(idx.setdefault(s3, len(idx)))
                                        cols.append(n)
                                        vals.append(v * g1 * g2 * g3)
                if vals:
                    Amat = sp.csr_matrix((vals, (rows, cols)), shape=(len(idx), len(st_f)))
                    G += (Amat.getH() @ Amat).toarray()
    return G * 2 * np.pi * HA


# ---------------------------------------------------------------------------------------------
# Transfer test: the same relaxed all-channel widths on the d-only FP-Aci model of every oxide.
ION_CONFIGS = {   # Z, initial 2p5 configuration, charge, n_d in the 2p5 state
    "Ti4+": (22, "1s2 2s2 2p5 3s2 3p6 3d1", 4, 1),
    "Fe3+": (26, "1s2 2s2 2p5 3s2 3p6 3d6", 3, 6),
    "Ni2+": (28, "1s2 2s2 2p5 3s2 3p6 3d9", 2, 9),
    "Cu2+": (29, "1s2 2s2 2p5 3s2 3p6 3d10", 2, 10),
}


def _cfg(n3p, n3d, tail=""):
    return "1s2 2s2 2p6 3s2 3p%d" % n3p + (" 3d%d" % n3d if n3d else "") + tail


def relaxed_gammas_ion(ion, st_f, ns=120, r_max=60.0, n4s=0, n_scr=0, screen_4s=False):
    """n4s > 0: screened-atom variant, n4s electrons added in 4s (charge lowered by n4s) in the
    initial and every final configuration; 3d occupations unchanged.
    n_scr > 0: screened FINAL state (solid-state Cini-Sawatzky screening, 3d^(n-2) -> 3d^(n-1) L):
    the final-ion orbitals, field and Delta-SCF energy are those of the configuration with n_scr
    extra 3d electrons (charge q + 2 - n_scr); the Auger operator is unchanged (the hole pair is
    still created in the 3d/3p shells of the cluster).
    screen_4s: when the 3d shell is already full (Cu M23M23), put the screening electron in 4s."""
    Z, cfg0, q, nd = ION_CONFIGS[ion]
    tail = " 4s%d" % n4s if n4s else ""
    cfg0, q = cfg0 + tail, q - n4s

    def solve(cfg, charge):
        return Atom(Z, config=cfg, charge=charge, engine="bspline", basis=Basis(ns=ns, ks=11, r_max=r_max)).solve(
            DiracFock(nuclear=NuclearModel.POINT), max_iter=60).result
    E0 = solve(cfg0, q).total_energy
    at0 = atomic_setup(ns, r_max, Z, cfg0, q)
    full3p = sum(1 << (P3_OFFSET + i) for i in range(6))
    st3 = [int(s) | full3p for s in st_f]
    chans = {"M45M45": ([("3d", "3d")], 6, nd - 2), "M23M45": ([("3p", "3d"), ("3d", "3p")], 5, nd - 1),
             "M23M23": ([("3p", "3p")], 4, nd)}
    out, meta = {}, {}
    for name, (pairs, n3p, n3d) in chans.items():
        if n3d < 0:
            continue
        n3d_orb = min(n3d + n_scr, 10)
        n4s_scr = (n3d + n_scr - n3d_orb) if screen_4s else 0     # 3d full: screening charge -> 4s
        tail_c = tail if not n4s_scr else (" 4s%d" % (n4s + n4s_scr))
        cfg = _cfg(n3p, n3d_orb, tail_c)
        n_added = (n3d_orb - n3d) + n4s_scr
        at = atomic_setup(ns, r_max, Z, cfg, q + 2 - n_added)
        for sh in ("3d", "3p"):          # shells emptied in the final ion: take the initial-state orbital
            if sh not in at["orb"]:
                at["orb"][sh] = at0["orb"][sh]
                at["eps"][sh] = at0["eps"][sh]          # unused (E_kin is Delta-SCF)
        E = E0 - solve(cfg, q + 2 - n_added).total_energy
        R = {AB: channel_integrals(at, *AB, final_state_orbitals=True, E_kin=E)[0] for AB in pairs}
        out[name] = gamma_channel(R, pairs, st3)
        meta[name] = dict(E_kin_eV=E * HA)
    return out, meta


def pv_factors(ion="Ni2+", n_scr=1, ns=120, r_max=60.0, out_path=None,
               grid_eV=(2, 5, 10, 20, 50, 100, 200, 350, 500, 650, 750, 820, 900, 980, 1100, 1300, 1600, 2000,
                        3000, 5000, 8000)):
    """Principal-value factor of the Auger continuum coupling, per channel:
        Re Sigma_c = (I_c / 2 pi) Gamma_c,   I_c = PV int_0^inf g_c(E) / (E0_c - E) dE,
    g_c(E) = sum R^2(E) / sum R^2(E0) (same final-ion orbitals/field as relaxed_gammas_ion).
    Valid when the matrix-element pattern of A(E) is E independent (checked: d ln R^2/dE
    ~ -0.16 %/eV).  I_c is dimensionless; tail beyond the grid from a power-law fit."""
    Z, cfg0, q, nd = ION_CONFIGS[ion]
    at0 = atomic_setup(ns, r_max, Z, cfg0, q)

    def solve(cfg, charge):
        return Atom(Z, config=cfg, charge=charge, engine="bspline", basis=Basis(ns=ns, ks=11, r_max=r_max)).solve(
            DiracFock(nuclear=NuclearModel.POINT), max_iter=60).result
    E0tot = solve(cfg0, q).total_energy
    chans = {"M45M45": ([("3d", "3d")], 6, nd - 2), "M23M45": ([("3p", "3d"), ("3d", "3p")], 5, nd - 1),
             "M23M23": ([("3p", "3p")], 4, nd)}
    out = {}
    for name, (pairs, n3p, n3d) in chans.items():
        if n3d < 0:
            continue
        n3d_orb = min(n3d + n_scr, 10)
        cfg = _cfg(n3p, n3d_orb, "")
        at = atomic_setup(ns, r_max, Z, cfg, q + 2 - (n3d_orb - n3d))
        for sh in ("3d", "3p"):
            if sh not in at["orb"]:
                at["orb"][sh] = at0["orb"][sh]
                at["eps"][sh] = at0["eps"][sh]
        E0 = (E0tot - solve(cfg, q + 2 - (n3d_orb - n3d)).total_energy) * HA

        def s2(E_eV, at=at, pairs=pairs):
            R = {AB: channel_integrals(at, *AB, final_state_orbitals=True, E_kin=E_eV / HA)[0] for AB in pairs}
            return sum(v * v for r in R.values() for v in r.values())
        g0 = s2(E0)
        Eg = np.array(grid_eV, float)
        g = np.array([s2(e) for e in Eg]) / g0
        # PV with subtraction: int_0^Emax (g - 1)/(E0 - E) dE + ln(E0 / (Emax - E0)) + tail
        Ef = np.unique(np.concatenate([np.geomspace(Eg[0], Eg[-1], 4000), [E0]]))
        gi = np.exp(np.interp(np.log(Ef), np.log(Eg), np.log(np.clip(g, 1e-30, None))))
        integ = np.where(np.abs(Ef - E0) > 1e-9, (gi - 1.0) / np.where(Ef == E0, 1, E0 - Ef), 0.0)
        I = np.trapz(integ, Ef) + (g[0] - 1.0) * np.log(E0 / (E0 - Eg[0])) + np.log(E0 / (Eg[-1] - E0))
        p = -np.polyfit(np.log(Eg[-3:]), np.log(g[-3:]), 1)[0]
        I += -g[-1] / max(p, 1e-3) * (Eg[-1] / (Eg[-1] - E0))     # tail: -int g/(E - E0) ~ -g(Emax)/p
        out[name] = dict(E0_eV=E0, g=dict(zip(map(float, Eg), map(float, g), strict=True)), tail_power=float(p), I=float(I))
        print(name, "E0", round(E0, 1), "I", round(I, 3), "p", round(p, 2), np.round(g, 3), flush=True)
    if out_path is not None:
        import json
        from pathlib import Path
        Path(out_path).write_text(json.dumps(out, indent=1))
    return out


def pv_operator(st_f, ion="Ni2+", n_scr=1, ns=120, r_max=60.0,
                grid_eV=(2, 5, 10, 20, 50, 100, 150, 200, 275, 350, 425, 500, 575, 650, 725, 800, 860, 920, 1000,
                         1100, 1300, 1600, 2000, 3000, 5000)):
    """Partial-wave-resolved real part of the Auger self-energy on st_f (eV):
        Re Sigma = sum_l sum_{a,b} C^l_ab T_a^+ T_b,  C^l_ab = PV int R_a(E) R_b(E) / (E0 - E) dE
    (a, b = (ordered shell pair, k) sharing the continuum l), built from the eigen-decomposition of
    C^l with gamma_channel.  Replaces the scalar estimate I_c Gamma_c / 2 pi of pv_factors."""
    Z, cfg0, q, nd = ION_CONFIGS[ion]
    at0 = atomic_setup(ns, r_max, Z, cfg0, q)

    def solve(cfg, charge):
        return Atom(Z, config=cfg, charge=charge, engine="bspline", basis=Basis(ns=ns, ks=11, r_max=r_max)).solve(
            DiracFock(nuclear=NuclearModel.POINT), max_iter=60).result
    E0tot = solve(cfg0, q).total_energy
    full3p = sum(1 << (P3_OFFSET + i) for i in range(6))
    st3 = [int(x) | full3p for x in st_f]
    chans = {"M45M45": ([("3d", "3d")], 6, nd - 2), "M23M45": ([("3p", "3d"), ("3d", "3p")], 5, nd - 1),
             "M23M23": ([("3p", "3p")], 4, nd)}
    S = np.zeros((len(st_f), len(st_f)), complex)
    info = {}
    Eg = np.array(grid_eV, float)
    for name, (pairs, n3p, n3d) in chans.items():
        if n3d < 0:
            continue
        n3d_orb = min(n3d + n_scr, 10)
        cfg = _cfg(n3p, n3d_orb, "")
        at = atomic_setup(ns, r_max, Z, cfg, q + 2 - (n3d_orb - n3d))
        for sh in ("3d", "3p"):
            if sh not in at["orb"]:
                at["orb"][sh] = at0["orb"][sh]
                at["eps"][sh] = at0["eps"][sh]
        E0 = (E0tot - solve(cfg, q + 2 - (n3d_orb - n3d)).total_energy) * HA
        Es = np.sort(np.append(Eg, E0))
        Rs = [{AB: channel_integrals(at, *AB, final_state_orbitals=True, E_kin=e / HA)[0] for AB in pairs} for e in Es]
        keys = sorted({(AB, lk) for AB in pairs for lk in Rs[0][AB]}, key=str)
        X = np.array([[R[AB][lk] for AB, lk in keys] for R in Rs])            # (E, component)
        i0 = int(np.argmin(np.abs(Es - E0)))
        Ef = np.unique(np.concatenate([np.geomspace(Es[0], Es[-1], 6000), [E0]]))
        Xf = np.stack([np.interp(np.log(Ef), np.log(Es), X[:, c]) for c in range(X.shape[1])], 1)
        j0 = int(np.argmin(np.abs(Ef - E0)))
        lev = {}
        for l in sorted({lk[0] for _, lk in keys}):
            cs = [c for c, (_, lk) in enumerate(keys) if lk[0] == l]
            C = np.zeros((len(cs), len(cs)))
            for a_, ca in enumerate(cs):
                for b_, cb in enumerate(cs):
                    f = Xf[:, ca] * Xf[:, cb]
                    f0 = f[j0]
                    den = np.where(np.arange(len(Ef)) == j0, 1.0, E0 - Ef)
                    integ = np.where(np.arange(len(Ef)) == j0, 0.0, (f - f0) / den)
                    val = np.trapz(integ, Ef) + f0 * np.log(E0 / (Ef[-1] - E0))
                    val += f[0] * np.log(E0 / (E0 - Ef[0]))                   # 0..E_min, f ~ f(E_min)
                    p = max(-np.polyfit(np.log(Es[-3:]), np.log(np.abs(X[-3:, ca] * X[-3:, cb]) + 1e-30), 1)[0], 0.5)
                    val += -f[-1] / p * (Ef[-1] / (Ef[-1] - E0))
                    C[a_, b_] = val                                           # dimensionless (dE/(E0-E))
            lam, U = np.linalg.eigh(C)
            for n in range(len(lam)):
                if abs(lam[n]) < 1e-12:
                    continue
                R = {AB: {} for AB in pairs}
                for a_, c in enumerate(cs):
                    AB, lk = keys[c]
                    R[AB][lk] = float(U[a_, n])
                S += lam[n] * gamma_channel(R, pairs, st3) / (2 * np.pi)
            lev[l] = lam.tolist()
        info[name] = dict(E0_eV=E0, eigs=lev, R_at_E0={str(k): float(X[i0, c]) for c, k in enumerate(keys)})
        print(name, "E0", round(E0, 1), {l: np.round(v, 5).tolist() for l, v in lev.items()}, flush=True)
    return S, info
