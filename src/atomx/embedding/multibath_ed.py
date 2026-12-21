"""Multi-bath exact-diagonalisation impurity solver for 3d-oxide ED-DMFT.

The single-bath solver (``ed_dmft.solve_ed``) gives every cubic d orbital one bath level; the
spin polarisation of an antiferromagnetic bath (the exchange field of the neighbours) is then
represented by a single pole per orbital and spin.  Here each (orbital, spin) channel gets
``nb`` bath levels, projected from the real-axis hybridization in ``nb`` equal-weight
sub-windows (``project_bath_multi``).

The bath represents the occupied ligand band (O 2p window below mu), so in the relevant
particle-number sectors it is full up to a few holes: with n_d <= 10 the sector N0 - 1 of a
d^8 impurity has at most 3 bath holes, N0 at most 2.  Enumerating sectors by (n_d, bath holes)
is therefore exact and small (nb = 6: ~5e4 states for N0 - 1).

Numerics: determinants as multi-word uint64 bitsets (``atomx.embedding.bitset``, up to 10 +
10 nb spin-orbitals), vectorised sparse Hamiltonian assembly, Lanczos (eigsh) ground states, and
fully reorthogonalised Lanczos Green's functions (continued fraction -> exact poles of the
Krylov space; dense eigh for small sectors).  Self-energy poles from the zeros of G with the nb
bath poles of Delta removed by residue matching.
"""
from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import brentq

from atomx.embedding import bitset as bs
from atomx.embedding.ed_dmft import ND, coulomb_cubic, interaction_table

KB_EV = 8.617333262e-5


def _bath_bit(k: int, a: int, s: int) -> int:
    return ND + 10 * k + 2 * a + s


def sector_states(N: int, nb: int, max_holes: int | None = None) -> list[int]:
    """Determinants with N electrons, d count n_d and h = 10 nb + n_d - N bath holes."""
    nbath = 10 * nb
    full_bath = ((1 << nbath) - 1) << ND
    out = []
    for nd in range(ND + 1):
        h = nbath + nd - N
        if h < 0 or h > nbath or (max_holes is not None and h > max_holes):
            continue
        dlist = [sum(1 << i for i in c) for c in itertools.combinations(range(ND), nd)]
        for holes in itertools.combinations(range(ND, ND + nbath), h):
            b = full_bath
            for i in holes:
                b ^= 1 << i
            out.extend(b | d for d in dlist)
    return sorted(out)


def build_sector(states, eps_s, eb, Vb, table):
    """Sparse H on a sorted determinant list. eps_s (5, 2); eb, Vb (nb, 5, 2)."""
    nb = eb.shape[0]
    W = bs.n_words(ND + 10 * nb)
    S = bs.to_words(states, W)
    K = bs.keys(S)
    n = len(states)
    diag = np.zeros(n)
    for a in range(5):
        for s in (0, 1):
            diag += eps_s[a, s] * bs.test(S, 2 * a + s)
            for k in range(nb):
                diag += eb[k, a, s] * bs.test(S, _bath_bit(k, a, s))
    rows, cols, vals = [np.arange(n)], [np.arange(n)], [diag]
    src = np.arange(n)

    def add(S2, amp, sel):
        pos, found = bs.lookup(K, S2)
        rows.append(pos[found])
        cols.append(sel[found])
        vals.append(np.real(np.asarray(amp))[found])

    for k in range(nb):
        for a in range(5):
            for s in (0, 1):
                v = Vb[k, a, s]
                if v == 0.0:
                    continue
                i, j = 2 * a + s, _bath_bit(k, a, s)
                for src_b, dst_b in ((j, i), (i, j)):
                    S2, sg, ok = bs.apply_ops(S, [(src_b, False), (dst_b, True)])
                    add(S2[ok], v * sg[ok], src[ok])
    dmask = np.uint64((1 << ND) - 1)
    dval = (S[:, 0] & dmask).astype(np.int64)
    for u in np.unique(dval):
        sel = src[dval == u]
        base = S[sel].copy()
        base[:, 0] &= ~dmask
        for d2, amp in table[int(u)]:
            S2 = base.copy()
            S2[:, 0] |= np.uint64(d2)
            add(S2, np.full(len(sel), amp), sel)
    H = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    return (H + H.T) * 0.5, S, K


def _lowest(H, k):
    n = H.shape[0]
    if n <= 1500:
        e, v = np.linalg.eigh(H.toarray())
        return e[:k], v[:, :k]
    e, v = spla.eigsh(H, k=min(k, n - 2), which="SA", tol=1e-12)
    o = np.argsort(e)
    return e[o], v[:, o]


def lanczos_poles(H, phi, m=400):
    """Poles/residues of <phi|(z-H)^-1|phi> from a fully reorthogonalised Lanczos chain.
    Small spaces: exact dense eigendecomposition."""
    n = H.shape[0]
    nrm2 = float(np.vdot(phi, phi).real)
    if nrm2 < 1e-30:
        return np.zeros(0), np.zeros(0)
    if n <= 2500:
        e, v = np.linalg.eigh(H.toarray())
        r = np.abs(v.T @ phi) ** 2
        return e, r
    m = min(m, n)
    Q = np.zeros((n, m))
    a, b = np.zeros(m), np.zeros(m)
    q = phi / math.sqrt(nrm2)
    Q[:, 0] = q
    for j in range(m):
        w = H @ Q[:, j]
        a[j] = float(Q[:, j] @ w)
        w -= Q[:, : j + 1] @ (Q[:, : j + 1].T @ w)
        w -= Q[:, : j + 1] @ (Q[:, : j + 1].T @ w)
        if j + 1 == m:
            break
        b[j + 1] = float(np.linalg.norm(w))
        if b[j + 1] < 1e-10:
            m = j + 1
            break
        Q[:, j + 1] = w / b[j + 1]
    T = np.diag(a[:m]) + np.diag(b[1:m], 1) + np.diag(b[1:m], -1)
    e, u = np.linalg.eigh(T)
    return e, nrm2 * u[0] ** 2


def _merge_poles(p, r, wtol):
    keep = r > wtol
    p, r = p[keep], r[keep]
    o = np.argsort(p)
    p, r = p[o], r[o]
    P, R = [p[0]], [r[0]]
    for pi, ri in zip(p[1:], r[1:], strict=True):
        if pi - P[-1] < 1e-9:
            R[-1] += ri
        else:
            P.append(pi)
            R.append(ri)
    return np.array(P), np.array(R)


def _zeros(p, r):
    def f(x):
        return float((r / (x - p)).sum())

    zs, Rs = [], []
    for i in range(len(p) - 1):
        try:
            zj = brentq(f, p[i] + 1e-10 * max(1, abs(p[i])), p[i + 1] - 1e-10 * max(1, abs(p[i + 1])),
                        xtol=1e-13, maxiter=300)
        except ValueError:
            continue
        zs.append(zj)
        Rs.append(1.0 / float((r / (zj - p) ** 2).sum()))
    return np.array(zs), np.array(Rs)


def compress_poles(z, R, dz=0.02, rmin=1e-7, mu=None, far=15.0, dz_far=0.5):
    """Moment-conserving binning of a positive pole sum sum_j R_j/(w - z_j): poles in one bin are
    merged (R = sum R_j, z = sum R_j z_j / R), keeping the zeroth and first moment of each bin.
    Bin width dz within mu +- far, dz_far outside (the lattice only probes Sigma near mu with
    broadening eta >> dz).  Poles below rmin are folded into the nearest kept pole."""
    if len(z) == 0:
        return z, R
    ref = float(np.min(z)) if mu is None else float(mu)
    x = z - ref
    if mu is None:
        keys = np.floor(x / dz).astype(np.int64)
    else:
        inner = np.abs(x) <= far
        keys = np.where(inner, np.floor(x / dz), np.sign(x) * (1e6 + np.floor(np.abs(x) / dz_far))).astype(np.int64)
    uk, inv = np.unique(keys, return_inverse=True)
    Rb = np.bincount(inv, R)
    zb = np.bincount(inv, R * z) / np.maximum(Rb, 1e-300)
    small = Rb < rmin
    if small.any() and (~small).any():
        big = np.nonzero(~small)[0]
        for i in np.nonzero(small)[0]:
            j = big[np.argmin(np.abs(zb[big] - zb[i]))]
            tot = Rb[j] + Rb[i]
            zb[j] = (Rb[j] * zb[j] + Rb[i] * zb[i]) / tot
            Rb[j] = tot
        zb, Rb = zb[~small], Rb[~small]
    o = np.argsort(zb)
    return zb[o], Rb[o]


@dataclass
class MultiBathSolution:
    N0: int
    E0: float
    nb: int
    poles_s: dict = field(default_factory=dict)
    sigma_poles_s: dict = field(default_factory=dict)
    sigma_inf_s: np.ndarray = None
    weights: dict = field(default_factory=dict)
    n_d_imp: float = 0.0
    moment: float = 0.0
    cancel_err: float = 0.0          # max residue mismatch of the removed bath poles

    # PM-compatible views (spin up)
    @property
    def poles(self):
        return [self.poles_s[(a, 0)] for a in range(5)]

    @property
    def sigma_poles(self):
        return [self.sigma_poles_s[(a, 0)] for a in range(5)]

    @property
    def sigma_inf(self):
        return self.sigma_inf_s[:, 0].copy()


def _sz2(S):
    """2 S_z of every determinant (even bits spin up, odd bits spin down in every shell)."""
    even = np.uint64(0x5555555555555555)
    up = sum(np.bitwise_count(S[:, w] & even).astype(np.int64) for w in range(S.shape[1]))
    tot = sum(np.bitwise_count(S[:, w]).astype(np.int64) for w in range(S.shape[1]))
    return 2 * up - tot


def solve_multibath(eps_s, eb, Vb, slater, mu, *, table=None, T_K=100.0, wtol=1e-10, n_low=6, m_lanczos=600,
                    nd_guess=8, spins=(0, 1), sigma_bin=0.02, dense_max=8000):
    """eps_s (5, 2) impurity levels; eb, Vb (nb, 5, 2) bath levels / hoppings (eV).
    Sectors are (N, 2S_z) blocks; blocks up to dense_max are diagonalised densely once and give
    exact G for every orbital, larger ones use eigsh + reorthogonalised Lanczos."""
    eps_s = np.asarray(eps_s, float)
    eb, Vb = np.asarray(eb, float), np.asarray(Vb, float)
    nb = eb.shape[0]
    W = bs.n_words(ND + 10 * nb)
    if table is None:
        table = interaction_table(coulomb_cubic(slater))
    blocks = {}

    def block(N, m):
        """(states, H, S, K, e, v, dense) of the (N, 2Sz = m) block, or None if empty."""
        key = (N, m)
        if key not in blocks:
            if N not in _split:
                st = sector_states(N, nb)
                if st:
                    S = bs.to_words(st, W)
                    z = _sz2(S)
                    _split[N] = {int(mm): [st[i] for i in np.nonzero(z == mm)[0]] for mm in np.unique(z)}
                else:
                    _split[N] = {}
            st = _split[N].get(m)
            if not st:
                blocks[key] = None
            else:
                H, S, K = build_sector(st, eps_s, eb, Vb, table)
                if len(st) <= dense_max:
                    e, v = np.linalg.eigh(H.toarray())
                    blocks[key] = (st, H, S, K, e, v, True)
                else:
                    e, v = _lowest(H, n_low)
                    blocks[key] = (st, H, S, K, e, v, False)
        return blocks[key]

    _split = {}

    def ground(N):
        block(N, 0)
        ms = sorted(_split.get(N, {}))
        out = [(blk[4][i], m, i) for m in ms if (blk := block(N, m)) is not None for i in range(min(n_low, len(blk[4])))]
        return sorted(out)

    N0 = 10 * nb + nd_guess
    for _ in range(8):
        grand = {N: g[0][0] - mu * N for N in (N0 - 1, N0, N0 + 1) if (g := ground(N))}
        best = min(grand, key=grand.get)
        if best == N0:
            break
        N0 = best
    else:
        raise RuntimeError("ground sector search did not converge")
    low = ground(N0)
    E0 = low[0][0]
    w = np.array([math.exp(-(e - E0) / (KB_EV * T_K)) for e, _, _ in low])
    w /= w.sum()
    gs = [(low[i][1], low[i][2], w[i]) for i in range(len(low)) if w[i] > 1e-10]
    sol = MultiBathSolution(N0=N0, E0=float(E0), nb=nb)
    conf, nd_tot, mom = {}, 0.0, 0.0
    for m, i, wg in gs:
        st, _, S, _, _, v, _ = block(N0, m)
        prob = wg * np.abs(v[:, i]) ** 2
        ndc = np.bitwise_count(S[:, 0] & np.uint64((1 << ND) - 1)).astype(int)
        up = sum(bs.test(S, 2 * a).astype(int) for a in range(5))
        dn = sum(bs.test(S, 2 * a + 1).astype(int) for a in range(5))
        for k in np.unique(ndc):
            conf[int(k)] = conf.get(int(k), 0.0) + float(prob[ndc == k].sum())
        nd_tot += float((prob * ndc).sum())
        mom += float((prob * (up - dn)).sum())
    sol.weights, sol.n_d_imp, sol.moment = dict(sorted(conf.items())), nd_tot, mom
    sol.sigma_inf_s = np.zeros((5, 2))
    err = 0.0
    for s in spins:
        dm = 1 if s == 0 else -1                         # change of 2Sz on adding a spin-s electron
        for a in range(5):
            orb = 2 * a + s
            P, R = [], []
            for m, i, wg in gs:
                st0, _, S0, _, e0, v0, _ = block(N0, m)
                for create, Nt, mt in ((False, N0 - 1, m - dm), (True, N0 + 1, m + dm)):
                    tgt = block(Nt, mt)
                    if tgt is None:
                        continue
                    stt, Ht, _, Kt, et, vt, dense = tgt
                    S2, sg, ok = bs.apply_ops(S0, [(orb, create)])
                    pos, found = bs.lookup(Kt, S2[ok])
                    C = sp.csr_matrix((sg[ok][found].astype(float), (pos[found], np.nonzero(ok)[0][found])),
                                      shape=(len(stt), len(st0)))
                    phi = C @ v0[:, i]
                    if dense:
                        e, r = et, np.abs(vt.T @ phi) ** 2
                    else:
                        e, r = lanczos_poles(Ht, phi, m_lanczos)
                    P.append(e - e0[i] if create else e0[i] - e)
                    R.append(wg * r)
            p, r = _merge_poles(np.concatenate(P), np.concatenate(R), wtol)
            m1 = float((r * p).sum() / r.sum())
            zs, Rs = _zeros(p, r)
            for k in range(nb):
                vb, ebv = Vb[k, a, s], eb[k, a, s]
                if vb == 0 or not len(zs):
                    continue
                j = int(np.argmin(np.abs(zs - ebv)))
                err = max(err, abs(zs[j] - ebv), abs(Rs[j] - vb ** 2) / max(1.0, vb ** 2))
                zs, Rs = np.delete(zs, j), np.delete(Rs, j)
            if sigma_bin:
                zs, Rs = compress_poles(zs, np.clip(Rs, 0.0, None), sigma_bin, mu=mu)
            sol.poles_s[(a, s)] = (p, r)
            sol.sigma_poles_s[(a, s)] = (zs, Rs)
            sol.sigma_inf_s[a, s] = m1 - eps_s[a, s]
    sol.cancel_err = float(err)
    return sol


def project_bath_multi(delta_fn, mu_ref, nb, window=(-10.0, 0.0), eta=0.15, dw=0.02):
    """nb bath poles per orbital from Gamma(w) = -Im Delta(w + i eta)/pi on the window, split
    into nb sub-windows of equal hybridization weight: V_k^2 = int Gamma, eb_k = centroid.
    Static remainder c = Re[Delta(z0) - sum_k V_k^2/(z0 - eb_k)], z0 = mu_ref + 0.5 i.
    nb = 1 reduces to ed_dmft.project_bath.  Returns eb, V (nb, n_orb), c (n_orb,)."""
    om = np.arange(mu_ref + window[0], mu_ref + window[1], dw)
    D = delta_fn(om + 1j * eta)
    gam = np.clip(-D.imag / math.pi, 0.0, None)
    n_orb = gam.shape[0]
    eb, V = np.zeros((nb, n_orb)), np.zeros((nb, n_orb))
    for a in range(n_orb):
        cum = np.cumsum(gam[a]) * dw
        tot = cum[-1]
        edges = np.searchsorted(cum, tot * np.arange(1, nb) / nb)
        bounds = np.concatenate([[0], edges, [len(om)]])
        for k in range(nb):
            sl = slice(bounds[k], bounds[k + 1])
            v2 = gam[a, sl].sum() * dw
            V[k, a] = math.sqrt(max(v2, 0.0))
            eb[k, a] = (gam[a, sl] * om[sl]).sum() * dw / max(v2, 1e-12)
    z0 = mu_ref + 0.5j
    d0 = delta_fn(np.array([z0]))[:, 0]
    c = np.real(d0 - (V ** 2 / (z0 - eb)).sum(0))
    return eb, V, c


def _symm(x):
    """Cubic eg / t2g averaging along the orbital axis (last-but-one of (..., 5, 2) arrays)."""
    x = np.asarray(x, float).copy()
    x[..., [0, 3], :] = x[..., [0, 3], :].mean(-2, keepdims=True)
    x[..., [1, 2, 4], :] = x[..., [1, 2, 4], :].mean(-2, keepdims=True)
    return x


def _tr_pairs(Hl, tol=1e-9):
    """Time-reversal partner index of every k (H(-k) = H(k)^*) on an n^3 Gamma-centred mesh, or
    None if the mesh/Hamiltonian does not have the symmetry."""
    nk = Hl.shape[0]
    n = round(nk ** (1 / 3))
    if n ** 3 != nk:
        return None
    i, j, l = np.unravel_index(np.arange(nk), (n, n, n))
    partner = np.ravel_multi_index(((-i) % n, (-j) % n, (-l) % n), (n, n, n))
    if np.abs(Hl[partner] - Hl.conj()).max() > tol * max(1.0, np.abs(Hl).max()):
        return None
    return partner


def _lattice_projections(Hl, WA, WB, sol, s, edc, workers=None):
    """Eigenvalues of the AFM extended Hamiltonian of spin s (afm_dmft.afm_extended_hamiltonian),
    with the physical weight of every state and its |<W_A a|n>|^2.
    Performance: one k at a time (memory O(k n), no (k, n, n) eigenvector array), time-reversal
    k <-> -k halving when H_ext(-k) = H_ext(k)^* (real projector/aux couplings), and a thread pool
    of single-threaded LAPACK eigh calls (much better scaling than threaded eigh at n ~ 10^3)."""
    import concurrent.futures as cf
    import os

    from threadpoolctl import threadpool_limits

    from atomx.embedding.afm_dmft import _spin_sigma

    nk, nb_, _ = Hl.shape
    sA, sB = _spin_sigma(sol, s), _spin_sigma(sol, 1 - s)
    aux_e, aux_v = [], []
    for sig, W in ((sA, WA), (sB, WB)):
        for a in range(5):
            z, R = sig.sigma_poles[a]
            aux_e.extend(z)
            aux_v.extend(np.sqrt(Rj) * W[:, a] for Rj in R)
    na = len(aux_e)
    Hphys = WA @ np.diag(sA.sigma_inf - edc) @ WA.conj().T + WB @ np.diag(sB.sigma_inf - edc) @ WB.conj().T
    Vm = np.stack(aux_v, 1) if na else np.zeros((nb_, 0))
    aux_e = np.asarray(aux_e, float)
    n = nb_ + na
    partner = _tr_pairs(Hl)
    real_static = np.abs(Hphys.imag).max() < 1e-12 and np.abs(np.asarray(Vm).imag).max() < 1e-12
    if partner is not None and real_static:
        reps = np.array([k for k in range(nk) if k <= partner[k]])
    else:
        partner, reps = None, np.arange(nk)
    WAc = WA.conj()
    E = np.empty((nk, n))
    wph = np.empty((nk, n))
    pA = np.empty((nk, 5, n))
    idx = np.arange(nb_, n)

    def one(k):
        H = np.zeros((n, n), complex)
        H[:nb_, :nb_] = Hl[k] + Hphys
        H[:nb_, nb_:] = Vm
        H[nb_:, :nb_] = Vm.conj().T
        H[idx, idx] = aux_e
        e, V = np.linalg.eigh(H)
        Vp = V[:nb_]
        E[k] = e
        wph[k] = (np.abs(Vp) ** 2).sum(0)
        pA[k] = np.abs(WAc.T @ Vp) ** 2
        return k

    workers = workers or min(32, os.cpu_count() or 1)
    with threadpool_limits(limits=1), cf.ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(one, reps))
    if partner is not None:
        others = np.setdiff1d(np.arange(nk), reps)
        E[others], wph[others], pA[others] = E[partner[others]], wph[partner[others]], pA[partner[others]]
    return E, wph, pA


def _hybridization_proj(E, pA, eps, sig, z, chunk=64):
    """Delta_a(z) = z - eps_a - Sigma_a(z) - 1/G_loc,a(z) from eigenvalues and projections."""
    z = np.atleast_1d(np.asarray(z, dtype=complex))
    G = np.empty((5, len(z)), complex)
    for i in range(0, len(z), chunk):
        zc = z[i:i + chunk]
        G[:, i:i + chunk] = np.einsum("kan,knz->az", pA, 1.0 / (zc[None, None, :] - E[:, :, None]), optimize=True)
    G /= E.shape[0]
    D = np.empty_like(G)
    for a in range(5):
        zs, Rs = sig.sigma_poles[a]
        sg = sig.sigma_inf[a] + ((Rs[None, :] / (z[:, None] - zs[None, :])).sum(1) if len(zs) else 0.0 * z)
        D[a] = z - eps[a] - sg - 1.0 / G[a]
    return D


class ContourLattice:
    """Lattice Green's function of the AFM-II cell on complex frequencies, without auxiliary pole
    orbitals:  G_k,s(z) = [z - H_k - W_A (Sigma_A,s(z) - edc) W_A^+ - W_B (Sigma_B,-s(z) - edc) W_B^+]^-1
    with Sigma_B,-s = Sigma_A,s by AFM symmetry handled by spin reversal.  Cost is independent of
    the number of self-energy poles (the extended-Hamiltonian route scales as (n_phys + n_poles)^3).
    Occupations by exact contour integration (all poles real; the contour crosses the real axis in
    the gap); k and -k are related by G(-k) = G(k)^T for a real projector (time reversal)."""

    def __init__(self, Hl, WA, WB, sol, edc, chunk=48, workers=None):
        import os

        from atomx.embedding.afm_dmft import _spin_sigma

        self.WA, self.WB, self.edc = WA, WB, edc
        partner = _tr_pairs(Hl)
        real_w = np.abs(WA.imag).max() < 1e-12 and np.abs(WB.imag).max() < 1e-12
        if partner is not None and real_w:
            reps = np.array([k for k in range(len(Hl)) if k <= partner[k]])
            mult = np.array([1.0 if partner[k] == k else 2.0 for k in reps])
        else:
            reps, mult = np.arange(len(Hl)), np.ones(len(Hl))
        self.H, self.mult, self.nk = Hl[reps], mult, len(Hl)
        self.sig = [(_spin_sigma(sol, s), _spin_sigma(sol, 1 - s)) for s in (0, 1)]
        self.chunk = chunk
        self.workers = workers or min(16, os.cpu_count() or 1)
        self.n = Hl.shape[1]

    @staticmethod
    def _sigma(sig, z):
        out = np.empty((5, len(z)), complex)
        for a in range(5):
            zs, Rs = sig.sigma_poles[a]
            out[a] = sig.sigma_inf[a] + ((Rs[None, :] / (z[:, None] - zs[None, :])).sum(1) if len(zs) else 0.0)
        return out

    def traces(self, z, s):
        """k-averaged Tr G_s(z) over the cell and G_s,aa(z) projected on site A, shape (len(z),), (5, len(z))."""
        import concurrent.futures as cf

        from threadpoolctl import threadpool_limits

        z = np.atleast_1d(np.asarray(z, complex))
        sA, sB = self.sig[s]
        SA = self._sigma(sA, z) - self.edc
        SB = self._sigma(sB, z) - self.edc
        WA, WB = self.WA, self.WB
        tr = np.empty(len(z), complex)
        gA = np.empty((5, len(z)), complex)
        eye = np.eye(self.n)

        def block(i0):
            i1 = min(len(z), i0 + self.chunk)
            zz = z[i0:i1]
            P = np.einsum("ia,za,ja->zij", WA, SA[:, i0:i1].T, WA.conj()) + np.einsum(
                "ib,zb,jb->zij", WB, SB[:, i0:i1].T, WB.conj())
            M = zz[None, :, None, None] * eye - self.H[:, None] - P[None]
            G = np.linalg.inv(M)                                   # (k, z, n, n)
            tr[i0:i1] = np.einsum("k,kzii->z", self.mult, G) / self.nk
            gA[:, i0:i1] = np.einsum("k,ia,kzij,ja->az", self.mult, WA.conj(), G, WA, optimize=True) / self.nk
            return i0

        with threadpool_limits(limits=1), cf.ThreadPoolExecutor(self.workers) as ex:
            list(ex.map(block, range(0, len(z), self.chunk)))
        return tr, gA

    def occupation(self, x, e_low, n_pts=160):
        """(N_phys, n_A per spin) below x: (1/2 pi i) closed-contour integral of Tr G on a circle
        through e_low and x (upper half; the lower half is its complex conjugate)."""
        c, R = 0.5 * (x + e_low), 0.5 * (x - e_low)
        t, wq = np.polynomial.legendre.leggauss(n_pts)
        th = 0.5 * np.pi * (t + 1.0)                       # (0, pi) upper semicircle
        z = c + R * np.exp(1j * th)
        dz = 1j * R * np.exp(1j * th) * 0.5 * np.pi * wq
        N, nA = 0.0, []
        for s in (0, 1):
            tr, gA = self.traces(z, s)
            # counter-clockwise circle; lower half = -conj(upper half) since f(z*) = f(z)*:
            # (1/2 pi i) * 2i Im(I_upper) = Im(I_upper) / pi
            Ns = float(np.imag((tr * dz).sum()) / np.pi)
            nAs = float(np.imag((gA.sum(0) * dz).sum()) / np.pi)
            N += Ns
            nA.append(nAs)
        return N, nA

    def dos(self, om, eta):
        return sum(-self.traces(om + 1j * eta, s)[0].imag / np.pi for s in (0, 1))


def _hybridization_contour(lat, s, eps, sig, z):
    z = np.atleast_1d(np.asarray(z, complex))
    _, gA = lat.traces(z, s)
    S = lat._sigma(sig, z)
    return z[None, :] - eps[:, None] - S - 1.0 / gA


def afm_multibath_dmft_loop(Hl, WA, WB, n_electrons, U, J, mu0, n_d0, *, nb, init, maxit=30, mix=0.4, tol=2e-3,
                            h_seed=0.5, seed_its=3, window=(-10.0, 0.0), log=print):
    """AFM-II ED-DMFT (as afm_dmft.afm_dmft_loop) with nb bath levels per orbital and spin.
    init: dict(eb, Vb, cb) of a single-bath solution (5,) or (5, 2); the first bath splits each
    pole into nb equal-weight poles spread over +-1 eV, then the lattice projection takes over."""
    from atomx.embedding.afm_dmft import _spin_sigma
    from atomx.embedding.dmft import edc_fll, slater_from_UJ

    slater = slater_from_UJ(U, J)
    table = interaction_table(coulomb_cubic(slater))
    Hloc = np.real(np.diag(np.einsum("ia,kij,jb->ab", WA.conj(), Hl, WA) / len(Hl)))

    def sp2(x):
        x = np.asarray(x, float)
        return np.stack([x, x], -1) if x.shape[-1] != 2 or x.ndim == 1 else x

    eb1, Vb1, cb = sp2(init["eb"]), sp2(init["Vb"]), sp2(init["cb"])
    spread = np.linspace(-1.0, 1.0, nb) if nb > 1 else np.zeros(1)
    eb = eb1[None] + spread[:, None, None]
    Vb = np.repeat(Vb1[None] / math.sqrt(nb), nb, 0)
    mu, n_d, hist = mu0, n_d0, []
    sol = None
    for it in range(maxit):
        edc = edc_fll(n_d, U, J)
        eps = Hloc - edc
        h = h_seed if it < seed_its else 0.0
        eps_s = np.stack([eps - h, eps + h], 1) + cb
        t0 = time.perf_counter()
        sol = solve_multibath(eps_s, eb, Vb, slater, mu, table=table)
        t1 = time.perf_counter()
        # lattice on complex frequencies (ContourLattice): cost independent of the pole count
        lat = ContourLattice(Hl, WA, WB, sol, edc)
        e_low = min(float(np.linalg.eigvalsh(Hl).min()), min(float(v[0].min()) for v in sol.sigma_poles_s.values()
                                                                if len(v[0]))) - 5.0
        om = np.arange(mu0 - 12.0, mu0 + 8.0, 0.02)
        dos = lat.dos(om, 0.05)
        filled = dos > 0.01 * dos.max()
        gaps = []                                           # empty intervals of the DOS
        i = 0
        while i < len(om):
            if not filled[i]:
                j = i
                while j < len(om) and not filled[j]:
                    j += 1
                if i > 0 and j < len(om):
                    gaps.append((om[i], om[j - 1]))
                i = j
            else:
                i += 1
        mu_new, gap, nds = None, 0.0, None
        for lo_g, hi_g in sorted(gaps, key=lambda g: g[0] - g[1]):          # widest first
            N, nA = lat.occupation(0.5 * (lo_g + hi_g), e_low)
            if abs(N - n_electrons) < 0.05:
                mu_new, gap, nds = 0.5 * (lo_g + hi_g), hi_g - lo_g, nA
                break
        if mu_new is None:                                  # metallic: bisection on the contour count
            lo, hi = mu0 - 3.0, mu0 + 3.0
            for _ in range(30):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if lat.occupation(mid, e_low)[0] < n_electrons else (lo, mid)
            mu_new = 0.5 * (lo + hi)
            nds = lat.occupation(mu_new, e_low)[1]
        n_d_new, mom_latt = nds[0] + nds[1], nds[0] - nds[1]
        cbm, vbm = gap, 0.0
        t2 = time.perf_counter()
        eb_new, Vb_new, cb_new = np.zeros((nb, 5, 2)), np.zeros((nb, 5, 2)), np.zeros((5, 2))
        for s in (0, 1):
            sig = _spin_sigma(sol, s)
            e_s, v_s, c_s = project_bath_multi(
                lambda zz, s=s, sig=sig, eps=eps, lat=lat: _hybridization_contour(lat, s, eps, sig, zz), mu0, nb, window)
            eb_new[:, :, s], Vb_new[:, :, s], cb_new[:, s] = e_s, v_s, c_s
        eb_new, Vb_new = _symm(eb_new), _symm(Vb_new)
        cb_new = _symm(cb_new[None])[0]
        d_bath = float(np.abs(eb_new - eb).max() + np.abs(Vb_new - Vb).max() + np.abs(cb_new - cb).max())
        hist.append(dict(it=it, mu=mu_new, gap=max(cbm - vbm, 0.0), n_d=n_d_new, m_latt=mom_latt, m_imp=sol.moment,
                         N0=sol.N0, h=h, conf=sol.weights, d_bath=d_bath, cancel_err=sol.cancel_err))
        log(f"  it {it:2d}: h={h:.2f} N0={sol.N0} mu={mu_new:8.4f} gap={max(cbm - vbm, 0):.3f} n_d={n_d_new:.3f} "
            f"m(latt)={mom_latt:+.3f} m(imp)={sol.moment:+.3f} dbath={d_bath:.4f} cancel={sol.cancel_err:.1e} "
            f"naux={sum(len(v[0]) for v in sol.sigma_poles_s.values())} t(solve/lattice/proj)="
            f"{t1 - t0:.0f}/{t2 - t1:.0f}/{time.perf_counter() - t2:.0f}s")
        eb = (1 - mix) * eb + mix * eb_new
        Vb = (1 - mix) * Vb + mix * Vb_new
        cb = (1 - mix) * cb + mix * cb_new
        n_d = (1 - mix) * n_d + mix * n_d_new
        mu = mu_new
        if it >= seed_its + 2 and d_bath < tol:
            break
    return dict(mu=mu, n_d=n_d, sol=sol, edc=edc_fll(n_d, U, J), history=hist, Hloc=Hloc, eb=eb, Vb=Vb, cb=cb, nb=nb)
