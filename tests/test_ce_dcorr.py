"""Signed pole, metric and experimental gates for the CeO16 correlation test."""

import json
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from docs.branch_physics import ce_dcorr as d


def archive():
    return json.loads((d.HERE / "ce_dcorr.json").read_bytes())


def spin_star(eri, one, pair):
    """Fixed external alpha, unordered spin-orbital pairs. No spatial recoupling."""
    factors = []
    poles = []
    for i, spin in product(range(len(one)), (0, 1)):
        for a, b in product(range(2 * len(pair)), repeat=2):
            if b <= a:
                continue
            j, sa = divmod(a, 2)
            k, sb = divmod(b, 2)
            direct = eri[:, j, i, k] * (sa == 0 and sb == spin)
            crossed = eri[:, k, i, j] * (sb == 0 and sa == spin)
            factors.append(direct - crossed)
            poles.append(pair[j] + pair[k] - one[i])
    return np.column_stack(factors), np.array(poles)


def test_signed_response_against_pyscf_spin_orbitals():
    pyscf = pytest.importorskip("pyscf")
    mol = pyscf.gto.M(
        atom="O 0 0 0; H 0 .23 .91; H .78 -.2 -.4", basis="sto3g", verbose=0
    )
    mf = pyscf.scf.RHF(mol).density_fit().run()
    assert mf.converged
    o, v = mf.mo_coeff[:, mf.mo_occ > 0], mf.mo_coeff[:, mf.mo_occ == 0]
    eo, ev = mf.mo_energy[mf.mo_occ > 0], mf.mo_energy[mf.mo_occ == 0]
    b = pyscf.lib.unpack_tril(np.vstack(list(mf.with_df.loop())))
    roots = ev[None]
    h = np.diag(ev)
    matrices = []
    tails = []
    factors = []
    poles = []
    for u, w, one, pair in [(o, v, eo, ev), (v, o, ev, eo)]:
        eri = mf.with_df.ao2mo((v, w, u, w), compact=False).reshape(
            len(ev), len(pair), len(one), len(pair)
        )
        g, p = spin_star(eri, one, pair)
        t = g / (ev[:, None] - p)
        s, q = d._spectral(u.T @ b @ w, v.T @ b @ w, one, pair, roots, 2)
        np.testing.assert_allclose(s[0], (t @ g.T + g @ t.T) / 2, atol=1e-13, rtol=0)
        np.testing.assert_allclose(q[0], t @ t.T, atol=1e-13, rtol=0)
        assert np.max(abs(s[0] - np.diag(np.diag(s[0])))) > 1e-7
        factors.append(g)
        poles.append(p)
        matrices.append(s[0])
        tails.append(q[0])
    g = np.column_stack(factors)
    p = np.concatenate(poles)
    star = np.block([[h, g], [g.T, np.diag(p)]])
    frame = np.vstack([np.eye(len(h)), (g / (ev[:, None] - p)).T])
    heff, z = d.folded(h, sum(matrices), sum(tails))
    y = frame @ z
    np.testing.assert_allclose(y.T @ y, np.eye(len(h)), rtol=0, atol=1e-13)
    np.testing.assert_allclose(y.T @ star @ y, heff, rtol=0, atol=1e-13)


def test_common_energy_zero_and_guards():
    rng = np.random.default_rng(67)
    parts, legs = rng.normal(size=(6, 2, 4)), rng.normal(size=(6, 3, 4))
    one, pair, roots = (
        np.array([-2.0, -1.0]),
        np.array([1.0, 2.0, 3.0, 5.0]),
        np.array([[0.0, 0.1, 0.4]]),
    )
    s, q = d._spectral(parts, legs, one, pair, roots, 1)
    c = 3.75
    x, y = d._spectral(parts, legs, one + c, pair + c, roots + c, 2)
    np.testing.assert_allclose(s, x, rtol=0, atol=1e-11)
    np.testing.assert_allclose(q, y, rtol=0, atol=1e-11)
    h = np.diag(roots[0])
    a, z = d.folded(h, s[0], q[0])
    b, u = d.folded(h + c * np.eye(3), x[0], y[0])
    np.testing.assert_allclose(b - a, c * np.eye(3), rtol=0, atol=1e-12)
    np.testing.assert_allclose(z, u, rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="pole"):
        d._spectral(parts, legs, one, pair, roots + 3, 1)
    with pytest.raises(ArithmeticError):
        d.folded(h, s[0], -q[0])


def test_matched_frames_and_signed_centroids():
    z = archive()
    assert d._digest(Path(d.__file__)) == z["sha256"]
    assert set(z["samples"]) == set(d.KEYS)
    for key, sample in z["samples"].items():
        assert sample["engine"] == d._engine()
        for k, v in sample["source"]["sha256"].items():
            assert d._digest(d.HERE.parents[1] / k) == v
        path = d.HERE / f"ce_joint_light_{key}.json"
        ref = json.loads(path.read_bytes())
        assert sample["reference_sha256"] == d._digest(path)
        assert sample["observed_cm1"] == ref["experiment"]["observed_cm1"]
        assert sample["ground"]["free"]["retained_gradient_Ha"] < 1e-10
        assert (
            sample["peak_bytes"] < d.LIMIT
            and sample["response_limits"]["peak_bytes"] < d.LIMIT
        )
        for name, no in [("ghost", 13), ("host", 93)]:
            t = sample["endpoints"][name]
            assert t["counts"] == [no * (541 - no) ** 2, no**2 * (541 - no)]
            for r in t["radial"]:
                assert r["pole_margin_Ha"] > 0.0
                assert np.linalg.eigvalsh(r["tail"]).min() >= -1e-10
                assert np.linalg.eigvalsh(r["pp"]).max() < 1e-10
                assert np.linalg.eigvalsh(r["hh"]).min() > -1e-10


def test_replay_all_ranks():
    pytest.importorskip("pyscf")
    for key, sample in archive()["samples"].items():
        ref = json.loads((d.HERE / f"ce_joint_light_{key}.json").read_bytes())
        replay = d.summarize(sample, np.array(sample["observed_cm1"]), ref)
        for rank, check in replay.items():
            saved = sample["variants"][rank]
            for name in ("static", "electronic", "folded"):
                for k, v in check[name].items():
                    np.testing.assert_allclose(
                        saved[name][k],
                        v,
                        atol=1e-6 if k.endswith("cm1") else 1e-10,
                        rtol=0,
                    )
            l = check["diagonal_cm1"]
            net = np.subtract(l["host_pp"], l["ghost_pp"]) + np.subtract(
                l["host_hh"], l["ghost_hh"]
            )
            np.testing.assert_allclose(
                net, check["electronic"]["diagonal_shift_cm1"], atol=1e-8, rtol=0
            )
            assert all(0 < v <= 1 for v in check["folded"]["host_pole_fraction"])


@pytest.mark.parametrize("case", ["electronic", "folded"])
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Bare electronic correlation over-stabilizes the initial f manifold",
)
def test_unfitted_absolute_positions(case):
    assert all(
        abs(e) <= 0.01
        for row in archive()["samples"].values()
        for e in row["variants"]["3"][case]["relative"]
    )
