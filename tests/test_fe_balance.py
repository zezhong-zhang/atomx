"""Independent fixed-M counts and Fe XVII K-hole correlation gates."""

import json
from collections import Counter

import numpy as np
import pytest

from atomx.config.csf import count_j_resolved_csfs
from docs.spectra_atlas import fe_balance as k


def archive():
    return json.loads((k.sd.HERE / "fe_balance.json").read_bytes())


def test_all_electron_sd_complete():
    # Count all fixed-M determinants from the full J decomposition, without
    # enumerating the CSF coupling trees used to construct the Hamiltonian.
    all_sd = k.sd.generate_sd_excitations(k.sd.ref.configs(4)[0], k.VIRTUAL, [], 2)
    counts = Counter()
    for cfg in all_sd:
        shells = k.sd.parse_nr_shells(cfg)
        occupied = sum(q for n, _, q in shells if n == 1)
        parity = (-1) ** sum(l * q for _, l, q in shells)
        for j, n in count_j_resolved_csfs(cfg).items():
            counts[occupied, parity, j] += n
    base = [k.sd.csf_signature(c).key for c in k.sd.space("d4")]
    previous = []
    for name, min_k in (("d4", 2), ("kl", 1), ("kk", 0)):
        total, lo, hi, cap = k.SPACE[name]
        assert total == sum(n for (m, _, _), n in counts.items() if m >= min_k)
        magnetic = []
        for J, P, expected in ((0, 1, lo), (2, -1, hi)):
            assert expected == sum(counts[m, P, J] for m in range(min_k, 3))
            magnetic.append(
                sum(
                    n
                    for (m, p, j), n in counts.items()
                    if m >= min_k and p == P and j >= J
                )
            )
        assert cap == max(magnetic)
        current = k.space(name)
        assert all(c.n_electrons == 10 for c in current)
        keys = [k.sd.csf_signature(c).key for c in current]
        assert len(set(keys)) == len(keys)
        # The generator interleaves K–K before K–L pairs. Filtering its new
        # hole count must recover every previous coupling tree in order.
        assert previous == [
            key
            for key, c in zip(keys, current, strict=True)
            if sum(s.occupation for s in c.subshells if s.n == 1) > min_k
        ]
        assert keys[: len(base)] == base
        previous = keys


def test_fac_control_and_gauge_switches():
    d4 = k.deck("d4")
    assert k.deck("dc").replace("SetBreit(0,0)\n", "") == k.deck("dcb")
    assert "Closed(" not in d4
    assert k.deck("nomass").replace("SetMS(0,0)\n", "") == d4
    assert k.deck("dcb").replace("SetSE(0)\nSetVP(0)\n", "") == k.deck("nomass")
    assert "'1s1 2*8 4*1'" in k.deck("kl")
    assert "'2*8 3*1 4*1'" not in k.deck("kl")
    assert "'2*8 3*1 4*1'" in k.deck("kk")


def test_balance_and_hamiltonian_controls():
    a = archive()
    r = k.summary(a)
    assert r == a["report"]
    assert r["kk"]["mae"] == pytest.approx(0.8256858986)
    assert r["fackk"]["mae"] == pytest.approx(0.5177765)
    assert r["kk"]["ratio"] == pytest.approx(3.767944545)
    assert r["kk"]["velocity_ratio"] == pytest.approx(3.766836866)
    for prefix in ("", "fac"):
        control = r[prefix + "d4"]
        observed = r[prefix + "kk"]
        np.testing.assert_allclose(
            np.subtract(observed["upper_shift"], observed["ground_shift"]),
            np.subtract(observed["signed"], control["signed"]),
            atol=1e-12,
            rtol=0,
        )
        shift = np.array(observed["shift"])
        assert np.all(shift[[0, 1, 2, 3, 6, 7]] > 0)
        assert np.all(shift[4:6] < 0)
        assert np.max(abs(shift)) < 0.02
    # Verify the code-gap decomposition against raw photon shifts in each model.
    gap = r["gap"]
    np.testing.assert_allclose(
        gap["dc"], np.subtract(r["dc"]["signed"], r["facdc"]["signed"])
    )
    np.testing.assert_allclose(gap["breit"], np.subtract(gap["dcb"], gap["dc"]))
    assert min(gap["dc"]) > 0.5
    assert max(abs(np.asarray(gap["breit"]))) < 0.016
    np.testing.assert_allclose(
        gap["dcb"], np.subtract(r["dcb"]["signed"], r["facdcb"]["signed"])
    )
    np.testing.assert_allclose(gap["minus_fac_mass"], r["facnomass"]["shift"])
    np.testing.assert_allclose(
        gap["model_qed"],
        -np.array(r["dcb"]["shift"])
        + r["facdcb"]["shift"]
        - np.array(r["facnomass"]["shift"]),
    )
    # A common origin shift would cancel from each doublet splitting.
    np.testing.assert_allclose(
        np.subtract(gap["total"][1::2], gap["total"][::2]),
        np.subtract(r["d4"]["splittings"], r["facd4"]["splittings"]),
    )


def test_reject_ambiguous_inputs():
    a = archive()
    a["runs"]["kl"]["radial"] = "different"
    with pytest.raises(ValueError, match="snapshot"):
        k.summary(a)
    a = archive()
    a["fac"]["kk"]["lev"]["rows"][1] = a["fac"]["kk"]["lev"]["rows"][1].replace(
        "1*2.", "1*1."
    )
    with pytest.raises(ValueError, match="FAC state"):
        k.summary(a)
    a = archive()
    a["fac"]["dcb"]["deck"] = a["fac"]["d4"]["deck"]
    with pytest.raises(ValueError, match="FAC identity"):
        k.summary(a)
    a = archive()
    a["runs"]["d4"]["lines"][0]["velocity"][1][1] *= -1
    with pytest.raises(AssertionError):
        k.summary(a)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Full K+L n<=4 SD still misses FAC-MBPT positions and measured 3C/3D.",
)
def test_all_electron_joint_goal():
    a = archive()
    r = k.summary(a)["kk"]
    assert (
        r["mae"] < k.sd.ref.deviations(k.sd.ref.MBPT)["mae"]
        and abs(r["ratio"] - a["source"]["strength_ratio"]) < 0.04
    )
