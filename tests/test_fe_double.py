"""Fe XVII CI doubles and signed optical projections on a fixed spectral set."""

import json

import numpy as np
import pytest

from atomx.angular.one_body_tensor import one_body_tensor_matrix
from atomx.config.csf import count_j_resolved_csfs
from docs.spectra_atlas import fe_double as d


def archive():
    return json.loads((d.HERE / "fe_double.json").read_bytes())


def test_full_l_shell_dimensions():
    base = d.ref.configs(4)[0]
    all_sd = d.generate_sd_excitations(
        base, ["3s", "3p", "3d", "4s", "4p", "4d", "4f"], ["1s"], 2
    )
    blocks = [
        (
            count_j_resolved_csfs(cfg),
            (-1) ** sum(l * q for _, l, q in d.parse_nr_shells(cfg)),
        )
        for cfg in all_sd
    ]
    assert sum(sum(counts.values()) for counts, _ in blocks) == d.FAC_NLEV["d4"] == 5627
    for idx, (j, parity, magnetic) in enumerate(((0, 1, 2815), (2, -1, 2599)), 1):
        relevant = [counts for counts, p in blocks if parity == p]
        assert sum(row.get(j, 0) for row in relevant) == d.DIMS["d4"][idx]
        assert sum(n for row in relevant for k, n in row.items() if k >= j) == magnetic
    csfs = d.space("d4")
    assert len({d.csf_signature(c).key for c in csfs}) == 860
    assert all(c.n_electrons == 10 for c in csfs)


def test_correlated_operator_against_independent_magnetic_action():
    csfs = d.space("p3")
    bra, ket = (
        [d.csf_signature(c) for c in csfs if (c.total_J2, c.parity) == s]
        for s in ((2, -1), (0, 1))
    )
    t = d.operator(bra, ket)
    rng = np.random.default_rng(531)
    v = rng.normal(size=len(t[0]))
    upper, lower = rng.normal(size=(len(bra), 4)), rng.normal(size=len(ket))
    projected = d.project(t, upper, lower, 14, 7) @ v
    exact = one_body_tensor_matrix(bra, ket, 1, dict(zip(t[0], v, strict=True)))
    for a, r in enumerate((slice(None, 14), slice(14, None))):
        for b, c in enumerate((slice(None, 7), slice(7, None))):
            expected = upper[r].T @ exact[r, c] @ lower[c]
            np.testing.assert_allclose(
                projected[:, a, b], expected, rtol=1e-12, atol=1e-12
            )
    assert np.all(np.linalg.norm(projected, axis=0) > 0)
    with pytest.raises(ValueError, match="real"):
        d.project(t, upper * 1j, lower, 14, 7)


def test_joint_response_and_surviving_failures():
    a = archive()
    r = d.summary(a)
    assert r == a["report"]
    assert (
        r["s"]["mae"]
        > r["p3"]["mae"]
        > r["d3"]["mae"]
        > r["d34"]["mae"]
        > r["d4"]["mae"]
    )
    assert r["d4"]["mae6"] > r["d34"]["mae6"]
    assert r["d4"]["mae"] == pytest.approx(0.82571908563)
    assert r["d4"]["ratio"] == pytest.approx(3.76844789675)
    assert r["facd4"]["mae"] == pytest.approx(0.522195125)
    y = r["d4"]
    np.testing.assert_allclose(
        np.array(y["upper_shift"]) - y["ground_shift"],
        np.array(y["signed"]) - r["s"]["signed"],
        atol=1e-12,
    )
    assert 0.97 < y["f_over_projected"][3] < 0.99
    assert y["ratio"] / y["bare_ratio"] == pytest.approx(
        y["f_over_projected"][3] / y["f_over_projected"][2]
    )
    assert y["ratio"] > y["velocity_ratio"] > a["source"]["strength_ratio"]
    assert all(x > 0 for x in y["signed"])


def test_reject_changed_identity():
    a = archive()
    a["fac"]["d4"]["tr"]["header"] = a["fac"]["d4"]["tr"]["header"].replace(
        "MODE\t= 0", "MODE\t= 1"
    )
    with pytest.raises(ValueError, match="FAC table"):
        d.summary(a)
    a = archive()
    a["runs"]["d3"]["radial"] = "changed"
    with pytest.raises(ValueError, match="snapshot"):
        d.summary(a)
    a = archive()
    a["runs"]["d4"]["lines"][0]["weights"]["doubles"] = 0.5
    with pytest.raises(ValueError, match="projection"):
        d.summary(a)
    a = archive()
    a["runs"]["s"]["lines"][2]["length"][0][0] *= -1
    with pytest.raises(AssertionError):
        d.summary(a)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="L-shell SD misses both published FAC-MBPT MAE and the measured 3C/3D ratio.",
)
def test_joint_sota():
    a = archive()
    q = d.summary(a)["d4"]
    assert (
        q["mae"] < d.ref.deviations(d.ref.MBPT)["mae"]
        and abs(q["ratio"] - a["source"]["strength_ratio"]) < 0.04
    )
