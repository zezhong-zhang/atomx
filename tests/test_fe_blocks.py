"""Directed radial rows and signed off-diagonal CI before diagonalization."""

import json

import numpy as np
import pytest

from atomx.angular import csf_hamiltonian as angular
from atomx.physics.csf import paired_angular as pairs
from docs.spectra_atlas import fe_blocks, fe_double


def _blocks():
    csfs = fe_double.space("p3")
    # Noncanonical order, including the same (J,parity) twice.
    return [
        [
            angular.csf_signature(s)
            for s in reversed(csfs)
            if (s.total_J2, s.parity) == (j, p)
        ]
        for j, p in ((2, -1), (0, 1), (2, -1))
    ]


def test_signed_angular_map(monkeypatch):
    rng = np.random.default_rng(5512)
    blocks = _blocks()
    seen = {}

    def evaluate(key):
        if key not in seen:
            seen[key] = rng.normal()
        return seen[key]

    def run(dc, breit):
        return list(
            pairs.block_matrices(
                blocks, dc, max_determinants=500, breit_evaluator=breit
            )
        )

    for operator in (None, evaluate):
        want = [
            angular.exact_block_matrix(s, evaluate, breit_evaluator=operator)
            for s in blocks
        ]
        assert np.max(np.abs(np.triu(want[0], 1))) > 0.1
        # Do not permit an accidental pass by falling back for every block.
        with monkeypatch.context() as ctx:
            ctx.setattr(
                angular,
                "exact_block_matrix",
                lambda *a, **kw: pytest.fail("not factored"),
            )
            got = run(evaluate, operator)
            for x, y in zip(got, want, strict=True):
                np.testing.assert_allclose(x, y, atol=1e-12, rtol=0)
    assert {k[0] for k in seen} == set("hrgt")

    def negative(key):
        return -evaluate(key)

    for x, y in zip(run(negative, negative), want, strict=True):
        np.testing.assert_allclose(x, -y, atol=1e-12, rtol=0)
    with pytest.raises(ValueError, match="real static"):
        run(lambda _: 1j, None)
    with pytest.raises(angular.ExactCISpaceError):
        list(
            pairs.block_matrices(
                blocks, evaluate, max_determinants=4, breit_evaluator=None
            )
        )
    monkeypatch.setattr(pairs, "_MAX_REMOVALS", 1)
    for x, y in zip(run(evaluate, evaluate), want, strict=True):
        np.testing.assert_array_equal(x, y)


def test_large_masks_and_overlapping_sectors():
    labels = tuple((n, -1, m) for n in range(1, 36) for m in (-1, 1))
    dets = tuple(
        (1 << i) | (1 << j) | (1 << 69) for i in (0, 64, 66) for j in (1, 63, 67)
    )
    plan = pairs._plan((dets, dets[::-1]), labels)
    links, dc, breit = plan
    assert dc[1].shape[0] < sum(len(x[0]) for x in links)
    rng = np.random.default_rng(14)
    raw = dict(
        zip(dc[0] + breit[0], rng.normal(size=len(dc[0]) + len(breit[0])), strict=True)
    )
    vals = pairs._apply(dc, raw.__getitem__) + pairs._apply(breit, raw.__getitem__)
    for (r, c, s, idx), sector in zip(links, (dets, dets[::-1]), strict=True):
        actual = np.zeros((len(dets), len(dets)))
        np.add.at(actual, (r, c), s * vals[idx])
        for i, a in enumerate(sector):
            for j, b in enumerate(sector):
                want = sum(
                    raw[k] * x
                    for fn in (None, pairs.breit_terms)
                    for k, x in angular._pair_terms(a, b, labels, fn)
                )
                assert actual[i, j] == pytest.approx(want, abs=1e-13, rel=0)


def test_identity_and_timing():
    d = json.loads(fe_blocks.FILE.with_suffix(".json").read_bytes())
    assert fe_blocks.summary(d) == d["report"]
    d["sd"]["runs"][2]["load"].append(16)
    assert not fe_blocks.series(d["sd"])["controlled"]
    d["sources"]["pair"][fe_blocks.PAIR] = "foreign"
    with pytest.raises(ValueError, match="source"):
        fe_blocks.series(d)
