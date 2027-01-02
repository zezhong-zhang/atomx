import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

from atomx.config.ion_catalog import SEED_SHA256, IonSeed
from atomx.config.ionic import reference_candidates


def test_all_ions_lossless_expansion():
    info = json.loads(
        (
            Path(__file__).parents[1] / "docs/spectra_strategy/ion_summary.json"
        ).read_bytes()
    )
    assert info["csv_sha256"] == SEED_SHA256
    rows = []
    for z in range(1, 119):
        for q in range(z):
            seed = IonSeed(z, q)
            rows.append([z, q, seed.status, seed.selected, seed.alternative])
            candidates = seed.candidates(accept_unlisted=True)
            assert len(candidates.configurations) == 1 + bool(seed.alternative)
            assert candidates.configurations[0] == seed.selected
            assert candidates.electrons == z - q
    assert len(rows) == 7021
    assert Counter(r[2] for r in rows) == info["statuses"]
    assert sum(bool(r[-1]) for r in rows) == 713
    assert (
        hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()
        == info["grid_sha256"]
    )


@pytest.mark.parametrize("z,q", [(58, 3), (50, 13), (10, 0), (26, 16)])
def test_solve_space(z, q):
    seed = IonSeed(z, q)
    assert seed.status == "shell_agreement"
    space = seed.candidates(include_reference=True)
    assert space.configurations == reference_candidates(z, q).configurations
    assert SEED_SHA256 in space.source
    assert "p0-v1" in space.source


def test_explicit_policy():
    for z, q in ((109, 6), (110, 7)):
        seed = IonSeed(z, q)
        assert seed.status == "source_conflict"
        assert seed.selected.endswith("6d2 7s1") and seed.alternative.endswith("6d3")
        assert len(seed.candidates().configurations) == 2
    for q in (0, 117):
        missing = IonSeed(118, q)
        with pytest.raises(ValueError, match="unlisted"):
            missing.candidates()
        with pytest.raises(TypeError):
            missing.candidates(accept_unlisted="False")
    with pytest.raises(ValueError, match="no reference"):
        IonSeed(1, 0).candidates(include_reference=True)
    for z, q in [(0, 0), (119, 1), (1, 1), (2, -1), (3, True), (3.0, 2)]:
        with pytest.raises((TypeError, ValueError)):
            IonSeed(z, q)
