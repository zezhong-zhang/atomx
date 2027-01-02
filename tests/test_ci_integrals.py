"""Signed external Dirac-Coulomb tables on real angular bases."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

from atomx.angular.csf_hamiltonian import CSFSignature, csf_signature
from atomx.config.csf import enumerate_jj_csfs_many
from atomx.physics.csf.integrals import StaticCIIntegrals
from atomx.physics.csf.radial_symmetry import canonical_static_radial_key

FIXTURE = Path(__file__).parent / "data/fac_ci_operator.json"
A, B, C = (1, -1), (2, -1), (2, 1)
H = ("h", 1, -1, 2)
R = ("r", 1, A, C, C, B)


@pytest.mark.parametrize("index", range(4))
def test_complete_external_spectra(index):
    case = json.loads(FIXTURE.read_bytes())["cases"][index]
    rows = {}
    for entry in case["radial"]:
        tag, rank, *labels = entry["key"]
        key = (
            (tag, rank, *(tuple(x) for x in labels))
            if tag == "r"
            else tuple(entry["key"])
        )
        representative, sign = canonical_static_radial_key(key)
        assert sign == 1
        v = entry["value_Ha"]
        assert rows.setdefault(representative, v) == v
    radial = StaticCIIntegrals(
        rows.items(), source=f"FAC {case['sequence']} Z={case['z']}"
    )
    blocks = defaultdict(list)
    for c in enumerate_jj_csfs_many(case["configurations"]):
        blocks[c.total_J2, c.parity].append(csf_signature(c))
    for ref in case["blocks"]:
        a = radial.block(blocks.pop((ref["two_J"], ref["parity"])))
        np.testing.assert_allclose(a, a.T, atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            np.linalg.eigvalsh(a),
            np.linalg.eigvalsh(ref["matrix_Ha"]),
            atol=2e-10,
            rtol=0,
        )
    assert not blocks


def test_entry_contract_and_phases():
    items = [(R, -0.25), (H, 1e-33)]
    a = StaticCIIntegrals(items, source="reference")
    assert a[("r", 1, B, C, A, C)] == -0.25 and a["h", 2, -1, 1] == 1e-33
    assert a.digest == StaticCIIntegrals(reversed(items), source="reference").digest
    assert a.digest != StaticCIIntegrals(items, source="other").digest
    items[0] = (R, 0.25)
    assert a[R] == -0.25
    assert a.digest != StaticCIIntegrals(items, source="reference").digest
    with pytest.raises(ValueError, match="duplicate"):
        StaticCIIntegrals([*items, (("r", 1, C, B, C, A), 0.25)], source="duplicate")
    with pytest.raises(ValueError, match="identity"):
        StaticCIIntegrals(items, source=" ")


def test_offdiagonal_block_and_missing_data():
    sig = [CSFSignature(((i, -1, 1),), 1) for i in (1, 2)]
    table = [(("h", 1, -1, 1), -2.0), (("h", 2, -1, 2), -0.5)]
    h = StaticCIIntegrals(table + [(H, -0.4)], source="one")
    np.testing.assert_allclose(
        h.block(sig), [[-2.0, -0.4], [-0.4, -0.5]], rtol=0, atol=1e-14
    )
    with pytest.raises(KeyError):
        StaticCIIntegrals(table, source="incomplete").block(sig)
    for bad in ([], sig + sig, [*sig, CSFSignature(((2, 1, 1),), 1)]):
        with pytest.raises(ValueError, match="distinct"):
            h.block(bad)
    with pytest.raises(ValueError, match="budget"):
        h.block(sig, max_determinants=0)


@pytest.mark.parametrize(
    ("k", "v"),
    [
        (("r", 1, A, B, C, C), 0),
        (("h", 1, 0, 2), 1),
        (("h", 1, 1, 1), 0.2),
        (("h", 1.4, -1, 1), 1),
        (("g", 1, A, C, C, B), 0.1),
        (H, 1j),
        (H, np.nan),
        (H, np.inf),
        (H, True),
    ],
)
def test_bad_entries_rejected(k, v):
    with pytest.raises(ValueError):
        StaticCIIntegrals([(k, v)], source="bad")
