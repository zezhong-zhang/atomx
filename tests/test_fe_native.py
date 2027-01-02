"""FAC native 0+ and 1- blocks, from packed elements through absolute spectra."""

import os
from pathlib import Path

import numpy as np
import pytest

from docs.spectra_atlas import fe_balance
from docs.spectra_strategy import fe_native as fac


def test_cache_control_changes_only_after_optimization():
    base = fac.deck()
    off = fac.deck(disable_yk=True)
    assert base.startswith(fe_balance.deck("dc"))
    assert off.replace("LimitArray(0,0)\n", "") == base
    assert (
        off.index("OptimizeRadial(")
        < off.index("LimitArray(")
        < off.index("Structure(")
    )
    assert base.count("WaveFuncTable(") == 16
    assert (
        len({h for s in fac.SNAPSHOTS.values() for h in (s.values, s.values_post)}) == 4
    )


def test_packed_upper_triangle_retains_signs_and_csf_order():
    packed = np.array([1, -2, 3, 4, -5, 6], dtype="<f8")
    rows = np.arange(3 * 46, dtype="<i4").reshape(3, 46)
    raw = packed.tobytes() + rows.tobytes()
    h, ids, shells = fac._unpack(raw, 3)
    np.testing.assert_array_equal(h, [[1, -2, 4], [-2, 3, -5], [4, -5, 6]])
    np.testing.assert_array_equal(ids, rows[:, :4])
    np.testing.assert_array_equal(shells[:, 5, :], rows[:, -7:])
    with pytest.raises(ValueError, match="block length"):
        fac._unpack(raw[:-1], 3)


def test_csf_quantum_numbers():
    ids = np.array([[0, 1, 0, 0]])
    row = np.array(
        [
            [
                [3, -3, 1, 5, 2, 1, 0],
                [2, -2, 3, 3, 3, 1, 0],
                [2, 1, 2, 0, 0, 0, 0],
                [2, -1, 2, 0, 0, 0, 0],
                [1, -1, 2, 0, 0, 0, 0],
                [0] * 7,
            ]
        ]
    )
    fac._check_basis(ids, row, 1)
    with pytest.raises(ValueError, match="basis order"):
        fac._check_basis(ids + 1, row, 1)
    with pytest.raises(ValueError, match="symmetry"):
        fac._check_basis(ids, row, 0)
    with pytest.raises(ValueError, match="duplicate"):
        fac._check_basis(np.vstack([ids, ids + 1]), np.repeat(row, 2, axis=0), 1)
    for col, new, reason in (
        (2, 2, "occupation"),
        (4, 1, "coupling"),
        (5, 0, "coupling"),
    ):
        bad = row.copy()
        bad[0, 0, col] = new
        with pytest.raises(ValueError, match=reason):
            fac._check_basis(ids, bad, 1)


def test_absolute_all_root_gate():
    h = np.array([[-4.0, -1.0], [-1.0, -4.0]])
    roots = np.array([-5.0, -3.0])
    assert fac._root_error(h, roots) < fac.ROOT_ATOL_HA
    with pytest.raises(ValueError, match="spectrum"):
        fac._root_error(h, roots + 1e-7)
    for bad in (roots[:1], roots[::-1], np.array([-5.0, np.nan])):
        with pytest.raises(ValueError, match="root list"):
            fac._root_error(h, bad)
    h[1, 0] *= -1
    with pytest.raises(ValueError, match="matrix"):
        fac._root_error(h, roots)


@pytest.mark.slow
@pytest.mark.parametrize("disable_yk", [False, True])
def test_local_fac_native(tmp_path, disable_yk):
    build = os.environ.get("ATOMX_FAC_ROOT")
    if not build:
        pytest.skip("set ATOMX_FAC_ROOT to the pinned FAC build to run native CI")
    out = tmp_path / "native"
    report = fac.export(Path(build), out, disable_yk=disable_yk, check_reset=True)
    assert max(report["max_absolute_errors_Ha"]) <= fac.ROOT_ATOL_HA
    path = out / "ci.npz"
    data = fac.load(path, disable_yk=disable_yk)
    assert (len(data["roots0"]), len(data["roots1"])) == (238, 554)
    with pytest.raises(ValueError, match="identity"):
        fac.load(path, disable_yk=not disable_yk)
    # A simultaneous row/column sign change preserves all roots but invalidates
    # reuse of another calculation's signed matrix or transition operators.
    data["H1"][0, :] *= -1
    data["H1"][:, 0] *= -1
    with pytest.raises(ValueError, match="identity"):
        fac._validate(data, disable_yk)
