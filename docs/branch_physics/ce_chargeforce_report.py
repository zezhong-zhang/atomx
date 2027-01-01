"""Join two completed single-site jobs with explicit physical provenance."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from docs.branch_physics import ce_chargeforce_host as host
from docs.branch_physics import ce_chargeforce_optics as optics

base = optics.base
ROOT = optics.ce_outer.ROOT


def combine(directory, method):
    if method not in ("GFN1-xTB", "GFN2-xTB"):
        raise ValueError("method not registered")
    original = optics.read(optics.HERE / "ce_strain.json")
    result = {}
    expected = optics.source()["sha256"]
    for name in ("efg", "free"):
        row = optics.read(directory / f"{name}-opt.json")
        cell = optics.read(directory / f"{name}.json")
        y = optics.read(directory / f"{name}-host.json")
        target = original["scores"][name]
        obs = np.array(target["observed_cm1"])
        expected_shift = np.subtract(row["bands"]["bands_cm1"][:2], obs)
        expected_probe = host.difference(cell, y)
        if not (
            row["source"]["sha256"] == expected
            and row["cell"] == cell
            and cell["key"] == name
            and cell["method"] == method
            and y["comparison"] == expected_probe
            and row["geometry"] == optics.embedding(cell).info
            and row["sample"] == target["sample"]
            and row["scan_id"] == original["scans"][row["sample"]]
            and row["match"]["observed_cm1"] == target["observed_cm1"]
            and row["match"]["error_cm1"] == expected_shift.tolist()
            and row["match"]["relative"] == (expected_shift / obs).tolist()
            and row["match"]["spacing_error_cm1"]
            == float(np.subtract(*expected_shift[::-1]))
            and row["peak_KiB"] < 9 * 2**20
        ):
            raise ValueError("changed force, model or experimental assignment")
        row["host"] = y
        for f in (host.__file__, __file__):
            p = Path(f).resolve()
            row["source"]["sha256"][str(p.relative_to(ROOT))] = base.sha(p)
        result[name] = row
    a, b = result.values()
    if not (
        a["scan_id"] != b["scan_id"]
        and all(
            a[k] == b[k]
            for k in ("database_sha256", "radial_sha", "ion_reference", "source")
        )
        and all(
            a["ground"][k]["basis_sha256"] == b["ground"][k]["basis_sha256"]
            for k in ("host", "ghost", "gas")
        )
        and all(
            a["cell"]["source"][k] == b["cell"]["source"][k]
            for k in ("tblite_sha256", "openblas_sha256", "versions", "threads")
        )
    ):
        raise ValueError("unpaired electronic or optical inputs")
    return result


if __name__ == "__main__":
    directory, method, path = sys.argv[1:]
    base.dump(Path(path), combine(Path(directory), method))
