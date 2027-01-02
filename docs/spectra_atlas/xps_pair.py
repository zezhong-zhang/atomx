"""Fixed CORE65 XPS samples. Match SCAN by site and score after the solve."""

import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np

from docs.non_xas import scan, xps
from docs.spectra_atlas import lines, xps_scf
from scripts.experimental_sources import non_xas, other

HERE = Path(__file__).resolve().parent
REF = HERE.parent / "non_xas"


def scan14(text):
    """Jana and Herbert Table S2. Keep only derived errors from printed BEs."""
    title = "Table S2: K-shell CEBEs for the CORE65 data set"
    if text.count(title) != 1:
        raise ValueError("missing S2")
    block = text.split(title)[1].split("\f", 1)[0]
    if "def2-TZVP" not in block or "∆SCF STM GSTM Shifted" not in " ".join(
        block.split()
    ):
        raise ValueError("wrong table")
    result = {}
    for m, x, _ in other.iter_xps():
        pattern = rf"^\s*{re.escape(m['material'])}\s+{m['element']}1s\s+([^\n]+)$"
        rows = re.findall(pattern, block, flags=re.MULTILINE)
        if len(rows) != 1:
            raise ValueError("missing or duplicate site")
        values = list(map(float, rows[0].split()))
        if len(values) != 9 or values[0] != x[0] or not np.isfinite(values).all():
            raise ValueError("different experimental line")
        result[m["id"]] = round(values[2] - values[0], 2)
    return result


def validate(d, grid, names, shared):
    if (
        d["grid"] != grid
        or d["shared"] is not shared
        or d["sources"] != xps_scf.sources()
        or d["coordinates"] != xps.core.GEOMETRY_SHA256
        or d["failures"]
        or set(d["molecules"]) != set(names)
        or d["pyscf"] != "2.14.0"
    ):
        raise ValueError("wrong solver or incomplete panel")
    if not (
        np.isfinite([d["wall_s"], d["child_cpu_s"], d["peak_bound_KiB"]]).all()
        and min(d["wall_s"], d["child_cpu_s"], d["peak_bound_KiB"]) > 0
        and d["peak_bound_KiB"] <= 18 * 1024**2
        and len(d["load"]) == len(names) + 1
        and np.all(np.isfinite(d["load"]))
        and min(d["load"]) >= 0
    ):
        raise ValueError("invalid timing or resource record")
    ref = json.loads((REF / "xps.json").read_bytes())["molecules"]
    spins = []
    energies = []
    for name, site in scan.SITES:
        if name not in names:
            continue
        m = d["molecules"][name]
        g = m["initial"]
        n = ref[name]["initial"]["n_electrons"]
        # All parents are neutral. This def2-TZVP expansion gives 46 AOs
        # per C/N/O atom and eight per hydrogen, including polarization.
        atoms = [k[0] for k, indices in xps.SITES[name].items() for _ in indices]
        h_count = n - sum({"C": 6, "N": 7, "O": 8}[a] for a in atoms)
        xps.validate_state(g, n, 46 * len(atoms) + 8 * h_count)
        if m["cas"] != ref[name]["cas"] or set(m["lines"]) != set(xps.SITES[name]):
            raise ValueError("different molecule")
        line = m["lines"][site]
        holes = line["holes"]
        if [h["atom_index"] for h in holes] != xps.SITES[name][site]:
            raise ValueError("wrong ionic identity")
        values = []
        for h in holes:
            xps_scf.check_hole(h, n)
            spins.append(abs(h["s2"] - 0.75))
            value = xps.core.binding(g, h)
            np.testing.assert_allclose(h["binding_eV"], value, rtol=0, atol=1e-9)
            values.append(value)
        if np.ptp(values) > 0.01:
            raise ArithmeticError("equivalent sites disagree")
        np.testing.assert_allclose(
            line["binding_eV"], np.mean(values), rtol=0, atol=1e-9
        )
        energies.append(np.mean(values))
    return np.asarray(energies), np.asarray(spins)


def timing(runs, base):
    anchor = json.loads((REF / "nitrogen.json").read_bytes())["UKS"]
    reference = base["molecules"]["nitrogen"]["lines"]["N1s"]["holes"]
    np.testing.assert_allclose(
        reference[0]["binding_eV"], anchor["binding_eV"], atol=1e-7, rtol=0
    )
    for r, shared in zip(runs, (False, True, True, False), strict=True):
        validate(r, 3, ["nitrogen"], shared)
        if (
            r["workers"] != 1
            or r["cpu_ids"] != runs[0]["cpu_ids"]
            or len(r["cpu_ids"]) != 1
        ):
            raise ValueError("changed CPU allocation")
        test = r["molecules"]["nitrogen"]["lines"]["N1s"]["holes"]
        for h, a in zip(test, reference, strict=True):
            for k in ("binding_eV", "s2", "frozen_energy_Ha", "energy_Ha"):
                np.testing.assert_allclose(h[k], a[k], atol=1e-7, rtol=0)
    wall = [r["wall_s"] for r in runs]
    return dict(
        wall_s=wall,
        speedups=[wall[0] / wall[1], wall[3] / wall[2]],
        peak_load=max(max(r["load"]) for r in runs),
    )


def summary(d):
    if d["supplement"] != scan.SCAN_SHA or d["primary"] != xps.core.TABLE_SHA256:
        raise ValueError("unmatched references")
    panels = lines.summary()
    original = panels["xps14"]
    if set(d["scan14"]) != set(original["ids"]):
        raise ValueError("missing SCAN reference")
    controls = json.loads((REF / "scan.json").read_bytes())["metrics"]
    exp = json.loads((REF / "xps.json").read_bytes())["molecules"]
    observations = np.array(
        [exp[m]["lines"][k]["experiment_eV"] for m, k in scan.SITES]
    )
    previous = json.loads((REF / "uks.json").read_bytes())
    old = np.array(
        [previous["molecules"][m]["lines"][k]["binding_eV"] for m, k in scan.SITES]
    )
    np.testing.assert_allclose(
        scan.metrics(old - observations)["mae_eV"],
        previous["score"]["metrics"]["mae_eV"],
    )
    index = {
        (m["material"], m["conditions"]["site"]): (m["id"], x[0])
        for m, x, _ in non_xas.iter_xps()
    }
    if set(index) != set(scan.SITES) or any(
        index[k][1] != v for k, v in zip(scan.SITES, observations, strict=True)
    ):
        raise ValueError("experimental sites changed")
    # The solver and the measurement database put N2 in different positions.
    ids = panels["xps16"]["ids"]
    loc = {index[key][0]: i for i, key in enumerate(scan.SITES)}
    if set(loc) != set(ids):
        raise ValueError("unmatched line IDs")
    scores = {}
    for level in (3, 4):
        r = d[str(level)]
        values, spins = validate(r, level, xps.SITES, True)
        scores[str(level)] = dict(
            ids=ids,
            signed=[float(values[loc[k]] - observations[loc[k]]) for k in ids],
            metrics=scan.metrics(values - observations),
            contaminated=int((spins > 0.05).sum()),
            max_spin=float(max(spins)),
        )
    trial = scores["4"]
    change = np.subtract(trial["signed"], scores["3"]["signed"])
    drift = float(max(abs(change)))
    errs = [d["scan14"][k] for k in original["ids"]]
    return dict(
        grid=scores,
        drift_eV=drift,
        grid_ok=drift < 0.01,
        spin_ok=all(x["contaminated"] == 0 for x in scores.values()),
        beats_four=all(
            v < controls[col][k]
            for k, v in trial["metrics"].items()
            for col in scan.SCAN_COLUMNS
        ),
        scan14=dict(
            ids=original["ids"],
            signed=errs,
            mae=float(np.mean(np.abs(errs))),
            atomx_wins=int((np.abs(original["atomx"]["signed"]) < np.abs(errs)).sum()),
        ),
        previous=previous["score"]["metrics"],
        reference=controls["TZVP_uncontracted"],
        timing=timing(d["clock"], d["3"]),
    )


def assemble(folder, primary, supplement):
    lines.replay(primary, supplement)

    def read(name):
        return json.loads((folder / (name + ".json")).read_bytes())

    data = {str(i): read("grid" + str(i)) for i in (3, 4)}
    data.update(
        clock=[read(k) for k in ("a1", "b1", "b2", "a2")],
        primary=xps.core.sha(primary),
        supplement=xps.core.sha(supplement),
        scan14=scan14(
            subprocess.check_output(
                ["pdftotext", "-layout", str(supplement), "-"], text=True
            )
        ),
    )
    print(summary(data))
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("folder", "primary", "supplement", "out"):
        p.add_argument(field, type=Path)
    args = p.parse_args()
    data = assemble(args.folder, args.primary, args.supplement)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
