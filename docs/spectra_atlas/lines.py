"""Matched line-position errors (theory minus experiment, eV) for the atlas.

No recentering or pooling. Run `python -m docs.spectra_atlas.lines primary.pdf
scan.pdf` with the original local supplements to verify the XPS differences.
Only derived deviations are retained here, never the source tables.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path
from statistics import fmean

from scripts.experimental_sources import non_xas, other

DOC = Path(__file__).resolve().parents[1]
SOURCES = (
    "spectra_atlas/matched.json",
    "spectra_tier2/xps/core65.json",
    "non_xas/comparison.json",
    "non_xas/scan.json",
    "non_xas/xps.json",
    "non_xas/nist.json",
    "nist_next/nist.json",
    "nist_poles/independent.json",
    "nist_causal/magnetic.json",
)
# Golze, Keller & Rinke S1 (10.1021/acs.jpclett.9b03423.s001), evGW0@PBE.
# Subtract published BE columns, not independently rounded deviation columns.
_GW14 = {
    "core65-methane-c-1s": -0.22,
    "core65-carbon-monoxide-o-1s": 0.06,
    "core65-carbon-monoxide-c-1s": -0.43,
    "core65-fluoromethane-f-1s": -0.41,
    "core65-fluoromethane-c-1s": -0.21,
    "core65-methanol-o-1s": -0.28,
    "core65-methanol-c-1s": 0.01,
    "core65-formaldehyde-o-1s": -0.11,
    "core65-formaldehyde-c-1s": 0.01,
    "core65-water-o-1s": -0.36,
    "core65-ammonia-n-1s": -0.43,
    "core65-hydrogen-cyanide-n-1s": -0.18,
    "core65-hydrogen-cyanide-c-1s": -0.31,
    "core65-methylamine-n-1s": -0.35,
}
# Jana & Herbert S2 (10.1063/5.0134459), SCAN ΔSCF uncontracted TZVP,
# and Golze et al. evGW0@PBE on those same 16 measurements.
_SCAN_GW16 = {
    "core65-ethane-c-1s": (0.02, -0.12),
    "core65-ethene-c-1s": (-0.02, -0.08),
    "core65-ethyne-c-1s": (0.04, -0.11),
    "core65-carbon-dioxide-o-1s": (0.06, -0.35),
    "core65-carbon-dioxide-c-1s": (-0.03, -0.66),
    "core65-dimethyl-ether-o-1s": (0.21, -0.25),
    "core65-dimethyl-ether-c-1s": (0.08, -0.07),
    "core65-formic-acid-o-1s-oh": (0.05, -0.53),
    "core65-formic-acid-o-1s-c-o": (-0.17, -0.43),
    "core65-formic-acid-c-1s": (-0.03, -0.45),
    "core65-ozone-o-1s-middle": (0.51, 0.29),
    "core65-ozone-o-1s-terminal": (-0.24, -0.22),
    "core65-nitrogen-n-1s": (0.07, -0.18),
    "core65-acetonitrile-n-1s": (-0.16, -0.21),
    "core65-acetonitrile-c-1s-ch3": (-0.07, -0.41),
    "core65-acetonitrile-c-1s-cn": (0.12, -0.20),
}
_ELEMENTS = ("Mg", "Ar", "Ca", "Zn", "Kr", "Sr", "Pd", "Cd", "Xe", "Ba", "Yb", "Hg")


def _read(path, digest=None):
    raw = (DOC / path).read_bytes()
    if digest is not None and hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"changed archive {path}")
    return json.loads(raw)


def _check(value, expected):
    if not math.isclose(value, expected, abs_tol=1e-10, rel_tol=0):
        raise ValueError(f"line replay mismatch: {value} vs {expected}")


def _score(label, signed, mae, maximum):
    if not signed or not all(map(math.isfinite, signed)):
        raise ValueError("incomplete line errors")
    result = dict(
        label=label,
        signed=signed,
        mae=fmean(map(abs, signed)),
        mean=fmean(signed),
        rmse=math.sqrt(fmean(x * x for x in signed)),
        max_abs=max(map(abs, signed)),
    )
    _check(result["mae"], mae)
    _check(result["max_abs"], maximum)
    return result


def _comparison(ids, atomx, reference):
    """Strict wins on absolute error, without using a numerical tolerance to rank."""
    if len(ids) != len(set(ids)) or len(ids) != len(atomx["signed"]):
        raise ValueError("duplicate or missing experimental ID")
    outcomes = [
        "atomx" if abs(a) < abs(b) else "reference" if abs(b) < abs(a) else "tie"
        for a, b in zip(atomx["signed"], reference["signed"], strict=True)
    ]
    return dict(
        ids=ids,
        n=len(ids),
        unit="eV",
        atomx=atomx,
        reference=reference,
        outcomes=outcomes,
        wins=outcomes.count("atomx"),
        ties=outcomes.count("tie"),
        losses=outcomes.count("reference"),
    )


def _xps_errors(run, observations, group):
    """One observation per inequivalent site, averaging all equivalent holes."""
    result = {}
    for m, x, _ in observations:
        site = m["conditions"]["site"] if group == "lines" else m["element"]
        molecule = run["molecules"][m["material"]]
        row = molecule[group][site]
        if (
            m["axis"] != "binding_energy"
            or m["x_unit"] != "eV"
            or m["channel"] != "gas-phase"
            or m["conditions"]["CAS"] != molecule["cas"]
            or m["conditions"]["table_sha256"] != run["table_sha256"]
            or m["id"] in result
            or x.tolist() != [row["experiment_eV"]]
        ):
            raise ValueError("CORE65 measurement mismatch")
        ground = molecule["initial"]["energy_Ha"]
        values = [
            (h["energy_Ha"] - ground) * run["HARTREE_EV"]
            for h in (row["holes"] if group == "lines" else [row])
        ]
        _check(fmean(values), row["binding_eV"])
        value = row["binding_eV"] - row["experiment_eV"]
        _check(value, row["signed_error_eV" if group == "holes" else "error_eV"])
        result[m["id"]] = value
    return result


def _xps(comparison):
    old = _read("spectra_atlas/matched.json")
    path = "spectra_tier2/xps/core65.json"
    first = _read(path, old["sources"]["docs/" + path])
    second = _read("non_xas/xps.json", comparison["inputs"]["xps"])
    controls = _read("non_xas/scan.json", comparison["inputs"]["scan"])
    a = _xps_errors(first, other.iter_xps(), "holes")
    b = _xps_errors(second, non_xas.iter_xps(), "lines")
    table = controls["primary_sha256"]
    if (
        a.keys() != _GW14.keys()
        or b.keys() != _SCAN_GW16.keys()
        or len(a) != 14
        or len(b) != 16
        or first["molecules"].keys() & second["molecules"].keys()
        or first["table_sha256"] != table
        or second["table_sha256"] != table
        or controls["input_sha256"]["xps"] != comparison["inputs"]["xps"]
        or sorted(b)
        != [k for k in comparison["matched_ids"] if k.startswith("core65-")]
    ):
        raise ValueError("changed CORE65 cohort or measurement source")

    gw = "evGW₀@PBE"

    def old_score(label, values, key):
        s = old["xps"][key]
        return _score(label, values, s["mae"], s["max_error"])

    def new_score(label, values, s):
        return _score(label, values, s["mae_eV"], s["max_abs_eV"])

    original = _comparison(
        list(a),
        old_score("atomx + PySCF PBE0", list(a.values()), "atomx"),
        old_score(gw, [_GW14[i] for i in a], "evGW0"),
    )
    scan = "TZVP_uncontracted"
    added = _comparison(
        list(b),
        new_score(
            "atomx + PySCF PBE0 (heavy-s uncontracted)",
            list(b.values()),
            controls["metrics"]["xps"],
        ),
        new_score(
            "SCAN ΔSCF (uncontracted def2-TZVP)",
            [_SCAN_GW16[i][0] for i in b],
            controls["metrics"][scan],
        ),
    )
    ev = comparison["XPS"]["original"]["evGW0_PBE"]
    extra = new_score(gw, [_SCAN_GW16[i][1] for i in b], ev)
    paired = _comparison(list(b), added["atomx"], extra)
    if (
        added["wins"] != controls["comparison"]["xps"][scan]["lines_better"]
        or paired["wins"] != ev["lines_higher_than_atomx"]
    ):
        raise ValueError("changed XPS ranking")
    added["evGW0"] = extra | {
        k: paired[k] for k in ("outcomes", "wins", "ties", "losses")
    }
    return original, added


def _ka():
    magnetic = _read("nist_causal/magnetic.json")
    report = magnetic["report"]
    errors = report["errors_eV"]
    if any(set(errors[k]) != set(_ELEMENTS) for k in ("C", "C+B", "theory")):
        raise ValueError("changed K-alpha panel")
    table = _read("non_xas/nist.json")
    for path in ("nist_next/nist.json", "nist_poles/independent.json"):
        data = _read(path, magnetic["sources"]["docs/" + path])
        table.update(data.get("refs", data))
    measured = {}
    for m, x, _ in non_xas.iter_xes():
        key = (m["element"], m["edge"])
        if (
            key in measured
            or m["axis"] != "emission_energy"
            or m["channel"] != "Direct"
            or m["x_unit"] != "eV"
        ):
            raise ValueError("NIST Direct identity mismatch")
        measured[key] = (m["id"], float(x[0]))
    resolved = {(element, edge) for element in _ELEMENTS for edge in ("KL2", "KL3")}
    if measured.keys() != resolved | {("Ne", "KL2,3")}:
        raise ValueError("expected 24 resolved NIST lines and one Ne blend")
    ids, candidate, reference = [], [], []
    for element in _ELEMENTS:
        for edge in ("KL2", "KL3"):
            identifier, energy = measured[element, edge]
            line = table[element]["lines"][edge]
            if line["blend"] or line["direct_eV"] != energy:
                raise ValueError("unresolved or unmatched NIST measurement")
            ids.append(identifier)
            value = (
                errors["C"][element][edge]
                + report["difference_eV"][element]["delta"][edge]
            )
            _check(value, errors["C+B"][element][edge])
            candidate.append(value)
            reference.append(line["theory_eV"] - energy)
            _check(reference[-1], errors["theory"][element][edge])

    def score(label, values, key):
        s = report["summary"][key]
        return _score(label, values, s["mae_eV"], s["max_eV"])

    result = _comparison(
        ids,
        score("atomx C+B", candidate, "C+B"),
        score("NIST Theory", reference, "theory"),
    )
    result["excluded"] = [measured["Ne", "KL2,3"][0]]
    return result


def summary():
    """Separate line-weighted comparisons. Each ID resolves in the experiment DB."""
    first, second = _xps(_read("non_xas/comparison.json"))
    return dict(xps14=first, xps16=second, ka=_ka())


def replay(primary: Path, supplement: Path):
    """Recheck every external XPS residual against the two original publications."""
    from docs.non_xas import scan, xps
    from docs.spectra_atlas.collect import read_s1

    def text(path):
        return subprocess.check_output(
            ["pdftotext", "-layout", str(path), "-"], text=True
        )

    if hashlib.sha256(supplement.read_bytes()).hexdigest() != scan.SCAN_SHA:
        raise ValueError("different SCAN supplement")
    golze = xps.references(primary)
    experiment = {k: row[0] for k, row in golze.items()}
    jana = scan.scan_table(text(supplement), 2, "TZVP", experiment)
    first = {
        (m["material"], m["element"]): (m["id"], float(x[0]))
        for m, x, _ in other.iter_xps()
    }
    original = read_s1(text(primary), {k: v for k, (_, v) in first.items()})
    for key, (identifier, _) in first.items():
        _check(original[key][0][1], _GW14[identifier])
    for m, x, _ in non_xas.iter_xps():
        key = m["material"], m["conditions"]["site"]
        if x[0] != experiment[key] or golze[key][1] != m["conditions"]["table_S1_refs"]:
            raise ValueError("unmatched CORE65 source")
        a, b = _SCAN_GW16[m["id"]]
        _check(jana[key][1] - x[0], a)
        _check(golze[key][2][1] - x[0], b)
    return summary()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary", type=Path)
    parser.add_argument("supplement", type=Path)
    files = parser.parse_args()
    print(
        json.dumps(
            replay(files.primary, files.supplement), ensure_ascii=False, allow_nan=False
        )
    )
