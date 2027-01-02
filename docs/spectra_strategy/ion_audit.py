"""Audit historical seeds from read-only campaign databases. No energy inference."""

import argparse
import csv
import hashlib
import json
import math
import re
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

from atomx.config import ground_state_config
from atomx.config.parsing import parse_nr_shells
from atomx.config.subshell import L_LETTERS
from atomx.constants import chemical_symbols

GRID = [(z, q) for z in range(1, 119) for q in range(z)]
FILES = ("full_dhf.sqlite", "spectra.sqlite", "official_ionization_energies.html")
COLUMNS = ("electrons", "z_min", "z_max", "status", "selected", "alternative")


def file_digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshots(directory):
    for name in FILES[:2]:
        for ext in ("-wal", "-journal"):
            extra = directory / (name + ext)
            if extra.exists() and extra.stat().st_size:
                raise ValueError(f"requires offline, checkpointed sources: {extra}")
    return {name: file_digest(directory / name) for name in FILES}


def normalize(raw, n):
    def expand(match):
        return ground_state_config(chemical_symbols.index(match.group(1)))

    tokens = re.sub(r"^\[(Ne|Ar|Kr|Cd|Xe|Hg|Rn)\](?=\.| |$)", expand, raw)
    if ".." in tokens or tokens.startswith(".") or tokens.endswith("."):
        raise ValueError(raw)
    shells = sorted(parse_nr_shells(tokens.replace(".", " ")))
    if (
        len({s[:2] for s in shells}) != len(shells)
        or any(not s[2] for s in shells)
        or sum(s[2] for s in shells) != n
    ):
        raise ValueError(f"{raw} incompatible with {n} electrons")
    return " ".join(f"{i}{L_LETTERS[l]}{count}" for i, l, count in shells)


def classify(z, q, selected, listed):
    n = z - q
    ref = listed.get((z, q))
    if ref:
        if ref != selected:
            return "source_conflict", ref
        return "shell_agreement", ""
    neutral = normalize(ground_state_config(n), n)
    ancestor = next(
        (listed[t, t - n] for t in range(z - 1, n, -1) if (t, t - n) in listed), None
    )
    if selected not in (neutral, ancestor):
        raise ValueError(f"unknown campaign selection at {(z, q)}")
    if ancestor is None:
        return "unlisted_neutral", ""
    if ancestor == neutral:
        return "unlisted_analogue", ""
    return "unlisted_analogue", (neutral if selected == ancestor else ancestor)


def compress(keys):
    rows = []
    for (z, q), entry in sorted(
        keys.items(), key=lambda kv: (kv[0][0] - kv[0][1], kv[0][0])
    ):
        n = z - q
        if (
            rows
            and rows[-1][0] == n
            and rows[-1][2] == z - 1
            and tuple(rows[-1][3:]) == entry
        ):
            rows[-1][2] = z
        else:
            rows.append([n, z, z, *entry])
    return rows


def read_sources(directory, source):
    def connect(name):
        return closing(
            sqlite3.connect(
                (directory / name).as_uri() + "?mode=ro&immutable=1", uri=True
            )
        )

    with connect(FILES[0]) as a, connect(FILES[1]) as b:
        info = dict(
            a.execute(
                "SELECT key,value FROM metadata WHERE key IN ('model','solver_version','ground_selection_version')"
            )
        )
        info.update(
            b.execute(
                "SELECT key,value FROM metadata WHERE key IN ('official_ionization_sha256','official_ionization_url')"
            )
        )
        if info["official_ionization_sha256"] != source[FILES[2]]:
            raise ValueError("ASD capture does not match campaign metadata")
        calc = {}
        for z, q, config, status, conv, energy in a.execute(
            "SELECT z,charge,configuration,status,converged,energy_ha FROM config_jobs WHERE is_ground"
        ):
            if (
                (z, q) in calc
                or status != "done"
                or conv != 1
                or energy is None
                or not math.isfinite(energy)
            ):
                raise ValueError(f"incomplete or duplicate ground job {(z, q)}")
            calc[z, q] = normalize(config, z - q)
        if sorted(calc) != GRID:
            raise ValueError("incomplete ground grid")
        listed = {}
        kinds = Counter()
        conflicts = []
        for z, q, raw, abbr, kind in b.execute(
            "SELECT z,charge,ground_shells,ground_configuration,ionization_kind FROM nist_ionization ORDER BY z,charge"
        ):
            if (z, q) not in calc or (z, q) in listed:
                raise ValueError(f"unexpected or duplicate source {(z, q)}")
            listed[z, q] = normalize(raw, z - q)
            kinds[kind] += 1
            if listed[z, q] != calc[z, q]:
                conflicts.append(
                    dict(
                        z=z,
                        charge=q,
                        abbreviation=abbr,
                        full=listed[z, q],
                        job=calc[z, q],
                    )
                )
        info.update(ionization_kinds=dict(kinds), disagreements=conflicts)
    return calc, listed, info


def audit(directory, output):
    source = snapshots(directory)
    calc, listed, info = read_sources(directory, source)
    if snapshots(directory) != source:
        raise RuntimeError("sources changed during audit")
    entries = {}
    counts = []
    flags = (
        "listed",
        "neutral_vs_listed",
        "job_vs_listed",
        "unlisted",
        "neutral_vs_unlisted_job",
        "has_alternative",
    )
    for z in range(1, 119):
        totals = Counter()
        for q in range(z):
            job = calc[z, q]
            neutral = normalize(ground_state_config(z - q), z - q)
            status, alt = classify(z, q, job, listed)
            entries[z, q] = (status, job, alt)
            if (z, q) in listed:
                totals["listed"] += 1
                totals["neutral_vs_listed"] += neutral != listed[z, q]
                totals["job_vs_listed"] += job != listed[z, q]
            else:
                totals["unlisted"] += 1
                totals["neutral_vs_unlisted_job"] += neutral != job
            totals["has_alternative"] += bool(alt)
        counts.append([z, chemical_symbols[z], *[totals[k] for k in flags]])
    rows = compress(entries)
    output.mkdir(parents=True, exist_ok=True)
    for name, columns, data in (
        ("ion_seeds.csv", COLUMNS, rows),
        ("ion_coverage.csv", ("Z", "symbol", *flags), counts),
    ):
        with (output / name).open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(columns)
            w.writerows(data)
    logical = json.dumps(
        [[z, q, *entries[z, q]] for z, q in GRID], separators=(",", ":")
    ).encode()
    info.update(
        source_sha256=source,
        grid_sha256=hashlib.sha256(logical).hexdigest(),
        csv_sha256=file_digest(output / "ion_seeds.csv"),
        ions=len(entries),
        ranges=len(rows),
        statuses=dict(Counter(row[0] for row in entries.values())),
        elements_neutral_vs_listed=sum(row[3] > 0 for row in counts),
        totals={
            k: sum(row[idx] for row in counts) for idx, k in enumerate(flags, start=2)
        },
        scope="Historical configuration seeds only. No assignment of levels, new SCF, measured energies or accuracy.",
    )
    (output / "ion_summary.json").write_text(
        json.dumps(info, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    audit(args.directory.resolve(), args.output)
