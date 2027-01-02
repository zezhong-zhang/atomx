"""Controlled fresh-process comparison of Fe XVII static assembly at fixed DF."""

import argparse
import json
from pathlib import Path

from docs.spectra_atlas import fe_fast as bench

BASE = "41169789038e397cc66bf84aa29cef04f7f3e564"
ORDER = ("orbital", "pair", "pair", "orbital")
PAIR = "physics/csf/paired_angular.py"
FILE = Path(__file__).resolve()


def source(folder, *, legacy=False):
    import hashlib

    if legacy:
        raise ValueError("both arms require orbital exchange")
    result = bench.source(folder)
    if (folder / PAIR).is_file():
        result[PAIR] = hashlib.sha256((folder / PAIR).read_bytes()).hexdigest()
    return result


def series(data):
    if (
        data["base"] != BASE
        or tuple(q["engine"] for q in data["runs"]) != ORDER
        or bench.digest(data["sources"]["orbital"]) != bench.ORBITAL_DIGEST
        or data["sources"]["pair"] != source(FILE.parents[2] / "src/atomx")
        or PAIR not in data["sources"]["pair"]
    ):
        raise ValueError("Fe source or protocol")
    return bench.metrics(data)


def summary(data):
    if (
        data["doubles"]
        or not data["sd"]["doubles"]
        or data["sd"]["sources"] != data["sources"]
    ):
        raise ValueError("need both spaces and identical engines")
    result = dict(single=series(data), double=series(data["sd"]))
    if "repeats" in data:
        batches = data["repeats"]
        affinity = data["runs"][0]["affinity"]
        if len(batches) != 2 or any(
            q["doubles"]
            or q["sources"] != data["sources"]
            or q["runs"][0]["affinity"] != affinity
            for q in batches
        ):
            raise ValueError("small-space repeats")
        result["repeats"] = [series(q) for q in batches]
        all_small = [result["single"], *result["repeats"]]
        wall = [q["wall"] for q in all_small]
        if all(q["controlled"] for q in all_small):
            result["small_ratio"] = sum(a + d for a, b, c, d in wall) / sum(
                b + c for a, b, c, d in wall
            )
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("file", nargs="?", type=Path)
    p.add_argument("--worker", choices=set(ORDER))
    p.add_argument("--before", type=Path)
    p.add_argument("--doubles", action="store_true")
    p.add_argument("--diagnostic", action="store_true")
    p.add_argument("--combine", nargs=2, type=Path)
    p.add_argument("--repeats", nargs=2, type=Path)
    a = p.parse_args()
    if a.repeats and not a.combine:
        p.error("--repeats requires --combine")
    if a.worker:
        import atomx

        d = bench.worker("orbital", a.doubles)
        src = source(Path(atomx.__file__).parent)
        if (PAIR in src) != (a.worker == "pair"):
            raise ValueError("wrong worker tree")
        d.update(engine=a.worker, source=src)
    elif a.combine:
        d, sd = [json.loads(f.read_bytes()) for f in a.combine]
        d.update(sd=sd)
        if a.repeats:
            d["repeats"] = [json.loads(f.read_bytes()) for f in a.repeats]
        d["report"] = summary(d)
    elif a.before:
        roots = dict(orbital=a.before.resolve(), pair=FILE.parents[2] / "src")
        d = bench.measure(roots, BASE, ORDER, source, a.diagnostic, a.doubles, FILE)
        series(d)
    else:
        d = json.loads(FILE.with_suffix(".json").read_bytes())
        if summary(d) != d["report"]:
            raise ValueError("archived metrics changed")
        print(d["report"])
        return
    with a.file.open("x") as out:
        out.write(json.dumps(d, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
