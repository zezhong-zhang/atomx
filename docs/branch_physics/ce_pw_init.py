"""Audit the eight QE initialization logs independently of production SCFs."""

import re
import sys
from pathlib import Path

from docs.branch_physics import ce_pw_pair as pw


def collect(pairs, directory):
    logs = {}
    for geometry in ("original", "gfn2"):
        base = pairs / f"paired-{geometry}"
        m = pw.verify(base)
        if m["geometry"] != geometry:
            raise ValueError("wrong structure")
        if not logs:
            src = m["source"]["sha256"].copy()
            exe, pp = m["pw_hash"], m["potentials"]
        if m["source"]["sha256"] != src or m["pw_hash"] != exe or m["potentials"] != pp:
            raise ValueError("mixed source")
        for name, spec in m["jobs"].items():
            job = geometry + "-" + name
            folder = directory / job
            deck = (base / name / "pw.in").read_bytes()
            data = (folder / "dry.in").read_bytes()
            output = (folder / "dry.out").read_text()
            if (
                data != deck.replace(b"&CONTROL\n", b"&CONTROL\n nstep=0,\n", 1)
                or output.count("JOB DONE.") != 1
                or "iteration #" in output
                or "!    total energy" in output
            ):
                raise ValueError("expected initialization only")
            # The SCF reader must accept the complete physical header and stop
            # exactly at the missing total energy. No fake force lines.
            try:
                pw.parse(output, m["cells"][spec["key"]], spec)
            except ValueError as exc:
                if "total energy" not in str(exc):
                    raise
            else:
                raise ValueError("unexpected SCF result")
            (est,) = re.findall(
                r"Estimated max dynamical RAM per process >\s*([.\d]+) GB", output
            )
            wall, peak = (folder / "timing").read_text().split()
            logs[job] = dict(
                electrons=spec["electrons"],
                moment=spec["moment"],
                input_sha256=spec["input_sha256"],
                manifest_sha256=pw.base.sha(base / "manifest.json"),
                dry_sha256=pw.digest(data),
                output_sha256=pw.base.sha(folder / "dry.out"),
                metallic_notice="the system is metallic" in output,
                predicted_GB_lower=float(est),
                init_s=float(wall),
                init_peak_KiB=int(peak),
            )
    src[str(Path(__file__).resolve().relative_to(pw.ROOT))] = pw.base.sha(
        Path(__file__)
    )
    return dict(sha256=src, pw_hash=exe, potentials=pp, nstep=0, logs=logs)


if __name__ == "__main__":
    pw.base.dump(sys.argv[3], collect(Path(sys.argv[1]), Path(sys.argv[2])))
