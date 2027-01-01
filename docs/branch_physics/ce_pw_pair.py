"""Prepare and audit matched scalar PBE forces. No solver is launched.

The input identity covers one fixed 160-site cell, a co-located Ce/Y swap,
the collinear fixed-spin branch and pinned SSSP 1.1.2 files. The parser is
for a single QE 7.5 SCF run, normal verbosity, not relaxation trajectories.
Neither total magnetization nor a UPF configuration identifies a local 4f¹ state.
"""

from __future__ import annotations

import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from atomx.constants import BOHR_RADIUS_M, RYDBERG_EV
from docs.branch_physics import ce_structure as base

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GEOMETRY = HERE / "ce_chargeforce_gfn2.json"
GEOMETRY_HASH = "c7fd77592ae621430289ce4c701619b1dfd25b2b8daa13ce0a58e7e282713dd7"
SSSP = "https://archive.materialscloud.org/record/file?record_id=862&filename=SSSP_1.1.2_PBE_precision.tar.gz"
# SSSP PBE precision 1.1.2, element, mass (u), valence, filename, byte hash.
SPECIES = {
    "Y": (
        88.90584,
        11,
        "Y_pbe_v1.uspp.F.UPF",
        "5be8c6f04a4624425acd919bf34103b4498606638e23b0adb6386ce4f6fc86fc",
    ),
    "Ce": (
        140.116,
        12,
        "Ce.GGA-PBE-paw-v1.0.UPF",
        "ca67d99231b06308d8def9b98e5b787c07f45713c26fc122a48c37ffb23e278b",
    ),
    "Al": (
        26.9815385,
        3,
        "Al.pbe-n-kjpaw_psl.1.0.0.UPF",
        "fd7b78921e6d0939095b681c328732668eaefd1dee6882fdbc03be463550cc97",
    ),
    "O": (
        15.999,
        6,
        "O.pbe-n-kjpaw_psl.0.1.UPF",
        "7c4b6ed541f83d0afdf5c1d3a8c611340f073f3e2b11e95b7963bb2ee26929aa",
    ),
}
BOHR_A = BOHR_RADIUS_M * 1.0e10
CONV_RY = 1.0e-8
NBANDS = 496


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def check_upf(element, raw):
    """Check UPF2 PAW headers and the old-format Y USPP independently of names."""
    _, n, file, sha = SPECIES[element]
    if digest(raw) != sha:
        raise ValueError(f"unregistered SSSP file {file}")
    info = dict(file=file, hash=sha, valence=n, element=element, scalar=True)
    if element == "Y":
        text = raw.decode()
        if not all(
            k in text
            for k in [
                "Scalar-Relativistic",
                "PBE  Exchange-Correlation",
                "US                  Ultrasoft",
            ]
        ) or not (
            re.search(r"\n\s*Y\s+Element", text)
            and re.search(r"\n\s*11\.0+\s+Z valence", text)
        ):
            raise ValueError("unexpected Y USPP")
        return dict(info, kind="USPP")
    root = ET.fromstring(raw)
    h = root.find("PP_HEADER").attrib
    if not (
        h["element"].strip() == element
        and float(h["z_valence"]) == n
        and h["has_so"] == "F"
        and h["pseudo_type"] == "PAW"
        and h["relativistic"] == "scalar"
        and h["functional"].split() == ["SLA", "PW", "PBX", "PBC"]
    ):
        raise ValueError("unexpected PAW valence, XC or spin")
    if element == "Ce":
        f = [
            float(v.attrib["occupation"])
            for v in root.find("PP_PSWFC")
            if int(v.attrib["l"]) == 3
        ]
        if f != [1.0, 0.0]:
            raise ValueError("missing occupied or unoccupied Ce f channel")
        info["reference_f_occupations"] = f
    return dict(info, kind="PAW")


def cell(key, geometry):
    if key not in {"efg", "free"} or geometry not in {"original", "gfn2"}:
        raise ValueError("unknown geometry")
    raw = GEOMETRY.read_bytes()
    if digest(raw) != GEOMETRY_HASH:
        raise ValueError("unexpected cell record")
    record = json.loads(raw)[key]["cell"]
    c = record["source"]["case"]
    x = np.asarray(
        c["positions_A"] if geometry == "original" else record["positions_A"]
    )
    a = np.asarray(c["cell_A"])
    labels = list(base.SPECIES)
    labels[c["center"]] = "Ce"
    if not (
        c["key"] == key
        and c["center"] == 4
        and len(set(c["region"][:8])) == 8
        and all(64 <= i < 160 for i in c["region"][:8])
        and labels == c["symbols"]
        and labels.count("Y") == 23
        and record["method"] == "GFN2-xTB"
        and x.shape == (160, 3)
        and np.isfinite(x).all()
        and np.array_equal(a, np.eye(3) * a[0, 0])
        and 11 < a[0, 0] < 13
        and np.allclose(x[c["center"]], 0.0, atol=1e-12)
    ):
        raise ValueError("unexpected site ordering, units or lattice")
    return dict(
        key=key,
        geometry=geometry,
        cell_A=a.tolist(),
        positions_A=x.tolist(),
        center=c["center"],
        oxygen=c["region"][:8],
    )


def _vector(coords):
    return " ".join(f"{v:.15f}" for v in coords)


def job(c, atom, pseudo, cutoff=80):
    """Fixed total moment, no starting magnetization or fitted on-site potential."""
    if atom not in ("Ce", "Y") or type(cutoff) is not int or cutoff < 80:
        raise ValueError("use Ce or Y and a cutoff of at least 80 Ry")
    if any(v in str(pseudo) for v in ("'", "\n", "\r", "!")) or len(str(pseudo)) > 175:
        raise ValueError("unsupported namelist path")
    labels = list(base.SPECIES)
    labels[c["center"]] = atom
    elements = [s for s in SPECIES if s in labels]
    types = [elements.index(s) + 1 for s in labels]
    ne = sum(SPECIES[s][1] for s in labels)
    moment = int(atom == "Ce")
    if ne != 960 + moment:
        raise ValueError("wrong electron count")
    tag = f"{c['key']}_{atom}"
    text = f"""&CONTROL
 calculation='scf', restart_mode='from_scratch',
 prefix='{tag}', outdir='./scratch', pseudo_dir='{pseudo}',
 tprnfor=.true., tstress=.false., verbosity='low',
/
&SYSTEM
 ibrav=0, nat=160, ntyp={len(elements)}, nbnd={NBANDS},
 ecutwfc={cutoff}, ecutrho={10 * cutoff}, input_dft='PBE',
 nspin=2, tot_charge=0, tot_magnetization={moment},
 occupations='fixed', nosym=.true., noinv=.true.,
/
&ELECTRONS
 electron_maxstep=200, conv_thr={CONV_RY:.1e}, mixing_beta=0.3,
 startingpot='atomic', startingwfc='atomic',
/
ATOMIC_SPECIES
"""
    text += "".join(f"{s} {SPECIES[s][0]} {SPECIES[s][2]}\n" for s in elements)
    text += "CELL_PARAMETERS angstrom\n" + "".join(
        _vector(v) + "\n" for v in c["cell_A"]
    )
    text += "ATOMIC_POSITIONS angstrom\n" + "".join(
        f"{s} {_vector(v)}\n" for s, v in zip(labels, c["positions_A"], strict=True)
    )
    text += "K_POINTS gamma\n"
    # The title is echoed by pw.x. Bind it to every physical card and PP file.
    title = "atomx-" + digest(
        (text + "".join(SPECIES[s][3] for s in elements)).encode()
    )
    text = text.replace("&CONTROL\n", f"&CONTROL\n title='{title}',\n")
    return text, dict(
        atom=atom,
        title=title,
        symbols=labels,
        types=types,
        electrons=ne,
        moment=moment,
        cutoff_Ry=cutoff,
        input_sha256=digest(text.encode()),
    )


def inputs(qe, geometry, cutoff):
    qe = qe.resolve()
    pseudo = qe / "share/sssp/precision"
    files = {s: check_upf(s, (pseudo / v[2]).read_bytes()) for s, v in SPECIES.items()}
    sources = {
        str(p.relative_to(ROOT)): base.sha(p)
        for p in (
            Path(__file__).resolve(),
            GEOMETRY,
            Path(base.__file__).resolve(),
            ROOT / "src/atomx/constants.py",
        )
    }
    manifest = dict(
        qe=str(qe),
        pw_hash=base.sha(qe / "bin/pw.x"),
        source=dict(sha256=sources, sssp=SSSP),
        potentials=files,
        geometry=geometry,
        cutoff_Ry=cutoff,
        cells={},
        jobs={},
    )
    decks = {}
    for key in ("efg", "free"):
        c = cell(key, geometry)
        manifest["cells"][key] = c
        for atom in ("Ce", "Y"):
            name = key + "_" + atom
            decks[name], manifest["jobs"][name] = job(c, atom, pseudo, cutoff)
            manifest["jobs"][name]["key"] = key
    return manifest, decks


def prepare(directory, qe, geometry="original", cutoff=80):
    manifest, decks = inputs(qe, geometry, cutoff)
    directory.mkdir(parents=True, exist_ok=False)
    for name, text in decks.items():
        path = directory / name
        (path / "scratch").mkdir(parents=True)
        (path / "pw.in").write_text(text)
    base.dump(directory / "manifest.json", manifest)
    return manifest


def verify(directory):
    saved = json.loads((directory / "manifest.json").read_bytes())
    m, decks = inputs(Path(saved["qe"]), saved["geometry"], saved["cutoff_Ry"])
    if saved != m or any(
        (directory / k / "pw.in").read_bytes() != s.encode() for k, s in decks.items()
    ):
        raise ValueError("changed job, code, solver or input")
    return m


_NUM = r"([+-]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][+-]?\d+)?)"
_XYZ = r"\s+".join([_NUM] * 3)


def _float(s):
    value = float(s.upper().replace("D", "E"))
    if not np.isfinite(value):
        raise ValueError("nonfinite QE number")
    return value


def parse(text, c, spec):
    """Read one unmodified low-verbosity QE 7.5 SCF log. Reject incomplete runs."""
    if re.search(
        r"convergence NOT achieved|Error in routine|SCF correction compared to forces is large|WARNING:\s*integrated charge",
        text,
        re.I,
    ):
        raise ValueError("failed SCF or inaccurate forces")

    def one(regex):
        hits = list(re.finditer(r"^\s*" + regex + r"\s*$", text, re.M))
        if len(hits) != 1:
            raise ValueError(f"missing or repeated QE field {regex}")
        return hits[0]

    def scalar(label, units=""):
        return _float(one(re.escape(label) + r"\s*=\s*" + _NUM + units)[1])

    version = one(r"Program PWSCF v\.7\.5\s+starts .*")
    title = one(r"Title:\s*" + re.escape(spec["title"]))
    ne = one(
        r"number of electrons\s*=\s*"
        + _NUM
        + r"\s*\(up:\s*"
        + _NUM
        + r", down:\s*"
        + _NUM
        + r"\)"
    )
    n, m = spec["electrons"], spec["moment"]
    if list(map(_float, ne.groups())) != [n, (n + m) / 2, (n - m) / 2]:
        raise ValueError("electron count or fixed-spin branch")
    side = c["cell_A"][0][0]
    if not (
        scalar("number of atoms/cell") == 160
        and scalar("number of Kohn-Sham states") == NBANDS
        and scalar("kinetic-energy cutoff", r"\s+Ry") == spec["cutoff_Ry"]
        and scalar("charge density cutoff", r"\s+Ry") == 10 * spec["cutoff_Ry"]
        and scalar("scf convergence threshold") == CONV_RY
        and abs(scalar("lattice parameter (alat)", r"\s+a\.u\.") - side / BOHR_A) < 6e-5
        and scalar("number of k points") == 1
    ):
        raise ValueError("inconsistent SCF settings")
    for i, axis in enumerate(np.eye(3), 1):
        a = one(rf"a\({i}\)\s*=\s*\(\s*" + _XYZ + r"\s*\)")
        if not np.array_equal(list(map(_float, a.groups())), axis):
            raise ValueError("changed lattice")
    k = one(r"k\(\s*1\)\s*=\s*\(\s*" + _XYZ + r"\s*\),\s*wk\s*=\s*" + _NUM)
    if list(map(_float, k.groups())) != [0, 0, 0, 1]:
        raise ValueError("expected Gamma")
    tau = one(r"site n\.\s+atom\s+positions \(alat units\)")
    rows = re.findall(
        r"^\s*(\d+)\s+(\w+)\s+tau\(\s*(\d+)\)\s*=\s*\(\s*" + _XYZ + r"\s*\)\s*$",
        text,
        re.M,
    )
    if len(rows) != 160:
        raise ValueError("incomplete positions")
    for i, (idx, label, idx2, *xyz) in enumerate(rows):
        residual = (
            np.array(list(map(_float, xyz))) - np.asarray(c["positions_A"][i]) / side
        )
        # QE may translate a site by an integral lattice vector.
        if (
            int(idx) != i + 1
            or int(idx2) != i + 1
            or label != spec["symbols"][i]
            or np.max(np.abs(residual - np.rint(residual))) > 5.1e-8
        ):
            raise ValueError("changed position, species or site index")

    energy = one(r"!\s+total energy\s*=\s*" + _NUM + r"\s+Ry")
    done = one(r"convergence has been achieved in\s+(\d+)\s+iterations?")
    header = one(r"Forces acting on atoms \(cartesian axes, Ry/au\):")
    total = one(r"Total force\s*=\s*" + _NUM + r"\s+Total SCF correction\s*=\s*" + _NUM)
    end = one(r"JOB DONE\.")
    if not (
        version.start()
        < title.start()
        < tau.start()
        < energy.start()
        < done.start()
        < header.start()
        < total.start()
        < end.start()
    ):
        raise ValueError("out-of-order SCF log")
    region = text[energy.end() : done.start()]
    acc = re.findall(r"estimated scf accuracy\s*<\s*" + _NUM + r"\s+Ry", region)
    mag = re.findall(r"total magnetization\s*=\s*" + _NUM + r"\s+Bohr mag/cell", region)
    if (
        len(acc) != 1
        or not 0 <= _float(acc[0]) <= CONV_RY
        or len(mag) != 1
        or _float(mag[0]) != m
    ):
        raise ValueError("SCF accuracy or total magnetization")
    rows = re.findall(
        r"^\s*atom\s+(\d+)\s+type\s+(\d+)\s+force\s*=\s*" + _XYZ + r"\s*$",
        text[header.end() : total.start()],
        re.M,
    )
    forces = []
    if len(rows) != 160:
        raise ValueError("incomplete force block")
    for i, (idx, kind, *xyz) in enumerate(rows):
        if int(idx) != i + 1 or int(kind) != spec["types"][i]:
            raise ValueError("force index or species")
        forces.append(list(map(_float, xyz)))
    norm, correction = map(_float, total.groups())
    # F14.8 components and F12.6 norm give <= (sqrt(480)*5e-9 + 5e-7).
    if abs(np.linalg.norm(forces) - norm) > 6.2e-7 or correction < 0 or norm < 0:
        raise ValueError("inconsistent total force or SCF correction")
    scale = RYDBERG_EV / BOHR_A
    f = np.array(forces) * scale
    return dict(
        electrons=n,
        total_moment_muB=m,
        energy_Ry=_float(energy[1]),
        iterations=int(done[1]),
        estimated_accuracy_Ry=_float(acc[0]),
        force_eV_A=f.tolist(),
        correction_norm_eV_A=correction * scale,
        net_force_eV_A=f.sum(axis=0).tolist(),
        max_force_eV_A=float(np.linalg.norm(f, axis=1).max()),
    )


def collect(directory):
    """Force contrast at identical coordinates. No cross-composition energy difference."""
    m = verify(directory)
    jobs = {}
    for name, spec in m["jobs"].items():
        data = (directory / name / "pw.out").read_bytes()
        jobs[name] = dict(
            parse(data.decode(), m["cells"][spec["key"]], spec),
            output_sha256=digest(data),
            input_sha256=spec["input_sha256"],
        )
    contrast = {}
    for key, c in m["cells"].items():
        diff = np.array(jobs[key + "_Ce"]["force_eV_A"]) - np.array(
            jobs[key + "_Y"]["force_eV_A"]
        )
        r = (
            np.asarray(c["positions_A"])[c["oxygen"]]
            - np.asarray(c["positions_A"])[c["center"]]
        )
        u = r / np.linalg.norm(r, axis=1)[:, None]
        radial = np.sum(diff[c["oxygen"]] * u, axis=1)
        contrast[key] = dict(
            Ce_minus_Y_eV_A=diff.tolist(),
            oxygen_zero_based=c["oxygen"],
            radial_out_eV_A=radial.tolist(),
            short_long_sum_eV_A=radial.reshape(2, 4).sum(axis=1).tolist(),
        )
    return dict(
        manifest_sha256=base.sha(directory / "manifest.json"),
        jobs=jobs,
        contrast=contrast,
        force_unit_Ry_bohr_to_eV_A=RYDBERG_EV / BOHR_A,
        localization_verified=False,
        basis_and_k_convergence_verified=False,
    )


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    build = sub.add_parser("prepare")
    build.add_argument("directory", type=Path)
    build.add_argument("--qe-root", type=Path, required=True)
    build.add_argument("--geometry", choices=["original", "gfn2"], default="original")
    build.add_argument("--cutoff-ry", type=int, default=80)
    sub.add_parser("verify").add_argument("directory", type=Path)
    audit = sub.add_parser("collect")
    audit.add_argument("directory", type=Path)
    audit.add_argument("output", type=Path)
    args = p.parse_args()
    if args.action == "prepare":
        prepare(args.directory, args.qe_root, args.geometry, args.cutoff_ry)
    elif args.action == "collect":
        base.dump(args.output, collect(args.directory))
    else:
        verify(args.directory)
    print(args.action, "ok", base.sha(args.directory / "manifest.json"))


if __name__ == "__main__":
    main()
