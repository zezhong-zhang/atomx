"""Replay frozen Si IPA and exciting spectra on all Jellison (1992) samples."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from docs.non_xas import mesh
from docs.non_xas import optics as op

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "si_pair.yml"
ARCHIVE = HERE / "si_pair.json"
MESH = Path(mesh.__file__).with_suffix(".json")
MESH_SHA = "e6f0b28ecf6514b8996893f63cf11c6f1659697e07591238f47acc4b460957f0"
SOURCE_SHA = "7f8217eeaac5ec7f79590a6471fc9fa4d0863f34bdbc61e4ed4666f5fa04be8a"
ARRAY_SHA = "e8d380bb85b4b1cd5bd5dd0e9a20e4072da10f8714a8a9cbba3261752830f324"
METHODS = ("atomx", "exciting")
METRICS = [(p, k) for p in ("real", "imag") for k in ("R", "MAE")]
HC = 1.2398419843320026  # eV μm, unchanged from optics.coordinates


def measurement(path=SOURCE):
    """Read one 3-column transcription, without accepting a different scan."""
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != SOURCE_SHA:
        raise ValueError("Jellison transcription changed")
    header, sep, data = blob.partition(b"  - type: tabulated nk\n    data: |\n")
    if not sep or b"CC0 1.0" not in header or b"<100>" not in header:
        raise ValueError("unexpected sample, columns or licence")
    nk = np.loadtxt(io.BytesIO(data), dtype="<f8")
    if (
        nk.shape != (186, 3)
        or np.any(np.diff(nk[:, 0]) <= 0)
        or not np.all(np.isfinite(nk) & (nk > 0))
        or hashlib.sha256(nk.tobytes()).hexdigest() != ARRAY_SHA
    ):
        raise ValueError("incomplete or changed wavelength, n, k columns")
    return nk


def provenance():
    return dict(
        scan_id="si-jellison-1992-100",
        source="G. E. Jellison Jr., Optical Materials 1 (1992) 41–47",
        doi="10.1016/0925-3467(92)90015-F",
        transcription="https://raw.githubusercontent.com/polyanskiy/refractiveindex.info-database/main/database/data/main/Si/nk/Jellison.yml",
        license="CC0-1.0",
        sample="Si <100>, n-type, 0.2–0.3 Ω cm, room temperature",
        method="two-channel polarization modulation ellipsometry",
        locator="Jellison.yml DATA, tabulated nk, columns 1 through 3",
        columns=["vacuum wavelength (μm)", "n (1)", "k (1)"],
        source_sha256=SOURCE_SHA,
        numeric_f64le_row_major_sha256=ARRAY_SHA,
        split="external retrospective evaluation of archived calculations",
        processing="All rows, equal weight. E=hc/λ, ε=(n+ik)², linear interpolation of each prediction without shift, scaling or extrapolation.",
        uncertainty=None,
    )


def _reference():
    if op.digest(MESH) != MESH_SHA:
        raise ValueError("original mesh reference changed")
    old = json.loads(MESH.read_bytes())
    for p in (Path(mesh.__file__), Path(op.__file__), Path(op.bo.__file__), op.ARCHIVE):
        if op.digest(p) != old["sources"][p.name]:
            raise ValueError(f"original source or input changed: {p.name}")
    if op.digest(mesh.ARCHIVE) != old["mesh_sha256"]:
        raise ValueError("oscillator archive changed")
    return old


def _exciting(blob, expected, w):
    if hashlib.sha256(blob).hexdigest() != expected:
        raise ValueError("unexpected exciting spectrum")
    grid, real, imag = np.loadtxt(io.BytesIO(blob), skiprows=1).T
    np.testing.assert_array_equal(grid, w)
    return real + 1j * imag


def shared_grid(aspnes, jellison):
    """Additional control only. Keep every covered original Aspnes wavelength."""
    subset = aspnes[
        (aspnes[:, 0] >= jellison[0, 0]) & (aspnes[:, 0] <= jellison[-1, 0])
    ]
    if subset.shape != (38, 3) or np.any(np.diff(subset[:, 0]) <= 0):
        raise ValueError("changed common sample grid")
    wavelength = subset[:, 0]
    n, k = [np.interp(wavelength, jellison[:, 0], x) for x in jellison[:, 1:].T]
    return subset, np.column_stack((wavelength, n, k))


def _score(nk, w, eps, ex):
    x = HC / nk[:, 0] / op.bo.EV_PER_HA
    if x.min() < w[0] or x.max() > w[-1]:
        raise ValueError("extrapolation forbidden")
    target = (nk[:, 1] + 1j * nk[:, 2]) ** 2
    return dict(
        atomx=op.score(np.interp(x, w, eps), target),
        exciting=op.score(np.interp(x, w, ex), target),
    )


def evaluate(spectra):
    """Evaluate both models on the measured grid. Preserve the prior mesh gates."""
    old = _reference()
    nk = measurement()
    runs = {}
    if set(spectra) != set(map(str, mesh.SIZES)):
        raise ValueError("incomplete mesh panel")
    with (
        np.load(op.ARCHIVE, allow_pickle=False) as base,
        np.load(mesh.ARCHIVE, allow_pickle=False) as dense,
    ):
        w = base["omega"]
        if w[0] != 0 or np.any(np.diff(w) <= 0):
            raise ValueError("unexpected frequency grid")
        asp, jel = shared_grid(base["nk"], nk)
        common = dict(
            samples=len(asp), wavelength_um=asp[:, 0].tolist(), aspnes={}, jellison={}
        )
        for size in mesh.SIZES:
            key = str(size)
            ex = _exciting(
                spectra[key].encode("ascii"), old["raw"][f"ex{size}/EPSILON_33.OUT"], w
            )
            # Verify the exact older comparison on its *own* sample grid.
            np.testing.assert_array_equal(
                np.interp(op.coordinates(base["nk"]), w, ex), dense[f"ex{size}"]
            )
            de = base["de100"] if size == 4 else dense[f"de{size}"]
            s = base["weights100"].mean(axis=1) if size == 4 else dense[f"s{size}"]
            eps = op.check(de, s, w, float(base["volume"]))
            runs[key] = dict(transitions=len(de), **_score(nk, w, eps, ex))
            common["aspnes"][key] = _score(asp, w, eps, ex)
            common["jellison"][key] = _score(jel, w, eps, ex)
    stable = {
        name: all(
            abs(runs["12"][name][a][k] / runs["8"][name][a][k] - 1) < 0.05
            for a, k in METRICS
        )
        for name in METHODS
    }
    beats = all(
        runs[n]["atomx"][a][k] < runs[n]["exciting"][a][k]
        for a, k in METRICS
        for n in ("8", "12")
    )
    return dict(
        observation=provenance(),
        mesh_sha256=MESH_SHA,
        samples=len(nk),
        common=common,
        energy_range_eV=[HC / nk[-1, 0], HC / nk[0, 0]],
        runs=runs,
        stable=stable,
        beats_exciting=beats,
    )


def replay(data):
    result = evaluate(data["spectra"])
    expected = data["report"]
    for current, saved in (
        (result["runs"], expected["runs"]),
        (result["common"]["aspnes"], expected["common"]["aspnes"]),
        (result["common"]["jellison"], expected["common"]["jellison"]),
    ):
        if set(current) != set(saved):
            raise ValueError("mesh records changed")
        for n, row in current.items():
            if saved[n].get("transitions") != row.get("transitions"):
                raise ValueError("transition count changed")
            for name in METHODS:
                for part in ("real", "imag"):
                    for field, value in row[name][part].items():
                        np.testing.assert_allclose(
                            value, saved[n][name][part][field], atol=1e-10, rtol=0
                        )
    common = result["common"] | {
        k: expected["common"][k] for k in ("aspnes", "jellison")
    }
    if expected != result | {"runs": expected["runs"], "common": common}:
        raise ValueError("sample metadata or gate mismatch")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, metavar="ROOT")
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    if args.export:
        outputs = {
            str(n): (args.export / f"ex{n}" / "EPSILON_33.OUT")
            .read_bytes()
            .decode("ascii")
            for n in mesh.SIZES
        }
        payload = dict(report=evaluate(outputs), spectra=outputs)
        with args.archive.open("x") as file:
            json.dump(payload, file, indent=2, allow_nan=False, ensure_ascii=False)
            file.write("\n")
    print(replay(json.loads(args.archive.read_bytes()))["runs"])
