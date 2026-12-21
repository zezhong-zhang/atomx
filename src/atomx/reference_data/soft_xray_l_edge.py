"""Measured 3d transition-metal L2,3 absorption: reader and edge normalisation.

Reads the Ritsumeikan SR Center BL-11 scan files distributed by the NIMS
Materials Data Repository (XAFS spectra, deposited 2021; licence CC-BY-NC-SA,
so the data are read from the caller's copy and never vendored).  Each file
holds the raw counts of three detectors -- sample current (TEY), MCP partial
electron yield (PEY), SDD fluorescence (PFY) -- the Au-mesh I0 and the
encoder-calibrated photon energy ("Real eV").

Normalisation contract (``normalise_l23``):

* signal = detector / I0 on the calibrated energy axis;
* a straight line fitted to the pre-edge window is subtracted;
* the result is divided by the mean of the post-edge window (edge jump = 1);
* optionally a two-step continuum with statistical heights 2/3 (L3) and 1/3 (L2),
  centred on the L3 and L2 white-line maxima and broadened by an arctangent of
  declared width, is subtracted.  The step is a convention (it is not part of a
  bound-state multiplet calculation) and is reported with the result.

Dataset location is the caller's responsibility; nothing here touches the network.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

#: detector channel -> column name in the BL-11 file
CHANNELS = {"TEY": "Ch0/I0", "PEY": "Ch1/I0", "PFY": "Ch2/I0"}


@dataclass(frozen=True)
class LEdgeScan:
    """One measured L2,3 scan: calibrated energy and I0-normalised yields."""

    sample: str
    edge: str
    mode: str
    date: str
    source: str
    energy_eV: np.ndarray
    yields: dict[str, np.ndarray] = field(repr=False)


def read_bl11_scan(path: str | Path) -> LEdgeScan:
    """Parse one BL-11 ``.dat`` scan (Shift-JIS header, CSV body)."""
    path = Path(path)
    lines = path.read_bytes().decode("shift_jis", errors="replace").splitlines()
    meta_keys: list[str] | None = None
    meta: dict[str, str] = {}
    date = ""
    columns: list[str] | None = None
    rows: list[list[str]] = []
    for line in lines:
        if line.startswith("#Date:"):
            date = line.split(":", 1)[1].strip()
        elif line.startswith("#File,"):
            meta_keys = line[1:].split(",")
        elif meta_keys is not None and not meta and line.startswith("#") and line[1:2].isdigit():
            meta = dict(zip(meta_keys, line[1:].split(","), strict=False))
        elif line.startswith("#Energy,"):
            columns = line[1:].split(",")
        elif columns is not None and line and not line.startswith("#"):
            rows.append(line.split(","))
    if columns is None or not rows:
        raise ValueError(f"{path}: no data table found")
    table = np.array([[float(c) if c.strip() else math.nan for c in r[: len(columns)]] for r in rows])
    col = {name: i for i, name in enumerate(columns) if name}
    energy = table[:, col["Real eV"]]
    order = np.argsort(energy)
    yields = {ch: table[order, col[name]] for ch, name in CHANNELS.items()}
    return LEdgeScan(sample=meta.get("Sample", ""), edge=meta.get("Edge", ""),
                     mode=meta.get("Mode", ""), date=date, source=str(path),
                     energy_eV=energy[order], yields=yields)


def find_bl11_l_edges(root: str | Path) -> dict[str, LEdgeScan]:
    """All L-edge scans under a NIMS ``nims_raw_data`` directory, keyed by sample."""
    out: dict[str, LEdgeScan] = {}
    for f in sorted(Path(root).glob("*/*.dat")):
        head = f.read_bytes()[:4000].decode("shift_jis", errors="replace")
        if "-L edge" not in head:
            continue
        scan = read_bl11_scan(f)
        out[scan.sample] = scan
    return out


@dataclass(frozen=True)
class NormalisedL23:
    energy_eV: np.ndarray
    mu: np.ndarray            # edge-jump normalised, pre-edge removed
    step: np.ndarray          # continuum step that was subtracted (zeros if none)
    l3_peak_eV: float
    l2_peak_eV: float
    convention: dict


def normalise_l23(energy_eV, signal, *, pre_edge: tuple[float, float],
                  post_edge: tuple[float, float], l3_window: tuple[float, float],
                  l2_window: tuple[float, float], step_width_eV: float | None = 1.0) -> NormalisedL23:
    """Pre-edge line, edge-jump normalisation and optional 2:1 arctan continuum step."""
    E = np.asarray(energy_eV, float)
    y = np.asarray(signal, float)
    pre = (pre_edge[0] <= E) & (pre_edge[1] >= E)
    post = (post_edge[0] <= E) & (post_edge[1] >= E)
    if pre.sum() < 3 or post.sum() < 2:
        raise ValueError("pre-/post-edge windows hold too few points")
    a, b = np.polyfit(E[pre], y[pre], 1)
    y = y - (a * E + b)
    jump = float(y[post].mean())
    y = y / jump
    w3 = (l3_window[0] <= E) & (l3_window[1] >= E)
    w2 = (l2_window[0] <= E) & (l2_window[1] >= E)
    e3 = float(E[w3][np.argmax(y[w3])])
    e2 = float(E[w2][np.argmax(y[w2])])
    step = np.zeros_like(E)
    if step_width_eV is not None:
        def arct(e0: float) -> np.ndarray:
            return 0.5 + np.arctan((E - e0) / step_width_eV) / math.pi
        step = (2.0 / 3.0) * arct(e3) + (1.0 / 3.0) * arct(e2)
    return NormalisedL23(energy_eV=E, mu=y - step, step=step, l3_peak_eV=e3, l2_peak_eV=e2,
                         convention={"pre_edge": pre_edge, "post_edge": post_edge,
                                     "edge_jump_raw": jump, "step_heights": (2 / 3, 1 / 3),
                                     "step_width_eV": step_width_eV,
                                     "step_centres_eV": (e3, e2) if step_width_eV else None})
