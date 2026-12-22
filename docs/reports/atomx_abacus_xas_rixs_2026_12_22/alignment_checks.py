"""Two measurements behind the alignment advice (post hoc, no acceptance rule attached).

1. Reproducibility of the experiment itself: PEY vs TEY (and PFY) of the same BL-11 scan, same
   normalisation and window as the theory score, no energy shift.
2. Sensitivity of the theory score to the assumed instrument resolution (stored spectra).
Writes alignment_checks.json next to this file.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from fp_xas_score import OUT, experiment, score  # noqa: E402

MODELS = {"rutile-TiO2": "atomx_FP-Aci-band_rutile-TiO2_min.npz", "a-Fe2O3": "atomx_FP-Aci_a-Fe2O3.npz",
          "NiO": "nio_auger_on_bath_ch16o_U6nb3s_D4.669_J.npz", "CuO": "atomx_FP-Aci_CuO.npz"}
res = {}
for name, f in MODELS.items():
    curves = {}
    for ch in ("PEY", "TEY", "PFY"):
        E, mu, w = experiment(name, ch)
        g = np.arange(w["lo"], w["hi"], 0.02)
        curves[ch] = np.interp(g, E, mu)
    z = np.load(OUT / f)
    res[name] = {"r_PEY_TEY": round(float(np.corrcoef(curves["PEY"], curves["TEY"])[0, 1]), 4),
                 "r_PEY_PFY": round(float(np.corrcoef(curves["PEY"], curves["PFY"])[0, 1]), 4),
                 "r_vs_fwhm": {str(x): score(name, z["omega"], z["mu"], instrument_fwhm_eV=x)["pearson_r"]
                               for x in (0.1, 0.2, 0.3, 0.4, 0.6)},
                 "r_vs_TEY": score(name, z["omega"], z["mu"], channel="TEY")["pearson_r"], "file": f}
(HERE / "alignment_checks.json").write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps(res))
