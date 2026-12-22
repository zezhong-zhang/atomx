"""NiO L3-edge RIXS (Kramers-Heisenberg, isotropic) from the atomx first-principles cluster.

Predeclared comparison: experimental d-d loss features of NiO at the L3 resonance,
~1.1 (3T2), ~1.8 (3T1 + 1E), ~3.0 eV (3T1(P) region) (Ghiringhelli et al., J. Phys.:
Condens. Matter 17, 5397 (2005); Chiuzbaian et al., PRL 95, 197402 (2005)).  Rule: for each
anchor the strongest theory loss peak within +-0.5 eV; deviation reported, no fitting.
Incident energy: maximum of the model's own L3 XAS.  Core-hole FWHM 0.30 eV (as XAS),
loss resolution 0.10 eV FWHM.  The cluster has no superexchange -> no spin-flip/magnon.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fp_xas_atomx as F  # noqa: E402

from atomx.embedding import charge_transfer_multiplet as ai  # noqa: E402

ANCHORS = [1.1, 1.8, 3.0]


SPIN_FLIP_EXP_EV = 0.125   # Chiuzbaian et al., PRL 95, 197402 (2005)


def exchange_field():
    """Weiss field h = z J2 S (z = 6 180-degree neighbours, S = 1; the J1 field cancels in AFM-II) from the first-principles J2
    (scripts/fp_nio_exchange.py: DFT+U with linear-response U); None if not computed."""
    f = F.OUT / "nio_j2.json"
    if not f.exists():
        return None
    return 6 * json.loads(f.read_text())["J2_eV"] * 1.0


def blocks(model):
    w = F.wannier_inputs("NiO")
    ini, fin = F.ion_integrals("Ni2+")
    if model.startswith("FP-A"):
        h = w["d_h_d"] - np.trace(w["d_h_d"]).real / 5 * np.eye(5)
        k = F.model_kappa(model.replace("+Jex", ""), "NiO")
        bi, bf = ai.block_from_integrals(ini, h, kappa=k), ai.block_from_integrals(fin, h, kappa=k)
        if model.endswith("+Jex"):
            bi.spin_field = bf.spin_field = exchange_field()
        return bi, bf, False, fin
    u = F.U_LIT["NiO"]
    dc = F.FPB_DC[model]
    m = ai.mlft_setup(8, w["pd_h_d"], w["pd_h_L"], w["pd_V_dL"], ini, fin, U_dd=u["U_dd"], U_pd=u["U_pd"],
                      n_d_target=float(w["pd_n_d"]), double_counting=dc,
                      delta_target=u["delta"] if dc == "delta" else None)
    return m.initial, m.final, True, fin


out = {}
loss = np.arange(-0.5, 6.0, 0.005)
models = ["FP-A", "FP-Aci", "FP-Aat", "FP-A80", "FP-B-fll", "FP-B-lit"]
if exchange_field() is not None:
    models.append("FP-Aci+Jex")
for model in models:
    bi, bf, lig, fin = blocks(model)
    xas, cut = F._spectrum(8, bi, bf, fin.zeta_p, with_ligands=lig)
    m = xas.omega_eV < cut
    w_in = float(xas.omega_eV[m][np.argmax(xas.spectrum[m])])
    r = ai.rixs_map(8, bi, bf, omega_in_eV=np.array([w_in]), loss_eV=loss, gamma_core_eV=0.30, loss_fwhm_eV=0.10,
                    with_ligands=lig)
    y = r.map[0]
    pk, _ = find_peaks(y, prominence=0.01 * y[loss > 0.5].max())
    pk = pk[loss[pk] > 0.5]
    match = []
    for a in ANCHORS:
        near = [p for p in pk if abs(loss[p] - a) <= 0.5]
        if near:
            p = max(near, key=lambda p: y[p])
            match.append({"exp_eV": a, "theory_eV": round(float(loss[p]), 3), "dev_eV": round(float(loss[p] - a), 3)})
        else:
            match.append({"exp_eV": a, "theory_eV": None, "dev_eV": None})
    # spin-flip: read from the sticks (a 0.1 eV peak sits on the elastic line at 0.1 eV resolution)
    ef, wf = r.final_energies_eV, r.final_weights[0]
    sel = (ef > 0.03) & (ef < 0.5) & (wf > 0.01 * wf.sum())
    spin_flip = float(np.round(np.sum(ef[sel] * wf[sel]) / np.sum(wf[sel]), 4)) if sel.any() else None
    spin_flip_weight = float(wf[sel].sum() / wf.sum()) if sel.any() else 0.0
    out[model] = {"omega_in_rel_eV": w_in, "spin_flip_eV": spin_flip, "spin_flip_weight": round(spin_flip_weight, 4),
                  "low_lines": [[round(float(e), 4), float(x / wf.sum())] for e, x in zip(ef[sel], wf[sel], strict=True)],
                  "spin_flip_exp_eV": SPIN_FLIP_EXP_EV, "peaks_eV": [round(float(loss[p]), 3) for p in pk],
                  "peak_heights_rel": [round(float(y[p] / y[pk].max()), 3) for p in pk], "anchors": match}
    print(model, json.dumps(out[model]), flush=True)
    np.savez(F.OUT / f"rixs_nio_{model}.npz", loss=loss, intensity=y)
(F.OUT / "rixs_nio_scores.json").write_text(json.dumps(out, indent=1))
