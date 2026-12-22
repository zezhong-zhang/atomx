"""Quasi-static link to strong-field pumping: response of NiO L2,3 XAS and d-d levels to U_dd.

TDDFT+U (Tancogne-Dejean, Sentef & Rubio, PRL 121, 097402 (2018)) finds a light-induced
reduction of the effective Hubbard U in NiO.  This script does NOT simulate the pump: it
evaluates the FP-B-fll cluster (U_pd/U_dd ratio kept at 8.5/7.3) for U_dd reduced by 0, 5, 10 %
and reports the feature shifts per eV of U, i.e. the observable a pumped trXAS/trRIXS
experiment would read out if U is the parameter that moves.  In FLL the d level follows U
(Delta = Delta_DFT + U (n - n_DFT + 1/2)), so Delta changes too.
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

w = F.wannier_inputs("NiO")
ini, fin = F.ion_integrals("Ni2+")
rows = []
for frac in (1.0, 0.95, 0.90):
    U = 7.3 * frac
    m = ai.mlft_setup(8, w["pd_h_d"], w["pd_h_L"], w["pd_V_dL"], ini, fin, U_dd=U, U_pd=U * 8.5 / 7.3,
                      n_d_target=float(w["pd_n_d"]), double_counting="fll")
    res, cut = F._spectrum(8, m.initial, m.final, fin.zeta_p, with_ligands=True)
    om, mu = res.omega_eV, res.spectrum
    pk, _ = find_peaks(mu, prominence=0.02 * mu.max())
    main = om[pk][np.argmax(mu[pk])]
    rel = sorted(float(round(x - main, 3)) for x in om[pk] if -3 < x - main < 8)
    E = np.linalg.eigvalsh(ai.build_block(ai.ras_states(8, 6, 2, True), m.initial).toarray())
    E = E - E[0]
    rows.append(dict(U_dd=U, Delta=m.charge_transfer_energy, weights=m.weights,
                     l3_features_rel_main_eV=rel, l3_l2_cut_rel_eV=float(cut),
                     first_dd_levels_eV=[float(round(x, 3)) for x in np.unique(np.round(E[E > 1e-3], 2))[:6]]))
    print(json.dumps(rows[-1]), flush=True)
(F.OUT / "nio_u_sensitivity.json").write_text(json.dumps(rows, indent=1))
