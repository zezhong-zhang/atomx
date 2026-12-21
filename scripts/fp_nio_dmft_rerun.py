"""AFM ED-DMFT for NiO with the interaction of the XAS cluster (FP-B-JU-ci): U_avg = U_LR 6.073 eV,
J = kappa_CI (F2+F4)/14 = 1.165 eV  ->  F0 = U_avg + (2/63) 14 J = 6.591 eV (dmft.slater_from_UJ).
Same ABACUS PBE Hamiltonian and solver as ~/data/dmft/nio_afm/run_afm.py (U=8, J=1); bath initialised
from the paramagnetic ED-DMFT projection.  Output: ~/data/dmft/nio_afm/afm_U6.59J1.165.pkl."""
import os
import pickle
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "16")
import numpy as np

from atomx.embedding import abacus_hr as ah
from atomx.embedding import afm_dmft as af

D = os.path.expanduser("~/data/dmft/nio_afm/")
P = os.path.expanduser("~/data/dmft/nio_pm/")
PP = os.path.expanduser("~/code/abacus-develop/tests/PP_ORB")
U = float(sys.argv[1]) if len(sys.argv) > 1 else 6.591
J = float(sys.argv[2]) if len(sys.argv) > 2 else 1.165
NB = int(sys.argv[3]) if len(sys.argv) > 3 else 0          # 0: single-bath afm_dmft; >=1: multibath_ed

HR = ah.read_csr(D + "OUT.NiO_AFMcell/data-HR-sparse_SPIN0.csr")
SR = ah.read_csr(D + "OUT.NiO_AFMcell/data-SR-sparse_SPIN0.csr")
lay = ah.parse_layout(D + "STRU", PP)
Hl, _ = ah.lowdin_hk(HR, SR, ah.kmesh(6))
WA, mu, ndA, _ = ah.natural_d_projector(Hl, lay, 0, 48.0)
WB, _, _, _ = ah.natural_d_projector(Hl, lay, 1, 48.0)
with open(P + "eddmft_proj_U8J1.pkl", "rb") as fh:
    r0 = pickle.load(fh)
init = dict(eb=np.asarray(r0["eb"]) + (mu - r0["mu_pbe"]), Vb=r0["Vb"], cb=np.array([-2.30, -1.28, -1.28, -2.30, -1.28]))
t = time.time()
if NB:
    from atomx.embedding import multibath_ed as mb
    res = mb.afm_multibath_dmft_loop(Hl, WA, WB, 48.0, U, J, mu, ndA, nb=NB, init=init, maxit=30, mix=0.4,
                                     log=lambda m: print(m, flush=True))
else:
    res = af.afm_dmft_loop(Hl, WA, WB, 48.0, U, J, mu, ndA, init=init, maxit=30, mix=0.4,
                           log=lambda m: print(m, flush=True))
print("time", round(time.time() - t, 1), "s", flush=True)
s = res["sol"]
with open(D + f"afm_U{U:.2f}J{J:.3f}" + (f"_nb{NB}" if NB else "") + ".pkl", "wb") as fh:
    pickle.dump(dict(history=res["history"], mu=res["mu"], n_d=res["n_d"], edc=res["edc"], eb=res["eb"], Vb=res["Vb"],
                     cb=res["cb"], sigma_inf_s=s.sigma_inf_s, sigma_poles_s=s.sigma_poles_s, poles_s=s.poles_s, N0=s.N0,
                     conf=s.weights, moment=s.moment, WA=WA, WB=WB, mu_pbe=mu, U=U, J=J, nb=NB), fh)
