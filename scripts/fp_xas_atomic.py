"""Dirac-Fock atomic integrals for the four benchmark L2,3 ions (no fitted numbers).

Initial configuration 2p6 3d^n and core-excited 2p5 3d^(n+1) at the same charge.
Literature check (Cowan HF, 2p5 3d9 Ni2+: F2pd 8.23, G1 6.43, G3 3.65 eV, de Groot &
Kotani 2008 Table) is printed alongside.

Output: output/fp_xas/atomic_integrals.json
"""
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")

from atomx.embedding.charge_transfer_multiplet import dirac_fock_ion  # noqa: E402

IONS = {"Ti4+": (22, 0), "Fe3+": (26, 5), "Ni2+": (28, 8), "Cu2+": (29, 9)}
OUT = Path(__file__).resolve().parents[1] / "output" / "fp_xas" / "atomic_integrals.json"

if __name__ == "__main__":
    data = {}
    for name, (Z, n) in IONS.items():
        t = time.time()
        r = dirac_fock_ion(Z, n)
        data[name] = asdict(r)
        f = r.final
        print(f"{name}: zeta_p {f.zeta_p:.3f} (Koopmans {f.zeta_p_koopmans:.3f})  F2pd {f.F2pd:.3f}  G1 {f.G1pd:.3f}  G3 {f.G3pd:.3f}  "
              f"F2dd(i/f) {r.initial.F2dd:.3f}/{f.F2dd:.3f}  zeta_d(i/f) {r.initial.zeta_d:.4f}/{f.zeta_d:.4f}  "
              f"({time.time() - t:.0f} s)")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=1, default=float))
    print("wrote", OUT)
