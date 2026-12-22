"""Embedded NiO6 ligand-field multiplets: CLI over atomx.embedding.embedded_cluster.

The model, methods and validation live in the library (src/atomx/providers/pyscf_embedded_cluster.py,
src/atomx/embedding/embedded_cluster.py); this script reproduces the recorded runs.

  madelung                                           Madelung potential of the embedding vs half edge N
  freeion  [--method M] [--basis B] [--rel x2c|none] [--no-so]  free Ni2+ anchor (default nevpt2-d, relativistic)
  cluster  [--method M] [--basis B] [--N 6] [--tip lanl2dz] [--roots representative|all] [--rel x2c|none] [--no-so]
           M: a key of embedded_cluster.METHODS (default nevpt2); B: preset (relativistic|accurate|fast) or
           metal/ligand; defaults follow the library: X2C + SOMF spin-orbit, ANO-RCC

Writes output/fp_xas/nio_ligand_field_<method>_<basis>_N<N>[_tip-<ecp>][_roots-all][_x2c][_so].json and
nio_ligand_field_freeion_<method>_<basis>[_x2c][_so].json.  (Files nio_embedded_*.json were written by the
pre-library version of this script, commit 00902b05; the library reproduces them, tests/test_embedded_cluster.py.)
"""
import json
import sys
from dataclasses import replace
from pathlib import Path

from atomx.embedding import embedded_cluster as lf

OUT = Path(__file__).resolve().parents[1] / "output" / "fp_xas"


def opt(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def basis_arg(b):
    return tuple(b.split("/")) if "/" in b else b


def summary(res):
    print(json.dumps({"method": res.provenance.get("method"), "basis": res.basis, "wall_s": res.provenance["wall_s"],
                      "groups": [(g["degeneracy"], round(g["casscf_eV"], 4), round(g["energy_eV"], 4)) for g in res.groups],
                      "ligand_field": res.ligand_field,
                      "fine_structure": None if res.spin_orbit is None else
                      [(lv["degeneracy"], round(lv["energy_eV"], 4)) for lv in res.spin_orbit["correlated"]["levels"][:16]]},
                     indent=1), flush=True)
    return res.to_dict()


def main():
    cmd = sys.argv[1]
    if cmd == "madelung":
        for n in (4, 6, 8, 10):
            print(n, replace(lf.SYSTEMS["NiO"], evjen_half_edge=n).madelung_check())
        return
    method = opt("--method", "nevpt2-d" if cmd == "freeion" else lf.DEFAULT_METHOD)
    b = opt("--basis", "relativistic")
    rel, so = opt("--rel", "x2c"), "--no-so" not in sys.argv
    suffix = ("" if rel == "none" else f"_{rel}") + ("_so" if so else "")
    if cmd == "freeion":
        res = lf.free_ion("Ni", 2, 8, method=method, basis=lf.BASIS_PRESETS.get(b, (b,))[0], relativity=rel,
                          spin_orbit=so)
        (OUT / f"nio_ligand_field_freeion_{method}_{b}{suffix}.json").write_text(json.dumps(summary(res), indent=1))
        return
    n, tip, roots = int(opt("--N", 6)), opt("--tip", "lanl2dz"), opt("--roots", "representative")
    res = lf.d_d_excitations("NiO", method, basis=basis_arg(b), nevpt2_roots=roots, relativity=rel, spin_orbit=so,
                             evjen_half_edge=n, tip_ecp=tip)
    tag = f"{method}_{b.replace('/', '+')}_N{n}" + ("" if tip == "lanl2dz" else f"_tip-{tip}") + \
        ("" if roots == "representative" else "_roots-all") + suffix
    (OUT / f"nio_ligand_field_{tag}.json").write_text(json.dumps(summary(res), indent=1))


if __name__ == "__main__":
    main()
