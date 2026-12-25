"""Generate ``src/atomx/data/fse_tables.py`` from QEDMOD v7 ``fse_dat.f``.

The QEDMOD v7 FSE tables (Shabaev–Tupitsyn–Yerokhin, PRA 88, 012513 (2013))
are stored as explicit Fortran assignments::

    FSE   (  3, -1, 1, 1) =         7.5044932215 d0
    FSEfns( 10, -1, 1, 1) =        -0.0000332422 d0 !# Fermi    3.005 fm

so a regex parse is exact.  Only the FSE / FSEfns lines are consumed
(errtot uncertainty lines are skipped — QEDMOD's ``FSE_dat`` never reads
them for values).

Storage convention (kept identical to the Fortran):
* ``FSE_PNT[(z, kappa, n1, n2)]`` — point-nucleus table.  For ``kappa == -1``
  the leading Bethe-logarithm term ``(4/3)·(−2)·ln(Z/acl)`` is SUBTRACTED
  in the table (``acl = 137.0359895``) and must be added back after
  interpolation, exactly as ``FSE_dat`` does.
* ``FSE_FNS[(z, kappa, n1, n2)]`` — finite-nuclear-size correction
  (Fermi-model radii as tabulated); already a plain correction, no log
  convention.

Run: ``.venv/bin/python -I scripts_tmp/gen_fse_tables.py``
"""

import re

SRC = "/data/code/qedmod/qedmod_v7/f/potgen/fse_dat.f"
OUT = "/data/code/atomx/src/atomx/data/fse_tables.py"

PAT = {
    "FSE_PNT": re.compile(
        r"^\s*FSE\s*\(\s*(\d+)\s*,\s*(-?\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)"
        r"\s*=\s*([-+0-9.eEdD]+)\s*d?0?\s*(?:!.*)?$"),
    "FSE_FNS": re.compile(
        r"^\s*FSEfns\s*\(\s*(\d+)\s*,\s*(-?\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)"
        r"\s*=\s*([-+0-9.eEdD]+)\s*d?0?\s*(?:!.*)?$"),
}


def main():
    tables = {name: {} for name in PAT}
    with open(SRC) as fh:
        for line in fh:
            for name, pat in PAT.items():
                m = pat.match(line)
                if m:
                    z, kappa, n1, n2 = (int(m.group(i)) for i in range(1, 5))
                    val = float(m.group(5).replace("D", "E").replace("d", "e"))
                    key = (z, kappa, n1, n2)
                    if key in tables[name]:
                        raise RuntimeError(f"duplicate {name} entry {key}")
                    tables[name][key] = val
                    break

    for name, tab in tables.items():
        zs = sorted({k[0] for k in tab})
        ks = sorted({k[1] for k in tab})
        print(f"{name}: {len(tab)} entries, z={zs[0]}..{zs[-1]}, "
              f"kappa={ks}")

    with open(OUT, "w") as out:
        out.write('"""FSE self-energy matrix-element tables (Shabaev-Tupitsyn-Yerokhin).\n\n')
        out.write("GENERATED FILE - do not edit by hand.  Regenerate with\n")
        out.write("``scripts_tmp/gen_fse_tables.py`` from the QEDMOD v7 source\n")
        out.write("``f/potgen/fse_dat.f`` (programmatic parse, no transcription).\n\n")
        out.write("Reference: V. M. Shabaev, I. I. Tupitsyn, V. A. Yerokhin,\n")
        out.write("Phys. Rev. A 88, 012513 (2013); tables as distributed with\n")
        out.write("QEDMOD v7 (Comput. Phys. Commun. 189, 175 (2015)).\n\n")
        out.write("Storage convention is identical to the Fortran source:\n")
        out.write("* keys are ``(z, kappa, n1, n2)``; missing keys are the\n")
        out.write("  interpolation ``holes`` (treated as absent, not zero,\n")
        out.write("  by the ported Newton interpolation).\n")
        out.write("* for ``kappa == -1`` the term ``(4/3)*(-2)*ln(z/ACL)``\n")
        out.write("  is SUBTRACTED in the table (``ACL = 137.0359895``, the\n")
        out.write("  1995 CODATA c used by QEDMOD v7) and must be added back\n")
        out.write("  after interpolation - see ``atomx.corrections.qedmod.fse``.\n\n")
        out.write('"""\n\n')
        out.write("ACL = 137.0359895\n\n")
        for name, tab in tables.items():
            out.write(f"{name} = {{\n")
            for key in sorted(tab):
                out.write(f"    {key!r}: {tab[key]!r},\n")
            out.write("}\n\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
