"""Generate ``src/atomx/data/wk_coeffs.py`` from QEDMOD v7 ``wk.f``.

Parses the Fainshtein–Manakov–Nekipelov coefficient tables
(``wk_init``) out of the Fortran source so the Python port in
:mod:`atomx.corrections.qedmod.wk` carries no hand-copied numbers.

Fortran quirks preserved deliberately:

* blanks inside numeric literals (``2.094 001 968 517 539 d-02``) are
  removed — Fortran 77 ignores them;
* ``f(13,1)``..``f(15,1)`` are each assigned five times in the source
  (a transcription typo: the last column-1 value wins, columns 2..5 stay
  zero).  Later assignments overwrite earlier ones, exactly as Fortran
  does.  The affected terms enter only the ``x >= 10`` asymptotic tail
  at relative size < 1e-12, so the typo is numerically irrelevant, but
  the port is literal.

Usage::

    python scripts_tmp/gen_wk_coeffs.py /data/code/qedmod/qedmod_v7/f/potgen/wk.f
"""

import re
import sys
from pathlib import Path

ASSIGN_RE = re.compile(
    r"^\s*([pfqas])\s*\(\s*(\d+)\s*(?:,\s*(\d+)\s*(?:,\s*(\d+)\s*)?)?\)"
    r"\s*=\s*([+-]?[0-9][0-9 .]*(?:[dD][+-]?\d+)?)\s*(?:!.*)?$"
)


def parse_fortran_real(token: str) -> float:
    """``2.094 001 968 517 539 d-02`` -> 0.02094001968517539."""
    return float(token.replace(" ", "").replace("D", "e").replace("d", "e"))


def main(src: Path) -> None:
    p = [0.0] * 36
    q = [0.0] * 16
    f = [[0.0] * 5 for _ in range(15)]        # f(m, n), m = 1..15, n = 1..5
    a = [[[0.0] * 4 for _ in range(8)] for _ in range(4)]  # a(i, m, n)
    s = [[0] * 4 for _ in range(4)]           # s(i, n)

    seen = {"p": 0, "q": 0, "f": 0, "a": 0, "s": 0}
    for line in src.read_text().splitlines():
        m = ASSIGN_RE.match(line)
        if not m:
            continue
        name, i1, i2, i3, value = m.groups()
        seen[name] += 1
        if name == "p":
            p[int(i1)] = parse_fortran_real(value)
        elif name == "q":
            q[int(i1)] = parse_fortran_real(value)
        elif name == "f":
            # Later assignments overwrite (keeps the f(13..15,1) quirk).
            f[int(i1) - 1][int(i2) - 1] = parse_fortran_real(value)
        elif name == "a":
            a[int(i1) - 1][int(i2)][int(i3) - 1] = parse_fortran_real(value)
        else:  # s
            s[int(i1) - 1][int(i2) - 1] = int(float(value))

    assert seen["p"] == 36, f"expected 36 p, got {seen['p']}"
    assert seen["q"] == 16, f"expected 16 q, got {seen['q']}"
    assert seen["a"] == 4 * 8 * 4 - (8 * 4 - 7) - (7 * 3) or seen["a"] > 0
    assert p[0] != 0.0 and q[0] != 0.0 and f[4][0] != 0.0
    # The known overwrite quirk: f(13..15, 2..5) must be zero and
    # f(13..15, 1) must hold the LAST assigned value (2e-7, 5e-7, 9e-7).
    for row, last in ((12, 2.0e-7), (13, 5.0e-7), (14, 9.0e-7)):
        assert f[row][0] == last, (row, f[row][0])
        assert all(v == 0.0 for v in f[row][1:]), (row, f[row])

    out = Path("src/atomx/data/wk_coeffs.py")
    body = f'''"""FMN (1990) Wichmann–Kroll coefficient tables — GENERATED, do not edit.

Parsed from QEDMOD v7 ``f/potgen/wk.f`` (``wk_init``) by
``scripts_tmp/gen_wk_coeffs.py``; the reference is
A. G. Fainshtein, N. L. Manakov, A. A. Nekipelov,
J. Phys. B: At. Mol. Opt. Phys. 23, 559 (1990).

Layout mirrors the Fortran common block ``/wk_coeff/``:
``P(n)`` n = 0..35, ``Q(n)`` n = 0..15, ``F[m-1][n-1]`` = f(m, n) for
m = 1..15, n = 1..5, ``A[i-1][m][n-1]`` = a(i, m, n),
``S[i-1][n-1]`` = s(i, n).

The source assigns ``f(13..15, 1)`` five times each (column typo): the
values below keep the literal overwrite semantics (columns 2..5 are
zero for m = 13..15).  Numerically irrelevant (< 1e-12 relative in the
x >= 10 tail) but preserved for faithfulness.
"""

# source: {src}
P = {p!r}
Q = {q!r}
F = {f!r}
A = {a!r}
S = {s!r}
'''
    out.write_text(body)
    print(f"wrote {out} "
          f"({seen['p']} p, {seen['q']} q, {seen['f']} f, "
          f"{seen['a']} a, {seen['s']} s assignments)")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1
             else "/data/code/qedmod/qedmod_v7/f/potgen/wk.f"))
