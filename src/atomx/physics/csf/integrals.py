"""CI on a fixed, external real Dirac–Coulomb integral table in Hartree."""

from dataclasses import dataclass, field
from hashlib import sha256
from numbers import Integral, Real
from types import MappingProxyType

import numpy as np

from atomx.angular.csf_hamiltonian import MAX_BLOCK_DETERMINANTS, exact_block_matrix
from atomx.angular.recoupling import l_of_kappa, twoj_of_kappa
from atomx.physics.csf.radial_symmetry import canonical_static_radial_key


def _integer(x):
    if isinstance(x, bool) or not isinstance(x, Integral):
        raise ValueError("expected an integer radial label")
    return int(x)


def _orbital(key):
    n, k = map(_integer, key)
    if not k or n <= l_of_kappa(k):
        raise ValueError(f"invalid bound orbital {key}")
    return n, k


def _representative(key):
    if len(key) == 4 and key[0] == "h":
        _, a, k, c = key
        x, k = _orbital((a, k))
        y, _ = _orbital((c, k))
        label = ("h", x, k, y)
    elif len(key) == 6 and key[0] == "r":
        order = _integer(key[1])
        a, c, b, d = map(_orbital, key[2:])
        for x, y in ((a, c), (b, d)):
            ja, jb = twoj_of_kappa(x[1]), twoj_of_kappa(y[1])
            if (
                not abs(ja - jb) <= 2 * order <= ja + jb
                or (l_of_kappa(x[1]) + l_of_kappa(y[1]) + order) % 2
            ):
                raise ValueError(f"forbidden electric multipole {key}")
        label = ("r", order, a, c, b, d)
    else:
        raise ValueError("only real static Dirac h and Coulomb r keys are supported")
    return canonical_static_radial_key(label)[0]


@dataclass(frozen=True, init=False, eq=False)
class StaticCIIntegrals:
    """Exchange a single fixed table between atomic CI calculations.

    Supply (key, value_Ha) entries with keys ('h', n_a, kappa, n_c)
    or ('r', rank, a, c, b, d). Each orbital is (n, kappa). The Coulomb
    pairs (a,c) and (b,d) are densities on coordinates 1 and 2. Supply one
    representative per symmetry orbit, including explicit physical zeros.
    Use a distinct source identity for each nuclear, radial and operator
    snapshot. The digest includes all labels, signed values and the source.

    The input defines an orthonormal spinor *model* with the rest energy
    subtracted. The producer must separately verify the physical metric.
    This interface cannot repair a nonorthogonal basis or evaluate a shift
    for an absent integral. It provides no default nucleus, Breit or QED.
    """

    source: str
    digest: str
    _values: MappingProxyType = field(repr=False)

    def __init__(self, entries, *, source: str):
        if not isinstance(source, str) or not source.strip():
            raise ValueError("supply the integral source identity")
        table = {}
        for key, value in entries:
            label = _representative(key)
            if label in table:
                raise ValueError(f"duplicate symmetry representative {label}")
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not np.isfinite(float(value))
            ):
                raise ValueError(f"expected a finite real integral at {label}")
            table[label] = float(value)
        if not table:
            raise ValueError("empty integral table")
        h = sha256(repr(("DC-Ha-v1", source)).encode())
        for label, v in sorted(table.items()):
            h.update(repr((label, v.hex())).encode())
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "digest", h.hexdigest())
        object.__setattr__(self, "_values", MappingProxyType(table))

    def __len__(self):
        return len(self._values)

    def __getitem__(self, key):
        return self._values[_representative(key)]

    def block(self, signatures, *, max_determinants=MAX_BLOCK_DETERMINANTS):
        """Project in the supplied coupling order, retaining every signed term."""
        signatures = tuple(signatures)
        labels = {
            (
                s.total_J2,
                sum(q for _, _, q in s.pattern),
                sum(l_of_kappa(k) * q for _, k, q in s.pattern) % 2,
            )
            for s in signatures
        }
        if len(labels) != 1 or len(set(signatures)) != len(signatures):
            raise ValueError(
                "expected one nonempty N, J, parity block of distinct CSFs"
            )
        if _integer(max_determinants) <= 0:
            raise ValueError("positive determinant budget required")
        # Angular projection requests canonical keys. Missing rows must raise,
        # even if a partial input happens to omit only small integrals.
        return exact_block_matrix(
            signatures,
            self._values.__getitem__,
            radial_symmetry=True,
            max_determinants=max_determinants,
        )
