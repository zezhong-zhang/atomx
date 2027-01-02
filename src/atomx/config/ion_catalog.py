"""Read-only seeds from the archived DHF campaign. See docs/spectra_strategy/results.md."""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass, field
from functools import lru_cache
from importlib.resources import files

from atomx.config.ionic import IonCandidates, _ion, reference_candidates
from atomx.config.parsing import parse_nr_shells

SEED_SHA256 = "c83812dd2299f8fa05960cf30ca9f1c2dd8e5995347db031d12ed95c16ec3d27"


@lru_cache(maxsize=1)
def _ranges():
    payload = files("atomx.config").joinpath("ion_seeds.csv").read_bytes()
    if hashlib.sha256(payload).hexdigest() != SEED_SHA256:
        raise ValueError("DHF campaign seed snapshot mismatch")
    data = csv.reader(payload.decode("ascii").splitlines())
    next(data)
    ranges = [[] for _ in range(119)]
    for n, lo, hi, status, job, alternate in data:
        ranges[int(n)].append((int(lo), int(hi), status, job, alternate))
    return tuple(map(tuple, ranges))


@dataclass(frozen=True)
class IonSeed:
    """An archived occupation, never an assigned level or a ground-state proof.

    Shells are ordered by (n,l), regardless of the historical coupling order.
    Inspect status before using. For unlisted systems the alternative, if
    present, is the competing neutral or ionic analogue. In a source conflict
    it is the competing full-shell entry. Neither is chosen using spectra.
    """

    Z: int
    charge: int
    status: str = field(init=False)
    selected: str = field(init=False)
    alternative: str = field(init=False)

    def __post_init__(self):
        z, q = _ion(self.Z, self.charge)
        object.__setattr__(self, "Z", z)
        object.__setattr__(self, "charge", q)
        for lo, hi, status, job, alternate in _ranges()[z - q]:
            if lo <= z <= hi:
                object.__setattr__(self, "status", status)
                object.__setattr__(self, "selected", job)
                object.__setattr__(self, "alternative", alternate)
                return
        raise ValueError(f"missing DHF seed for {(z, q)}")

    def candidates(
        self, *, accept_unlisted: bool = False, include_reference: bool = False
    ) -> IonCandidates:
        """Retain alternatives. Require explicit consent to use unlisted seeds.

        include_reference uses the declared P0 space and coupling order after
        checking that it covers all archived occupations of this ion.
        """
        if type(accept_unlisted) is not bool or type(include_reference) is not bool:
            raise TypeError("expected boolean seed policy flags")
        if self.status.startswith("unlisted") and not accept_unlisted:
            raise ValueError("unlisted ion requires accept_unlisted=True")
        configs = (
            (self.selected, self.alternative) if self.alternative else (self.selected,)
        )
        source = f"dhf/{SEED_SHA256}/{self.status}"
        if include_reference:
            ref = reference_candidates(self.Z, self.charge)

            def keys(configs):
                return {tuple(sorted(parse_nr_shells(c))) for c in configs}

            if not keys(configs) <= keys(ref.configurations):
                raise ValueError("reference space omits a campaign candidate")
            configs = ref.configurations
            source += "+" + ref.source
        return IonCandidates(self.Z, self.charge, configs, source)
