"""Shared rank-zero tensor lifting for real CI eigenvectors."""

from collections import defaultdict

import numpy as np
from scipy.sparse import csr_matrix

from atomx.angular.csf_hamiltonian import csf_signature, one_body_tensor_terms


def _candidates(csfs, signatures):
    """A scalar can remove and insert only an electron with the same kappa.

    Group by the spectator occupation, keeping distinct coupling trees as
    separate rows. Identical occupations share several possible spectators,
    but each CSF pair must enter the reduced-tensor kernel exactly once.
    """
    buckets = defaultdict(list)
    for j, sig in enumerate(signatures):
        pattern = tuple(shell for shell in sig.pattern if shell[2])
        previous = set()
        for h, (n, k, q) in enumerate(pattern):
            residual = ((n, k, q - 1),) if q > 1 else ()
            spectators = pattern[:h] + residual + pattern[h + 1 :]
            group = buckets[sig.total_J2, csfs[j].parity, k, spectators]
            previous.update(group)
            group.append(j)
        for i in sorted(previous):
            yield i, j
        yield j, j


def scalar_expectations(csfs, mixing, keys, radials):
    """Return each radial scalar's expectation per column of real CI mixing.

    All operators share the supplied ordered (n, kappa) keys and orthonormal
    CSF basis. Only the same-kappa radial blocks enter the angular lift.
    No normalization, state selection or small-coefficient cutoff is applied.
    """
    if not radials:
        return {}
    csfs, keys = tuple(csfs), tuple(keys)
    index = {key: i for i, key in enumerate(keys)}
    if len(index) != len(keys):
        raise ValueError("duplicate radial orbital key")
    c = np.asarray(mixing)
    if (
        c.ndim != 2
        or c.shape[0] != len(csfs)
        or c.dtype.kind not in "fiu"
        or not np.isfinite(c).all()
    ):
        raise ValueError("finite real mixing columns required in CSF order")
    matrices = np.stack(list(radials.values()))
    if (
        matrices.shape != (len(radials), len(keys), len(keys))
        or matrices.dtype.kind not in "fiu"
        or not np.isfinite(matrices).all()
        or not np.array_equal(matrices, matrices.transpose(0, 2, 1))
    ):
        raise ValueError(
            "finite real symmetric radial matrices required in orbital order"
        )
    signatures = [csf_signature(csf) for csf in csfs]
    for sig in signatures:
        for n, k, q in sig.pattern:
            if q and (n, k) not in index:
                raise ValueError(f"missing radial orbital {(n, k)}")

    rows, columns, dests, sources, factors = [], [], [], [], []
    for i, j in _candidates(csfs, signatures):
        bra, ket = signatures[i], signatures[j]
        for dest, src, angular in one_body_tensor_terms(bra, ket, 0):
            if dest[1] != src[1]:
                continue
            rows.append(i)
            columns.append(j)
            dests.append(index[dest])
            sources.append(index[src])
            factors.append(angular * np.sqrt(2 * abs(dest[1]) / (bra.total_J2 + 1)))
    # On a real diagonal expectation the lower triangle contributes the
    # same as its transpose. Build one sparse upper triangle per operator.
    weights = np.asarray(factors) * np.where(np.equal(rows, columns), 1.0, 2.0)
    lifted = matrices[:, dests, sources] * weights
    out = {}
    for name, values in zip(radials, lifted, strict=True):
        operator = csr_matrix((values, (rows, columns)), shape=(len(csfs), len(csfs)))
        out[name] = np.einsum("ik,ik->k", c, operator @ c)
    return out
