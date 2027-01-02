"""Exact spectator factorization of real, static CI in a shared spinor basis.

Removing the same sorted pair a<b from a determinant fixes its residual
determinant and the sign of a_b a_a. A matrix element is a sum over *equal*
residual determinants. Only the ordered bra/ket pair labels enter the angular
map, even when the spectators differ. The one-body map uses single removals.
"""

from array import array
from collections import defaultdict
from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix

from atomx.angular import csf_hamiltonian as angular
from atomx.physics.csf.breit_ci import breit_terms

# Bound the incidence expansion before broadcasting. Larger spaces use the
# existing exact Slater-Condon implementation, without altering the CI space.
_MAX_REMOVALS = 300_000
_MAX_LINKS = 3_000_000


def _incidence(dets, labels):
    buckets = defaultdict(list)
    channels = {}
    for row, mask in enumerate(dets):
        bits = list(angular._bits(mask))
        for i, a in enumerate(bits):
            rem = mask ^ (1 << a)
            slot = channels.setdefault((a,), len(channels))
            buckets[rem].append((row, slot, 1 - 2 * (i & 1)))
            for j in range(i):
                b = bits[j]
                slot = channels.setdefault((b, a), len(channels))
                sign = 1 - 2 * ((i + j - 1) & 1)
                buckets[rem ^ (1 << b)].append((row, slot, sign))
    # Residual electron number already distinguishes single from double removals.
    count = sum(len(v) ** 2 for v in buckets.values())
    if count > _MAX_LINKS:
        return None
    by_size = defaultdict(list)
    for v in buckets.values():
        by_size[len(v)].extend(v)
    rows = np.empty(count, dtype=np.int32)
    cols = np.empty_like(rows)
    signs = np.empty(count, dtype=np.int8)
    pairs = np.empty(count, dtype=np.int64)
    start = 0
    for n, group in by_size.items():
        row, slot, phase = np.asarray(group, dtype=np.int64).T.reshape(3, -1, n)
        end = start + len(group) * n
        shape = (-1, n, n)
        rows[start:end].reshape(shape)[:] = row[:, :, None]
        cols[start:end].reshape(shape)[:] = row[:, None, :]
        signs[start:end].reshape(shape)[:] = phase[:, :, None] * phase[:, None, :]
        pairs[start:end].reshape(shape)[:] = (
            slot[:, :, None] * len(channels) + slot[:, None, :]
        )
        start = end
    codes, inverse = np.unique(pairs, return_inverse=True)
    if len(codes) > 400_000:
        return None
    states = tuple(channels)
    # A pi rotation about y takes |jm> to (-1)^(j-m)|j,-m>.
    # Both operators are scalars. Reverse the magnetic projections only,
    # preserving the order of all four radial labels even within a shell.
    position = {label: i for i, label in enumerate(labels)}
    opposite = [position[n, k, -m] for n, k, m in labels]
    phase = [1 - 2 * (((angular.twoj(k) - m) // 2) & 1) for _, k, m in labels]
    flipped = [tuple(opposite[i] for i in state) for state in states]
    factors = [phase[v[0]] * (phase[v[1]] if len(v) == 2 else 1) for v in states]
    unique = []
    phases = np.ones(len(codes), dtype=np.int8)
    for k, code in enumerate(codes.tolist()):
        i, j = divmod(code, len(states))
        if flipped[i] < states[i]:
            unique.append((flipped[i], flipped[j]))
            phases[k] = factors[i] * factors[j]
        else:
            unique.append((states[i], states[j]))
    index = inverse.ravel().astype(np.int32)
    signs *= phases[index]
    return rows, cols, signs, index, unique


def _coefficients(unique, labels, operator):
    keys = {}
    offsets, columns, data = array("i", [0]), array("i"), array("d")
    for left, right in unique:
        if len(left) == 1:
            n, k, m = labels[left[0]]
            p, kp, mp = labels[right[0]]
            if operator is angular._radial_terms and (k, m) == (kp, mp):
                columns.append(keys.setdefault(("h", n, k, p), len(keys)))
                data.append(1.0)
        else:
            a, b = left
            c, d = right
            for x, y, sign in ((c, d, 1.0), (d, c, -1.0)):
                for key, value in operator(a, b, x, y, sign, labels):
                    columns.append(keys.setdefault(key, len(keys)))
                    data.append(value)
        offsets.append(len(data))
    mat = csr_matrix(
        (
            np.frombuffer(data, dtype=np.float64),
            np.frombuffer(columns, dtype=np.int32),
            np.frombuffer(offsets, dtype=np.int32),
        ),
        shape=(len(unique), len(keys)),
    )
    mat.sum_duplicates()
    return tuple(keys), mat


@lru_cache(maxsize=2)
def _plan(sectors, labels):
    """Share angular rows across J/parity sectors with identical spinor layouts."""
    ordering = {}
    links = []
    count = 0
    for dets in sectors:
        slot = _incidence(dets, labels)
        if slot is None:
            return None
        rows, cols, signs, index, unique = slot
        count += len(rows)
        if count > _MAX_LINKS:
            return None
        mapping = np.fromiter(
            (ordering.setdefault(x, len(ordering)) for x in unique),
            dtype=np.int32,
            count=len(unique),
        )
        links.append((rows, cols, signs, mapping[index]))
    if len(ordering) > 200_000:
        return None
    return (
        links,
        _coefficients(ordering, labels, angular._radial_terms),
        _coefficients(ordering, labels, breit_terms),
    )


def _apply(plan, evaluate):
    keys, matrix = plan
    radial = np.asarray([evaluate(k) for k in keys])
    if (
        radial.shape != (len(keys),)
        or not np.isrealobj(radial)
        or not np.isfinite(radial).all()
    ):
        raise ValueError("expected finite real static radial integrals")
    return matrix @ radial


def block_matrices(blocks, evaluate_integral, *, max_determinants, breit_evaluator):
    """Evaluate ordered real DC or DCB blocks. All radial data are local to this build."""
    blocks = tuple(blocks)
    prepared = []
    layouts = defaultdict(list)
    for signatures in blocks:
        j2 = int(signatures[0].total_J2)
        groups = defaultdict(list)
        for sig in signatures:
            if int(sig.total_J2) != j2:
                raise angular.ExactCISpaceError("need a single J block")
            groups[sig.pattern].append(sig)
        patterns, dets, _, labels = angular._block_basis(
            tuple(groups), j2, max_determinants
        )
        n = dets[0].bit_count() if dets else 0
        use = (
            len(dets) >= 64
            and n > 0
            and len(dets) * n * (n + 1) // 2 <= _MAX_REMOVALS
            and all(m.bit_count() == n for m in dets)
        )
        if use:
            layouts[labels].append(dets)
        prepared.append((patterns, labels, groups, j2, len(dets), use))

    # Keep one layout resident. Large or interleaved layouts can be revisited
    # without sharing values with other radial snapshots.
    positions = defaultdict(int)
    current = plan = None
    for signatures, (patterns, labels, groups, j2, dim, use) in zip(
        blocks, prepared, strict=True
    ):
        if use and current != labels:
            current = labels
            plan = _plan(tuple(layouts[labels]), labels)
            if plan is not None:
                links, dc, breit = plan
                values = _apply(dc, evaluate_integral)
                if breit_evaluator is not None:
                    values += _apply(breit, breit_evaluator)
        if not use or plan is None:
            yield angular.exact_block_matrix(
                signatures,
                evaluate_integral,
                max_determinants=max_determinants,
                breit_evaluator=breit_evaluator,
            )
            continue
        projection, perm = angular._block_projection(
            signatures, groups, patterns, j2, True
        )
        rows, cols, signs, index = links[positions[labels]]
        positions[labels] += 1
        det = csr_matrix((signs * values[index], (rows, cols)), shape=(dim, dim))
        h = (projection.T @ (det @ projection)).toarray()[np.ix_(perm, perm)]
        yield 0.5 * (h + h.T)
