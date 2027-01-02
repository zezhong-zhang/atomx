"""ABBA check of N=17 plus a full d-shell and one-bath-per-orbital solve."""

import hashlib
import json
import os
import resource
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from atomx.embedding import dmft
from atomx.embedding import ed_dmft as ed


def run():
    if len(os.sched_getaffinity(0)) != 1 or any(
        os.environ.get(n) != "1"
        for n in (
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMBA_NUM_THREADS",
        )
    ):
        raise RuntimeError("requires one CPU and serial BLAS")
    epsilon = np.array([1.3, 0, 0, 1.3, 0]) - 56.0
    bath = np.array([-60.0, -61.0, -61.0, -60.0, -61.0])
    hybrid = np.array([2.0, 1.0, 1.0, 2.0, 1.0])
    slater = dmft.slater_from_UJ(8.0, 1.0)
    t0, cpu = time.perf_counter(), time.process_time()
    sol = ed.solve_ed(epsilon, bath, hybrid, slater, -4.0, spins=(0, 1))
    full = dict(
        wall=time.perf_counter() - t0,
        cpu=time.process_time() - cpu,
        N0=sol.N0,
        tied=sol.tied_sectors,
        energy_eV=sol.E0,
        occupancy=sol.n_d_imp,
        moment=sol.moment,
        load=os.getloadavg()[0],
        residue_sums=[float(r.sum()) for p, r in sol.poles_s.values()],
    )
    table = ed.interaction_table(ed.coulomb_cubic(slater))
    sectors = {}
    for n in (16, 19, 18, 17):
        _, h = ed.build_sector(n, epsilon, bath, hybrid, table)
        blocks, labels = connected_components(csr_matrix(h != 0), directed=False)
        dims = np.bincount(labels)
        sectors[n] = dict(
            count=int(blocks),
            size=len(h),
            largest=int(dims.max()),
            cubic_ratio=float(len(h) ** 3 / (dims**3).sum()),
            matrix_sha256=hashlib.sha256(h.tobytes()).hexdigest(),
        )
    # Paired spectral measures in the same determinant basis at N=17.
    seed = 3507
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=(2, len(h), 3))
    sources = (a + 1j * b) / np.sqrt(2 * len(h))
    paired = []
    for i, fn in enumerate(
        (np.linalg.eigh, ed._sector_eigh, ed._sector_eigh, np.linalg.eigh)
    ):
        t0, cpu = time.perf_counter(), time.process_time()
        e, v = fn(h)
        entry = dict(
            method=fn.__name__,
            wall=time.perf_counter() - t0,
            cpu=time.process_time() - cpu,
            load=os.getloadavg()[0],
            peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        amp = v.conj().T @ sources
        z = full["energy_eV"] - 4.0 + 0.5j
        g = amp.conj().T @ (amp / (z - e[:, None]))
        if not i:
            reference = e
            probe = g
        np.testing.assert_allclose(e, reference, rtol=0, atol=1e-9)
        np.testing.assert_allclose(g, probe, rtol=0, atol=1e-10)
        entry.update(
            max_energy_delta_eV=float(abs(e - reference).max()),
            max_matrix_delta_per_eV=float(abs(g - probe).max()),
        )
        paired.append(entry)
    return dict(
        solver_sha256=hashlib.sha256(Path(ed.__file__).read_bytes()).hexdigest(),
        numpy=np.__version__,
        affinity=sorted(os.sched_getaffinity(0)),
        seed=seed,
        sectors=sectors,
        full=full,
        paired=paired,
        controlled=max(full["load"], *[r["load"] for r in paired]) < 16,
    )


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, indent=2, allow_nan=False))
