"""Frozen CORE65 geometry to fully decontracted SCAN XPS. No reference energies."""

import argparse
import json
import multiprocessing as mp
import os
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from docs.non_xas import uks, xps


def _model(xyz, shells, ion, grid):
    if grid not in (3, 4):
        raise ValueError("invalid quadrature")
    mf = xps.core.make_scf(xyz, shells, int(ion))
    if mf.mol.nao > 186:
        raise MemoryError("outside the 186 AO budget")
    mf.xc = "SCAN"
    mf.grids.level = grid
    mf.max_memory = mf.mol.max_memory = 2600
    return mf.to_uks() if ion else mf


def _share(ground, ion):
    """The packed Coulomb integrals depend on AO basis and geometry only."""
    from pyscf import gto

    a, b = ground.mol, ion.mol
    if (
        a.cart
        or b.cart
        or a.charge != 0
        or b.charge != 1
        or not np.array_equal(a.atom_charges(), b.atom_charges())
        or not np.array_equal(a.atom_coords(), b.atom_coords())
        or a._basis != b._basis
        or a.ao_labels() != b.ao_labels()
        or a.has_ecp()
        or b.has_ecp()
        or a.omega
        or b.omega
        or (a._atm[:, gto.NUC_MOD_OF] != gto.NUC_GAUSS).any()
        or (b._atm[:, gto.NUC_MOD_OF] != gto.NUC_GAUSS).any()
    ):
        raise ValueError("different basis, molecule or operator")
    n = a.nao * (a.nao + 1) // 2
    eri = ground._eri
    if eri is None or eri.shape != (n * (n + 1) // 2,) or eri.dtype != np.float64:
        raise ValueError("missing full eightfold Coulomb tensor")
    eri.flags.writeable = False
    ion._eri = eri


def _hole(g, u, site, shared):
    s = g.get_ovlp()
    np.testing.assert_array_equal(s, u.get_ovlp())
    np.testing.assert_allclose(u.get_hcore(), g.get_hcore(), atol=1e-10, rtol=0)
    if shared:
        _share(g, u)
    n = g.mol.nelectron
    core = (g.mo_occ == 2) & (g.mo_energy < -5)
    if core.sum() != sum(g.mol.atom_charges() > 1):
        raise ArithmeticError("incomplete occupied 1s")
    lo, hi = g.mol.aoslice_by_atom()[site, 2:]
    ref, weight, gap = xps.localize(g.mo_coeff[:, core], s, lo, hi)
    u.get_occ = lambda mo_energy, mo_coeff: uks.occupations(
        mo_energy, mo_coeff, s, ref, n
    )[0]
    one = np.asarray(g.make_rdm1()) * 0.5
    frozen = np.stack((one, one - np.outer(ref, ref)))
    e0 = float(u.energy_tot(dm=frozen))
    u.kernel(dm0=frozen.copy())
    c = u.mo_coeff
    occ, idx, overlap = uks.occupations(u.mo_energy, c, s, ref, n)
    if not u.converged or not np.array_equal(occ, u.mo_occ):
        raise ArithmeticError("SCF or occupation failure")
    if shared and u._eri is not g._eri:
        raise ArithmeticError("lost shared tensor")
    result = dict(
        atom_index=site,
        n_electrons=n - 1,
        energy_Ha=float(u.e_tot),
        frozen_energy_Ha=e0,
        gradient_Ha=float(np.linalg.norm(u.get_grad(c, occ))),
        trace_DS=np.trace(u.make_rdm1() @ s, axis1=1, axis2=2).tolist(),
        orthogonality=float(np.max(abs(c.transpose(0, 2, 1) @ s @ c - np.eye(len(s))))),
        gap=gap,
        initial_weight=weight,
        overlap=overlap,
        final_weight=float(xps.projection(c[1, :, idx], s, lo, hi)),
        cycles=u.cycles,
        s2=float(u.spin_square()[0]),
    )
    check_hole(result, n)
    return result


def check_hole(h, n):
    if not (
        h["n_electrons"] == n - 1
        and 0 <= h["gradient_Ha"] <= 1e-5
        and np.shape(h["trace_DS"]) == (2,)
        and np.max(np.abs(np.array(h["trace_DS"]) - [n // 2, n // 2 - 1])) <= 1e-7
        and 0 <= h["orthogonality"] <= 1e-7
        and h["gap"] >= 0.5
        and all(
            0.9 <= h[k] <= 1 + 1e-7
            for k in ("overlap", "initial_weight", "final_weight")
        )
        and np.isfinite([h["s2"], h["energy_Ha"], h["frozen_energy_Ha"]]).all()
        and h["s2"] >= 0.75 - 1e-7
    ):
        raise ArithmeticError("invalid spin, metric or beta hole")


def molecule(item, grid, shared=True):
    from pyscf import gto, lib

    lib.num_threads(1)
    name, cas, xyz, n = item
    shells = {
        a: gto.uncontract(gto.basis.load("def2-tzvp", a))
        for a in sorted({r.split()[0] for r in xyz.split(";")})
    }
    g = _model(xyz, shells, False, grid)
    g.kernel()
    initial = xps.core.verify(g, n)
    lines = {}
    for key, sites in xps.SITES[name].items():
        hs = []
        for i in sites:
            h = _hole(g, _model(xyz, shells, True, grid), i, shared)
            h["binding_eV"] = xps.core.binding(initial, h)
            hs.append(h)
        values = [h["binding_eV"] for h in hs]
        if np.ptp(values) > 0.01:
            raise ArithmeticError("inequivalent predicted sites")
        lines[key] = dict(holes=hs, binding_eV=float(np.mean(values)))
    return dict(cas=cas, initial=initial, lines=lines)


def sources():
    return xps.sources() | {
        "uks.py": xps.core.sha(uks.__file__),
        "xps_scf.py": xps.core.sha(__file__),
    }


def run(path, grid, nitrogen=False, shared=True):
    import pyscf

    start = time.monotonic()
    loads = [os.getloadavg()[0]]
    items = xps.inputs(path)
    selected = ["nitrogen"] if nitrogen else sorted(items, key=lambda k: -items[k][3])
    workers = 1 if nitrogen else 5
    results, failures = {}, {}
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        jobs = {k: pool.submit(molecule, items[k], grid, shared) for k in selected}
        for key, job in jobs.items():
            try:
                results[key] = job.result()
            except (ValueError, ArithmeticError, RuntimeError, MemoryError) as err:
                failures[key] = str(err)
            loads.append(os.getloadavg()[0])
            print(key, time.monotonic() - start, failures.get(key, "done"), flush=True)
    wall = time.monotonic() - start
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    peak = (
        workers * usage.ru_maxrss + resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    )
    if peak > 18 * 1024**2:
        raise MemoryError("18 GiB budget")
    return dict(
        sources=sources(),
        coordinates=xps.core.sha(path),
        pyscf=pyscf.__version__,
        grid=grid,
        shared=shared,
        workers=workers,
        cpu_ids=sorted(os.sched_getaffinity(0)),
        molecules=results,
        failures=failures,
        wall_s=wall,
        load=loads,
        child_cpu_s=usage.ru_utime + usage.ru_stime,
        peak_bound_KiB=peak,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--grid", type=int, choices=(3, 4), required=True)
    parser.add_argument("--nitrogen", action="store_true")
    parser.add_argument("--separate", action="store_true")
    args = parser.parse_args()
    data = run(args.geometry, args.grid, args.nitrogen, not args.separate)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
