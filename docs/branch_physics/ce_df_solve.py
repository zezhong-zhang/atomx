"""Device-resident D2 singlet Hessians and common-shift TDHF solves.

Use the same affine symmetric pencil as ce_joint_light. Keep factors,
Gram blocks and all dense solves on the device. Only Krylov vectors and
small projected systems visit the CPU. Reapply the full two time orders
with the unreduced DF factors independently of the projected solve.
"""

from __future__ import annotations

from time import perf_counter

import numpy as np

from atomx.numerics.df_response import ResidentResponse
from docs.branch_physics import ce_joint_light, ce_light, ce_modes


def columns(x, indices):
    import torch

    return x.flatten(1).index_select(1, torch.as_tensor(indices, device=x.device))


def blocks(line, lines, direct, oo, vv):
    """(ij|ab) from three-index factors and (ib|ja) from all four irreps."""
    import torch

    plus = 4 * direct[line.k]
    minus = torch.empty_like(plus)
    for a, row in enumerate(line.slices):
        i, u = line.occ[a], line.vir[a]
        for b, col in enumerate(line.slices[: a + 1]):
            j, v = line.occ[b], line.vir[b]
            if not len(i) * len(j) * len(u) * len(v):
                continue
            ij = columns(oo, (i[:, None] * oo.shape[-1] + j).ravel())
            ab = columns(vv, (u[:, None] * vv.shape[-1] + v).ravel())
            shape = (len(i), len(u), len(j), len(v))
            kernel = (ij.T @ ab).view(len(i), len(j), len(u), len(v)).transpose(1, 2)
            g = line.k ^ a ^ b
            other = lines[g].slices
            crossed = (
                direct[g][other[a], other[b]]
                .view(len(i), len(v), len(j), len(u))
                .transpose(1, 3)
            )
            plus[row, col].view(shape).sub_(kernel).sub_(crossed)
            torch.sub(crossed, kernel, out=minus[row, col].view(shape))
            if a != b:
                plus[col, row].copy_(plus[row, col].T)
                minus[col, row].copy_(minus[row, col].T)
    gap = torch.as_tensor(line.gap, device=oo.device)
    for matrix in (plus, minus):
        matrix.diagonal().add_(gap)
    return plus, minus


def cholesky(a):
    import torch

    if not (a - a.mT).abs().amax().item() < 1e-10:
        raise ValueError("nonfinite or asymmetric Hessian")
    factor, info = torch.linalg.cholesky_ex(a)
    if info.any().item():
        raise ArithmeticError("unstable or above first pole")
    return factor


def solve(plus, minus, fo, d, u, bath, w, inv_mass):
    """One positive edge factor for every requested shift, no interpolation."""
    import torch

    n, r = len(plus), len(bath)
    omega = torch.as_tensor(w, device=d.device)
    edge = float(np.max(w * w))
    unit = torch.eye(n, device=d.device, dtype=d.dtype)
    li = torch.linalg.solve_triangular(cholesky(minus), unit, upper=False)
    im = li.T @ li
    del li, unit
    bath_blocks = bath.expand(len(w), r, r).clone()
    bath_blocks.diagonal(dim1=1, dim2=2).sub_((omega.square() / inv_mass)[:, None])
    external = torch.cholesky_solve(
        -u.expand(len(w), r)[..., None], cholesky(bath_blocks)
    )
    a = d.new_empty(n + r, n + r)
    torch.add(plus, im, alpha=-edge, out=a[:n, :n])
    a[n:, :n] = -2 * fo
    a[:n, n:] = -2 * fo.T
    a[n:, n:] = bath_blocks[np.argmax(w * w)]
    l = cholesky(a)
    del a

    def lower(b):
        return torch.linalg.solve_triangular(l, b, upper=False)

    def upper(b):
        return torch.linalg.solve_triangular(l.T, b, upper=True)

    def apply(v):
        z = upper(torch.as_tensor(v[:, None], device=d.device))
        z[:n] = im @ z[:n]
        z[n:] /= inv_mass
        return lower(z)[:, 0].cpu().numpy()

    source = -torch.cat((d, u / 2))
    rhs = lower(source[:, None])[:, 0].cpu().numpy()
    y, report = ce_joint_light._project(apply, rhs, edge - w * w)
    roots = upper(torch.as_tensor(y, device=d.device))
    z = roots[:n]
    m = (im @ z) * omega
    return (
        *(x.cpu().numpy() for x in (z.T, m.T, 2 * roots[n:].T, external[..., 0])),
        report,
    )


def estimate_bytes(data, lines):
    """Serial axes. Four Grams, up to 12 square work arrays and 6 GiB scratch."""
    n = max(len(line.gap) for line in lines) + len(data["fo"])
    factors = sum(data[k].nbytes for k in ("oo", "ov", "vv", "fo", "ft", "dipole"))
    return int(
        factors
        + 8 * (12 * n * n + sum(len(line.gap) ** 2 for line in lines))
        + 6 * 2**30
    )


def driven(data, w, *, device="cuda", observer=None):
    """Solve on one explicit torch device. observer sees full roots for an AO audit."""
    import torch

    if not (w.ndim == 1 and len(w) and w.dtype == np.float64 and np.isfinite(w).all()):
        raise ValueError("expected real, finite frequencies in Hartree")
    t = perf_counter()
    lines = [ce_light.Sector(data["labels"], data["gaps"], k) for k in range(4)]
    ids = ce_light.axes(lines, data["dipole"])
    size = estimate_bytes(data, lines)
    cuda = torch.device(device).type == "cuda"
    if cuda:
        free, total = torch.cuda.mem_get_info(device)
        allocated = torch.cuda.memory_allocated(device)
        cached = torch.cuda.memory_reserved(device)
        if size > min(34 * 2**30, free + cached - 2 * 2**30):
            raise MemoryError(
                f"need {size} bytes for resident solve, {allocated} allocated"
            )
        torch.cuda.reset_peak_memory_stats(device)

    def clock():
        if cuda:
            torch.cuda.synchronize(device)
        return perf_counter()

    inv_mass = ce_light.inverse_mass(float(data["cell"]))
    r = ResidentResponse(data, axes=ce_modes._AXES, inv_mass=inv_mass, device=device)

    def gram(line):
        f = columns(r.ov, line.indices)
        return f.T @ f

    direct = [gram(line) for line in lines]
    first = clock()
    print("Gram", first - t, flush=True)
    roots, krylov = [], []
    for axis, sector in enumerate(ids):
        line = lines[sector]
        plus, minus = blocks(line, lines, direct, r.oo, r.vv)
        fo = columns(r.fo, line.indices)
        d = columns(r.dipole, line.indices)[axis]
        u = r.axes[axis].repeat(len(fo) // 3)
        z, m, p, q, report = solve(plus, minus, fo, d, u, r.hessian, w, inv_mass)
        del plus, minus
        full = np.zeros((2, len(w), *data["gaps"].shape))
        full.reshape(2, len(w), -1)[:, :, line.indices] = z, m
        roots.append((full, p, q))
        krylov.append(report)
        print("solved", axis, report["dimension"], clock() - t, flush=True)
    direct.clear()
    second = clock()
    terms, checks = [], []
    for axis, (full, p, q) in enumerate(roots):
        tensor, report = r.check(axis, w, *full, p, q)
        terms.append(tensor)
        checks.append(report)
    result = np.stack(terms, axis=2)
    stop = clock()
    report = dict(
        sizes=[len(line.gap) for line in lines],
        irreps=ids,
        omega_Ha=w.tolist(),
        gram_s=first - t,
        solve_s=second - first,
        check_s=stop - second,
        estimate_bytes=size,
        krylov=krylov,
        axes=checks,
        torch=str(torch.__version__),
        device=torch.cuda.get_device_name(device) if cuda else "cpu",
        cuda=torch.version.cuda if cuda else None,
        peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if cuda else 0,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if cuda else 0,
    )
    if observer is not None:
        observer(roots, result)
    return result, report
