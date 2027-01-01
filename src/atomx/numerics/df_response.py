"""Batched, real FP64 action of a supplied singlet DF response on CPU or CUDA.

The caller supplies a single canonical orbital frame, the applied dipoles,
and a harmonic dipole bath in atomic units. No irreps or projected Hessians
are used for verification. A finite-frequency one-spin density has two
distinct time orders, dP_vo = (z + m).T and dP_ov = z - m. Both enter
2 J[dP] - K[dP], including the crossed exchange and the signed active block.
"""

from __future__ import annotations

import numpy as np


def _array(name, value, shape):
    a = np.asarray(value)
    if a.dtype != np.float64 or a.shape != shape:
        raise ValueError(f"expected real float64 {name} of shape {shape}")
    return np.ascontiguousarray(a)


def _sandwich(left, packed, right, count):
    """Sum left[P] @ amplitude[f] @ right[P] without replicating either.

    The amplitudes are packed as (inner, f * inner'). Fold P and the
    outside row together for a single GEMM, then fold f into the row
    for batched right multiplication. Only the final sum needs a transpose.
    """
    n, rows, _ = left.shape
    work = left.flatten(0, 1) @ packed
    result = (work.reshape(n, rows * count, -1) @ right).sum(0)
    return result.reshape(rows, count, -1).transpose(0, 1)


class ResidentResponse:
    """Load one stationary frame on an explicit torch device, once per geometry.

    NumPy arrays are copied. Already resident contiguous torch oo, ov, vv
    tensors are borrowed, and must remain unchanged for this entire solve.
    All three share the same whitened auxiliary index P. The frame
    contains oo[P,i,j], ov[P,i,a], vv[P,a,b], active[t,a], gaps[i,a],
    dipole[3,i,a], bare[3,t,u], fo[r,i,a], ft[r,t,u] and hessian[r,s].
    Axes are the rows of the lab-to-local rotation and r indexes lab
    components of the polarizable sites, three per site. inv_mass multiplies
    the identity in the inverse bath mass. Use the exposed device tensors
    read-only, e.g. for the paired projected solve. Do not reuse after any
    change of basis, orbitals or bath. Complex or broadened poles are outside
    this kernel. Scratch scales with the auxiliary block and frequency count.
    """

    def __init__(self, data, *, axes, inv_mass, device, block_size=12):
        if type(block_size) is not int or block_size <= 0:
            raise ValueError("expected a positive integer auxiliary block size")
        if not isinstance(inv_mass, (float, np.floating)) or not (
            np.isfinite(inv_mass) and inv_mass > 0
        ):
            raise ValueError("expected a positive finite inverse mass")
        axes = _array("axes", axes, (3, 3))
        if not np.allclose(axes @ axes.T, np.eye(3), atol=1e-12, rtol=0):
            raise ValueError("expected orthonormal Cartesian axes")
        no, nv = data["gaps"].shape
        n, r, t = (len(data[key]) for key in ("ov", "fo", "active"))
        if min(no, nv, n, r, t) < 1 or r % 3 or not np.all(data["gaps"] > 0):
            raise ValueError("invalid DF response dimensions or gap")
        shapes = dict(
            gaps=(no, nv),
            oo=(n, no, no),
            ov=(n, no, nv),
            vv=(n, nv, nv),
            active=(t, nv),
            fo=(r, no, nv),
            ft=(r, t, t),
            dipole=(3, no, nv),
            bare=(3, t, t),
            hessian=(r, r),
        )
        import torch

        self._torch = torch
        self.block_size = block_size
        self.inv_mass = float(inv_mass)
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("expected CPU or CUDA device")
        self.axes = torch.tensor(axes, device=self.device)
        self.device = self.axes.device
        limits = []
        for key, shape in shapes.items():
            a = data[key]
            if key in {"oo", "ov", "vv"} and torch.is_tensor(a):
                if not (
                    a.shape == shape
                    and a.dtype == torch.float64
                    and a.device == self.device
                    and a.is_contiguous()
                    and not a.requires_grad
                ):
                    raise ValueError(
                        f"expected a contiguous resident float64 {key} of shape {shape}"
                    )
            else:
                a = torch.tensor(_array(key, a, shape), device=self.device)
            setattr(self, key, a)
            # Check even entries unreachable from a particular drive, without
            # allocating elementwise masks the size of the virtual factors.
            limits.extend(torch.aminmax(a))
        if not torch.isfinite(torch.stack(limits)).all():
            raise ValueError("nonfinite response frame")

    def _load(self, name, value, shape):
        a = _array(name, value, shape)
        if not np.isfinite(a).all():
            raise ValueError(f"nonfinite {name}")
        return self._torch.tensor(a, device=self.device)

    def _pair(self, z, m):
        if np.ndim(z) != 3 or len(z) == 0:
            raise ValueError("expected a nonempty frequency batch")
        shape = (len(z), *self.gaps.shape)
        return self._load("z", z, shape), self._load("m", m, shape)

    def _action(self, z, m):
        torch = self._torch
        nf, _, nv = z.shape
        na = len(self.active)
        xy = torch.cat((z + m, z - m))
        forward = xy.transpose(0, 1).flatten(1)
        reverse = xy.flatten(0, 1).T
        exchange = torch.zeros_like(xy)
        field = torch.zeros_like(z)
        h = z.new_zeros((nf, na, na))
        k = torch.zeros_like(h)
        for start in range(0, len(self.ov), self.block_size):
            sl = slice(start, start + self.block_size)
            b, r, v = self.oo[sl], self.ov[sl], self.vv[sl]
            weights = 4 * (z.flatten(1) @ r.flatten(1).T)
            field.add_((weights @ r.flatten(1)).reshape_as(z))
            exchange.sub_(_sandwich(b, forward, v, 2 * nf))
            crossed = _sandwich(r, reverse, r, 2 * nf)
            exchange[:nf].sub_(crossed[nf:])
            exchange[nf:].sub_(crossed[:nf])
            av = self.active @ v
            ia = r @ self.active.T
            h.add_((weights @ av.flatten(1)).reshape(nf, na, nv) @ self.active.T)
            leg = _sandwich(av, reverse, ia, 2 * nf)
            k.sub_(leg[:nf] + leg[nf:].transpose(1, 2))
        return field + exchange[:nf], field + exchange[nf:], h, k

    def contract(self, z, m):
        """Return (VO.T, OV, active direct, active exchange), frequency first."""
        result = self._action(*self._pair(z, m))
        return tuple(a.cpu().numpy() for a in result)

    def check(self, axis, w, z, m, p, external):
        """Verify every unprojected driven solution, returning terms and reports.

        w is a vector in Hartree. z and m have shape (nf, no, nv), p and
        external have shape (nf, r). The five returned active matrices per
        frequency are bare, exterior-only, direct, exchange and feedback.
        """
        if type(axis) is not int or axis not in range(3):
            raise ValueError("invalid Cartesian axis")
        torch = self._torch
        z, m = self._pair(z, m)
        nf, nr = len(z), len(self.fo)
        omega = self._load("frequency", w, (nf,))
        p = self._load("p", p, (nf, nr))
        external = self._load("external", external, (nf, nr))
        iq, qi, h, k = self._action(z, m)
        x, y = z + m, z - m
        f = self.fo.flatten(1)
        d = self.dipole[axis]
        u = self.axes[axis].repeat(nr // 3)
        pot = (p @ f).reshape_as(z)
        pole = omega[:, None].square() / self.inv_mass
        delta = omega[:, None, None]

        def norm(a):
            return torch.linalg.vector_norm(a.flatten(1), dim=1)

        residuals = torch.stack(
            [
                norm((self.gaps - delta) * x + d + iq - pot),
                norm((self.gaps + delta) * y + d + qi - pot),
                norm(p @ self.hessian.T - pole * p - 4 * (z.flatten(1) @ f.T) + u),
                norm(external @ self.hessian.T - pole * external + u),
            ],
            dim=1,
        )
        classical = -(external @ self.ft.flatten(1)).reshape_as(h)
        induced = -(p @ self.ft.flatten(1)).reshape_as(h)
        terms = (
            torch.stack(
                [self.bare[axis].expand_as(h), classical, h, k, induced - classical],
                dim=1,
            )
            .cpu()
            .numpy()
        )
        chi = 4 * (z.flatten(1) @ self.dipole.flatten(1).T)
        chi += p.reshape(nf, -1, 3).sum(1) @ self.axes.T
        norms = torch.stack([norm(x), norm(y), norm(k - k.transpose(1, 2))], dim=1)
        results = torch.cat((residuals, chi, norms), dim=1).cpu().numpy()
        if not np.all(results[:, :4] < 1e-8):
            raise ArithmeticError(f"full driven residuals {results[:, :4]}")
        if not (
            np.isfinite(terms).all()
            and np.isfinite(results).all()
            and np.all(results[:, 4 + axis] < 0)
            and np.max(abs(np.delete(results[:, 4:7], axis, axis=1))) < 1e-7
        ):
            raise ArithmeticError("inconsistent dipole susceptibility")
        if np.any((np.asarray(w) == 0) & (results[:, -1] > 1e-10)):
            raise ArithmeticError("static exchange asymmetry")
        return terms, [
            dict(
                residual=row[:4],
                polarizability_au=-row[4 + axis],
                x_norm=row[7],
                y_norm=row[8],
                exchange_skew=row[9],
            )
            for row in results.tolist()
        ]
