"""Density-gradient (DG) correction as an augmented drift-diffusion system.

Unknowns are dimensionless band corrections at free semiconductor vertices.
With y = sqrt(n), w = lambda^2 Laplacian(y)/y. Natural or finite barrier
conditions at the gate are selectable. The coefficient is a model parameter,
not a claim of a fitted effective mass for a particular technology.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .device import KB, H, finite
from .solver import NotConverged, _add, _row_scale

HBAR = 1.054571817e-34
M0 = 9.1093837139e-31


def _matrix(r, c, val, shape):
    return sp.coo_matrix((val, (r, c)), shape=shape).tocsr()


class DensityGradient:
    def __init__(self, t):
        cfg = t.dev.model.get("quantum")
        self.fermi = t.dev.model.get("statistics") == "fermi"
        self.dg = cfg not in (None, False, "off", "classical")
        if not self.dg:
            cfg = {}
        if isinstance(cfg, str):
            cfg = {"method": cfg}
        if not isinstance(cfg, dict) or (
            self.dg and cfg.get("method") not in ("dg", "density_gradient", "bqp")
        ):
            raise ValueError("Use quantum.method=dg or bqp")
        self.bqp = cfg.get("method") == "bqp"
        allowed = {"method", "mass_n", "mass_p", "penetration_nm", "axes"}
        if self.bqp:
            allowed.update({"alpha_n", "alpha_p", "gamma_n", "gamma_p"})
        if set(cfg) - allowed:
            raise ValueError("Unknown confinement option")
        self.exponents = [
            finite(cfg.get("alpha_" + k, 0.5), "BQP density exponent", True) for k in ("n", "p")
        ]
        if any(a > 1.0 for a in self.exponents):
            raise ValueError("Use BQP exponents in (0,1]")
        if t.sch:
            raise ValueError("DG with Schottky contacts is not yet supported")
        if t.hooks:
            raise ValueError(
                "DG needs its own coupled Jacobian. Cannot combine with a custom local hook."
            )
        self.t = t
        n = t.m.n
        self.free = np.flatnonzero((t.m.active_volume > 0) & (t.pin[:, 0] < 0))
        if not len(self.free):
            raise ValueError("No free semiconductor nodes for DG")
        self.size = len(self.free)
        self.names = ["electron", "hole"]
        self.boundary = np.zeros_like(t.quantum)
        if self.fermi:
            from .statistics import contacts

            self.dos, self.boundary = contacts(t)
        self.groups = []
        self.wall = np.zeros(n)
        pen = cfg.get("penetration_nm")
        if pen is not None:
            pen = finite(pen, "penetration length", True)
            from .interfaces import surface_area

            self.wall = surface_area(t.dev, t.m, axes=cfg.get("axes"), include_gates=True) / pen
            if not self.wall.any():
                raise ValueError(
                    "Use a semiconductor-insulator or gate boundary normal to the selected DG axes"
                )
        i, j = t.m.edges.T
        mask = t.m.transport > 0
        vec = t.m.points[i] - t.m.points[j]
        self.axis = cfg.get("axes", "xyz"[: t.m.dim])
        axes = [k for k, c in enumerate("xyz"[: t.m.dim]) if c in self.axis]
        if not axes or set(self.axis) - set("xyz"[: t.m.dim]):
            raise ValueError("Invalid DG direction")
        angle = (vec[:, axes] ** 2).sum(1) / (t.m.length**2)
        for label, default in [("n", 0.26), ("p", 0.49)]:
            mass = finite(cfg.get("mass_" + label, default), "DG relative mass", True)
            l2 = HBAR**2 / (6.0 * M0 * mass * KB * t.temp * H**2) if self.dg else 0.0
            if self.bqp:
                gamma = finite(cfg.get("gamma_" + label, 1.0 / 3.0), "BQP multiplier")
                if gamma < 0.0:
                    raise ValueError("BQP multiplier cannot be negative")
                l2 *= 3.0 * gamma
            self.groups.append((i[mask], j[mask], t.m.transport[mask] * angle[mask] * l2, l2))
        self.factor = 1.0
        self.nvar = 2 * self.size

    def prepare(self, z):
        t = self.t
        if z.extra is None:
            z.extra = np.zeros(self.nvar)
        t.quantum[:] = self.boundary
        t.quantum[self.free] = z.extra.reshape(2, -1).T
        t.P[:, 2:4] = t.classical + t.quantum

    def matrices(self, z, J, storage=False, *, residual_only=False):
        t = self.t
        ids = self.free
        n = t.m.n
        NF = len(ids)
        vol, dop, un0, up0, tn, tp, augn, augp, rad, gen, srh, _, _, _, _, _, _ = t.P.T
        ne, ph = t.np.T
        hi = np.exp(0.5 * (un0 + up0))
        inv = srh / (tp * (ne + hi) + tn * (ph + hi))
        excess = hi * hi * np.expm1(z.x[:, 1] + z.x[:, 2] + z.lo[:, 1] + z.lo[:, 2])
        rate = inv + augn * ne + augp * ph + rad
        ddn = ne * (augn - tp * inv * inv)
        ddp = ph * (augp - tn * inv * inv)
        source_diag = excess * vol * (ddn - ddp)
        F = []
        B = []
        C = []
        D = []
        mass_columns = []
        for ch, (i, j, k, lam2) in enumerate(self.groups):
            sign = 1.0 if ch == 0 else -1.0
            ell = sign * z.x[:, 0] + z.x[:, 1 + ch] + t.P[:, 2 + ch]
            exponent = self.exponents[ch]
            delta = exponent * (ell[j] - ell[i])
            if np.max(abs(delta), initial=0) > 300:
                raise NotConverged("Density gradient overflow")
            w = k * self.factor
            val = (t.quantum[:, ch] * vol + self.factor * self.wall * lam2).copy()
            np.add.at(val, i, -w * np.expm1(delta))
            np.add.at(val, j, -w * np.expm1(-delta))
            if self.fermi:
                from .statistics import excess as excess_potential

                ent, der = excess_potential(ell[ids] - self.dos[ids, ch])
                val[ids] += vol[ids] * ent * self.factor
            F.append(val[ids])
            if residual_only:
                continue
            di = exponent * w * np.exp(delta)
            dj = exponent * w * np.exp(-delta)
            Lap = _matrix(np.r_[i, i, j, j], np.r_[i, j, j, i], np.r_[di, -di, dj, -dj], (n, n))[ids]
            if self.fermi:
                Lap += _matrix(np.arange(NF), ids, vol[ids] * der * self.factor, (NF, n))
            D.append(Lap[:, ids] + sp.diags(vol[ids]))
            L = Lap.tocoo()
            C.append(
                _matrix(
                    np.r_[L.row, L.row],
                    np.r_[3 * L.col, 3 * L.col + 1 + ch],
                    np.r_[sign * L.data, L.data],
                    (NF, 3 * n),
                )
            )
            # Changing the quantum potential changes both the density and the
            # edge Bernoulli terms, and changes the equilibrium SRH density.
            R = vol * excess * (rate + (ddn if ch == 0 else ddp) - 0.5 * hi * (tp + tn) * inv * inv)
            base = 3 * ids
            xyz = np.arange(NF)
            pder = vol[ids] * (ne[ids] if ch == 0 else -ph[ids])
            bmat = _matrix(
                np.r_[base, base + 1, base + 2],
                np.tile(xyz, 3),
                np.r_[pder, R[ids], R[ids]],
                (3 * n, NF),
            )
            edge = (J[1 + ch :: 3, ::3] - sp.diags(source_diag))[:, ids].tocoo()
            bmat += _matrix(3 * edge.row + 1 + ch, edge.col, sign * edge.data, (3 * n, NF))
            B.append(bmat)
            mass_columns.append(_matrix(base + 1 + ch, xyz, sign * t.t0 * pder, (3 * n, NF)))
        if residual_only:
            return np.concatenate(F)
        matrix = sp.bmat([[J, sp.hstack(B)], [sp.vstack(C), sp.block_diag(D)]], format="csr")
        return np.concatenate(F), matrix, sp.hstack(mass_columns, format="csr")

    def output(self, z):
        if self.fermi:
            return dict(
                band_correction_n_V=self.t.quantum[:, 0] * self.t.vt,
                band_correction_p_V=self.t.quantum[:, 1] * self.t.vt,
            )
        return dict(Qn_V=self.t.quantum[:, 0] * self.t.vt, Qp_V=self.t.quantum[:, 1] * self.t.vt)

    def indices(self, t):
        return np.r_[t.free, np.arange(3 * t.m.n, 3 * t.m.n + self.nvar)]


def extended_newton(sim, z):
    t = sim.op
    opt = sim.options
    extra = sim.additional
    t.set_bias(z.bias)
    t.enforce(z.x, z.lo)
    free = extra.indices(t)
    for it in range(opt.max_iterations):
        if sim.cancel and sim.cancel():
            raise InterruptedError("Cancelled")
        extra.prepare(z)
        R = sim._evaluate(z)
        g, J, _ = extra.matrices(z, t.matrix())
        A = J[free, :][:, free].tocsr()
        scale = _row_scale(A)
        A.data *= np.repeat(scale, np.diff(A.indptr))
        r = np.r_[R.ravel(), g][free] * scale
        step = sim._linear(A, -r)
        error = float(np.max(np.abs(step)))
        residual = float(np.max(np.abs(r)))
        if error < opt.atol and residual < opt.rtol:
            return dict(iterations=it + 1, residual=residual, update=error)
        if not np.isfinite(residual):
            raise NotConverged("Nonfinite coupled residual")
        # Use a common damping factor for the coupled state and the band corrections.
        length = min(1.0, opt.max_update / max(error, 1.0e-30))
        inc = np.zeros_like(z.x)
        inc.ravel()[t.free] = step[: len(t.free)] * length
        _add(z.x, z.lo, inc)
        z.extra += step[len(t.free) :] * length
    raise NotConverged(f"Coupled solve failed: update={error:.4g}, residual={residual:.4g}")
