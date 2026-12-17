"""Fused compact CSR assembly for TorchTCAD Boltzmann + two quantum potentials.

The drift fluxes/Poisson equations remain on CUDA in the measured configuration.
A compact interleaved matrix reuses one cuDSS analysis across the state path.
The general DG operator remains the small-mesh reference.
"""

import math
import time
from time import perf_counter as now

import numba as nb
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

from ..solver import NotConverged, Simulation, _add


@nb.njit(cache=True)
def layout(start, dof, ptr, col, weight, ind, idx, write):
    # Each oxide node has one variable, a free semiconductor node has five.
    n = 0
    for i in range(len(start)):
        u = start[i]
        for eq in range(dof[i]):
            for k in range(ptr[i], ptr[i + 1]):
                j = col[k]
                if dof[j] == 0:
                    continue
                v = start[j]
                if dof[i] == 1:
                    if write:
                        idx[n] = v
                    n += 1
                elif i == j and eq <= 2:
                    if write:
                        for a in range(5):
                            idx[n + a] = v + a
                    n += 5
                elif eq == 0:
                    if write:
                        idx[n] = v
                    n += 1
                elif (i == j or weight[k, 0] > 0.0) and dof[j] == 5:
                    f = 1 + ((eq - 1) % 2)
                    if write:
                        idx[n] = v
                        idx[n + 1] = v + f
                        idx[n + 2] = v + f + 2
                    n += 3
            ind[u + eq + 1] = n
    return n


@nb.njit(cache=True, parallel=True)
def build(
    start,
    dof,
    ptr,
    col,
    diag,
    K,
    P,
    wall,
    blocks,
    R,
    x,
    npop,
    quantum,
    factor,
    ind,
    data,
    rhs,
    scale,
):
    for i in nb.prange(len(start)):
        if dof[i] == 0:
            continue
        base = start[i]
        rhs[base] = R[i, 0]
        if dof[i] > 1:
            vol = P[i, 0]
            n, p = npop[i, 0], npop[i, 1]
            tn, tp = P[i, 4], P[i, 5]
            hi = math.exp(0.5 * (P[i, 2] + P[i, 3]))
            inv = P[i, 10] / (tp * (n + hi) + tn * (p + hi))
            ex = (n * p - hi * hi) * vol
            ddn = n * (P[i, 6] - tp * inv * inv)
            ddp = p * (P[i, 7] - tn * inv * inv)
            sd = ex * (ddn - ddp)
            rate = inv + P[i, 6] * n + P[i, 7] * p + P[i, 8] - 0.5 * hi * (tp + tn) * inv * inv
            rn, rp = ex * (rate + ddn), ex * (rate + ddp)
            rhs[base + 1] = R[i, 1]
            rhs[base + 2] = R[i, 2]
        for eq in range(dof[i]):
            a = ind[base + eq]
            f = 1 + ((eq - 1) % 2)
            sign = 1.0 if f == 1 else -1.0
            dgdiag = 0.0
            loc = -1
            if eq >= 3:
                rhs[base + eq] = vol * quantum[i, eq - 3] + factor * wall[i, eq - 3]
                ell = sign * x[i, 0] + x[i, f] + P[i, f + 1]
            for k in range(ptr[i], ptr[i + 1]):
                j = col[k]
                if eq >= 3 and i != j and K[k, 0] > 0.0:
                    delta = 0.5 * ((sign * x[j, 0] + x[j, f] + P[j, f + 1]) - ell)
                    w = K[k, f - 1] * factor
                    rhs[base + eq] -= w * math.expm1(delta)
                    dl = 0.5 * w * math.exp(delta)
                    dgdiag += dl
                if dof[j] == 0:
                    continue
                if dof[i] == 1:
                    data[a] = blocks[k, 0, 0]
                    a += 1
                elif i == j and eq <= 2:
                    data[a] = blocks[k, eq, 0]
                    data[a + 1] = blocks[k, eq, 1]
                    data[a + 2] = blocks[k, eq, 2]
                    if eq == 0:
                        data[a + 3] = vol * n
                        data[a + 4] = -vol * p
                    elif eq == 1:
                        data[a + 3] = rn + blocks[k, eq, 0] - sd
                        data[a + 4] = rp
                    else:
                        data[a + 3] = rn
                        data[a + 4] = rp - blocks[k, eq, 0] + sd
                    a += 5
                elif eq == 0:
                    data[a] = blocks[k, 0, 0]
                    a += 1
                elif (i == j or K[k, 0] > 0.0) and dof[j] == 5:
                    if eq < 3:
                        data[a] = blocks[k, f, 0]
                        data[a + 1] = blocks[k, f, f]
                        data[a + 2] = sign * blocks[k, f, 0]
                    elif i == j:
                        loc = a
                    else:
                        data[a] = -sign * dl
                        data[a + 1] = -dl
                        data[a + 2] = -dl
                    a += 3
            if eq >= 3:
                data[loc] = sign * dgdiag
                data[loc + 1] = dgdiag
                data[loc + 2] = vol + dgdiag
            mag = 0.0
            ix = base + eq
            for b in range(ind[ix], ind[ix + 1]):
                mag = max(mag, abs(data[b]))
            scale[ix] = 1.0 / mag
            for b in range(ind[ix], ind[ix + 1]):
                data[b] *= scale[ix]
            rhs[ix] *= scale[ix]


class Compact:
    def __init__(self, sim):
        t = sim.op
        m = t.m
        a = sim.additional
        if not a.dg or a.bqp or a.fermi or t.hooks or t.sch or sim.linear == "schur":
            raise ValueError("Only Boltzmann DG, shared ohmic and metal contacts")
        dof = np.zeros(m.n, np.int32)
        dof[t.poisson] = 1
        dof[a.free] = 5
        self.dof = dof
        self.start = np.cumsum(dof, dtype=np.int32) - dof
        self.n = n = int(dof.sum())
        self.K = np.zeros((len(t.col), 2))
        self.wall = np.zeros((m.n, 2))
        mask = m.transport > 0
        for c, (i, j, w, lam) in enumerate(a.groups):
            self.K[t.off[mask, 0], c] = w
            self.K[t.off[mask, 1], c] = w
            self.wall[:, c] = a.wall * lam
        self.ind = np.zeros(n + 1, np.int32)
        args = (self.start, self.dof, t.ptr, t.col, self.K, self.ind)
        count = layout(*args, self.ind, False)
        self.idx = np.empty(count, np.int32)
        if count != layout(*args, self.idx, True):
            raise ArithmeticError("Compact matrix layout changed")
        self.val = np.empty(count)
        self.rhs = np.empty(n)
        self.scale = np.empty(n)
        self.A = sp.csr_matrix((self.val, self.idx, self.ind), shape=(n, n), copy=False)
        if not self.A.has_canonical_format:
            raise ValueError("Compressed row pattern is not sorted")
        self.map = np.full((m.n, 3), -1, np.int32)
        self.map[t.poisson, 0] = self.start[t.poisson]
        self.map[a.free, 1] = self.start[a.free] + 1
        self.map[a.free, 2] = self.start[a.free] + 2
        self.qmap = (self.start[a.free] + np.array([[3], [4]], np.int32)).ravel()
        self.to_classic = np.r_[self.map.ravel()[t.free], self.qmap]
        if np.min(self.to_classic) < 0 or len(np.unique(self.to_classic)) != n:
            raise ValueError("broken DoF map")
        self.delta = np.zeros_like(t.R)

    def assemble(self, sim, z):
        t = sim.op
        before = time.perf_counter()
        build(
            self.start,
            self.dof,
            t.ptr,
            t.col,
            t.diag,
            self.K,
            t.P,
            self.wall,
            t.blocks,
            t.R,
            z.x,
            t.np,
            t.quantum,
            sim.additional.factor,
            self.ind,
            self.val,
            self.rhs,
            self.scale,
        )
        sim.add_local_derivatives(self, z)
        sim.stats["dg_jacobian_s"] = (
            sim.stats.get("dg_jacobian_s", 0) + time.perf_counter() - before
        )
        return self.A, self.rhs

    def add(self, sim, z, dz):
        t = sim.op
        self.delta.ravel()[t.free] = dz[self.to_classic[: len(t.free)]]
        _add(z.x, z.lo, self.delta)
        z.extra += dz[self.qmap]


@nb.njit(cache=True)
def anchor_equilibrium(dof, start, ind, col, values, rhs, idx, x, lo):
    for i in idx:
        if dof[i] != 5:
            continue
        for eq in (1, 2):
            u = start[i] + eq
            for k in range(ind[u], ind[u + 1]):
                values[k] = 1.0 if col[k] == u else 0.0
            rhs[u] = x[i, eq] + lo[i, eq]


class FastSimulation(Simulation):
    # A disconnected body with one grounded ohmic terminal and no generation
    # is exactly at quasi-Fermi equilibrium at every static bias.
    bulk_lock = False

    def constrain_bulk(self, z):
        t = self.op
        if not hasattr(self, "bulk_nodes"):
            active = t.m.points[: t.m.s, 1] < 0
            i, j = t.ed[t.m.transport > 0].T
            if np.any(active[i] ^ active[j]):
                raise ArithmeticError("The body is not isolated")
            self.bulk_nodes = np.flatnonzero(active)
            ip = t.pin[self.bulk_nodes, 1]
            if not np.array_equal(np.unique(ip[ip >= 0]), [t.terminals.index("body")]):
                raise ArithmeticError("Check body contact")
            if t.hooks or np.any(t.P[self.bulk_nodes, 9]):
                raise ValueError("Body sources require transport")
            self.stats["bulk_equilibrium_nodes"] = len(self.bulk_nodes)
        if z.bias[t.terminals.index("body")] != 0.0:
            raise ValueError("Body must be grounded")
        z.x[self.bulk_nodes, 1:] = 0.0
        z.lo[self.bulk_nodes, 1:] = 0.0

    def _newton(self, z, poisson=False):
        if poisson:
            return super()._newton(z, True)
        t = self.op
        t.set_bias(z.bias)
        t.enforce(z.x, z.lo)
        opt = self.options
        if not hasattr(self, "compact"):
            self.compact = Compact(self)
            self.stats["compact_nnz"] = self.compact.A.nnz
            self.stats["assembly_note"] = "TorchTCAD DD plus interleaved DG CSR"
        plan = self.compact
        for it in range(opt.max_iterations):
            if self.cancel and self.cancel():
                raise InterruptedError("Job cancelled")
            if self.bulk_lock:
                self.constrain_bulk(z)
            self.additional.prepare(z)
            self._evaluate(z)
            A, r = plan.assemble(self, z)
            if self.bulk_lock:
                anchor_equilibrium(
                    plan.dof,
                    plan.start,
                    plan.ind,
                    plan.idx,
                    plan.val,
                    r,
                    self.bulk_nodes,
                    z.x,
                    z.lo,
                )
            residual = float(abs(r).max())
            if not np.isfinite(residual):
                raise NotConverged("Invalid DG residual")
            step = self._linear(A, -r)
            error = float(abs(step).max())
            if error < opt.atol and residual < opt.rtol:
                return dict(iterations=it + 1, residual=residual, update=error)
            factor = min(1.0, opt.max_update / max(error, 1.0e-30))
            plan.add(self, z, step * factor)
        raise NotConverged(f"Large coupled update={error:.3g}, residual={residual:.3g}")


class DGSession(FastSimulation):
    reuse = True
    restart = 22

    def _linear(self, a, b, poisson=False):
        if self.linear != "cudss" or poisson or not self.reuse:
            return super()._linear(a, b, poisson)
        t = now()
        v = self._cuda.solvers.get("dd")
        stat = self.stats
        for k in (
            "fresh",
            "krylov",
            "refine_attempts",
            "backsubstitutions",
            "fallback",
            "reuse_s",
            "factor_s",
        ):
            stat.setdefault(k, 0)
        count = 0
        if v is not None and v.analysed:

            def solve(x):
                nonlocal count
                count += 1
                return v.backsolve(x)

            # Iteratively refine an initial prediction from the previous factors.
            # Only the *current* assembled scaled Jacobian defines the residual.
            # Use right-preconditioning to avoid minimizing a scaled proxy for this residual.
            norm = max(np.linalg.norm(b), 1.0e-300)
            rtol = 2.0e-8 if norm > 0.05 else 3.0e-9
            op = sla.LinearOperator(a.shape, matvec=lambda x: a @ solve(x), dtype=np.float64)
            y, info = sla.gmres(op, b, rtol=rtol, atol=0.0, maxiter=1, restart=self.restart)
            x = solve(y)
            err = np.linalg.norm(b - a @ x) / norm
            stat["refine_attempts"] += 1
            stat["backsubstitutions"] += count
            stat["reuse_s"] += now() - t
            if np.isfinite(x).all() and np.isfinite(err) and err <= 1.0e-7:
                stat["linear_s"] += now() - t
                stat["linear_solves"] += 1
                stat["krylov"] += 1
                stat["max_reused_linear_relres"] = max(
                    stat.get("max_reused_linear_relres", 0.0), float(err)
                )
                return x
            stat["linear_s"] += now() - t
            stat["fallback"] += 1
        tic = now()
        x = super()._linear(a, b, poisson)
        stat["fresh"] += 1
        stat["factor_s"] += now() - tic
        return x
