"""Self-consistent gate exchange and local Hurkx pair terms for the stacked device."""

import math
from dataclasses import asdict

import numba as nb
import numpy as np

from .device import GateBarrier, Hurkx
from .tunneling import GateTunneling, occ


def gradient_arrays(t):
    """Weighted fit to scalar gradients on each silicon vertex.
    The map is affine-exact on axes that have a silicon neighbour.
    Only semiconductor-to-semiconductor edges contribute to the Si field.
    """
    m = t.m
    select = m.transport > 0
    h = np.where(select)[0]
    i, j = m.edges[h].T
    dx = m.points[j] - m.points[i]
    d = np.argmax(abs(dx), axis=1)
    if not (np.max((abs(dx) > 1e-10).sum(axis=1)) == 1):
        raise ArithmeticError("GAA3D geometry or field operator check failed")
    dist = dx[np.arange(len(i)), d]
    weighted = dist * m.transport[h]
    norm = dist * weighted
    diag = np.bincount(3 * i + d, weights=norm, minlength=3 * m.s) + np.bincount(
        3 * j + d, weights=norm, minlength=3 * m.s
    )
    size = t.ptr[m.s]
    v = np.zeros((size, 3))
    v[t.off[h, 0], d] = (weighted / diag[i * 3 + d]) * (1.0e7 * t.vt)
    v[t.off[h, 1], d] = -(weighted / diag[j * 3 + d]) * (1.0e7 * t.vt)
    if not (np.array_equal(t.col[t.off[h, 0]], j) and np.array_equal(t.col[t.off[h, 1]], i)):
        raise ArithmeticError("GAA3D geometry or field operator check failed")
    return v, int((diag == 0).sum())


@nb.njit(cache=True, parallel=True)
def pair_rates(ptr, col, grad, x, lo, P, gA, gB, gp, rate, local, field, fjac):
    for i in nb.prange(len(rate)):
        u = x[i, 0]
        ex = 0.0
        ey = 0.0
        ez = 0.0
        for k in range(ptr[i], ptr[i + 1]):
            diff = x[col[k], 0] - u
            ex += grad[k, 0] * diff
            ey += grad[k, 1] * diff
            ez += grad[k, 2] * diff
        fm = math.sqrt(ex * ex + ey * ey + ez * ez)
        field[i] = fm
        if fm < 1.0e-4 or gA == 0.0:
            rate[i] = 0.0
            for j in range(5):
                local[i, j] = 0.0
            for j in range(3):
                fjac[i, j] = 0.0
            continue
        # For n and p scaled to sqrt(Nc*Nv)*exp(-Eg/2kT),
        # offset accounts for both DG corrections via t.P.
        c = u + 0.5 * (P[i, 2] - P[i, 3])
        nlog = c + x[i, 1]
        plog = -c + x[i, 2]
        a = x[i, 1] + x[i, 2] + (lo[i, 1] + lo[i, 2])
        if a <= 0.0:
            D = occ(-nlog) * occ(-plog) * math.expm1(a)
        else:
            D = -occ(nlog) * occ(plog) * math.expm1(-a)
        factor = P[i, 0] * gA * (fm**gp) * math.exp(-gB / fm)
        bn = factor * occ(nlog) * occ(-nlog)
        bp = factor * occ(plog) * occ(-plog)
        rate[i] = factor * D
        local[i, 0] = bn - bp
        local[i, 1] = bn
        local[i, 2] = bp
        local[i, 3] = 0.5 * (bn - bp)
        local[i, 4] = -0.5 * (bn - bp)
        cgrad = rate[i] * (gp + gB / fm) / (fm * fm)
        fjac[i, 0] = ex * cgrad
        fjac[i, 1] = ey * cgrad
        fjac[i, 2] = ez * cgrad


@nb.njit(cache=True, parallel=True)
def couple_pairs(ptr, col, grad, local, fjac, planptr, start, dof, active, scale, mat):
    # The compact continuity graph has a local five-column block and one
    # [phi, carrier, quantum] triplet per free semiconductor neighbour.
    for i in nb.prange(len(fjac)):
        if dof[i] != 5:
            continue
        for eq in (1, 2):
            r = start[i] + eq
            a = planptr[r]
            diag = -1
            ss = scale[r]
            extra = 0.0
            for k in range(ptr[i], ptr[i + 1]):
                j = col[k]
                if i == j:
                    diag = a
                    a += 5
                    continue
                if not active[k]:
                    continue
                z = ss * (
                    grad[k, 0] * fjac[i, 0] + grad[k, 1] * fjac[i, 1] + grad[k, 2] * fjac[i, 2]
                )
                extra -= z
                if dof[j] == 5:
                    mat[a] += z
                    a += 3
            for j in range(5):
                mat[diag + j] += ss * local[i, j]
            mat[diag] += extra


class LeakageTerms:
    def configure_current(self, p, gate=GateBarrier(), pairs=Hurkx()):
        self.wkb = GateTunneling(self, p, gate) if gate is not None else None
        self.pairs = pairs
        self.gindex = None
        self.current_charge = None
        self.rates = None
        if self.wkb:
            self.stats.update(
                electron_barrier=asdict(gate),
                rays=len(self.wkb.ids),
                bottom_area_nm2=self.wkb.area[self.wkb.body].sum(),
                sheet_area_nm2=self.wkb.area[~self.wkb.body].sum(),
            )
        if pairs:
            t = self.op
            if abs(t.temp - 300.0) > 0.01:
                raise ValueError("Hurkx parameters require 300 K")
            self.grad, missing = gradient_arrays(t)
            self.stats.update(silicon_missing_axis=missing, btbt=asdict(pairs))
            self.rates = np.zeros(t.m.s)
            self.der = np.zeros((t.m.s, 5))
            self.field = np.zeros(t.m.s)
            self.fjac = np.zeros((t.m.s, 3))
        self.lower = self.mesh.points[: self.mesh.s, 1] < 0

    def _evaluate(self, z):
        r = super()._evaluate(z)
        t = self.op
        if not hasattr(self, "pairs") or z.extra is None:
            return r
        if self.pairs is not None:
            p = self.pairs
            pair_rates(
                t.ptr,
                t.col,
                self.grad,
                z.x,
                z.lo,
                t.P,
                p.A * t.t0 / 1.0e18,
                p.B,
                p.gamma,
                self.rates,
                self.der,
                self.field,
                self.fjac,
            )
            t.R[: t.m.s, 1:] += self.rates[:, None]
        if self.wkb is not None:
            g = self.wkb
            self.current_charge = cc = g.evaluate(t, z)
            np.add.at(t.R[:, 1], g.ids, cc[:, 0])
            t.exchange[g.tag] = (g.ids, cc[:, 0], None)
        return r

    def add_local_derivatives(self, plan, z):
        if not hasattr(self, "pairs") or z.extra is None:
            return
        t = self.op
        if self.pairs is not None:
            if not hasattr(self, "edge_active"):
                self.edge_active = plan.K[: t.ptr[t.m.s], 0] > 0.0
                ids = self.additional.free
                # Map verification before writing directly to CSR values.
                active = np.bincount(
                    np.repeat(np.arange(t.m.s), np.diff(t.ptr[: t.m.s + 1])),
                    self.edge_active * (plan.dof[t.col[: t.ptr[t.m.s]]] == 5),
                    minlength=t.m.s,
                )
                for eq in (1, 2):
                    rows = plan.start[ids] + eq
                    if not np.all(plan.ind[rows + 1] - plan.ind[rows] == 5 + active[ids] * 3):
                        raise ArithmeticError("Unexpected continuity stencil")
            couple_pairs(
                t.ptr,
                t.col,
                self.grad,
                self.der,
                self.fjac,
                plan.ind,
                plan.start,
                plan.dof,
                self.edge_active,
                plan.scale,
                plan.val,
            )
        if self.wkb is not None:
            if self.gindex is None:
                nodes = self.wkb.ids
                if not np.all(plan.dof[nodes] == 5):
                    raise ArithmeticError("Gate ray reaches a pinned carrier")
                r = plan.start[nodes] + 1
                self.gr = r
                self.gindex = np.array(
                    [
                        lo_ptr + np.searchsorted(plan.idx[lo_ptr:h], k - 1)
                        for k, lo_ptr, h in zip(r, plan.ind[r], plan.ind[r + 1])
                    ]
                )
                if not (
                    np.all(plan.idx[self.gindex] == r - 1)
                    and np.all(plan.idx[self.gindex + 3] == r + 2)
                ):
                    raise ArithmeticError("Invalid gate reaction map")
            v = self.current_charge
            di = plan.scale[self.gr]
            # Exact emitter supply derivative for a, fixed-escape-barrier
            # derivatives for u and DGn. All barriers are refreshed next step.
            np.add.at(plan.val, self.gindex, (v[:, 1] - v[:, 2]) * di)
            np.add.at(plan.val, self.gindex + 1, v[:, 1] * di)
            np.add.at(plan.val, self.gindex + 3, (v[:, 1] - v[:, 2]) * di)

    def extra_currents(self):
        t = self.op
        flow = dict(
            gate_right_A=0.0,
            gate_left_A=0.0,
            gate_bottom_A=0.0,
            gate_sheets_A=0.0,
            pair_gen_A=0.0,
            pair_loss_A=0.0,
            pair_gen_lower_A=0.0,
            pair_gen_upper_A=0.0,
        )
        if self.wkb is not None:
            j = self.current_charge[:, 0] * t.i0
            g = self.wkb
            flow.update(
                gate_right_A=j[g.right].sum(),
                gate_left_A=j[~g.right].sum(),
                gate_bottom_A=j[g.body].sum(),
                gate_sheets_A=j[~g.body].sum(),
                gate_abs_A=abs(j).sum(),
            )
        if self.pairs is not None:
            stable = np.maximum(-self.rates, 0) * t.i0
            flow.update(
                pair_gen_A=stable.sum(),
                pair_loss_A=np.maximum(self.rates, 0).sum() * t.i0,
                pair_gen_lower_A=stable[self.lower].sum(),
                pair_gen_upper_A=stable[~self.lower].sum(),
                max_F_V_cm=np.max(self.field),
            )
        return flow
