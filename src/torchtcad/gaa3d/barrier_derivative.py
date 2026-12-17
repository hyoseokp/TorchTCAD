"""Derivatives of the nonlocal transmission lagged during the primal iteration."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numba as nb
import numpy as np
from scipy import sparse

from .tunneling import area_sqrt, soft


@nb.njit(inline="always")
def endpoints(a, b):
    """Partials of integral_0^1 sqrt(positive((1-t)*a+t*b)) dt."""
    if a <= 0.0 and b <= 0.0:
        if a == 0.0 and b == 0.0:
            return np.nan, np.nan
        return 0.0, 0.0
    if a < 0.0:
        s = math.sqrt(b) / (b - a)
        d = (2.0 / 3.0) * s * (b / (b - a))
        return d, s - d
    if b < 0.0:
        s = math.sqrt(a) / (a - b)
        d = (2.0 / 3.0) * s * (a / (a - b))
        return s - d, d
    x = math.sqrt(a)
    y = math.sqrt(b)
    inv = 1 / (3 * (x + y) ** 2)
    return (x + 2 * y) * inv, (y + 2 * x) * inv


@nb.njit(cache=True, parallel=True)
def line_gradient(line, u, quant, eta, gap, wt, c1, c2, b1, b2, energy, weights, vt):
    # A ray samples 2*s+1 potentials. The two layers share the middle sample.
    out = np.zeros_like(line)
    s = (line.shape[1] - 1) // 2
    for i in nb.prange(len(wt)):
        deriv = np.empty(2 * s + 1)
        for j in range(len(energy)):
            x = eta[i] - energy[j] / vt
            z = x + gap[i]
            if max(x, z) < -53.0 or x == z:
                continue
            deriv[:] = 0.0
            action = 0.0
            for layer in range(2):
                c = c1[i] if layer == 0 else c2[i]
                if c <= 0.0:
                    continue
                h = (b1 if layer == 0 else b2) + u[i] + quant[i] - energy[j]
                integral = 0.0
                for k in range(layer * s, layer * s + s):
                    a = h - line[i, k]
                    b = h - line[i, k + 1]
                    integral += area_sqrt(a, b)
                    da, db = endpoints(a, b)
                    deriv[k] += c * da
                    deriv[k + 1] += c * db
                action += c * integral
            # -d(action)/d(phi_line) is positive. Scale to the internal voltage.
            value = vt * wt[i] * weights[j] * math.exp(-action) * (soft(x) - soft(z))
            for k in range(len(deriv)):
                out[i, k] += value * deriv[k]
    return out


@dataclass(frozen=True)
class Barrier:
    matrix: sparse.csr_matrix
    gate_V: np.ndarray


def barrier_matrix(sim, state):
    """Unscaled per-ray corrections to the electron-continuity Jacobian.

    The supply contribution is already present in the compact matrix.
    This part differentiates the moving band edge and all interpolation
    points along the two dielectric layers, including chamfered corners.
    """
    g = sim.wkb
    t = sim.op
    plan = sim.compact
    ids = g.ids
    nr = len(ids)
    u = state.x[:, 0] * t.vt
    eta = t.P[ids, 2] + state.x[ids, 0] + state.x[ids, 1] - g.logNc
    gap = -state.x[ids, 1] - t.bias[g.tag] / t.vt
    grad = line_gradient(
        (g.rays @ u).reshape(nr, -1),
        u[ids],
        t.quantum[ids, 0] * t.vt,
        eta,
        gap,
        g.factor,
        g.si,
        g.hk,
        g.p.oxide_offset_eV,
        g.p.hk_offset_eV,
        g.e,
        g.w,
        t.vt,
    )
    if not np.isfinite(grad).all():
        raise ArithmeticError("Nondifferentiable gate barrier at a quadrature energy")
    # First pull back through ray interpolation to mesh vertices.
    sample = sparse.csr_matrix(
        (grad.ravel(), np.arange(grad.size), np.arange(nr + 1) * grad.shape[1]),
        shape=(nr, grad.size),
    )
    edge = (sample @ g.rays).tocoo()
    dof = plan.map[edge.col, 0]
    keep = dof >= 0
    # A uniform upward shift of the emitter band increases the action
    # by the same amount as a uniform downward shift along the ray.
    origin = -grad.sum(axis=1)
    emitter = plan.start[ids]
    row = np.arange(nr)
    matrix = sparse.csr_matrix(
        (
            np.r_[edge.data[keep], origin, origin],
            (np.r_[edge.row[keep], row, row], np.r_[dof[keep], emitter, emitter + 3]),
        ),
        shape=(nr, plan.n),
    )
    gate = t.pin[edge.col, 0] == g.tag
    dgate = np.bincount(edge.row[gate], edge.data[gate], minlength=nr) / t.vt
    return Barrier(matrix, dgate)
