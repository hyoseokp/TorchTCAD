"""Density-weighted finite-volume solve used by the 24/32-interval models."""

import math

import numba as nb
import numpy as np

from .model import GATES, MAXITER, TOL, VT, grid, materials, mlp


@nb.njit(parallel=True, nogil=True, cache=True)
def solve(params, mesh, kg, gate, out, adj, store, ref, ga, skip):
    n = mesh.shape[1]
    for b in nb.prange(len(params)):
        beta, r, d, lam = params[b]
        u = np.zeros(n + 1)
        p = np.zeros(n + 1)
        v = np.zeros(n + 1)
        charge = np.empty(n)
        k = np.empty(n)
        for j in range(n):
            charge[j] = d * math.exp(-mesh[0, j] / lam)
            k[j] = kg[b, j] if kg.shape[1] else mesh[2, j]
        for s in range(len(gate)):
            vg = gate[s] / VT
            steps = -1
            for it in range(MAXITER):
                for j in range(n - 1, -1, -1):
                    kl = k[j - 1] if j else beta
                    ul = u[j - 1] if j else vg
                    kr = k[j]
                    z = u[j]
                    ez = math.exp(z)
                    h = 1.0 / ez
                    el = r * ez
                    w = kg[b, j + n] if kg.shape[1] else mesh[1, j]
                    rhs = kl * (ul - z) + kr * (u[j + 1] - z) - w * ((1.0 - h) + (el - r) + charge[j])
                    inv = 1.0 / (kl + kr * (1.0 - p[j + 1]) + w * (el + h))
                    p[j] = kl * inv
                    v[j] = (rhs + kr * v[j + 1]) * inv
                du = 0.0
                err = 0.0
                for j in range(n):
                    du = v[j] + p[j] * du
                    err = max(err, abs(du))
                    u[j] += min(max(du, -3.0), 3.0)
                if err < TOL:
                    steps = it + 1
                    break
            out[b, s, 0] = gate[s] - VT * u[0]  # Q_gate/Cox in volts
            out[b, s, 1] = 1.0 - p[0]  # C_quasi-static/Cox
            out[b, s, 2] = steps
            if store.shape[2]:
                for j in range(store.shape[2]):
                    store[b, s, j] = VT * u[j * skip]
            if adj.shape[2]:
                wnext = 0.0
                for j in range(n - 1, -1, -1):
                    kl = k[j - 1] if j else beta
                    wnext = (VT * u[j] - ref[b, s, j] + k[j] * wnext) * p[j] / kl
                    v[j] = wnext
                z = VT * p[0]
                lam0 = 0.0
                for j in range(n):
                    lj = v[j] + p[j] * lam0
                    ln = v[j + 1] + p[j + 1] * lj
                    tmp = k[j] * (u[j] - u[j + 1])
                    ga[b, j] -= VT * (lj - ln) * tmp
                    adj[b, s, j] = z * (1.0 - p[j + 1]) * tmp / beta
                    ez = math.exp(u[j])
                    ff = 1.0 - 1.0 / ez + r * (ez - 1.0) + charge[j]
                    ga[b, n + j] -= VT * lj * ff
                    adj[b, s, n + j] = z * ff / beta
                    lam0 = lj
                    z *= p[j + 1]


def closure(a, mesh, weights):
    if weights is None:
        return np.empty((len(a), 0))
    n = mesh.shape[1]
    y = mlp(a, weights)
    k = mesh[2] * np.exp(y[:, :n])
    shifted = y[:, n:] / mesh[2]
    w = mesh[1] + shifted
    w[:, 1:] -= shifted[:, :-1]
    assert np.min(w) > 0
    return np.ascontiguousarray(np.concatenate([k, w], axis=1))


def solve2(a, n, alpha, weights=None, ref=None, sample_n=32):
    mesh = grid(n, alpha)
    kg = closure(a, mesh, weights)
    out = np.empty((len(a), len(GATES), 3))
    jac = np.empty((len(a), len(GATES), 2 * n if ref is not None else 0))
    store = np.empty((len(a), len(GATES), sample_n))
    ga = np.zeros((len(a), sample_n * 2))
    solve(
        materials(a),
        mesh,
        kg,
        GATES,
        out,
        jac,
        store,
        ref if ref is not None else store,
        ga,
        n // sample_n,
    )
    if not np.isfinite(out).all() or out[..., 2].min() < 0:
        raise ArithmeticError("Newton failure")
    return out, store, jac, ga
