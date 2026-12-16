"""Classical quasi-static 1D MOS capacitor. FP64, SI units, p-type silicon.
Potential u is scaled by Vt, x by the bulk majority Debye length.
Stack: ideal gate / EOT / Si with prescribed acceptor enrichment / grounded back.
The oxide is condensed into a Robin condition. No transport or AC dispersion.
"""

import math

import numpy as np

VT = 1.380649e-23 * 300 / 1.602176634e-19
EPS = 11.7 * 8.8541878128e-12
GATES = np.linspace(-0.35, 1.25, 33)
L = 24.0
MAXITER = 48
TOL = 1e-10


def designs(count, seed, dist="test"):
    rng = np.random.default_rng(seed)
    a = rng.uniform(-1.0, 1.0, (count, 4))
    if dist == "ood":
        a[:, 0] = rng.choice([-1, 1], count) * rng.uniform(1.03, 1.23, count)
        a[:, 2] = rng.uniform(1.05, 1.6, count)
    if dist == "uniform":
        a[:, 2] = -1.0
    return np.ascontiguousarray(a)


def materials(a):
    p0 = 10 ** (23 + 0.8 * a[:, 0])  # m^-3
    r = (1e16 / p0) ** 2
    ld = np.sqrt(EPS * VT / (1.602176634e-19 * p0))
    eot = (1.8 + 1.0 * a[:, 1]) * 1e-9
    beta = ld / (3 * eot)
    d = 1.0 + a[:, 2]
    lam = 1.2 * 2.5 ** a[:, 3]
    return np.ascontiguousarray(np.column_stack([beta, r, d, lam]))


def grid(n, alpha):
    t = np.arange(n + 1, dtype=float) / n
    x = L * np.expm1(alpha * t) / math.expm1(alpha) if alpha else L * t
    h = np.diff(x)
    w = 0.5 * (h + np.r_[0.0, h[:-1]])
    return np.ascontiguousarray(np.stack([x[:-1], w, 1 / h]))


def mlp(a, weights):
    return 0.22 * np.tanh(np.tanh(a @ weights["U"] + weights["b"]) @ weights["W"] + weights["c"])


def effective(a, mesh, weights):
    if weights is None:
        return np.empty((len(a), 0))
    return np.ascontiguousarray(np.exp(mlp(a, weights)) * mesh[2])


def stats(y, ref):
    e = np.abs(y[..., :2] - ref[..., :2])
    return dict(
        q_mV_max=float(1e3 * e[..., 0].max()),
        q_mV_rms=float(1e3 * np.sqrt(np.mean(e[..., 0] ** 2))),
        c_max=float(e[..., 1].max()),
        c_rms=float(np.sqrt(np.mean(e[..., 1] ** 2))),
        c_p99=float(np.quantile(e[..., 1], 0.99)),
        unconverged=int((y[:, :, 2] < 0).sum()),
    )


def cpu_functions():
    import numba as nb

    @nb.njit(parallel=True, nogil=True, cache=True)
    def solve(params, mesh, kg, gate, out, adj):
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
                        w = mesh[1, j]
                        rhs = (
                            kl * (ul - z) + kr * (u[j + 1] - z) - w * ((1.0 - h) + (el - r) + charge[j])
                        )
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
                if adj.shape[2]:
                    z = VT * p[0]
                    for j in range(n):
                        # d (Q/Cox) / d log(k_j) from symmetric Poisson Jacobian
                        adj[b, s, j] = z * (1.0 - p[j + 1]) * k[j] * (u[j] - u[j + 1]) / beta
                        z *= p[j + 1]

    return solve


_solve = None


def cpu(a, n, alpha, weights=None, gates=GATES, grad=False, given=None):
    global _solve
    if _solve is None:
        _solve = cpu_functions()
    mesh = grid(n, alpha)
    params = materials(a)
    kg = effective(a, mesh, weights) if given is None else given
    out = np.empty((len(a), len(gates), 3))
    jac = np.empty((len(a), len(gates), n if grad else 0))
    _solve(params, mesh, kg, gates, out, jac)
    if not np.isfinite(out).all() or out[..., 2].min() < 0:
        raise ArithmeticError("unconverged: " + str((out[..., 2] < 0).sum()))
    return (out, jac) if grad else out
