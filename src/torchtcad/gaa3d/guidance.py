"""Barycentric prolongation and coarse-grid initialization. Fine equations stay intact."""

from __future__ import annotations

from dataclasses import replace
from time import perf_counter as now

import numpy as np
from scipy.sparse import csr_matrix

from ..solver import NotConverged, Simulation, State, _add


def weights(target, source, ns, p):
    # Recreate the containing Freudenthal simplex using the same interval
    # orientations as geometry._build. Weights are nonnegative barycentric
    # differences of the three ordered coordinates, also on chamfer faces.
    x = target.points[:ns]
    lo = np.zeros((ns, 3), np.int32)
    w = np.zeros((ns, 3))
    for j, (v, ax) in enumerate(zip(x.T, source.axes)):
        pos = np.searchsorted(ax, v, side="right").clip(1, len(ax) - 1)
        lo[:, j] = pos - 1
        w[:, j] = ((v - ax[pos - 1]) / (ax[pos] - ax[pos - 1])).clip(0.0, 1.0)
    y = 0.5 * (source.axes[1][lo[:, 1]] + source.axes[1][lo[:, 1] + 1])
    z = 0.5 * (source.axes[2][lo[:, 2]] + source.axes[2][lo[:, 2] + 1])
    neg = np.zeros_like(lo)
    neg[:, 1] = (np.mod(y, p.pitch_nm) > (p.height_nm + 2 * (p.il_nm + p.highk_nm)) * 0.5) & (
        y >= 0
    )
    neg[:, 2] = z < source.axes[2][-1] * 0.5
    w = np.where(neg, 1.0 - w, w)
    order = np.argsort(-w, axis=1)
    coord = lo + neg
    vec = 1 - 2 * neg
    descending = np.take_along_axis(w, order, axis=1)
    basis = np.column_stack((np.ones(ns), descending)) - np.column_stack((descending, np.zeros(ns)))
    indices = []
    rr = np.arange(ns)
    for k in range(4):
        indices.append((source.index[tuple(coord.T)], basis[:, k]))
        if k < 3:
            idx = rr, order[:, k]
            coord[idx] += vec[idx]
    return indices


def prolongator(target, source, active, p):
    n = target.s if active else target.n
    m = source.s if active else source.n
    indices = weights(target, source, n, p)
    cols = np.column_stack([j for j, _ in indices])
    vals = np.column_stack([k for _, k in indices])
    invalid = (cols < 0) | (cols >= m)
    if np.max(vals[invalid], initial=0.0) > 1e-10:
        raise ArithmeticError("Incompatible tetrahedra")
    vals[invalid] = 0.0
    cols[invalid] = 0
    missing = np.flatnonzero(vals.sum(1) < 1.0e-12)
    if len(missing):
        raise ArithmeticError("Unmapped fine vertices")
    vals /= vals.sum(1, keepdims=True)
    P = csr_matrix(
        (vals.ravel(), cols.ravel(), len(indices) * np.arange(n + 1, dtype=np.int32)), shape=(n, m)
    )
    P.eliminate_zeros()
    P.sort_indices()
    if max(abs(P @ np.ones(m) - 1.0)) > 1.0e-10 or np.any(P.data < 0.0):
        raise ArithmeticError("Inconsistent prolongation")
    return P, len(missing)


def id_bias(z):
    return tuple(z.bias)


class Guidance:
    coarse = None

    def initialize_guide(self):
        tick = now()
        spec = replace(self.config, grid="coarse")
        opts = replace(self.options, stack_guidance="none", strict=True, keep_fields=False)
        self.coarse = Simulation(spec.device(), options=opts)
        self.coarse._internal = True
        self.pot, ma = prolongator(self.mesh, self.coarse.mesh, False, spec)
        self.act, mb = prolongator(self.mesh, self.coarse.mesh, True, spec)
        self.cache = {}
        self.stats["guidance"] = dict(
            setup_s=now() - tick,
            per_bias_s=0.0,
            unmapped_vertices=(ma, mb),
            coarse=self.coarse.stats,
            operator_active=opts.learned,
            initialization=self.options.stack_guidance,
            initial_fallback=False,
            corrector="unmodified fine DG",
            grid=spec.grid,
        )
        if opts.learned:
            self.stats["weights_sha256"] = self.coarse.stats["weights_sha256"]

    def coarse_state(self, z):
        k = id_bias(z)
        if k in self.cache:
            return self.cache[k]
        cs = self.coarse
        start = now()
        if cs.state is None and not np.any(z.bias):
            state = cs.equilibrium()
        else:
            state = cs.solve_bias(dict(zip(cs.op.terminals, z.bias)))
        rec = cs.record()
        if not rec["accepted"]:
            raise ArithmeticError("Bad predictor control")
        # Only the two previous states and the current candidate are needed.
        if len(self.cache) >= 8:
            self.cache.pop(next(iter(self.cache)))
        self.cache[k] = state.copy()
        self.stats["guidance"]["per_bias_s"] += now() - start
        return self.cache[k]

    def lift(self, x, q):
        sf = self.mesh.s
        cs = self.coarse
        approx = np.zeros_like(self.op.ref)
        approx[:, 0] = self.pot @ x[:, 0]
        approx[:sf, 1:] = self.act @ x[: cs.mesh.s, 1:]
        dq = np.zeros((cs.mesh.s, 2))
        dq[cs.additional.free, :] = q.reshape(2, -1).T
        corr = (self.act @ dq)[self.additional.free].T.ravel()
        return approx, corr

    def equilibrium(self):
        if self.coarse is None:
            return super().equilibrium()
        self._previous.clear()
        self.cache.clear()
        tick = now()
        self.stats["coupled_model"] = type(self.additional).__name__
        z = State(self.op.ref.copy(), np.zeros_like(self.op.ref), np.zeros(len(self.op.terminals)))
        self.coarse.state = None
        a = self.coarse_state(z)
        z.x, z.extra = self.lift(a.x, a.extra)
        self.additional.factor = 1.0
        try:
            info = self._newton(z, False)
            self.state = z
            self._log(z, "coarse-equilibrium", tick, info)
            return z
        except (NotConverged, FloatingPointError) as exc:
            self.stats["guidance"]["initial_fallback"] = True
            self._log(z, "coarse-equilibrium", tick, error=exc)
            self.op.P[:, 2:4] = self.op.classical
            self.op.quantum.fill(0.0)
            return super().equilibrium()

    def _extrapolate(self, z, last):
        # Use exactly the same accepted-solution history for both meshes.
        # Extrapolate the difference F - P C and then add P C(new).
        if self.coarse is None:
            return super()._extrapolate(z, last)
        gate = self.op.terminals.index("gate")
        if self.options.stack_guidance == "ramp" and (
            abs(z.bias[gate] - last.bias[gate]) > 1.0e-14 or abs(z.bias[gate]) > 1.0e-14
        ):
            info = self.stats["guidance"]
            info["gate_steps_with_native_predictor"] = (
                info.get("gate_steps_with_native_predictor", 0) + 1
            )
            return super()._extrapolate(z, last)
        c0 = self.coarse_state(last)
        c1 = self.coarse_state(z)
        base = self._previous
        used = super()._extrapolate(z, last)
        x, q = c1.x - c0.x, c1.extra - c0.extra
        if used:
            v = base[-1]
            cv = self.coarse_state(v)
            h = np.max(abs(last.bias - v.bias))
            s = np.max(abs(last.bias - z.bias))
            px = (c0.x - cv.x) / h
            pq = (c0.extra - cv.extra) / h
            x = x - s * px
            q = q - s * pq
            if len(base) > 1:
                v2 = base[-2]
                a = v.bias - v2.bias
                g = np.max(abs(a))
                if (
                    g > 1.0e-12
                    and 0.3 <= h / g <= 3.0
                    and np.max(abs(a * (h / g) - (last.bias - v.bias))) <= 1.0e-11
                ):
                    v0 = self.coarse_state(v2)
                    f = s * (s + h) / (h + g)
                    x -= f * (px - (cv.x - v0.x) / g)
                    q -= f * (pq - (cv.extra - v0.extra) / g)
        delta, dq = self.lift(x, q)
        _add(z.x, z.lo, delta.clip(-4.0, 4.0))
        z.extra += dq.clip(-2.0, 2.0)
        # Retrying a failed step must permit a smaller step. The fine solver
        # may clear extrapolation history after the first failed prediction.
        return used

    def close(self):
        if self.coarse is not None:
            self.coarse.close()
            self.coarse = None
        super().close()
