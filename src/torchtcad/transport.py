"""Conservative, dimensionless drift diffusion operators.

x = (electrostatic potential / Vt, electron log activity, hole log activity).
An edge is oriented from i to j. Electron/hole particle rates are both positive
outwards. Conventional current into the device from a pinned contact is Fp-Fn.
"""

from __future__ import annotations

import math

import numba as nb
import numpy as np
from scipy.sparse import bsr_matrix

from .device import EPS0, KB, MU, NREF, H, Q, finite


@nb.njit(cache=True, inline="always")
def _shape(x):
    # B(-x), derivative of log B(-x). Derivative at zero is 1/2.
    if abs(x) < 0.003:
        t = x * x
        return 1.0 + 0.5 * x + t * (1.0 / 12.0 - t / 720.0 + t * t / 30240.0), 0.5 - x * (
            1.0 / 12.0 - t / 720.0 + t * t / 30240.0
        )
    if x > 0:
        e = math.exp(-x)
        return x / (1.0 - e), 1.0 / x - e / (1.0 - e)
    e = math.exp(x)
    return -x * e / (1.0 - e), 1.0 / x + 1.0 / (1.0 - e)


@nb.njit(cache=True, inline="always")
def _flux(ui, uj, ai, aj, loi, loj, base, sat):
    delta = (ai - aj) + (loi - loj)
    B, z = _shape(uj - ui)
    # Negative signed parameter selects longitudinal electrostatic driving.
    drive = (ui - uj) if sat < 0 else delta
    scale = base / math.sqrt(1.0 + (sat * drive) ** 2)
    if delta >= 0:
        g = scale * math.exp(ui + ai) * B
        f = -g * math.expm1(-delta)
        h = g * math.exp(-delta)
    else:
        h = scale * math.exp(ui + aj) * B
        f = h * math.expm1(delta)
        g = h * math.exp(delta)
    slope = -f * sat * sat * drive / (1.0 + (sat * drive) ** 2)
    if sat < 0:
        return f, f * (1.0 - z) + slope, f * z - slope, g, -h
    return f, f * (1.0 - z), f * z, g + slope, -h - slope


@nb.njit(cache=True, nogil=True)
def evaluate_cpu(x, lo, P, E, edges, diag, offs, blocks, r, flux, state):
    blocks[:] = 0.0
    r[:] = 0.0
    for i in range(len(x)):
        u, a, b = x[i]
        # un/up include the intrinsic reference energy, density of states and
        # any fixed quantum corrections. Derivatives are taken at fixed offsets.
        vol, dop, un0, up0, tn, tp, augn, augp, rad, gen, srh, k, c, kn, kp, nc, pc = P[i]
        un = u + un0
        up = -u + up0
        n = math.exp(un + a) if vol > 0 else 0.0
        p = math.exp(up + b) if vol > 0 else 0.0
        state[i, 0] = n
        state[i, 1] = p
        D = blocks[diag[i]]
        r[i, 0] = vol * (n - p - dop) + k * u - c
        D[0, 0] = vol * (n + p) + k
        D[0, 1] = vol * n
        D[0, 2] = -vol * p
        if vol <= 0:
            continue
        hi = math.exp(0.5 * (un0 + up0))
        np0 = hi * hi
        excess = np0 * math.expm1((a + b) + (lo[i, 1] + lo[i, 2]))
        inv = srh / (tp * (n + hi) + tn * (p + hi))
        f = inv + augn * n + augp * p + rad
        rate = (excess * f - gen) * vol
        dn = vol * (n * p * f + excess * n * (augn - tp * inv * inv))
        dp = vol * (n * p * f + excess * p * (augp - tn * inv * inv))
        r[i, 1] = rate + kn * (n - nc)
        r[i, 2] = rate + kp * (p - pc)
        D[1, 0] = dn - dp + kn * n
        D[1, 1] = dn + kn * n
        D[1, 2] = dp
        D[2, 0] = dn - dp - kp * p
        D[2, 1] = dn
        D[2, 2] = dp + kp * p
    for ie in range(len(edges)):
        i, j = edges[ie]
        g, en, ep, sn, sp = E[ie]
        p_i, p_j = diag[i], diag[j]
        o_i, o_j = offs[ie, 0], offs[ie, 1]
        f = g * ((x[i, 0] - x[j, 0]) + (lo[i, 0] - lo[j, 0]))
        flux[ie, 0] = f
        r[i, 0] += f
        r[j, 0] -= f
        blocks[p_i, 0, 0] += g
        blocks[p_j, 0, 0] += g
        blocks[o_i, 0, 0] = -g
        blocks[o_j, 0, 0] = -g
        if en <= 0:
            flux[ie, 1] = 0.0
            flux[ie, 2] = 0.0
            continue
        for t in range(1, 3):
            sign = 1.0 if t == 1 else -1.0
            ui = sign * x[i, 0] + P[i, t + 1]
            uj = sign * x[j, 0] + P[j, t + 1]
            f, a, b, c, d = _flux(ui, uj, x[i, t], x[j, t], lo[i, t], lo[j, t], E[ie, t], E[ie, t + 2])
            flux[ie, t] = f
            a *= sign
            b *= sign
            r[i, t] += f
            r[j, t] -= f
            blocks[p_i, t, 0] += a
            blocks[p_i, t, t] += c
            blocks[p_j, t, 0] -= b
            blocks[p_j, t, t] -= d
            blocks[o_i, t, 0] = b
            blocks[o_i, t, t] = d
            blocks[o_j, t, 0] = -a
            blocks[o_j, t, t] = -c


def _layout(m):
    n = m.n
    a, b = m.edges.T
    rows = np.r_[np.arange(n), a, b]
    cols = np.r_[np.arange(n), b, a]
    perm = np.lexsort((cols, rows))
    idx = np.empty(len(perm), dtype=np.int32)
    idx[perm] = np.arange(len(perm))
    ptr = np.r_[0, np.bincount(rows, minlength=n).cumsum()].astype(np.int32)
    return ptr, cols[perm].astype(np.int32), idx[:n].copy(), idx[n:].reshape(2, -1).T.copy()


class Transport:
    """Build once per mesh. The sparse pattern is shared by all DC and AC points."""

    def __init__(self, device, mesh):
        self.dev = device
        self.m = mesh
        n = mesh.n
        s = mesh.s
        self.terminals = device.terminals
        self.temp = finite(device.temperature_K, "Temperature", True)
        self.vt = self.temp * KB / Q
        self.t0 = H * H / (MU * self.vt)
        self.q0 = Q * NREF * H**3
        self.i0 = self.q0 / self.t0
        self.diel = EPS0 * self.vt / (Q * NREF * H**2)
        self.ptr, self.col, self.diag, self.off = _layout(mesh)
        self.ed = np.ascontiguousarray(mesh.edges, dtype=np.int32)
        self.P = np.zeros((n, 17))
        self.E = np.zeros((mesh.nedges, 5))
        self.blocks = np.empty((len(self.col), 3, 3))
        self.R = np.empty((n, 3))
        self.F = np.empty((mesh.nedges, 3))
        self.np = np.empty((n, 2))
        self.pin = np.full((n, 3), -1, dtype=np.int32)
        self.pin[s:, 1:] = -2
        self.ref = np.zeros((n, 3))
        self.gate = []
        self.sch = []
        self.quantum = np.zeros((n, 2))
        self._material()
        self._patches()
        self.free = np.flatnonzero(self.pin.ravel() == -1)
        self.poisson = np.flatnonzero(self.pin[:, 0] == -1)
        self.bias = np.zeros(len(self.terminals))
        self.set_bias(self.bias)
        self.hooks = []
        self.exchange = {}
        self.cuda = None
        self.scatter = bsr_matrix((self.blocks, self.col, self.ptr), shape=(3 * n, 3 * n), copy=False)
        self.position = np.full(3 * n, -1, np.int32)
        self.position[self.free] = np.arange(len(self.free))
        self._compressed()

    def _compressed(self):
        # Remove fixed, inactive and structural-zero rows and columns once.
        n = self.m.n
        r = np.repeat(np.arange(n, dtype=np.int32), np.diff(self.ptr))
        mask = np.ones((len(r), 3, 3), dtype=bool)
        mask[:, 0, 1:] = False
        mask[:, 1, 2] = False
        mask[:, 2, 1] = False
        mask[self.diag] = True
        mask &= (self.pin[r] == -1)[:, :, None]
        mask &= (self.pin[self.col] == -1)[:, None, :]
        b, i, j = np.nonzero(mask)
        rows = self.position[3 * r[b] + i]
        cols = self.position[3 * self.col[b] + j]
        sort = np.argsort(rows, kind="stable")
        self.Jpos = ((9 * b + 3 * i + j)[sort]).astype(np.int32)
        self.Jcol = cols[sort].astype(np.int32)
        self.Jptr = np.r_[0, np.bincount(rows, minlength=len(self.free)).cumsum()].astype(np.int32)
        self.Jdiag = np.flatnonzero(rows[sort] == self.Jcol).astype(np.int32)
        if len(self.Jdiag) != len(self.free):
            raise ValueError("Missing diagonal")
        self.Jrow = rows[sort].astype(np.int32)

    def _material(self):
        n = self.m.n
        M = self.dev.model
        known = {
            "interface_charge_cm2",
            "temperature",
            "mobility",
            "srh",
            "auger",
            "radiative",
            "vsat",
            "driving",
            "generation_cm3_s",
            "mu_n_scale",
            "mu_p_scale",
            "quantum",
            "statistics",
        }
        if "temperature" in M:
            raise ValueError("Set temperature_K on the device, not the model")
        if set(M) - known:
            raise ValueError(f"Unknown physical models: {sorted(set(M) - known)}")
        for name in ("srh", "auger", "radiative", "vsat"):
            if name in M and type(M[name]) != bool:
                raise ValueError(f"{name} must be boolean")
        if not 100 <= self.temp <= 650:
            raise ValueError("Current transport parameterization requires 100 to 650 K")

        def field(name, default):
            v = np.array([m.get(name, default) for m in self.m.materials], float)[self.m.mat]
            if not np.isfinite(v).all():
                raise ValueError(name)
            return v

        temp = self.temp
        # Varshni band-gap scaling for Si. Other material models may override ni(T).
        eg = lambda t: 1.17 - 4.73e-4 * t * t / (t + 636.0)
        si = np.array(
            [
                m.get("temperature_law", "silicon" if m.get("name") == "Si" else "fixed") == "silicon"
                for m in self.m.materials
            ]
        )[self.m.mat]
        ni = field("ni_cm3", 1.0e10) * 1.0e6 / NREF
        ni[si] *= (temp / 300.0) ** 1.5 * math.exp((eg(300) / 300 - eg(temp) / temp) * Q / (2 * KB))
        shift = field("intrinsic_shift_V", 0.0) / self.vt
        self.ni = ni
        self.offset = shift
        geom = self.m.active_volume
        self.P[:, 0] = geom
        self.P[:, 1] = self.m.doping * 1.0e6 / NREF
        self.P[:, 2] = np.log(ni) + shift
        self.P[:, 3] = np.log(ni) - shift
        self.classical = self.P[:, 2:4].copy()
        self.P[:, 4] = field("tau_n_s", 1e-6) / self.t0
        self.P[:, 5] = field("tau_p_s", 1e-6) / self.t0
        if M.get("auger", False):
            self.P[:, 6] = field("Cn_cm6_s", 2.8e-31) * (NREF * 1e-6) ** 2 * self.t0
            self.P[:, 7] = field("Cp_cm6_s", 9.9e-32) * (NREF * 1e-6) ** 2 * self.t0
        if M.get("radiative", False):
            self.P[:, 8] = field("B_cm3_s", 4.73e-15) * NREF * 1e-6 * self.t0
        self.P[:, 9] = np.broadcast_to(M.get("generation_cm3_s", 0.0), (n,)) * self.t0 / (NREF * 1e-6)
        self.P[:, 10] = float(bool(M.get("srh", True)))
        self.ref[:, 0] = np.arcsinh(self.P[:, 1] / (2.0 * ni)) - shift
        mob = M.get("mobility", "doping")
        if mob not in ("constant", "doping"):
            raise ValueError("mobility must be constant or doping")
        self.E[:, 0] = self.m.dielectric * self.diel
        a, b = self.m.edges.T
        self.mobility = np.zeros((n, 2))
        for j, (label, hi, low, c, beta, v0) in enumerate(
            [("n", 1350.0, 52.2, 9.68e16, 0.68, 1.07e7), ("p", 480.0, 44.9, 2.23e17, 0.70, 8.37e6)]
        ):
            mu = field("mu_" + label, hi)
            if mob == "doping":
                floor = np.minimum(mu, field("mu_" + label + "_min", low))
                mu = floor + (mu - floor) / (
                    1.0
                    + (np.abs(self.m.doping) / field("nref_" + label, c))
                    ** field("exponent_" + label, beta)
                )
            mu = (
                mu
                * (temp / 300.0) ** field("mobility_temp_exp", -2.2 if mob == "doping" else 0.0)
                * finite(M.get("mu_" + label + "_scale", 1.0), "mobility scale", True)
            )
            if np.any(mu <= 0):
                raise ValueError("Mobility must be positive")
            self.mobility[:, j] = mu
            avg = 2.0 * mu[a] * mu[b] / (mu[a] + mu[b]) * 1e-4
            self.E[:, j + 1] = avg / MU * self.m.transport
            if M.get("vsat", False):
                v = field("vsat_" + label + "_cm_s", v0) * 0.01
                force = M.get("driving", "electric")
                if force not in ("electric", "quasi_fermi"):
                    raise ValueError("driving must be electric or quasi_fermi")
                self.E[:, j + 3] = (
                    (-1 if force == "electric" else 1)
                    * avg
                    * self.vt
                    / (self.m.length * H * 0.5 * (v[a] + v[b]))
                )
        if not np.isfinite(self.E).all() or not np.isfinite(self.P).all():
            raise ValueError("Invalid model parameters")

    def _patches(self):
        for p in self.m.patches:
            k = self.terminals.index(p.name)
            idx = p.nodes
            opt = p.settings
            if p.kind == "ohmic":
                self.pin[idx] = k
            elif p.kind == "metal":
                self.pin[idx, 0] = k
                self.ref[idx, 0] = -float(opt.get("workfunction_V", 0.0)) / self.vt
            elif p.kind == "gate":
                cap = 3.9 * self.diel * p.area / opt["eot_nm"]
                vref = -finite(opt.get("workfunction_V", 0.0), "workfunction") / self.vt
                self.P[idx, 11] += cap
                self.gate.append((k, idx, cap, vref))
            elif p.kind == "schottky":
                self.pin[idx, 0] = k
                self.ref[idx, 0] = finite(opt["surface_potential_V"], "surface_potential") / self.vt
                self.P[idx, 13] += (
                    p.area * finite(opt.get("sn_cm_s", 1e7), "sn", True) * 1.0e-2 * H / (MU * self.vt)
                )
                self.P[idx, 14] += (
                    p.area * finite(opt.get("sp_cm_s", 1e7), "sp", True) * 1.0e-2 * H / (MU * self.vt)
                )
                self.P[idx, 15] = np.exp(self.P[idx, 2] + self.ref[idx, 0])
                self.P[idx, 16] = np.exp(self.P[idx, 3] - self.ref[idx, 0])
                self.sch.append((k, p))
            else:
                raise ValueError("Use a fixed_charge_cm2 parameter on a gate patch")
        self.fixed_charge = np.zeros(self.m.n)
        if "interface_charge_cm2" in self.dev.model:
            from .interfaces import surface_area

            specified = self.dev.model["interface_charge_cm2"]
            values = specified if isinstance(specified, dict) else {None: specified}
            for insulator, charge in values.items():
                area = surface_area(self.dev, self.m, materials=insulator)
                if not area.any():
                    raise ValueError("No matching explicit semiconductor-insulator boundary")
                self.fixed_charge += area * finite(charge, "interface charge") * 1.0e4 / (NREF * H)
        for p in self.m.patches:
            if "fixed_charge_cm2" in p.settings:
                self.fixed_charge[p.nodes] += (
                    p.area
                    * finite(p.settings["fixed_charge_cm2"], "interface charge")
                    * 1e4
                    / (NREF * H)
                )

    def set_bias(self, volts):
        self.bias = np.array(volts, float)
        self.P[:, 12] = self.fixed_charge
        for k, idx, cap, vref in self.gate:
            self.P[idx, 12] += cap * (self.bias[k] / self.vt + vref)

    def enforce(self, x, lo):
        for j, sign in enumerate([1.0, -1.0, 1.0]):
            idx = self.pin[:, j] >= 0
            x[idx, j] = self.ref[idx, j] + sign * self.bias[self.pin[idx, j]] / self.vt
            lo[idx, j] = 0.0

    def evaluate(self, x, lo):
        if self.cuda is None:
            evaluate_cpu(
                x,
                lo,
                self.P,
                self.E,
                self.ed,
                self.diag,
                self.off,
                self.blocks,
                self.R,
                self.F,
                self.np,
            )
        else:
            self.cuda.evaluate(self, x, lo)
        self.exchange.clear()
        for fn in self.hooks:
            fn(self, x, lo)
        return self.R

    def gate_charge(self, x):
        Qs = np.zeros(len(self.bias))
        for k, idx, cap, vref in self.gate:
            Qs[k] += cap @ (self.bias[k] / self.vt + vref - x[idx, 0])
        return Qs

    def terminal(self, x):
        I = np.zeros(len(self.bias))
        Qs = self.gate_charge(x)
        for k in range(len(self.bias)):
            mask = self.pin[:, 0] == k
            Qs[k] += self.R[mask, 0].sum()
            pin = self.pin[:, 1] == k
            I[k] = (self.R[pin, 2] - self.R[pin, 1]).sum()
            t = mask & ~pin
            I[k] += (
                (self.np[t, 0] - self.P[t, 15]) * self.P[t, 13]
                - (self.np[t, 1] - self.P[t, 16]) * self.P[t, 14]
            ).sum()
        for term, (_, correction, _) in self.exchange.items():
            I[term] += correction.sum()
        return I * self.i0, Qs * self.q0

    def matrix(self):
        return self.scatter.tocsr()

    def reduced(self):
        from scipy.sparse import csr_matrix

        n = len(self.free)
        return csr_matrix(
            (self.blocks.ravel()[self.Jpos], self.Jcol, self.Jptr), shape=(n, n), copy=False
        )
