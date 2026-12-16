"""Trusted Python material laws. Models operate on independent nodes or edges.

Callbacks receive SI geometry, volts, densities in cm^-3, and return physical
rates or dimensionless factors. Local vectorized differences are used only
for the callback. The finite-volume Jacobian itself remains analytic.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from .device import NREF, H, finite


@dataclass
class Local:
    xyz_nm: np.ndarray
    voltage: np.ndarray
    n_cm3: np.ndarray
    p_cm3: np.ndarray
    doping_cm3: np.ndarray
    temperature_K: float
    Fn_V: np.ndarray
    Fp_V: np.ndarray


def local(t, x, ids, shift=-1, h=0.0):
    u, a, b = x[ids].T
    if shift == 0:
        u = u + h
    if shift == 1:
        a = a + h
    if shift == 2:
        b = b + h
    n = t.np[ids, 0] * NREF * 1e-6 * (np.exp(h) if shift in (0, 1) else 1.0)
    p = t.np[ids, 1] * NREF * 1e-6 * (np.exp(-h if shift == 0 else h) if shift in (0, 2) else 1.0)
    return Local(t.m.points[ids], t.vt * u, n, p, t.m.doping[ids], t.temp, -t.vt * a, t.vt * b)


def _array(values, shape):
    a = np.broadcast_to(np.asarray(values, float), shape)
    if not np.isfinite(a).all():
        raise FloatingPointError("Nonfinite constitutive law")
    return a


class Rate:
    """Additional e-h recombination in cm^-3/s. Negative values represent generation.

    For a specified contact, the same interface receives cm^-2/s instead.
    Both species receive an identical source term, so electric charge is conserved.
    """

    def __init__(self, fn, contact=None, step=2.0e-5, insulator=None):
        if contact and insulator:
            raise ValueError("Select an electrode or an explicit insulator")
        self.insulator = insulator
        self.fn = fn
        self.contact = contact
        self.step = step

    def __call__(self, t, x, lo):
        if self.insulator is not None:
            from .interfaces import surface_area

            area = surface_area(t.dev, t.m, materials=self.insulator)
            ids = np.flatnonzero(area > 0)
            if not len(ids):
                raise ValueError("Unknown insulator or no semiconductor interface")
            weight = area[ids] * t.t0 / (NREF * 1.0e-4 * H)
        elif self.contact is None:
            ids = np.arange(t.m.s)
            weight = t.P[ids, 0] * t.t0 / (NREF * 1.0e-6)
        else:
            area = np.zeros(t.m.n)
            for p in t.m.patches:
                if p.name == self.contact:
                    area[p.nodes] += p.area
            ids = np.flatnonzero(area > 0)
            if not len(ids) or np.max(ids) >= t.m.s:
                raise ValueError("Surface-rate contact not found in semiconductor")
            weight = area[ids] * t.t0 / (NREF * 1.0e-4 * H)

        def v(j, h):
            return weight * _array(self.fn(local(t, x, ids, j, h)), ids.shape)

        value = v(-1, 0.0)
        t.R[ids, 1:] += value[:, None]
        for j in range(3):
            d = (v(j, self.step) - v(j, -self.step)) / (2 * self.step)
            t.blocks[t.diag[ids], 1:, j] += d[:, None]


class Mobility:
    """Scale edge flux and differentiate the ratio. fn(left,right) returns (electron,hole).

    Ratios must be positive and should be symmetric on exchanging the two ends.
    The function must act pointwise over independent rows.
    """

    def __init__(self, fn, step=2.0e-5):
        self.fn = fn
        self.step = step

    def __call__(self, t, x, lo):
        sel = np.flatnonzero(t.m.transport > 0)
        i, j = t.m.edges[sel].T
        L, R = local(t, x, i), local(t, x, j)

        def val(a, b):
            n, p = self.fn(a, b)
            y = np.column_stack([_array(n, i.shape), _array(p, i.shape)])
            if np.min(y, initial=1.0) <= 0:
                raise ValueError("Mobility must stay positive")
            return y

        factor = val(L, R)
        oi, oj = t.off[sel].T
        raw = t.F[sel, 1:].copy()
        delta = raw * (factor - 1.0)
        dl = -t.blocks[oj, 1:, :] * (factor - 1.0)[:, :, None]
        dr = t.blocks[oi, 1:, :] * (factor - 1.0)[:, :, None]
        for var in range(3):
            h = self.step
            dl[:, :, var] += (
                raw * (val(local(t, x, i, var, h), R) - val(local(t, x, i, var, -h), R)) / (2 * h)
            )
            dr[:, :, var] += (
                raw * (val(L, local(t, x, j, var, h)) - val(L, local(t, x, j, var, -h))) / (2 * h)
            )
        # The off-diagonal contains the derivative of this face, not a node sum.
        np.add.at(t.blocks[:, 1:, :], t.diag[i], dl)
        np.add.at(t.blocks[:, 1:, :], t.diag[j], -dr)
        t.blocks[oi, 1:, :] += dr
        t.blocks[oj, 1:, :] -= dl
        t.F[sel, 1:] += delta
        np.add.at(t.R[:, 1:], i, delta)
        np.add.at(t.R[:, 1:], j, -delta)


class Traps:
    """Example of a user-supplied coupled scalar field with a finite relaxation time.

    Bound electrons f obey tau df/dt = n/(n+n_half)-f. The Poisson equation
    sees negative occupied charge. The AC electron storage includes that charge.
    """

    def __init__(self, op, density_cm3=1e15, n_half_cm3=1e15, tau_s=1e-8):
        self.t = op
        self.ids = np.flatnonzero((op.m.active_volume > 0) & (op.pin[:, 0] < 0))
        self.nvar = len(self.ids)
        self.charge = finite(density_cm3, "density_cm3", True) * 1.0e6 / NREF * op.P[self.ids, 0]
        self.half = finite(n_half_cm3, "n_half_cm3", True) * 1.0e6 / NREF
        self.tau = finite(tau_s, "tau_s", True)

    def prepare(self, z):
        if z.extra is None:
            z.extra = np.zeros(self.nvar)
        self.t.P[:, 1] = self.t.m.doping * 1.0e6 / NREF
        self.t.P[self.ids, 1] -= self.charge * z.extra / self.t.P[self.ids, 0]

    def matrices(self, z, J, storage=False):
        k = np.arange(self.nvar)
        p = 3 * self.ids
        f = self.t.np[self.ids, 0] / (self.t.np[self.ids, 0] + self.half)
        b = sp.csr_matrix((self.charge, (p, k)), shape=(J.shape[0], self.nvar))
        dg = -f * (1.0 - f)
        c = sp.csr_matrix(
            (np.r_[dg, dg], (np.tile(k, 2), np.r_[p, p + 1])), shape=(self.nvar, J.shape[0])
        )
        g = sp.bmat([[J, b], [c, sp.eye(self.nvar)]], format="csr")
        m = sp.csr_matrix((self.charge * self.t.t0, (p + 1, k)), shape=b.shape)
        return z.extra - f, g, m

    def dynamic_mass(self):
        return sp.eye(self.nvar, format="csr") * self.tau

    def indices(self, t):
        return np.r_[t.free, 3 * t.m.n + np.arange(self.nvar)]

    def output(self, z):
        y = np.zeros(self.t.m.n)
        y[self.ids] = z.extra
        return dict(trap_occupancy=y)


class ContactFlux:
    """Replace the particle exchange law at one Schottky electrode.

    fn(state) gives two outward fluxes in cm^-2 s^-1. The state contains
    the carrier concentrations and the potentials referred to the local
    electrode voltage. Pointwise laws independent of absolute voltage
    preserve common-mode symmetry. The electric potential remains pinned.
    """

    def __init__(self, contact, fn, step=1.0e-5):
        self.contact = contact
        self.fn = fn
        self.step = finite(step, "differentiation step", True)

    def __call__(self, t, x, lo):
        if self.contact not in t.terminals:
            raise ValueError("Unknown contact name")
        k = t.terminals.index(self.contact)
        if k in t.exchange:
            raise ValueError("Only one exchange law per terminal")
        area = np.zeros(t.m.n)
        for term, patch in t.sch:
            if term == k:
                area[patch.nodes] += patch.area
        ids = np.flatnonzero(area > 0)
        if not len(ids):
            raise ValueError("ContactFlux requires a Schottky contact")
        weight = area[ids] * t.t0 / (NREF * 1.0e-4 * H)

        def v(j, h):
            state = local(t, x, ids, j, h)
            voltage = state.voltage - t.ref[ids, 0] * t.vt
            state.voltage = state.voltage - voltage
            state.Fn_V = state.Fn_V - voltage
            state.Fp_V = state.Fp_V - voltage
            fn, fp = self.fn(state)
            return weight[:, None] * np.column_stack([_array(fn, ids.shape), _array(fp, ids.shape)])

        native = t.P[ids, 13:15]
        mn, mp = (native * t.np[ids]).T
        correction = v(-1, 0.0) - native * (t.np[ids] - t.P[ids, 15:17])
        jac = np.empty((len(ids), 2, 3))
        h = self.step
        for j in range(3):
            jac[:, :, j] = (v(j, h) - v(j, -h)) / (2.0 * h)
        jac[:, 0, 0] -= mn
        jac[:, 0, 1] -= mn
        jac[:, 1, 0] += mp
        jac[:, 1, 2] -= mp
        t.R[ids, 1:] += correction
        t.blocks[t.diag[ids], 1:, :] += jac
        t.exchange[k] = (ids, correction[:, 0] - correction[:, 1], jac[:, 0] - jac[:, 1])
