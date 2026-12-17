"""Diagnostic electron transfer from Si to the gate through the actual oxide stack.

Supply is Tsu-Esaki, with a WKB integral on piecewise-linear electrostatic
barriers. Currents are coupled to continuity. The barrier derivative is
lagged inside Newton. The residual always re-evaluates the barrier.
This is an illustrative effective supply model, without traps or holes.
"""

import math
from itertools import combinations

import numba as nb
import numpy as np
from scipy.constants import elementary_charge as q
from scipy.constants import hbar, m_e
from scipy.sparse import csr_matrix

from .device import GateBarrier


def skin(cells):
    f = []
    for select in combinations(range(4), 3):
        q = np.sort(cells[:, select], axis=1).astype(np.int64)
        f.append((q[:, 0] << 40) + (q[:, 1] << 20) + q[:, 2])
    k, c = np.unique(np.concatenate(f), return_counts=True)
    if not (c.max() <= 2):
        raise ArithmeticError("GAA3D geometry or field operator check failed")
    v = k[c == 1]
    return np.column_stack((v >> 40, (v >> 20) & 1048575, v & 1048575)).astype(np.int32)


def interface_rays(m, p):
    """Control areas on Si faces. Integrate with vertex mass lumping.
    Each chamfer has its own normal; a vertex can own several rays.
    """
    surf = skin(m.cells[(m.region == 0) | (m.region == 2)])
    xyz = m.points[surf]
    mid = xyz.mean(1)
    E = p.extension_nm
    sort_x = (mid[:, 0] > E + 1e-10) & (mid[:, 0] < E + p.length_nm - 1e-10)
    good = sort_x & ((mid[:, 1] > 0) | np.isclose(mid[:, 1], -p.box_nm))
    tri = surf[good]
    pts = xyz[good]
    center = mid[good]
    norm = np.cross(pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0])
    if not (np.max(abs(norm[:, 0])) < 1.0e-9):
        raise ArithmeticError("GAA3D geometry or field operator check failed")
    area = 0.5 * np.linalg.norm(norm, axis=1)
    D = p.highk_nm + p.il_nm
    A = p.height_nm + 2 * D
    B = p.width_nm + 2 * D
    body = center[:, 1] < 0
    ycenter = np.floor(center[:, 1] / p.pitch_nm) * p.pitch_nm + A / 2
    away = np.array([np.zeros_like(ycenter), center[:, 1] - ycenter, center[:, 2] - B / 2]).T
    away[body] = [0, 1, 0]
    outward = norm * np.sign(np.sum(norm * away, axis=1))[:, None]
    orient = np.rint(np.sign(outward[:, 1:]) * (np.abs(outward[:, 1:]) > 1.0e-10)).astype(np.int32)
    aa = np.column_stack((tri.ravel(), np.repeat(orient, 3, axis=0)))
    active, back = np.unique(aa, axis=0, return_inverse=True)
    areas = np.bincount(back.ravel(), np.repeat(area / 3.0, 3))
    ids = active[:, 0]
    direction = active[:, 1:].astype(float)
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    yz = m.points[ids, 1:]
    body = yz[:, 0] < 0
    a = np.floor(yz[:, 0] / p.pitch_nm) * p.pitch_nm
    pos = np.column_stack((yz[:, 0] - a, yz[:, 1]))
    layers = []
    for cap in [p.highk_nm, 0.0]:
        end = np.where(direction > 0, np.array([A, B]) - cap, cap)
        dist = np.full_like(end, np.inf)
        np.divide(end - pos, direction, where=direction != 0, out=dist)
        length = np.min(dist, axis=1)
        length[body] = p.box_nm
        layers.append(length)
    d1, d2 = layers
    perimeter = 2 * (p.height_nm + p.width_nm) - 4 * p.bevel_nm * (2.0 - math.sqrt(2.0))
    if not np.isclose(areas[~body].sum(), p.length_nm * 3 * perimeter, rtol=1e-11, atol=1e-10):
        raise ArithmeticError("Invalid sheet tunneling area")
    if not np.isclose(areas[body].sum(), p.length_nm * B, rtol=1e-11, atol=1e-10):
        raise ArithmeticError("Invalid lower gate area")
    if not (np.all(np.isfinite(direction)) and np.min(d1) > 0 and np.min((d2 - d1)[~body]) > 0):
        raise ArithmeticError("GAA3D geometry or field operator check failed")
    if not (np.max(ids) < m.s):
        raise ArithmeticError("GAA3D geometry or field operator check failed")
    return ids, direction, areas, d1, d2


def interp_yz(m, p, ids, coord):
    """Interpolate on the constant-x Freudenthal triangle in the YZ plane."""
    Y, Z = m.axes[1:]
    ix = np.searchsorted(m.axes[0], m.points[ids, 0])
    shape = coord.shape[:2]
    y, z = coord.reshape(-1, 2).T
    j = np.searchsorted(Y, y, side="right").clip(1, len(Y) - 1) - 1
    k = np.searchsorted(Z, z, side="right").clip(1, len(Z) - 1) - 1
    yc = 0.5 * (Y[j] + Y[j + 1])
    zc = 0.5 * (Z[k] + Z[k + 1])
    negy = (np.mod(yc, p.pitch_nm) > p.height_nm * 0.5 + p.highk_nm + p.il_nm) & (yc >= 0)
    negz = zc < Z[-1] * 0.5
    wy = ((y - Y[j]) / (Y[j + 1] - Y[j])).clip(0.0, 1.0)
    wz = ((z - Z[k]) / (Z[k + 1] - Z[k])).clip(0.0, 1.0)
    wy = np.where(negy, 1.0 - wy, wy)
    wz = np.where(negz, 1.0 - wz, wz)
    i = np.repeat(ix, shape[1])
    j0 = j + negy
    k0 = k + negz
    j1 = j + (~negy)
    k1 = k + (~negz)
    v0 = m.index[i, j0, k0]
    v1 = m.index[i, np.where(wy > wz, j1, j0), np.where(wy > wz, k0, k1)]
    v2 = m.index[i, j1, k1]
    verts = np.column_stack([v0, v1, v2]).astype(np.int32)
    weights = np.column_stack([1.0 - np.maximum(wy, wz), abs(wy - wz), np.minimum(wy, wz)])
    if not (np.min(weights) >= 0 and np.max(abs(weights[verts < 0]), initial=0.0) < 1.0e-11):
        raise ArithmeticError("GAA3D geometry or field operator check failed")
    weights[verts < 0] = 0.0
    verts[verts < 0] = 0
    n = len(y)
    R = csr_matrix(
        (weights.ravel(), verts.ravel(), np.arange(n + 1, dtype=np.int32) * 3), shape=(n, m.n)
    )
    R.eliminate_zeros()
    if not (
        np.max(abs(R @ m.points[:, 1] - y)) < 1e-10 and np.max(abs(R @ m.points[:, 2] - z)) < 1e-10
    ):
        raise ArithmeticError("GAA3D geometry or field operator check failed")
    return R


def quadrature(order):
    a, w = np.polynomial.legendre.leggauss(order)
    e = []
    weights = []
    intervals = (0.0, 0.16, 0.50, 1.05, 1.85, 3.20)
    for lo, hi in zip(intervals, intervals[1:]):
        e.extend(lo + (hi - lo) * 0.5 * (1.0 + a))
        weights.extend(0.5 * (hi - lo) * w)
    return np.array(e), np.array(weights)


@nb.njit(inline="always")
def area_sqrt(aa, bb):
    # Exact integral on a unit segment of sqrt(max(U-linear-E,0)).
    if max(aa, bb) <= 0.0:
        return 0.0
    if min(aa, bb) < 0.0:
        z = max(aa, bb)
        return 2.0 / 3.0 * z * math.sqrt(z) / abs(bb - aa)
    a = math.sqrt(aa)
    b = math.sqrt(bb)
    return (2.0 / 3.0) * (aa + a * b + bb) / (a + b)


@nb.njit(inline="always")
def soft(x):
    return max(x, 0.0) + math.log1p(math.exp(-abs(x)))


@nb.njit(inline="always")
def occ(x):
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0.0 else math.exp(x) / (1.0 + math.exp(x))


@nb.njit(cache=True, parallel=True)
def integrate(line, u, quant, eta, delta, wt, c1, c2, b1, b2, energy, w, vt):
    n = len(wt)
    stats = np.empty((n, 3))
    s = (line.shape[1] - 1) // 2
    for i in nb.prange(n):
        e1 = b1 + u[i] + quant[i]
        e2 = b2 + u[i] + quant[i]
        a = 0.0
        b = 0.0
        c = 0.0
        for j in range(len(energy)):
            x = eta[i] - energy[j] / vt
            z = x + delta[i]
            if max(x, z) < -53.0:
                continue
            el = e1 - energy[j]
            ek = e2 - energy[j]
            v = 0.0
            r = 0.0
            for segment in range(s):
                v += area_sqrt(el - line[i, segment], el - line[i, segment + 1])
                if c2[i] > 0.0:
                    r += area_sqrt(ek - line[i, segment + s], ek - line[i, segment + s + 1])
            t = w[j] * math.exp(-v * c1[i] - r * c2[i])
            # Exact zero for equal electrochemical voltages.
            a += t * (soft(x) - soft(z))
            b += t * occ(x)
            c += t * occ(z)
        stats[i, 0] = a * wt[i]
        stats[i, 1] = b * wt[i]
        stats[i, 2] = c * wt[i]
    return stats


class GateTunneling:
    def __init__(self, sim, p, barrier=GateBarrier()):
        t = sim.op
        m = sim.mesh
        ids, v, areas, l1, l2 = interface_rays(m, p)
        self.area = areas
        self.ids = ids
        self.tag = t.terminals.index("gate")
        self.body = m.points[ids, 1] < 0
        self.p = barrier
        r = barrier.nline
        d = np.column_stack(
            (
                np.linspace(np.zeros_like(l1), l1, r + 1, axis=-1),
                np.linspace(l1, l2, r + 1, axis=-1)[:, 1:],
            )
        )
        sample = m.points[ids, None, 1:] + v[:, None, :] * d[:, :, None]
        self.rays = interp_yz(m, p, ids, sample)
        tip = self.rays[2 * r :: (2 * r + 1)] @ (t.pin[:, 0] == self.tag).astype(float)
        if not np.allclose(tip, 1.0, atol=1e-10, rtol=0):
            raise ArithmeticError("Open gate ray")
        # Energy and band edges are in eV. Lengths are in nm. Area is in nm².
        self.factor = (
            areas
            * 1.0e-18
            * q**2
            * (barrier.si_mass * m_e)
            * (q * t.vt)
            / (2 * math.pi**2 * hbar**3)
            / t.i0
        )
        wave = 2.0e-9 * math.sqrt(2 * m_e * q) / hbar / r
        self.si = wave * l1 * math.sqrt(barrier.oxide_mass)
        self.hk = wave * (l2 - l1) * math.sqrt(barrier.hk_mass)
        self.e, self.w = quadrature(barrier.order)
        self.logNc = math.log(barrier.Nc_cm3 / 1.0e18)
        self.centre = p.extension_nm + 0.5 * p.length_nm
        self.right = m.points[ids, 0] >= self.centre

    def evaluate(self, t, z):
        idx = self.ids
        u = z.x[:, 0] * t.vt
        line = (self.rays @ u).reshape(len(idx), -1)
        eta = t.P[idx, 2] + z.x[idx, 0] + z.x[idx, 1] - self.logNc
        # E_Fn = -Fn, E_FG = -Vg, for electron energies in eV.
        gap = -z.x[idx, 1] - t.bias[self.tag] / t.vt
        v = integrate(
            line,
            u[idx],
            t.quantum[idx, 0] * t.vt,
            eta,
            gap,
            self.factor,
            self.si,
            self.hk,
            self.p.oxide_offset_eV,
            self.p.hk_offset_eV,
            self.e,
            self.w,
            t.vt,
        )
        return v
