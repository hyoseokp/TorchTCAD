"""Fermi–Dirac carrier statistics for 3D parabolic bands.

F_{1/2} is normalized to exp(eta) in the dilute limit. We tabulate both the
forward log integral and its inverse correction on a strictly monotone grid.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.special import expit, roots_legendre


@lru_cache(maxsize=1)
def _table():
    # t=sqrt(E/kT) removes the derivative singularity at the band edge.
    t, w = roots_legendre(560)
    t = (t + 1) * 5.5
    w = w * 5.5 * t * t * (4.0 / np.sqrt(np.pi))
    axis = np.linspace(-24.0, 60.0, 8401)
    vals = []
    slopes = []
    for et in np.array_split(axis, 16):
        occ = expit(et[:, None] - t[None, :] ** 2)
        fd = occ @ w
        vals.append(np.log(fd))
        slopes.append((occ * (1.0 - occ)) @ w / fd)
    q = np.concatenate(vals)
    derivative = np.concatenate(slopes)
    if not (np.diff(q) > 0).all():
        raise ArithmeticError("Invalid Fermi integral table")
    return (
        CubicHermiteSpline(axis, q, derivative),
        CubicHermiteSpline(q, axis - q, 1.0 / derivative - 1.0),
        q[-1],
    )


def log_fd(eta):
    eta = np.asarray(eta, float)
    if not np.isfinite(eta).all() or np.max(eta, initial=-np.inf) > 60.0:
        raise ValueError("Reduced Fermi level exceeds 60 kT")
    return np.where(
        eta <= -24,
        eta - np.exp(np.minimum(eta, -24.0)) / (2 * np.sqrt(2)),
        _table()[0](np.maximum(eta, -24.0)),
    )


def excess(log_ratio):
    q = np.asarray(log_ratio, float)
    _, spline, hi = _table()
    if not np.isfinite(q).all() or np.max(q, initial=-np.inf) > hi:
        raise ValueError("Density above the supported parabolic-band Fermi range")
    low = q <= -24.0
    b = np.exp(np.minimum(q, -24.0)) / (2.0 * np.sqrt(2.0))
    return np.where(low, b, spline(np.maximum(q, -24.0))), np.where(
        low, b, spline(np.maximum(q, -24.0), 1)
    )


def contacts(t):
    """Enforce charge neutrality at fixed quasi-Fermi levels."""
    arr = []
    for name, value in [("Nc_cm3", 2.8e19), ("Nv_cm3", 1.04e19)]:
        dos = (
            np.array([mat.get(name, value) for mat in t.m.materials])[t.m.mat]
            * 1.0e-18
            * (t.temp / 300.0) ** 1.5
        )
        if np.min(dos) <= 0:
            raise ValueError("Positive density of states required")
        arr.append(np.log(dos))
    nc, nv = arr
    phi = t.ref[:, 0].copy()
    a = t.classical[:, 0] - nc
    b = t.classical[:, 1] - nv
    lo = phi - 30.0
    hi = phi + 30.0
    for _ in range(60):
        m = 0.5 * (lo + hi)
        err = np.exp(nc + log_fd(m + a)) - np.exp(nv + log_fd(b - m)) - t.P[:, 1]
        hi = np.where(err >= 0, m, hi)
        lo = np.where(err < 0, m, lo)
    fixed = t.pin[:, 1] >= 0
    t.ref[fixed, 0] = m[fixed]
    corr = np.zeros_like(t.quantum)
    for j, eta in enumerate((m + a, b - m)):
        corr[fixed, j] = log_fd(eta[fixed]) - eta[fixed]
    t.quantum[:] = corr
    t.P[:, 2:4] = t.classical + corr
    return np.column_stack([nc, nv]), corr
