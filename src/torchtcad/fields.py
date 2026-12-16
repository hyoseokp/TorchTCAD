"""Derived vector fields and exact edge-current cuts.

The plotted point vectors solve a weighted local projection problem.
Conservation and terminal checks must use the original oriented fluxes.
"""

from __future__ import annotations

import numpy as np


def project(xyz, edges, coefficients, values):
    """Recover vectors from directional data by local weighted least squares."""
    m = len(xyz)
    d = xyz.shape[1]
    i, j = edges.T
    delta = xyz[j] - xyz[i]
    h = np.linalg.norm(delta, axis=1)
    unit = delta / h[:, None]
    weights = np.maximum(coefficients, 0.0) * h
    axes = np.count_nonzero(unit, axis=1)

    def scatter(quant):
        return np.bincount(i, quant, minlength=m) + np.bincount(j, quant, minlength=m)

    rhs = np.stack([scatter(weights * unit[:, k] * values) for k in range(d)], axis=1)
    if np.all(axes == 1):
        diag = np.stack([scatter(weights * unit[:, k] ** 2) for k in range(d)], axis=1)
        return np.divide(rhs, diag, out=np.zeros_like(rhs), where=diag > 0.0)
    mat = np.empty((m, d, d))
    for row in range(d):
        for col in range(row + 1):
            mat[:, row, col] = mat[:, col, row] = scatter(weights * unit[:, row] * unit[:, col])
    return np.einsum("nij,nj->ni", np.linalg.pinv(mat, hermitian=True, rcond=1.0e-10), rhs)


def reconstruct(xyz, edges, transport, dielectric, state):
    """Electric field in V/m and conventional current density in A/cm²."""
    i, j = edges.T
    area = transport * np.linalg.norm(xyz[j] - xyz[i], axis=1) * 1.0e-14

    def density(flux):
        return project(
            xyz, edges, transport, np.divide(flux, area, out=np.zeros_like(flux), where=area > 0)
        )

    jn = density(state["electron_A"])
    jp = density(state["hole_A"])
    E = project(xyz, edges, dielectric, state["E_edge_V_m"])
    return dict(E_V_m=E, Jn_A_cm2=jn, Jp_A_cm2=jp, J_A_cm2=jn + jp)


def vectors(mesh, state):
    return reconstruct(mesh.points, mesh.edges, mesh.transport, mesh.dielectric, state)


def magnitudes(components):
    return {k: np.linalg.norm(v, axis=1) for k, v in components.items()}


def cut_current(result, position_nm, axis=0):
    """Net current in A crossing a coordinate cut, positive along increasing axis.

    The selected half-space contains nodes with x <= position. Each crossing
    edge contributes once. For branches this is a total over all sheets.
    """
    if not result.fields:
        raise ValueError("Save the fields to integrate cuts")
    m = result.mesh
    if type(axis) != int or not 0 <= axis < m.dim:
        raise ValueError("Invalid cut axis")
    x = m.points[:, axis]
    if not x.min() <= position_nm < x.max():
        raise ValueError("Place the cut inside the mesh")
    i, j = m.edges.T
    mask = (x <= position_nm).astype(int)
    s = mask[i] - mask[j]

    def cur(key):
        return np.array([np.sum(state[key] * s) for state in result.fields])

    n, p = cur("electron_A"), cur("hole_A")
    return dict(electron_A=n, hole_A=p, total_A=n + p, edges=int((s != 0).sum()))
