"""Self-consistent 1D (100) Si inversion-layer reference, independent of DD.

Two groups of parabolic valleys are treated by transverse effective-mass
eigensolves. The in-plane states use analytical Fermi–Dirac occupation.
This module is limited to equilibrium n-type inversion of p-type Si.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.constants import Boltzmann as KB
from scipy.constants import electron_mass as M0
from scipy.constants import elementary_charge as Q
from scipy.constants import epsilon_0 as EPS
from scipy.constants import hbar
from scipy.linalg import eigh_tridiagonal, solve_banded
from scipy.optimize import brentq
from scipy.special import expit

MT = 0.19
ML = 0.916
GROUPS = ((2, ML, MT), (4, MT, np.sqrt(MT * ML)))


def box_states(conduction_J, mesh_m, mass_rel, count):
    """Dirichlet walls at the first and last node. States are normalized in m."""
    v = np.asarray(conduction_J, dtype=float)
    if (
        v.ndim != 1
        or not np.isfinite(v).all()
        or not 0 < count <= len(v) - 2
        or min(mesh_m, mass_rel) <= 0
    ):
        raise ValueError("Invalid confinement problem")
    t = hbar**2 / (2.0 * mass_rel * M0 * mesh_m**2)
    e, y = eigh_tridiagonal(
        2 * t + v[1:-1],
        np.full(len(v) - 3, -t),
        select="i",
        select_range=(0, count - 1),
        check_finite=False,
    )
    psi = np.pad(y / np.sqrt(mesh_m), ((1, 1), (0, 0)))
    return e, psi


@lru_cache(maxsize=1)
def _quadrature():
    t, w = np.polynomial.legendre.leggauss(64)
    x = 4.5 * (t + 1.0)
    return x * x, (4 / np.sqrt(np.pi)) * x * x * w * 4.5


def holes(eta, nv):
    """Independent quadrature for normalized F_1/2 and its derivative."""
    x, w = _quadrature()
    f = expit(np.asarray(eta)[..., None] - x)
    return nv * (f @ w), nv * ((f * (1.0 - f)) @ w)


def conduction(u, dx, kT, Nc, ni, count):
    E = kT * (np.log(Nc / ni) - u)
    bands = []
    n = np.zeros_like(u)
    slope = np.zeros_like(u)
    for degeneracy, normal, transverse in GROUPS:
        energies, states = box_states(E, dx, normal, count)
        # One factor of two for spin is included in the two-dimensional DOS.
        coeff = degeneracy * (transverse * M0 * kT) / (np.pi * hbar**2)
        occ = coeff * np.logaddexp(0.0, -energies / kT)
        prob = states**2
        n += prob @ occ
        slope += prob @ (coeff * expit(-energies / kT))
        bands.append(
            dict(
                valleys=degeneracy,
                normal_mass=normal,
                inplane_DOS_mass=transverse,
                energies_eV=(energies / Q).tolist(),
                occupations_m2=occ.tolist(),
                last_fraction=float(occ[-1] / max(occ.sum(), 1.0e-200)),
            )
        )
    return n, slope, bands


def inversion(
    gate_V,
    *,
    intervals=640,
    depth_nm=160.0,
    eot_nm=1.5,
    acceptor_cm3=1.0e17,
    states=32,
    workfunction_V=0.0,
    max_steps=100,
    tol_V=5.0e-10,
    profiles=True,
):
    """Return equilibrium curves at 300 K. The surface is at x=0.

    Charges in C/m², depth in nm and densities in cm⁻³. Edge displacements
    are per area. Capacitive small-signal transport needs the coupled DD solver.
    """
    gate = np.atleast_1d(np.asarray(gate_V, float))
    if (
        gate.ndim != 1
        or not len(gate)
        or not np.isfinite(gate).all()
        or not np.isfinite([depth_nm, eot_nm, acceptor_cm3, workfunction_V, tol_V]).all()
    ):
        raise ValueError("Expected finite inputs")
    if (
        min(depth_nm, eot_nm, acceptor_cm3, tol_V) <= 0
        or type(intervals) != int
        or type(states) != int
        or not 2 <= states < intervals <= 50000
        or not 1 <= max_steps <= 1000
    ):
        raise ValueError("Invalid 1D inversion grid")
    if np.max(abs(gate - workfunction_V)) > 2.0:
        raise ValueError("Use moderate gate biases")
    kT = KB * 300.0
    vt = kT / Q
    n0 = 1.0e16
    Nc = 2 * 6 * (M0 * kT / (2 * np.pi * hbar**2)) ** 1.5 * np.sqrt(ML * MT * MT)
    Nv = 1.04e25
    A = acceptor_cm3 * 1.0e6
    dx = depth_nm * 1.0e-9 / intervals
    x = np.linspace(0.0, depth_nm, intervals + 1)
    C = 3.9 * EPS / (eot_nm * 1.0e-9)
    D = 11.7 * EPS * vt / dx
    ub = brentq(lambda v: float(holes(np.log(n0 / Nv) - v, Nv)[0] - n0 * np.exp(v) - A), -50.0, 0.0)
    u = np.full(len(x), ub)
    vol = np.full(intervals, dx)
    vol[0] *= 0.5
    rows = []
    for bias in gate:
        target = bias - workfunction_V
        stages = []
        for quantum in (False, True):
            converged = False
            for it in range(max_steps):
                p, dp = holes(np.log(n0 / Nv) - u, Nv)
                if quantum:
                    n, dn, bands = conduction(u, dx, kT, Nc, n0, states)
                else:
                    n = n0 * np.exp(u)
                    dn = n
                residual = D * (u[:-1] - u[1:])
                residual[1:] += D * (u[1:-1] - u[:-2])
                residual[0] += C * (vt * u[0] - target)
                residual += Q * vol * (n[:-1] - p[:-1] + A)
                # Gummel response uses the local compressibility as a
                # preconditioner. Check the full quantum residual at acceptance.
                band = np.empty((3, intervals))
                band[0] = band[2] = -D
                band[1] = 2 * D + Q * vol * (dn[:-1] + dp[:-1])
                band[1, 0] += C * vt - D
                change = solve_banded((1, 1), band, -residual, check_finite=False)
                error = float(vt * np.max(abs(change)))
                if error <= tol_V and np.max(abs(residual)) < max(1.0e-12, tol_V * C):
                    converged = True
                    break
                u[:-1] += np.clip(change, -3.0, 3.0) * (0.65 if quantum else 1.0)
            if not converged:
                raise ArithmeticError(f"Inversion iteration failed at Vg={bias}, quantum={quantum}")
            stages.append(it + 1)
        sheet = dx * n.sum()
        state = dict(
            gate_V=float(bias),
            surface_V=float(vt * u[0]),
            charge_C_m2=float(C * (target - vt * u[0])),
            electrons_cm2=float(sheet * 1.0e-4),
            centroid_nm=float(n @ x / n.sum()),
            bands=bands,
            residual_C_m2=float(np.max(abs(residual))),
            update_V=error,
            steps=stages,
            max_last_fraction=max(g["last_fraction"] for g in bands),
        )
        if profiles:
            state.update(
                phi_V=(vt * u).tolist(), n_cm3=(n * 1.0e-6).tolist(), p_cm3=(p * 1.0e-6).tolist()
            )
        rows.append(state)
    return dict(
        schema="torchtcad.inversion/1",
        orientation="(100) Si",
        temperature_K=300.0,
        Nc_cm3=Nc * 1.0e-6,
        Nv_cm3=Nv * 1.0e-6,
        ni_cm3=n0 * 1.0e-6,
        depth_nm=depth_nm,
        eot_nm=eot_nm,
        acceptor_cm3=acceptor_cm3,
        intervals=intervals,
        states_per_group=states,
        x_nm=x.tolist(),
        workfunction_V=workfunction_V,
        points=rows,
        assumptions="Equilibrium, parabolic electron valleys, local holes, infinite barriers, fixed bulk contact. Examine state cutoff and grid convergence.",
    )
