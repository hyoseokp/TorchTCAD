"""Cotangent pullbacks for arbitrary scalar objectives on the GAA3D DC fields.

The caller supplies partials with respect to named outputs in physical units.
This module uses only sparse operations and one transpose solve per bias.
No dense field-by-design Jacobian is constructed.
"""

from __future__ import annotations

import numpy as np

from ..device import NREF, H
from .adjoint import _at_fixed_state, _linearize, _terminal_rhs, _transpose
from .voltage import VoltageColumn, voltage_partial


def available(config):
    names = {
        "I_A",
        "Q_C",
        "sheet_A",
        "body_cut_A",
        "phi_V",
        "Fn_V",
        "Fp_V",
        "n_cm3",
        "p_cm3",
        "Qn_V",
        "Qp_V",
        "electron_A",
        "hole_A",
        "E_edge_V_m",
        "points_nm",
        "volume_nm3",
        "active_volume_nm3",
        "doping_cm3",
    }
    if config.leakage in ("both", "gate"):
        names.add("gate_e_transfer_A")
    if config.leakage in ("both", "btbt"):
        names.update(("Si_field_V_cm", "BTBT_recombination_A"))
    return names


def samples(sim, names):
    """Return selected outputs in the same order as the requested names."""
    t, m, z = sim.op, sim.mesh, sim.state
    data = dict(
        points_nm=m.points,
        volume_nm3=m.volume,
        active_volume_nm3=m.active_volume,
        doping_cm3=m.doping,
    )
    if "I_A" in names or "Q_C" in names:
        data["I_A"], data["Q_C"] = t.terminal(z.x)
    if "sheet_A" in names or "body_cut_A" in names:
        edge, sign, band = sim._cut
        flow = t.i0 * sign * (t.F[edge, 1] - t.F[edge, 2])
        data["sheet_A"] = np.array([flow[band == k].sum() for k in range(3)])
        data["body_cut_A"] = np.asarray(flow[band < 0].sum())
    if any(k not in data for k in names):
        data.update(sim.fields())
    return {key: data[key] for key in names}


def _scatter(rhs, dof, val):
    free = dof >= 0
    np.add.at(rhs, dof[free], val[free])


def _flux_rhs(sim, seed, rhs):
    # t.off[e,0] indexes row i, column j. It holds the derivative
    # of the signed edge flux with respect to its second endpoint.
    t = sim.op
    p = sim.compact
    cut = "sheet_A" in seed or "body_cut_A" in seed
    if cut:
        ids, sign, band = sim._cut
        sheets = seed.get("sheet_A", np.zeros(3))
        body = seed.get("body_cut_A", 0.0)
        section = sign * np.where(band >= 0, sheets[band.clip(min=0)], body)
    for carrier, name, orient in [(1, "electron_A", -1.0), (2, "hole_A", 1.0)]:
        if not cut and name not in seed:
            continue
        coeff = np.zeros(len(t.ed)) if name not in seed else seed[name].copy()
        if cut:
            coeff[ids] -= section
        coeff *= orient * t.i0
        for side in (0, 1):
            nodes = t.ed[:, side]
            active = (p.dof[nodes] == 5) & (coeff != 0)
            base = p.start[nodes[active]]
            blocks = t.off[active, 1 - side]
            weight = coeff[active] * (1 if side else -1)
            dphi = weight * t.blocks[blocks, carrier, 0]
            da = weight * t.blocks[blocks, carrier, carrier]
            np.add.at(rhs, base, dphi)
            np.add.at(rhs, base + carrier, da)
            np.add.at(rhs, base + carrier + 2, -orient * dphi)
    if "E_edge_V_m" in seed:
        v = seed["E_edge_V_m"] * (t.vt / H) / t.m.length
        _scatter(rhs, p.map[t.ed[:, 0], 0], v)
        _scatter(rhs, p.map[t.ed[:, 1], 0], -v)


def _rate_rhs(sim, seed, rhs, barrier):
    t = sim.op
    p = sim.compact
    if "gate_e_transfer_A" in seed:
        ids = sim.wkb.ids
        a = seed["gate_e_transfer_A"][ids] * t.i0
        _, b, c = sim.current_charge.T
        base = p.start[ids]
        np.add.at(rhs, base, a * (b - c))
        np.add.at(rhs, base + 1, a * b)
        np.add.at(rhs, base + 3, a * (b - c))
        rhs += barrier.matrix.T @ a
    if "BTBT_recombination_A" not in seed and "Si_field_V_cm" not in seed:
        return
    n = t.m.s
    vec = np.zeros((n, 3))
    row = np.repeat(np.arange(n), np.diff(t.ptr[: n + 1]))
    col = t.col[: len(row)]
    if "BTBT_recombination_A" in seed:
        a = seed["BTBT_recombination_A"][:n] * t.i0
        ids = sim.additional.free
        for k in range(5):
            rhs[p.start[ids] + k] += a[ids] * sim.der[ids, k]
        vec += a[:, None] * sim.fjac
    if "Si_field_V_cm" in seed:
        u = sim.state.x[:, 0]
        field = np.add.reduceat(sim.grad * (u[col] - u[row])[:, None], t.ptr[:n], axis=0)
        # Choose the zero subgradient of the Euclidean norm at the origin.
        weight = np.divide(
            seed["Si_field_V_cm"][:n], sim.field, out=np.zeros(n), where=sim.field > 0
        )
        vec += field * weight[:, None]
    dv = np.einsum("ij,ij->i", sim.grad, vec[row])
    _scatter(rhs, p.map[col, 0], dv)
    _scatter(rhs, p.map[row, 0], -dv)


def _field_rhs(sim, seed, barrier):
    p = sim.compact
    t = sim.op
    rhs = np.zeros(p.n)
    for kind, key in (("current", "I_A"), ("charge", "Q_C")):
        if key in seed:
            for name, alpha in zip(t.terminals, seed[key]):
                if alpha != 0:
                    rhs += alpha * _terminal_rhs(sim, kind, name, barrier)
    if "phi_V" in seed:
        ids = t.poisson
        rhs[p.start[ids]] += seed["phi_V"][ids] * t.vt
    ids = sim.additional.free
    start = p.start[ids]
    for j, (fermi, quantum, pop, sign) in enumerate(
        [("Fn_V", "Qn_V", "n_cm3", 1), ("Fp_V", "Qp_V", "p_cm3", -1)]
    ):
        if fermi in seed:
            rhs[start + 1 + j] -= sign * seed[fermi][ids] * t.vt
        if quantum in seed:
            rhs[start + 3 + j] += seed[quantum][ids] * t.vt
        if pop in seed:
            weight = seed[pop][ids] * t.np[ids, j] * (NREF * 1e-6)
            rhs[start] += sign * weight
            rhs[start + 1 + j] += weight
            rhs[start + 3 + j] += weight
    _flux_rhs(sim, seed, rhs)
    _rate_rhs(sim, seed, rhs, barrier)
    return rhs


def field_vjp(sim, seed, probes):
    """Differentiate a scalar loss through the accepted state and the mesh."""
    if not seed or set(seed) - available(sim.config):
        raise ValueError("Supply active GAA3D fields")
    for name, ref in samples(sim, seed).items():
        if seed[name].shape != ref.shape or not np.isfinite(seed[name]).all():
            raise ValueError(f"Invalid cotangent for {name}")
    jac, barrier = _linearize(sim)
    rhs = _field_rhs(sim, seed, barrier)
    lam, check = _transpose(sim, jac, rhs[:, None])
    del jac, rhs
    result = {}
    for name, desc in probes.items():
        if isinstance(desc, VoltageColumn):
            data, r = voltage_partial(sim, desc, barrier, seed)
            direct = sum(np.sum(seed[k] * data[k]) for k in seed if k in data)
            value = direct - lam[:, 0] @ (sim.compact.scale * r)
        else:
            a, b, delta = desc
            with _at_fixed_state(sim, a) as (left, rm):
                fm = samples(left, seed)
            del left
            with _at_fixed_state(sim, b) as (right, rp):
                fp = samples(right, seed)
            del right
            direct = sum(np.sum(seed[k] * (fp[k] - fm[k])) for k in seed)
            implicit = lam[:, 0] @ (sim.compact.scale * (rp - rm))
            value = (direct - implicit) / delta
        if not np.isfinite(value):
            raise ArithmeticError(f"Invalid derivative for {name}")
        result[name] = float(value)
    return result, float(check[0])
