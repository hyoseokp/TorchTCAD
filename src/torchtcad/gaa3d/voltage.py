"""Analytic contact-voltage columns for the steady-state stack residual."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..device import H


@dataclass(frozen=True)
class VoltageColumn:
    terminal: str


def voltage_partial(sim, column, barrier, fields=()):
    """Direct field and raw residual partials per applied volt, at fixed free state.

    Ideal ohmic contacts shift potential and quasi-Fermi levels together.
    Their log densities, the two DG equations, and local reaction
    occupations are unchanged. Fluxes and nonlocal fields still vary.
    """
    t, compact = sim.op, sim.compact
    tag = t.terminals.index(column.terminal)
    contact = (t.pin[:, 0] == tag).astype(float)
    # A unit lifting on the p-type substrate avoids subtracting the
    # extremely large back-contact conductance from its nearly identical
    # implicit response. The lifting adds J*v to the residual partial and
    # dg/dz*v to the direct partial, so the adjoint result is unchanged.
    if column.terminal == "body":
        substrate = (t.m.points[:, 1] < 0) & (t.P[:, 1] < 0) & (t.pin[:, 1] == -1)
        contact[substrate] = 1.0
    dphi = contact / t.vt
    i, j = t.ed.T
    drop = dphi[i] - dphi[j]
    flux = np.zeros((len(t.ed), 3))
    flux[:, 0] = t.E[:, 0] * drop
    crossing = (drop != 0) & (t.E[:, 1] > 0)
    for side, sign in [(0, -1), (1, 1)]:
        end = t.ed[:, side]
        mask = crossing & (contact[end] != 0)
        pos = t.off[mask, 1 - side]
        for k, factor in ((1, -1), (2, 1)):
            flux[mask, k] = (sign / t.vt) * (t.blocks[pos, k, 0] + factor * t.blocks[pos, k, k])
    dr = np.zeros_like(t.R)
    for k in range(3):
        dr[:, k] = np.bincount(i, flux[:, k], minlength=t.m.n) - np.bincount(
            j, flux[:, k], minlength=t.m.n
        )
    values = {"phi_V": contact}
    if "Fn_V" in fields or "Fp_V" in fields:
        values["Fn_V"] = values["Fp_V"] = contact * (t.P[:, 0] > 0)
    if "E_edge_V_m" in fields:
        values["E_edge_V_m"] = drop * (t.vt / H) / t.m.length
    if "electron_A" in fields:
        values["electron_A"] = -t.i0 * flux[:, 1]
    if "hole_A" in fields:
        values["hole_A"] = t.i0 * flux[:, 2]
    if "sheet_A" in fields or "body_cut_A" in fields:
        edge, sign, band = sim._cut
        cut = sign * (flux[edge, 1] - flux[edge, 2]) * t.i0
        values["sheet_A"] = np.array([cut[band == k].sum() for k in range(3)])
        values["body_cut_A"] = np.asarray(cut[band < 0].sum())
    if sim.pairs is not None:
        n = t.m.s
        row = np.repeat(np.arange(n), np.diff(t.ptr[: n + 1]))
        col = t.col[: len(row)]

        def direction(v):
            return np.add.reduceat(sim.grad * (v[col] - v[row])[:, None], t.ptr[:n], axis=0)

        shift = direction(dphi)
        rate = np.einsum("ij,ij->i", sim.fjac, shift)
        dr[:n, 1:] += rate[:, None]
        if "BTBT_recombination_A" in fields:
            values["BTBT_recombination_A"] = np.pad(rate * t.i0, (0, t.m.n - n))
        if "Si_field_V_cm" in fields:
            dot = np.einsum("ij,ij->i", shift, direction(sim.state.x[:, 0]))
            df = np.divide(dot, sim.field, out=np.zeros(n), where=sim.field > 0)
            values["Si_field_V_cm"] = np.pad(df, (0, t.m.n - n))
    it = np.zeros(len(t.terminals))
    qt = np.zeros_like(it)
    if barrier is not None:
        # The collector occupation depends directly on the voltage
        # difference between the emitter and the gate metal.
        gate = float(tag == sim.wkb.tag)
        dj = gate * barrier.gate_V + (gate - contact[sim.wkb.ids]) * sim.current_charge[:, 2] / t.vt
        if column.terminal == "body":
            lift = np.zeros(compact.n)
            lift[compact.start[t.poisson]] = dphi[t.poisson]
            dj += barrier.matrix @ lift
        np.add.at(dr[:, 1], sim.wkb.ids, dj)
        it[sim.wkb.tag] = dj.sum()
        if "gate_e_transfer_A" in fields:
            values["gate_e_transfer_A"] = t.i0 * np.bincount(sim.wkb.ids, dj, minlength=t.m.n)
    for k in range(len(it)):
        pins = t.pin[:, 1] == k
        it[k] += (dr[pins, 2] - dr[pins, 1]).sum()
        qt[k] = dr[t.pin[:, 0] == k, 0].sum()
    values["I_A"] = it * t.i0
    values["Q_C"] = qt * t.q0
    r = np.zeros(compact.n)
    r[compact.to_classic[: len(t.free)]] = dr.ravel()[t.free]
    return values, r
