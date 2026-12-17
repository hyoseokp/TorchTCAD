"""First derivatives for the three-sheet DC system on a fixed mesh topology.

Differentiate the accepted DD + DG state, not the continuation sequence.
The transpose includes the part of the WKB derivative lagged in Newton.
Design partials use two residual evaluations, without nonlinear re-solves.
"""

from __future__ import annotations

from contextlib import contextmanager
from time import perf_counter

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

from ..device import Device
from ..sensitivity import compatible
from ..solver import NotConverged, Simulation
from ..transport import Transport
from .barrier_derivative import barrier_matrix
from .compact import anchor_equilibrium
from .device import configuration
from .voltage import VoltageColumn, voltage_partial


def _terminal_rhs(sim, kind, terminal, barrier):
    """Pull back a scalar terminal reaction to the interleaved free variables."""
    t = sim.op
    k = t.terminals.index(terminal)
    p = sim.compact
    rhs = np.zeros(p.n)
    if kind == "current":
        mask = t.pin[:, 1] == k
    elif kind == "charge":
        mask = t.pin[:, 0] == k
    else:
        raise ValueError("Expected current or charge")
    # The full electrode rows exist before Dirichlet elimination. Only their
    # off-diagonal blocks can couple pinned ideal contacts to free states.
    cells = np.flatnonzero(mask)
    if len(cells):
        counts = t.ptr[cells + 1] - t.ptr[cells]
        loc = np.repeat(t.ptr[cells] - (counts.cumsum() - counts), counts)
        idx = loc + np.arange(len(loc))
        j = t.col[idx]
        if kind == "charge":
            phi = p.map[j, 0]
            free = phi >= 0
            np.add.at(rhs, phi[free], t.q0 * t.blocks[idx[free], 0, 0])
        else:
            free = p.dof[j] == 5
            start = p.start[j[free]]
            b = t.i0 * t.blocks[idx[free]]
            for a in range(3):
                np.add.at(rhs, start + a, b[:, 2, a] - b[:, 1, a])
            np.add.at(rhs, start + 3, -b[:, 1, 0])
            np.add.at(rhs, start + 4, -b[:, 2, 0])
    if kind == "current" and barrier is not None and k == sim.wkb.tag:
        _, b, c = sim.current_charge.T
        base = p.start[sim.wkb.ids]
        np.add.at(rhs, base, t.i0 * (b - c))
        np.add.at(rhs, base + 1, t.i0 * b)
        np.add.at(rhs, base + 3, t.i0 * (b - c))
        rhs += t.i0 * np.asarray(barrier.matrix.sum(axis=0)).ravel()
    return rhs


def _linearize(sim):
    t, z = sim.op, sim.state
    if z is None or z.extra is None or sim.additional.factor != 1.0:
        raise ValueError("Need a converged three-sheet DC solution")
    t.set_bias(z.bias)
    sim._evaluate(z)
    if not sim.record()["accepted"]:
        raise NotConverged("Adjoints require a conserved DC state")
    p = sim.compact
    A, r = p.assemble(sim, z)
    if sim.bulk_lock:
        anchor_equilibrium(p.dof, p.start, p.ind, p.idx, p.val, r, sim.bulk_nodes, z.x, z.lo)
    if not np.isfinite(r).all() or abs(r).max() > sim.options.rtol:
        raise NotConverged("State outside the DC residual tolerance")
    barrier = None
    if sim.wkb is not None:
        barrier = barrier_matrix(sim, z)
        rows = p.start[sim.wkb.ids] + 1
        scatter = sp.csr_matrix(
            (p.scale[rows], (rows, np.arange(len(rows)))), shape=(p.n, len(rows))
        )
        A = A + scatter @ barrier.matrix
        A.sort_indices()
    return A, barrier


def _system(sim, outputs):
    A, barrier = _linearize(sim)
    rhs = np.column_stack([_terminal_rhs(sim, *key, barrier) for key in outputs])
    return A, rhs, barrier


def _transpose(sim, jac, rhs):
    mat = jac.T.tocsr()
    mat.sort_indices()
    norm = np.linalg.norm(rhs, axis=0)
    check = np.zeros(len(norm))
    result = np.zeros_like(rhs)
    active = norm > 0.0
    if not np.isfinite(norm).all():
        raise ArithmeticError("Nonfinite terminal partials")
    if not active.any():
        return result, check
    b = rhs[:, active] / norm[active]
    cuda = sim.linear == "cudss"
    key = "stack-adjoint"
    # The largest mesh can fill one card with the primal LU alone.
    # Dropping it affects only reuse across biases, never the residual.
    if cuda and mat.shape[0] > 200_000:
        for name in ("dd", "poisson"):
            old = sim._cuda.solvers.pop(name, None)
            if old is not None:
                old.close()
    try:
        if cuda:
            solver = sim._cuda.factor(key, mat, b.shape[1])
            x = solver.solve(mat, b)
            refine = solver.backsolve
        else:
            solver = sla.splu(mat.tocsc())
            refine = solver.solve
            x = refine(b)
        for it in range(3):
            residual = b - mat @ x
            err = np.linalg.norm(residual, axis=0)
            if it == 2 or err.max() < 1e-11:
                break
            x += refine(residual)
        if not np.isfinite(err).all() or err.max() > 1e-7:
            raise ArithmeticError(f"Transpose relative residual {err.max():g}")
        result[:, active] = x * norm[active]
        check[active] = err
    finally:
        if cuda and key in sim._cuda.solvers:
            sim._cuda.solvers.pop(key).close()
    return result, check


def _values(t, state, outputs):
    i, q = t.terminal(state.x)
    return np.array(
        [(i if kind == "current" else q)[t.terminals.index(name)] for kind, name in outputs]
    )


def _same_equations(p, v):
    return (p.grid, p.body, p.leakage, p.barrier.order, p.barrier.nline) == (
        v.grid,
        v.body,
        v.leakage,
        v.barrier.order,
        v.barrier.nline,
    )


@contextmanager
def _probe(sim, desc):
    device = desc.dev if isinstance(desc, Transport) else desc
    if isinstance(device, dict):
        device = Device.from_dict(device)
    v = configuration(device)
    if not _same_equations(sim.config, v):
        raise ValueError("Perturbation changed the GAA3D equations or mesh level")
    # A two-grid predictor is only a warm start for the unmodified fine equation.
    learned = sim.options.learned and sim.options.stack_guidance == "none"
    with Simulation(
        device,
        backend="cpu",
        linear="superlu",
        keep_fields=False,
        learned=learned,
        closure=sim.options.closure if learned else "current",
    ) as probe:
        if not (
            compatible(sim.op, probe.op)
            and np.array_equal(sim.mesh.cells, probe.mesh.cells)
            and np.array_equal(sim.mesh.region, probe.mesh.region)
            and np.array_equal(sim.additional.free, probe.additional.free)
            and (sim.wkb is None or np.array_equal(sim.wkb.ids, probe.wkb.ids))
        ):
            raise ValueError("Topology changed during GAA3D differentiation")
        yield probe


@contextmanager
def _at_fixed_state(sim, desc):
    plan = sim.compact
    with _probe(sim, desc) as probe:
        t = probe.op
        z = sim.state.copy()
        t.set_bias(z.bias)
        t.enforce(z.x, z.lo)
        probe._evaluate(z)
        # Freeze the nominal row scaling. This avoids differentiating the
        # residual norm or the pivoting/ordering used in the linear solver.
        r = np.empty(plan.n)
        r[plan.to_classic[: len(t.free)]] = t.R.ravel()[t.free]
        r[plan.qmap] = probe.additional.matrices(z, None, residual_only=True)
        if sim.bulk_lock:
            nodes = sim.bulk_nodes
            rows = plan.start[nodes[plan.dof[nodes] == 5]]
            r[rows + 1] = 0.0
            r[rows + 2] = 0.0
        probe.state = z
        yield probe, r


def _partial(sim, desc, outputs):
    with _at_fixed_state(sim, desc) as (probe, r):
        return _values(probe.op, probe.state, outputs), r


def terminal_jacobian(sim, outputs, perturbations):
    """Return a list matching outputs, with a single multi-RHS transpose solve."""
    outputs = tuple(outputs)
    if not outputs or not perturbations:
        raise ValueError("Supply nonempty outputs and perturbations")
    for key, desc in perturbations.items():
        if isinstance(desc, VoltageColumn):
            continue
        _, _, delta = desc
        if not np.isfinite(delta) or delta <= 0:
            raise ValueError(f"Invalid differentiation interval for {key}")
    tic = perf_counter()
    A, rhs, barrier = _system(sim, outputs)
    lam, checks = _transpose(sim, A, rhs)
    sim.stats["adjoint_solves"] = sim.stats.get("adjoint_solves", 0) + int(np.any(rhs))
    sim.stats["adjoint_rhs"] = sim.stats.get("adjoint_rhs", 0) + int(np.any(rhs, axis=0).sum())
    del A, rhs
    values = _values(sim.op, sim.state, outputs)
    results = [
        dict(
            kind=k,
            terminal=t,
            value=float(v),
            gradient={},
            adjoint_residual=float(e),
            system="gaa3d-dd-dg",
        )
        for (k, t), v, e in zip(outputs, values, checks)
    ]
    for name, desc in perturbations.items():
        if sim.cancel and sim.cancel():
            raise InterruptedError("Cancelled")
        if isinstance(desc, VoltageColumn):
            direct, residual = voltage_partial(sim, desc, barrier)
            dg = np.array(
                [
                    direct["I_A" if kind == "current" else "Q_C"][sim.op.terminals.index(term)]
                    for kind, term in outputs
                ]
            )
            derivative = dg - lam.T @ (sim.compact.scale * residual)
        else:
            a, b, delta = desc
            fm, rm = _partial(sim, a, outputs)
            fp, rp = _partial(sim, b, outputs)
            derivative = ((fp - fm) - lam.T @ (sim.compact.scale * (rp - rm))) / delta
        if not np.isfinite(derivative).all():
            raise ArithmeticError(f"Nonfinite GAA3D derivative for {name}")
        for target, gradient in zip(results, derivative):
            target["gradient"][name] = float(gradient)
    sim.stats["adjoint_s"] = sim.stats.get("adjoint_s", 0.0) + perf_counter() - tic
    return results
