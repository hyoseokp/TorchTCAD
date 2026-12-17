"""Re-optimize on the unmodified finer DC equations, with geometry continuation."""

from __future__ import annotations

from dataclasses import replace
from time import perf_counter

import numpy as np

from ..solver import NotConverged, Simulation
from .adjoint import terminal_jacobian
from .design import BOX, SHAPE, _refinement_inputs, _search, problem, variables_for
from .geometry import topo_hash


def _layout(sim):
    t, m = sim.op, sim.mesh
    return topo_hash(m.cells, m.region, m.edges, t.pin, t.free, sim.additional.free)


def _correct(sim, source, point):
    """Use a neighboring state only as a predictor. Apply all new contact values."""
    start = perf_counter()
    sim._check(point)
    z = source.copy()
    goal = np.array([point.get(k, 0.0) for k in sim.op.terminals])
    if z.extra is None or not np.array_equal(z.bias, goal):
        raise ValueError("Expected matching DG states and operating points")
    sim.additional.factor = 1.0
    info = sim._newton(z)
    sim.state = z
    sim._log(z, "geometry-continuation", start, info)
    sim._refine_balance()
    if not sim.record()["accepted"]:
        raise NotConverged("Rejected geometry continuation")


class _Sweep:
    """Keep two accepted host-side states. No linear factorization crosses designs."""

    def __init__(
        self, backend, linear, *, closure=None, outputs=(("current", "drain"),), cancel=None
    ):
        self.cancel = cancel
        self.backend = backend
        self.linear = linear
        self.closure = closure
        self.outputs = outputs
        self.prior = None

    def __call__(self, p):
        if self.cancel and self.cancel():
            raise InterruptedError("Cancelled")
        start = perf_counter()
        try:
            report = self.solve(p, self.prior)
        except NotConverged:
            if self.prior is None:
                raise
            self.prior = None
            report = self.solve(p, None)
            report["stats"]["geometry_fallback"] = True
        report["wall_s"] = perf_counter() - start
        return report

    def solve(self, p, prior):
        learned = self.closure is not None
        values, h = variables_for(p, SHAPE, None, learned)
        biases = [dict(gate=v, drain=0.7) for v in (0.0, 0.7)]
        device, _, probes, spans = problem(p, values, h, biases, learned, BOX)
        opts = dict(backend=self.backend, linear=self.linear, strict=True)
        seed = None
        cold = prior is None
        if cold and p.grid == "full" and p.leakage != "off":
            seed = replace(p, leakage="off").solve(
                0.0, 0.7, keep_fields=True, cancel=self.cancel, **opts
            )
        points, states = [], []
        if learned:
            opts.update(learned=True, closure=self.closure)
        with Simulation(device, keep_fields=False, **opts) as sim:
            sim.cancel = self.cancel
            signature = _layout(sim)
            if not cold and prior[0] != signature:
                raise ValueError("Cannot transfer an iterate across a topology change")
            if seed is not None:
                sim.start_from(seed)
                del seed
            for index, point in enumerate(biases):
                if cold:
                    sim.solve_bias(point)
                else:
                    _correct(sim, prior[1][index], point)
                row = sim.record()
                if not row["accepted"]:
                    raise NotConverged("Rejected refinement operating point")
                row["sensitivities"] = terminal_jacobian(sim, self.outputs, probes)
                points.append(row)
                states.append(sim.state.copy())
            self.prior = signature, states
            stats = dict(sim.stats, geometry_continuation=not cold)
        return dict(points=points, intervals=spans, stats=stats)


def refine_design(
    report,
    *,
    grid="control",
    backend="cpu",
    linear="auto",
    off_fraction=None,
    maxiter=12,
    progress=None,
    cancel=None,
):
    """Use the previous design as the initial point of a new direct optimization.

    Recompute the OFF budget from the starting geometry on the new mesh.
    Both ON and OFF are converged again for every proposed geometry.
    The solver can fall back to a fresh bias path when a warm start fails.
    """
    case, target, candidate = _refinement_inputs(report, grid, off_fraction)
    result = _search(
        replace(case, grid=grid),
        _Sweep(backend, linear, cancel=cancel),
        backend,
        target,
        maxiter,
        progress,
        initial=candidate,
    )
    result["initialized_from"] = dict(
        grid=case.grid, closure=report.get("closure"), geometry_nm=candidate
    )
    return result
