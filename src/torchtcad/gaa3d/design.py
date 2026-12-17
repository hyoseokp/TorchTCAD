"""Public DC sensitivities and a reproducible constrained geometry demo."""

from __future__ import annotations

from dataclasses import asdict, replace
from time import perf_counter

import numpy as np

from ..device import bias_points, finite
from ..solver import NotConverged, Simulation
from .adjoint import terminal_jacobian
from .operators import CENTER, SPAN
from .voltage import VoltageColumn

SHIFTS = {k + "_shift_V": k for k in ("gate", "drain", "source", "body")}
SHAPE = ("length_nm", "width_nm", "height_nm")
OBSERVABLES = (("current", "drain"), ("charge", "gate"))
BOX = {k: (float(a), float(b)) for k, a, b in zip(SHAPE, CENTER - SPAN, CENTER + SPAN)}
_STEPS = dict(length_nm=2e-4, width_nm=2e-4, height_nm=5e-5, workfunction_V=2e-6, underlap_nm=5e-5)


def update(p, parameters):
    """Replace real-valued parameters, including dotted names within leakage laws."""
    values = {}
    for name, v in parameters.items():
        if name in SHIFTS:
            continue
        prefix, sep, key = name.partition(".")
        if sep:
            model = values.get(prefix, getattr(p, prefix))
            values[prefix] = replace(model, **{key: v})
        else:
            values[name] = v
    return replace(p, **values)


def variables_for(p, variables, steps, learned):
    names = tuple(variables)
    steps = dict(steps or {})
    if (
        not names
        or any(not isinstance(k, str) for k in names)
        or len(set(names)) != len(names)
        or steps.keys() - set(names)
    ):
        raise ValueError("Select distinct design variables and matching step names")
    values = asdict(p)
    current = {}
    result = {}
    for key in names:
        if key in SHIFTS:
            if (learned and key != "gate_shift_V") or (not p.connected and key == "body_shift_V"):
                raise ValueError(f"Unsupported voltage variable {key} in this family")
            current[key] = 0.0
            if key in steps:
                raise ValueError("Voltage derivatives are analytic and have no step")
            result[key] = 1.0  # DeviceLayer requires a positive placeholder for analytic columns.
            continue
        a, sep, b = key.partition(".")
        value = values.get(a)
        if sep:
            value = value.get(b) if isinstance(value, dict) else None
        if not isinstance(value, float):
            raise ValueError(f"Expected a continuous GAA3D parameter, got {key}")
        if learned and key not in SHAPE:
            raise ValueError("StackDG allows only length_nm, width_nm and height_nm")
        if (
            (a == "barrier" and p.leakage not in ("gate", "both"))
            or (a == "hurkx" and p.leakage not in ("btbt", "both"))
            or (not p.connected and a.startswith(("pts_", "sde_")))
        ):
            raise ValueError(f"Inactive design parameter {key}")
        current[key] = value
        default = _STEPS.get(key, max(abs(value), 0.1) * 1e-5)
        if key == "pts_cm3":
            default = max(value * 1e-5, 1e13)
        elif key == "channel_cm3":
            default = max(value * 1e-5, 1e10)
        result[key] = finite(steps.get(key, default), key, True)
    return current, result


def intervals(values, steps, bounds):
    for key, v in values.items():
        low, high = bounds.get(key, (-np.inf, np.inf))
        if not low <= v <= high:
            raise ValueError(f"{key} is outside the admitted bounds")
        if key in SHIFTS:
            yield key, None, None
            continue
        a, b = max(v - steps[key], low), min(v + steps[key], high)
        if not b > a:
            raise ValueError(f"Empty differentiation interval for {key}")
        yield key, float(a), float(b)


def problem(p, values, steps, biases, learned, bounds=None, *, differentiate=True):
    """Build the design, voltage path, and compact fixed-state probe recipes."""
    if not biases:
        raise ValueError("Empty path")
    actual = update(p, values)
    limits = dict(BOX if learned else {})
    limits.update(
        {
            "pts_cm3": (0.0, 2e19),
            "channel_cm3": (0.0, np.inf),
            "sde_depth_nm": (0.0, np.inf),
            "underlap_nm": (-actual.spacer_nm, actual.spacer_nm),
            "hurkx.gamma": (0.0, 5.0),
        }
    )
    for key in asdict(p.barrier):
        limits["barrier." + key] = (0.0, 1e23 if key == "Nc_cm3" else 10.0)
    for k, (lo, hi) in (bounds or {}).items():
        if k not in values:
            raise ValueError(f"No matching design variable for bound {k}")
        if np.isnan(lo) or np.isnan(hi) or lo > hi:
            raise ValueError(f"Invalid bounds for {k}")
        a, b = limits.get(k, (-np.inf, np.inf))
        limits[k] = max(a, lo), min(b, hi)
    if learned and "gate_shift_V" in values:
        gates = [q.get("gate", 0.0) for q in biases]
        a, b = limits.get("gate_shift_V", (-np.inf, np.inf))
        limits["gate_shift_V"] = max(a, -min(gates)), min(b, 1.5 - max(gates))
    shifted = []
    for bias in biases:
        row = dict(bias)
        for k, term in SHIFTS.items():
            if k in values:
                row[term] = row.get(term, 0.0) + values[k]
        shifted.append(row)
    probes, spans = {}, {}
    for k, a, b in intervals(values, steps, limits):
        if not differentiate:
            continue
        if k in SHIFTS:
            probes[k] = VoltageColumn(SHIFTS[k])
            spans[k] = None
            continue
        minus = update(actual, {k: a}).device()
        plus = update(actual, {k: b}).device()
        probes[k] = minus, plus, b - a
        spans[k] = [a, b]
    return actual.device(), shifted, probes, spans


def gradients(
    p,
    gate_V=(0.0, 0.7),
    drain_V=0.7,
    *,
    variables=SHAPE,
    outputs=OBSERVABLES,
    steps=None,
    bounds=None,
    backend="cpu",
    learned=False,
    closure="stackdg-anchored",
    cancel=None,
    **options,
):
    """One adjoint factorization per bias for current (A) and charge (C) derivatives.

    Parameter units are those of GAA3D. Steps are half widths for residual
    differences. At a box boundary the reported interval becomes one-sided.
    """
    tic = perf_counter()
    values, h = variables_for(p, variables, steps, learned)
    if cancel and cancel():
        raise InterruptedError("Cancelled")
    outputs = tuple(tuple(v) for v in outputs)
    if not outputs or any(
        len(v) != 2
        or v[0] not in ("current", "charge")
        or v[1] not in ("drain", "gate", "source", "body")
        for v in outputs
    ):
        raise ValueError("Specify current or charge and a GAA3D contact for each output")
    path = bias_points(p.device(gate_V=gate_V, drain_V=drain_V))
    device, path, probes, spans = problem(p, values, h, path, learned, bounds)
    points = []
    with Simulation(
        device,
        backend=backend,
        strict=True,
        keep_fields=False,
        learned=learned,
        closure=closure if learned else "current",
        **options,
    ) as s:
        s.cancel = cancel
        for bias in path:
            s.solve_bias(bias)
            record = s.record()
            if not record["accepted"]:
                raise NotConverged("Unaccepted GAA3D operating point")
            record["sensitivities"] = terminal_jacobian(s, outputs, probes)
            points.append(record)
        return dict(
            schema="torchtcad.gaa3d.gradients/1",
            parameters=asdict(p),
            variables=values,
            intervals=spans,
            points=points,
            stats=dict(s.stats),
            wall_s=perf_counter() - tic,
        )


def inverse_design(
    p,
    *,
    backend="cpu",
    learned=False,
    closure="stackdg-anchored",
    off_fraction=0.7,
    maxiter=20,
    progress=None,
    linear="auto",
    warm_start=True,
    cancel=None,
):
    """Maximize Id(0.7 V) at fixed Vd=0.7 V, with Ioff and area constraints.

    This demonstration uses only the three dimensions, a fixed design box,
    and the supplied starting geometry as its reference. A candidate requires
    a new direct solve on a finer grid before any transfer claim.
    """
    from .refinement import _Sweep

    if type(warm_start) is not bool:
        raise ValueError("warm_start must be a boolean")

    def fresh(case):
        return gradients(
            case,
            backend=backend,
            learned=learned,
            closure=closure,
            bounds=BOX,
            linear=linear,
            cancel=cancel,
        )

    selected = closure if learned else None
    if learned and selected is None:
        raise ValueError("Select a StackDG checkpoint")
    evaluator = (
        _Sweep(backend, linear, closure=selected, outputs=OBSERVABLES, cancel=cancel)
        if warm_start
        else fresh
    )
    report = _search(p, evaluator, backend, off_fraction, maxiter, progress, closure=selected)
    report["warm_start"] = warm_start
    return report


def _search(p, evaluator, backend, off_fraction, maxiter, progress, *, closure=None, initial=None):
    from scipy.optimize import minimize, nnls

    target = finite(off_fraction, "off_fraction", True)
    if target > 1 or type(maxiter) is not int or maxiter < 1:
        raise ValueError("Use 0 < off_fraction <= 1 and positive integer maxiter")
    start = np.array([getattr(p, name) for name in SHAPE])
    u0 = (start - CENTER) / SPAN
    if np.any(abs(u0) > 1.0):
        raise ValueError("Initial geometry outside the three-sheet design box")
    area0 = 3 * (start[1] * start[2] - 2 * p.bevel_nm**2)
    cache = {}
    trace = []
    tic = perf_counter()

    def evaluate(u):
        key = tuple(u)
        if key in cache:
            return cache[key]
        shape = CENTER + SPAN * np.asarray(u)
        dims = dict(zip(SHAPE, map(float, shape)))
        case = replace(p, **dims)
        report = evaluator(case)
        pts = report["points"]
        ids = np.array([r["I_A"]["drain"] for r in pts])
        if np.any(ids <= 0):
            raise ArithmeticError("Need positive ON and OFF drain currents")
        jac = np.array([[r["sensitivities"][0]["gradient"][n] for n in SHAPE] for r in pts])
        dq = pts[1]["Q_C"]["gate"] - pts[0]["Q_C"]["gate"]
        record = dict(
            geometry_nm=dims,
            area_nm2=float(3 * (shape[1] * shape[2] - 2 * p.bevel_nm**2)),
            off_A=float(ids[0]),
            on_A=float(ids[1]),
            delta_Qg_C=float(dq),
            charge_over_drive_s=float(abs(dq) / ids[1]),
            points=pts,
            intervals=report["intervals"],
            stats=report["stats"],
            seconds=report["wall_s"],
        )
        trace.append(record)
        cache[key] = record, jac * SPAN / ids[:, None]
        if progress is not None:
            progress(record)
        return cache[key]

    base, _ = evaluate(u0)
    limit = base["off_A"] * target
    if initial is not None:
        u0 = (np.array([initial[k] for k in SHAPE]) - CENTER) / SPAN
        if not np.isfinite(u0).all() or np.any(abs(u0) > 1):
            raise ValueError("Initial search candidate outside the design box")

    def objective(u):
        r, j = evaluate(u)
        return -np.log(r["on_A"] / base["on_A"]), -j[1]

    def constraints(u):
        r, _ = evaluate(u)
        return np.array([np.log(limit / r["off_A"]), 1 - r["area_nm2"] / area0])

    def constraint_gradient(u):
        _, jac = evaluate(u)
        _, w, h = CENTER + SPAN * np.asarray(u)
        return np.vstack((-jac[0], -3 * np.array([0, h, w]) * SPAN / area0))

    fit = minimize(
        objective,
        u0,
        method="SLSQP",
        jac=True,
        bounds=[(-1.0, 1.0)] * 3,
        constraints={"type": "ineq", "fun": constraints, "jac": constraint_gradient},
        options={"ftol": 1e-8, "maxiter": maxiter},
    )
    selected, _ = evaluate(fit.x)
    feasible = bool(np.min(constraints(fit.x)) >= -1e-7)
    # A small residual is a local first-order check, not a global certificate.
    slack = np.r_[constraints(fit.x), 1 + fit.x, 1 - fit.x]
    all_rows = np.vstack((constraint_gradient(fit.x), np.eye(3), -np.eye(3)))
    labels = ("off", "area", *[k + "_min" for k in SHAPE], *[k + "_max" for k in SHAPE])
    active = np.flatnonzero(slack <= 1e-6)
    cost_grad = objective(fit.x)[1]
    if len(active):
        multipliers, residual = nnls(all_rows[active].T, cost_grad)
    else:
        multipliers, residual = [], np.linalg.norm(cost_grad)
    optimality = dict(
        stationarity_l2=float(residual),
        active_multipliers={labels[k]: float(v) for k, v in zip(active, multipliers)},
        min_slack=float(slack.min()),
    )
    return dict(
        schema="torchtcad.gaa3d.design/1",
        start=asdict(p),
        backend=backend,
        closure=closure,
        bounds=BOX,
        off_fraction=target,
        optimality=optimality,
        area_limit_nm2=float(area0),
        off_limit_A=float(limit),
        iterations=int(fit.nit),
        success=bool(fit.success and feasible),
        feasible=feasible,
        message=str(fit.message),
        evaluations=len(trace),
        selected=next(i for i, v in enumerate(trace) if v is selected),
        history=trace,
        wall_s=perf_counter() - tic,
    )


def _refinement_inputs(report, grid, off_fraction):
    from .device import GAA3D, LEVELS

    if report.get("schema") != "torchtcad.gaa3d.design/1" or not report.get("success"):
        raise ValueError("Need a successful GAA3D design report")
    case = GAA3D(**report["start"])
    if grid not in LEVELS or LEVELS.index(grid) <= LEVELS.index(case.grid):
        raise ValueError("Verify the design on a finer grid")
    target = finite(
        report["off_fraction"] if off_fraction is None else off_fraction, "off_fraction", True
    )
    if target > 1:
        raise ValueError("Expected off_fraction <= 1")
    candidate = report["history"][report["selected"]]["geometry_nm"]
    if set(candidate) != set(SHAPE) or not all(
        BOX[k][0] <= candidate[k] <= BOX[k][1] for k in SHAPE
    ):
        raise ValueError("Candidate outside the design box")
    return case, target, candidate


def verify_design(report, *, grid="control", backend="cpu", linear="auto", off_fraction=None):
    """Independently solve the initial and selected devices on one finer grid.

    The default limit is the search budget. Specify a separate target only
    when it is part of the validation protocol (for example a search margin).
    No learned correction or projection of the search solution is used.
    """
    case, target, candidate = _refinement_inputs(report, grid, off_fraction)
    tic = perf_counter()
    endpoints = {}
    for key, q in (("baseline", case), ("candidate", replace(case, **candidate))):
        start = perf_counter()
        p = replace(q, grid=grid)
        seed = None
        if grid == "full" and p.leakage != "off":
            seed = replace(p, leakage="off").solve(
                0.0, 0.7, backend=backend, linear=linear, keep_fields=True
            )
        seed_s = perf_counter() - start if seed is not None else None
        r = p.solve(np.arange(15) / 20, 0.7, backend=backend, linear=linear, seed=seed)
        if not r.ok or len(r.points) != 15:
            raise NotConverged("Incomplete direct validation sweep")
        dg = r.points[-1]["Q_C"]["gate"] - r.points[0]["Q_C"]["gate"]
        off, on = r.points[0]["I_A"]["drain"], r.points[-1]["I_A"]["drain"]
        if min(off, on) <= 0:
            raise ArithmeticError("Invalid drive or OFF current for this design test")
        endpoints[key] = dict(
            geometry_nm={k: getattr(p, k) for k in SHAPE},
            off_A=off,
            on_A=on,
            area_nm2=3 * (p.width_nm * p.height_nm - 2 * p.bevel_nm**2),
            delta_Qg_C=dg,
            charge_over_drive_s=abs(dg) / on,
            points=r.points,
            stats=r.stats,
            nodes=r.mesh.n,
            tetrahedra=len(r.mesh.cells),
            wall_s=perf_counter() - start,
            activation_seed_s=seed_s,
        )
        del r, seed
    a, b = endpoints["baseline"], endpoints["candidate"]
    ratio = {k: b[k] / a[k] for k in ("off_A", "on_A", "area_nm2", "charge_over_drive_s")}
    return dict(
        schema="torchtcad.gaa3d.verification/1",
        grid=grid,
        backend=backend,
        off_fraction=target,
        ratio=ratio,
        drive_improved=ratio["on_A"] > 1,
        feasible=bool(ratio["off_A"] <= target * (1 + 1e-7) and ratio["area_nm2"] <= 1 + 1e-7),
        wall_s=perf_counter() - tic,
        **endpoints,
    )
