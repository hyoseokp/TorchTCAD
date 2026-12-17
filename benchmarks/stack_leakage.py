"""Constrained charging-time demo with seven dimensional inputs and terminal budgets.

Run with
    python benchmarks/stack_leakage.py --backend cuda --grid coarse -o leakage.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from torchtcad import GAA3D, __version__
from torchtcad.device import dumpable

NAMES = ("length_nm", "width_nm", "height_nm", "underlap_nm", "spacer_nm", "il_nm", "highk_nm")
CENTER = np.array([12.0, 15.0, 5.0, 2.22, 4.0, 0.5, 2.5])
SPAN = np.array([1.25, 1.75, 0.5, 0.65, 0.6, 0.065, 0.3])
BOX = {k: (float(a), float(b)) for k, a, b in zip(NAMES, CENTER - SPAN, CENTER + SPAN)}
SENSORS = (("current", "drain"), ("charge", "gate"), ("current", "gate"), ("current", "body"))
METRICS = ("off", "on", "swing", "gate_off", "body_off", "gate_on", "body_on", "area")


def observables(points, p):
    off, on = points
    result = np.array(
        [
            off["I_A"]["drain"],
            on["I_A"]["drain"],
            on["Q_C"]["gate"] - off["Q_C"]["gate"],
            *[state["I_A"][k] for state in points for k in ("gate", "body")],
            3 * (p.width_nm * p.height_nm - 2 * p.bevel_nm**2),
        ]
    )
    if not np.isfinite(result).all() or min(result[:3]) <= 0 or min(abs(result[3:])) <= 0:
        raise ArithmeticError("A nonzero terminal reference is needed for log ratios")
    return result


def log_derivatives(points, p, y):
    # d log|f| = df / f, retaining the signed reaction in the denominator.
    slopes = np.array(
        [[[v["gradient"][k] for k in NAMES] for v in pt["sensitivities"]] for pt in points]
    )
    geom = 3 * np.array([0.0, p.height_nm, p.width_nm, 0.0, 0.0, 0.0, 0.0])
    dy = np.vstack(
        [
            slopes[0, 0],
            slopes[1, 0],
            slopes[1, 1] - slopes[0, 1],
            slopes[0, 2:],
            slopes[1, 2:],
            geom,
        ]
    )
    return dy * SPAN / y[:, None]


def optimize(reference, targets, *, backend="cpu", initial=None, maxiter=20):
    """Use fresh adjoint calls for clarity. Each distinct shape is evaluated once."""
    start = perf_counter()
    cache = {}
    history = []
    limits = np.array(targets, dtype=float)
    if limits.shape != (8,) or not np.all(np.isfinite(limits)) or min(limits) < 0:
        raise ValueError("Use eight nonnegative limits, with zero for an inactive budget")
    active = limits > 0
    sign = np.array([-1, 1, -1, -1, -1, -1, -1, -1.0])[active]

    def evaluate(z):
        key = tuple(z)
        if key not in cache:
            params = dict(zip(NAMES, map(float, CENTER + SPAN * z)))
            p = replace(reference, **params)
            result = p.gradients(backend=backend, variables=NAMES, outputs=SENSORS, bounds=BOX)
            points = result["points"]
            raw = observables(points, p)
            jac = log_derivatives(points, p, raw)
            ratio = np.abs(raw / history[0]["raw"]) if history else np.ones_like(raw)
            row = dict(
                geometry_nm=params,
                raw=raw,
                ratio=ratio,
                points=points,
                time_indicator_ratio=ratio[2] / ratio[1],
                intervals=result["intervals"],
                stats=result["stats"],
                seconds=result["wall_s"],
            )
            cache[key] = (np.log(ratio), jac, len(history))
            print(len(history), params, ratio, flush=True)
            history.append(row)
        return cache[key]

    def objective(z):
        u, j, _ = evaluate(z)
        return u[2] - u[1], j[2] - j[1]

    def constraint(z):
        return sign * (evaluate(z)[0][active] - np.log(limits[active]))

    def gradient(z):
        return sign[:, None] * evaluate(z)[1][active]

    evaluate(np.zeros(len(NAMES)))
    x0 = (
        np.zeros(len(NAMES))
        if initial is None
        else (np.array([initial[k] for k in NAMES]) - CENTER) / SPAN
    )
    if np.max(abs(x0)) > 1 + 1e-12 or not np.isfinite(x0).all():
        raise ValueError("Initial device outside the declared bounds")
    sol = minimize(
        objective,
        x0,
        method="SLSQP",
        jac=True,
        bounds=[(-1.0, 1.0)] * len(NAMES),
        constraints=dict(type="ineq", fun=constraint, jac=gradient),
        options=dict(maxiter=maxiter, ftol=1e-7),
    )
    ix = evaluate(sol.x)[2]
    feasible = bool(np.min(constraint(sol.x), initial=0) >= -1e-6)
    return dict(
        version=__version__,
        start=asdict(reference),
        metrics=METRICS,
        parameter_bounds=BOX,
        targets=limits,
        selected=ix,
        history=history,
        success=bool(feasible and sol.success),
        feasible=feasible,
        iterations=int(sol.nit),
        message=str(sol.message),
        wall_s=perf_counter() - start,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--grid",
        choices=("tiny", "coarse", "intermediate", "control", "fine", "full"),
        default="coarse",
    )
    parser.add_argument("--off", type=float, default=0.74)
    parser.add_argument("--on", type=float, default=1.0)
    parser.add_argument("--gate-off", type=float, default=0.9)
    parser.add_argument("--body-off", type=float, default=0.98)
    parser.add_argument("--gate-on", type=float, default=0.95)
    parser.add_argument("--body-on", type=float, default=1.0)
    parser.add_argument("--maxiter", type=int, default=20)
    parser.add_argument("--start", type=Path, help="Initialize with a previously selected geometry")
    parser.add_argument("-o", "--out", type=Path, required=True)
    opt = parser.parse_args()
    if opt.out.exists():
        raise FileExistsError(opt.out)
    initial = None
    if opt.start:
        data = json.loads(opt.start.read_text(encoding="utf8"))
        if not data["success"]:
            raise ValueError("Previous search did not converge")
        initial = data["history"][data["selected"]]["geometry_nm"]
    targets = [opt.off, opt.on, 0.0, opt.gate_off, opt.body_off, opt.gate_on, opt.body_on, 1.0]
    p = GAA3D(grid=opt.grid, leakage="both")
    r = optimize(p, targets, backend=opt.backend, initial=initial, maxiter=opt.maxiter)
    payload = json.dumps(r, indent=2, allow_nan=False, default=dumpable)
    with opt.out.open("x", encoding="utf8") as stream:
        stream.write(payload + "\n")
    return 0 if r["success"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
