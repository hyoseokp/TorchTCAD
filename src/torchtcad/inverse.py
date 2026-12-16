"""GAA design example with geometric and leakage constraints and a terminal adjoint."""

from __future__ import annotations

import time

import numpy as np
from scipy.optimize import minimize

from .sensitivity import perturb, terminal_gradient
from .solver import NotConverged, Simulation
from .templates import example

NAMES = ("length_nm", "height_nm", "underlap_nm", "workfunction_V")
INITIAL = np.array([20.0, 6.0, 0.0, -0.08])
BOUNDS = np.array([[14.0, 24.0], [4.8, 7.5], [-1.5, 1.5], [-0.22, 0.07]])
EPS = dict(length_nm=0.001, height_nm=0.0005, underlap_nm=0.0002, workfunction_V=2.0e-6)


def structure(resolution=1.0, **kwargs):
    par = dict(zip(NAMES, INITIAL))
    par.update(kwargs)
    length = par["length_nm"]
    return example(
        "gaa",
        **par,
        extension_nm=(40.0 - length) / 2.0,
        width_nm=90.0 / par["height_nm"],
        eot_nm=1.0,
        resolution=resolution,
        channel_intervals=8,
    )


def evaluate(
    x,
    resolution=1.0,
    backend="cpu",
    gradient=False,
    linear="auto",
    learned=False,
    closure="current",
    charge_gradient=False,
):
    start = time.perf_counter()
    params = {k: float(v) for k, v in zip(NAMES, x)}
    make = lambda **p: structure(resolution=resolution, **p)
    dev = make(**params)
    if learned:
        from .splg import RANGES, normalized

        if resolution != 0.68 or np.max(abs(normalized(x))) > 1.00000001:
            raise ValueError("Outside calibrated design family")
    if learned and gradient:
        # Include the dependence of the learned metric on geometry and material input.
        derivative = {}
        for i, name in enumerate(NAMES):
            pair = []
            h = EPS[name]
            low = max(RANGES[i, 0], params[name] - h)
            high = min(RANGES[i, 1], params[name] + h)
            for value in (low, high):
                with Simulation(
                    make(**{**params, name: float(value)}),
                    learned=True,
                    closure=closure,
                    linear="superlu",
                ) as pert:
                    pair.append(pert.op)
            derivative[name] = (pair[0], pair[1], high - low)
    else:
        derivative = perturb(make, params, EPS) if gradient else None
    result = dict(parameters=params, width_nm=90 / params["height_nm"], resolution=resolution)
    with Simulation(
        dev,
        backend=backend,
        linear=linear,
        learned=learned,
        closure=closure,
        strict=True,
        atol=2.0e-10,
        rtol=1.0e-10,
        keep_fields=False,
    ) as sim:
        result["nodes"] = sim.mesh.n
        for key, v in [("off", 0.0), ("on", 0.7)]:
            sim.solve_bias(dict(gate=v, drain=0.7))
            r = sim.record()
            if not r["accepted"]:
                raise NotConverged(f"KCL failed: {r['kcl_A']}")
            val = r["I_A"]["drain"]
            if val <= 0:
                raise ArithmeticError("Unexpected nFET current sign")
            result[key + "_A"] = val
            result[key + "_gate_C"] = r["Q_C"]["gate"]
            result[key + "_kcl_A"] = r["kcl_A"]
            if gradient:
                g = terminal_gradient(sim, "drain", derivative)
                result[key + "_gradient"] = g["gradient"]
                result[key + "_adjoint_residual"] = g["adjoint_residual"]
                if charge_gradient:
                    gg = terminal_gradient(sim, "gate", derivative, kind="charge")
                    result[key + "_gate_gradient"] = gg["gradient"]
                    result[key + "_gate_adjoint_residual"] = gg["adjoint_residual"]
        dq = result["on_gate_C"] - result["off_gate_C"]
        if dq <= 0:
            raise ValueError("Expected a positive gate charge swing")
        result["swing_C"] = dq
        result["delay_proxy_s"] = dq / result["on_A"]
        if learned:
            result["closure"] = sim.stats["closure"]
        result["linear_solves"] = sim.stats["linear_solves"]
        result["seconds"] = time.perf_counter() - start
    return result


def optimize(
    resolution=0.68,
    backend="cpu",
    leakage_fraction=0.75,
    maxiter=18,
    callback=None,
    learned=False,
    closure="current",
    geometry_only=False,
    objective="drive",
    minimum_drive=1.0,
):
    """Maximize drive or minimize the static gate-charge/current proxy.

    The delay objective uses the change in Qg from 0 to 0.7 V with fixed
    Vd=0.7 V, divided by Ion. It is not a circuit transient calculation.
    """
    if objective not in ("drive", "delay"):
        raise ValueError("Choose drive or delay")
    if not 0.0 < minimum_drive <= 3.0:
        raise ValueError("Set minimum_drive in (0,3]")
    delay = objective == "delay"
    if not 0 < leakage_fraction <= 1:
        raise ValueError("Require 0 < leakage_fraction <= 1")
    bounds = BOUNDS
    if learned:
        from .splg import RANGES

        bounds = RANGES
        if resolution != 0.68:
            raise ValueError("Learned GAA design needs resolution 0.68")
    if not isinstance(geometry_only, bool):
        raise ValueError("geometry_only must be boolean")
    dim = 3 if geometry_only else 4
    scale = bounds[:dim, 1] - bounds[:dim, 0]
    history = []

    def run(y):
        x = INITIAL.copy()
        x[:dim] += y * scale
        if history and np.array_equal(history[-1]["design"], x):
            return history[-1]
        item = evaluate(
            x, resolution, backend, True, learned=learned, closure=closure, charge_gradient=delay
        )
        item.update(design=x.tolist(), number=len(history))
        history.append(item)
        if callback:
            callback(item)
        return item

    y0 = np.zeros(dim)
    start = run(y0)
    target = leakage_fraction * start["off_A"]

    def obj(y):
        if delay:
            return np.log(run(y)["delay_proxy_s"] / start["delay_proxy_s"])
        return -np.log(run(y)["on_A"] / start["on_A"])

    def ineq(y):
        return np.log(target / run(y)["off_A"])

    def grad(y, side):
        q = run(y)
        return -scale * np.array([q[side + "_gradient"][k] for k in NAMES[:dim]]) / q[side + "_A"]

    def derivative(y):
        g = grad(y, "on")
        if not delay:
            return g
        q = run(y)
        return (
            g
            + scale
            * np.array([q["on_gate_gradient"][k] - q["off_gate_gradient"][k] for k in NAMES[:dim]])
            / q["swing_C"]
        )

    rules = [dict(type="ineq", fun=ineq, jac=lambda y: grad(y, "off"))]
    if delay:
        rules.append(
            dict(
                type="ineq",
                fun=lambda y: np.log(run(y)["on_A"] / (start["on_A"] * minimum_drive)),
                jac=lambda y: -grad(y, "on"),
            )
        )
    result = minimize(
        obj,
        y0,
        method="SLSQP",
        jac=derivative,
        bounds=(bounds[:dim] - INITIAL[:dim, None]) / scale[:, None],
        constraints=rules,
        options={"maxiter": maxiter, "ftol": 1e-6},
    )
    feasible = [s for s in history if s["off_A"] <= target * (1 + 2.0e-6)]
    if delay:
        feasible = [q for q in feasible if q["on_A"] >= start["on_A"] * minimum_drive * (1.0 - 2.0e-6)]
    chosen = (
        min(feasible, key=lambda s: s["delay_proxy_s"] if delay else -s["on_A"]) if feasible else None
    )
    return dict(
        baseline=start,
        chosen=chosen,
        objective=objective,
        minimum_drive=minimum_drive if delay else None,
        optimizer_message=str(result.message),
        success=bool(result.success and feasible),
        off_limit_A=target,
        learned=learned,
        closure=closure,
        geometry_only=geometry_only,
        resolution=float(resolution),
        iterations=int(result.nit),
        history=history,
    )
