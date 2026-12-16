"""Fit effective device parameters using discrete current or charge adjoints.

The fit is limited to built-in transport laws and fixed connectivity. A model change
that changes the unknowns or electrode membership fails the derivative.
"""

from __future__ import annotations

import copy
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares

from .dataset import atomic
from .device import Device, bias_points, digest, finite
from .results import metadata
from .sensitivity import terminal_gradient
from .solver import NotConverged, Simulation
from .transport import Transport


def build_deck(parameters, case):
    """Override scalar values in an editable JSON deck or template.

    Names are dotted paths such as parameters.eot_nm, model.mu_n_scale
    or contacts.0.workfunction_V. Missing top-level sections are created
    only for model and parameters in a template.
    """
    desc = copy.deepcopy(case["device"])
    if not isinstance(desc, dict):
        raise ValueError("Each case needs a dictionary deck")
    for key, v in parameters.items():
        path = key.split(".")
        if path[0] in ("schema", "name", "sweep", "metadata", "graph"):
            raise ValueError("Unsupported fit path")
        if path[0] == "model" or (path[0] == "parameters" and "template" in desc):
            desc.setdefault(path[0], {})
        ref = desc
        for item in path[:-1]:
            if isinstance(ref, list):
                ref = ref[int(item)]
            elif isinstance(ref, dict):
                ref = ref[item]
            else:
                raise ValueError("Invalid path " + key)
        target = path[-1]
        if isinstance(ref, list):
            target = int(target)
        ref[target] = float(v)
    return Device.from_dict(desc)


def _bounds(parameters):
    values = []
    if not isinstance(parameters, dict) or not parameters:
        raise ValueError("Supply nonempty parameter bounds")
    for k, p in parameters.items():
        lo, x, hi = [finite(p[v], k) for v in ("min", "initial", "max")]
        if not lo <= x <= hi or hi == lo:
            raise ValueError("Invalid range for " + k)
        values.append([lo, x, hi])
    return np.asarray(values, float).T


def _check(curves):
    if not isinstance(curves, list) or not curves:
        raise ValueError("At least one measured curve is required")
    names = set()
    for c in curves:
        if c["name"] in names:
            raise ValueError("Unique curve names required")
        names.add(c["name"])
        if c.get("split", "fit") not in ("fit", "test"):
            raise ValueError("Expected fit or test")
        if c.get("kind", "current") not in ("current", "charge"):
            raise ValueError("Expected current or charge")
        a = np.asarray(c["target"], float)
        if a.ndim != 1 or not len(a) or not np.isfinite(a).all():
            raise ValueError("Expected a finite 1D target vector")
        finite(c["floor"], "floor", True)
        finite(c.get("weight", 1.0), "weight", True)
        if "point_weights" in c:
            weights = np.asarray(c["point_weights"], float)
            if weights.shape != a.shape or not np.isfinite(weights).all() or min(weights) <= 0:
                raise ValueError("Use one finite positive point weight per target")
    if not any(c.get("split", "fit") == "fit" for c in curves):
        raise ValueError("Training split is empty")


def _make(parameters, case, builder):
    d = builder(parameters, case)
    if not isinstance(d, Device):
        raise TypeError("Expected a Device")
    if case["terminal"] not in d.terminals:
        raise ValueError("Unknown measurement terminal")
    if d.model.get("statistics", "boltzmann") not in ("fermi", "boltzmann"):
        raise ValueError("Calibration requires built-in carrier statistics")
    if any(t["kind"] == "schottky" for t in d.contacts):
        raise ValueError("Calibration requires ideal contacts")
    return d


def calibrate(
    inputs,
    folder=None,
    *,
    builder=build_deck,
    backend="cpu",
    max_evaluations=35,
    callback=None,
    loss="soft_l1",
    finite_step=2.0e-5,
    ftol=1.0e-6,
    linear="auto",
):
    """Bounded nonlinear least squares with a scaled asinh residual for signed data.

    An input case contains name, terminal, kind, bias, target, floor and split.
    The floor has the units of the observable. A weight multiplies the squared
    residual. The optional Python builder(parameters,case) must return a Device.
    Holdouts are solved after the last optimizer step. Diagnostics use all points.
    """
    parameters = inputs["parameters"]
    labels = list(parameters)
    lo, initial, hi = _bounds(parameters)
    scale = hi - lo
    x0 = (initial - lo) / scale
    finite_step = finite(finite_step, "finite_step", True)
    if finite_step > 0.02:
        raise ValueError("Use a small fraction of the normalized parameter range")
    cases = inputs["curves"]
    _check(cases)
    training = [q for q in cases if q.get("split", "fit") == "fit"]
    n = sum(len(q["target"]) for q in training)
    if n < len(labels):
        raise ValueError("Fewer fitting observations than parameters")
    if type(max_evaluations) != int or max_evaluations <= 0:
        raise ValueError("Use a positive evaluation count")

    def physical(x):
        return dict(zip(labels, map(float, lo + x * scale)))

    path = None if folder is None else Path(folder)
    if path:
        path.mkdir(parents=True, exist_ok=False)
        atomic(path / "measurements.json", inputs)
    stamp = perf_counter()
    history = []
    store = {}

    def evaluate(x, case, grad):
        d = _make(physical(x), case, builder)
        states = bias_points(d, case["bias"])
        if len(states) != len(case["target"]):
            raise ValueError("Measurements and bias points must align one to one")
        kind = case.get("kind", "current")
        probes = {}
        if grad:
            for j, key in enumerate(labels):
                a = max(0.0, x[j] - finite_step)
                b = min(1.0, x[j] + finite_step)
                pair = []
                for v in (a, b):
                    z = x.copy()
                    z[j] = v
                    shifted = _make(physical(z), case, builder)
                    pair.append(Transport(shifted, shifted.mesh()))
                probes[key] = (pair[0], pair[1], b - a)
        measured = np.asarray(case["target"], float)
        floor = float(case["floor"])
        weights = np.sqrt(
            case.get("weight", 1.0)
            * np.broadcast_to(np.asarray(case.get("point_weights", 1.0), float), measured.shape)
        )
        y = []
        jac = []
        residual = []
        kcl = []
        backs = []
        with Simulation(d, backend=backend, linear=linear, keep_fields=False, strict=True) as s:
            for v, target, weight in zip(states, measured, weights):
                s.solve_bias(v)
                rec = s.record()
                if not rec["accepted"]:
                    raise NotConverged("Balance failed during calibration")
                kcl.append(rec["kcl_A"])
                f = rec["I_A" if kind == "current" else "Q_C"][case["terminal"]]
                y.append(f)
                residual.append(weight * (np.arcsinh(f / floor) - np.arcsinh(target / floor)))
                if grad:
                    slope = terminal_gradient(s, case["terminal"], probes, kind)
                    backs.append(slope["adjoint_residual"])
                    jac.append(
                        weight * np.asarray([slope["gradient"][k] for k in labels]) / np.hypot(floor, f)
                    )
        pred = np.array(y)
        norm = np.linalg.norm(measured)
        record = dict(
            name=case["name"],
            split=case.get("split", "fit"),
            kind=kind,
            terminal=case["terminal"],
            prediction=y,
            max_KCL_A=float(max(kcl)),
            device_id=d.id,
            nodes=s.mesh.n,
            max_adjoint_residual=max(backs) if backs else None,
            rms_asinh=float(np.sqrt(np.mean(np.square(np.asarray(residual) / weights)))),
            relative_L2=float(np.linalg.norm(pred - measured) / norm) if norm else None,
        )
        if (pred * measured > 0).all():
            record.update(rms_dec=float(np.mean(np.log10(pred / measured) ** 2) ** 0.5))
        return residual, jac, record

    def call(x):
        if "x" not in store or not np.array_equal(x, store["x"]):
            blocks = [evaluate(x, c, True) for c in training]
            r = np.concatenate([q[0] for q in blocks])
            j = np.vstack([q[1] for q in blocks])
            if not np.isfinite(r).all() or not np.isfinite(j).all():
                raise ArithmeticError("Nonfinite calibration")
            store.update(x=x.copy(), residual=r, jac=j)
            info = dict(
                evaluation=len(history) + 1,
                parameters=physical(x),
                rms_residual=float(np.mean(r * r) ** 0.5),
                max_adjoint_residual=max(q[2]["max_adjoint_residual"] for q in blocks),
                elapsed_s=perf_counter() - stamp,
            )
            history.append(info)
            if path:
                atomic(path / "history.json", history)
            if callback:
                callback(copy.deepcopy(info))
        return store

    optimum = least_squares(
        lambda x: call(x)["residual"].copy(),
        x0,
        jac=lambda x: call(x)["jac"].copy(),
        bounds=(0.0, 1.0),
        max_nfev=max_evaluations,
        loss=loss,
        ftol=ftol,
        xtol=1.0e-7,
    )
    # Singular values are for the normalized parameters before the robust-loss scaling.
    normalized = call(optimum.x)["jac"]
    sv = np.linalg.svd(normalized, compute_uv=False)
    rank = int(np.linalg.matrix_rank(normalized))
    at_bounds = [k for k, v in zip(labels, optimum.x) if min(v, 1.0 - v) < 1.0e-4]
    report = dict(
        schema="torchtcad.calibration/1",
        provenance=metadata(),
        input_sha256=digest(inputs),
        parameters=physical(optimum.x),
        optimizer_success=bool(optimum.success),
        loss=loss,
        detail=str(optimum.message),
        cost=float(optimum.cost),
        backend=backend,
        inferences="Effective parameters under a chosen model. Physical identifiability and process validity require independent evidence.",
        evaluations=int(optimum.nfev),
        near_bounds=at_bounds,
        training_points=n,
        singular_values=sv.tolist(),
        jacobian_rank=rank,
        parameter_order=labels,
        ok=bool(optimum.success and rank == len(labels)),
        curves=[],
        complete=False,
    )
    if path:
        atomic(path / "calibration.json", report)
    for c in cases:
        report["curves"].append(evaluate(optimum.x, c, False)[2])
        if path:
            atomic(path / "calibration.json", report)
    report.update(elapsed_s=perf_counter() - stamp, complete=True)
    if path:
        atomic(path / "calibration.json", report)
    return report
