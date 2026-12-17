"""Constrained, local GAA3D workbench job with independent direct verification."""

from __future__ import annotations

from dataclasses import asdict, replace

import numpy as np

from ..dataset import atomic
from ..device import canonical
from .device import CLOSURES, GAA3D, LEVELS


def stack_job(
    folder,
    *,
    family,
    variant,
    grid,
    reference_grid,
    length_nm,
    width_nm,
    height_nm,
    leakage_fraction,
    maxiter,
    backend,
    callback=None,
    cancel=None,
):
    """Keep the local workbench bounded. Larger cases use the Python API."""
    import json

    if family != "gaa3d" or variant not in ("bulk", "isolated", *CLOSURES):
        raise ValueError("Unsupported three-sheet design family")
    if backend not in ("cpu", "cuda") or type(maxiter) is not int or not 1 <= maxiter <= 35:
        raise ValueError("Select a valid backend and 1 to 35 iterations")
    if (
        grid not in ("tiny", "coarse")
        or reference_grid not in ("coarse", "intermediate", "control")
        or LEVELS.index(grid) >= LEVELS.index(reference_grid)
    ):
        raise ValueError("Select a finer verification grid up to control")
    learned = variant in CLOSURES
    if learned and grid != "coarse":
        raise ValueError("StackDG requires the coarse grid")
    p = GAA3D(
        length_nm=length_nm,
        width_nm=width_nm,
        height_nm=height_nm,
        grid=grid,
        body="bulk" if variant == "bulk" else "isolated",
        leakage="both" if variant == "bulk" else "off",
    )
    folder.mkdir(parents=True, exist_ok=False)
    steps = []

    def progress(row):
        if cancel and cancel():
            raise InterruptedError("Cancelled")
        entry = dict(
            number=len(steps),
            on_A=row["on_A"],
            off_A=row["off_A"],
            area_nm2=row["area_nm2"],
            geometry_nm=row["geometry_nm"],
            on_adjoint_residual=row["points"][-1]["sensitivities"][0]["adjoint_residual"],
        )
        steps.append(entry)
        if callback:
            callback(dict(kind="candidate", **entry))

    settings = dict(learned=True, closure=variant) if learned else {}
    search = p.inverse_design(
        backend=backend,
        off_fraction=leakage_fraction,
        maxiter=maxiter,
        progress=progress,
        cancel=cancel,
        **settings,
    )
    atomic(folder / "optimization.json", json.loads(canonical(search)))
    if not search["success"]:
        raise RuntimeError("Optimizer did not converge to a feasible point. See optimization.json")
    selected = search["history"][search["selected"]]
    cases = {}
    for label, params in (("initial", p), ("optimized", replace(p, **selected["geometry_nm"]))):
        if cancel and cancel():
            raise InterruptedError("Cancelled")
        if callback:
            callback(dict(kind="verification", label=label))
        actual = replace(params, grid=reference_grid)
        result = actual.solve(
            np.arange(15) / 20, 0.70, backend=backend, keep_fields=True, cancel=cancel
        )
        if not result.ok or len(result.points) != 15:
            raise ArithmeticError("Incomplete direct verification")
        result.save(folder / label)
        cases[label] = dict(
            parameters=asdict(actual),
            nodes=result.mesh.n,
            area_nm2=3 * (actual.width_nm * actual.height_nm - 2 * actual.bevel_nm**2),
            metrics=dict(
                Ion_A=result.points[-1]["I_A"]["drain"], Ioff_A=result.points[0]["I_A"]["drain"]
            ),
        )
        del result
    a, b = cases["initial"], cases["optimized"]
    ratio = b["metrics"]["Ioff_A"] / a["metrics"]["Ioff_A"]
    gain = b["metrics"]["Ion_A"] / a["metrics"]["Ion_A"] - 1
    report = dict(
        **cases,
        family=family,
        variant=variant,
        grid=grid,
        reference_grid=reference_grid,
        learned=learned,
        closure=search["closure"],
        history=steps,
        iterations=search["iterations"],
        weights_sha256=selected["stats"].get("weights_sha256"),
        objective="drive",
        geometry_only=True,
        optimizer_converged=True,
        leakage_limit=search["off_fraction"],
        leakage_ratio=ratio,
        drive_gain=gain,
        drive_improved=gain > 0,
        verified=(
            ratio <= search["off_fraction"] * (1 + 1e-7)
            and b["area_nm2"] <= a["area_nm2"] * (1 + 1e-7)
        ),
    )
    atomic(folder / "design.json", report)
    return report
