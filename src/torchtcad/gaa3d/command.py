"""CLI for the full stack. All files use the standard TorchTCAD run format."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .device import CLOSURES, GAA3D, LEAKAGE, LEVELS


def register(commands):
    cli = commands.add_parser(
        "gaa3d", help="Solve a three-sheet nFET with a connected or isolated Si substrate"
    )
    cli.add_argument("--body", choices=["bulk", "isolated"], default="bulk")
    cli.add_argument("--leakage", choices=LEAKAGE, default="off")
    cli.add_argument("--grid", choices=LEVELS, default="tiny")
    cli.add_argument("--pts-cm3", type=float)
    cli.add_argument(
        "--parameters",
        type=json.loads,
        default={},
        help="JSON geometry, transport or barrier parameters",
    )
    cli.add_argument("--drain", default=0.7, type=float)
    gate = cli.add_mutually_exclusive_group()
    gate.add_argument("--gate", nargs="+", type=float)
    gate.add_argument("--steps", type=int, help="Sample 0 to 1.5 V inclusive")
    cli.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    cli.add_argument(
        "--closure", choices=CLOSURES, help="Use a StackDG operator on the isolated coarse grid"
    )
    cli.add_argument("--stack-guidance", choices=["none", "ramp", "sweep"], default="none")
    cli.add_argument("--seed", help="Matching field-bearing bulk run without tunneling")
    cli.add_argument("--seed-point", type=int, default=0)
    cli.add_argument("--fields", action="store_true", help="Retain all volume and edge fields")
    cli.add_argument("--out", "-o", help="Save to a new run directory")


def run(a):
    from ..results import load, metadata

    if a.out and Path(a.out).exists():
        raise FileExistsError(a.out)
    if not isinstance(a.parameters, dict) or set(a.parameters) & {
        "grid",
        "body",
        "leakage",
        "pts_cm3",
    }:
        raise ValueError("Use dedicated arguments for grid, body, leakage and PTS")
    p = GAA3D(grid=a.grid, body=a.body, leakage=a.leakage, pts_cm3=a.pts_cm3, **a.parameters)
    if a.steps is not None and not 1 <= a.steps <= 100000:
        raise ValueError("Use 1 to 100000 steps")
    gate = np.linspace(0.0, 1.5, a.steps) if a.steps else a.gate or [0.0]
    seed = load(a.seed) if a.seed else None
    tick = perf_counter()
    r = p.solve(
        gate,
        a.drain,
        backend=a.backend,
        keep_fields=a.fields,
        seed=seed,
        seed_point=a.seed_point,
        learned=bool(a.closure),
        closure=a.closure or "current",
        stack_guidance=a.stack_guidance,
    )
    r.stats["device_s"] = perf_counter() - tick
    if a.out:
        r.save(a.out)
    return dict(**r.summary(), path=a.out, provenance=metadata())
