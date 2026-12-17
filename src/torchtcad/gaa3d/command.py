"""CLI for the full stack. All files use the standard TorchTCAD run format."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .device import CLOSURES, GAA3D, LEAKAGE, LEVELS


def register(commands):
    design_arguments(
        commands.add_parser(
            "stack-design",
            help="Run a constrained three-sheet DC adjoint demo or compute gradients",
        )
    )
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


def design_arguments(cli, *, learned=False):
    if not learned:
        cli.add_argument("--grid", choices=LEVELS, default="tiny")
        cli.add_argument("--body", choices=["bulk", "isolated"], default="bulk")
        cli.add_argument("--leakage", choices=LEAKAGE, help="Default both on bulk, off on isolated")
    else:
        cli.add_argument("--closure", choices=CLOSURES, default="stackdg-anchored")
    cli.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    cli.add_argument(
        "--off-fraction",
        type=float,
        default=0.70,
        help="Maximum fraction of starting Ioff, default 0.70",
    )
    cli.add_argument("--maxiter", type=int, default=20)
    cli.add_argument(
        "--cold", action="store_true", help="Disable reuse of converged states across designs"
    )
    cli.add_argument(
        "--reference-grid",
        choices=LEVELS,
        help="Re-solve baseline and candidate without corrections on a finer grid",
    )
    cli.add_argument(
        "--gradients", action="store_true", help="Only differentiate the starting design"
    )
    cli.add_argument("--length-nm", type=float, default=12.0)
    cli.add_argument("--width-nm", type=float, default=15.0)
    cli.add_argument("--height-nm", type=float, default=5.0)
    cli.add_argument("--out", "-o", help="Save full JSON to a new file and print a summary")


def run_design(a, *, learned=False, citation=None):
    from ..device import dumpable
    from ..results import metadata

    if a.out and Path(a.out).exists():
        raise FileExistsError(a.out)
    p = GAA3D(
        body="isolated" if learned else a.body,
        grid="coarse" if learned else a.grid,
        leakage="off" if learned else a.leakage or ("both" if a.body == "bulk" else "off"),
        length_nm=a.length_nm,
        width_nm=a.width_nm,
        height_nm=a.height_nm,
    )
    opts = dict(backend=a.backend, learned=learned)
    if learned:
        opts["closure"] = a.closure
    if a.reference_grid and (a.gradients or LEVELS.index(a.reference_grid) <= LEVELS.index(p.grid)):
        raise ValueError("--reference-grid requires an optimization and a finer grid")
    if a.gradients:
        outputs = [("current", "drain"), ("charge", "gate")]
        if p.connected:
            outputs += [("current", "gate"), ("current", "body")]
        r = p.gradients(outputs=outputs, **opts)
        r["ok"] = True
    else:
        r = p.inverse_design(
            maxiter=a.maxiter, off_fraction=a.off_fraction, warm_start=not a.cold, **opts
        )
        r["ok"] = r["success"]
        if r["ok"] and a.reference_grid:
            from .design import verify_design

            checked = verify_design(r, grid=a.reference_grid, backend=a.backend)
            r["verification"] = checked
            r["ok"] = checked["feasible"]
    r["provenance"] = metadata()
    if citation is not None:
        r["citation"] = citation
    if not a.out:
        return r
    path = Path(a.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(r, default=dumpable, indent=2, allow_nan=False)
    with path.open("x", encoding="utf8") as f:
        f.write(text + "\n")
    summary = dict(ok=r["ok"], path=str(path), wall_s=r["wall_s"], schema=r["schema"])
    if a.gradients:
        summary.update(points=len(r["points"]), variables=r["variables"])
    else:
        keys = ("geometry_nm", "area_nm2", "off_A", "on_A", "delta_Qg_C", "charge_over_drive_s")
        for label, i in (("baseline", 0), ("candidate", r["selected"])):
            summary[label] = {k: r["history"][i][k] for k in keys}
        summary.update(evaluations=r["evaluations"], message=r["message"], feasible=r["feasible"])
    if "verification" in r:
        checked = r["verification"]
        summary["verification"] = {
            k: checked[k] for k in ("grid", "wall_s", "ratio", "drive_improved", "feasible")
        }
    return summary
