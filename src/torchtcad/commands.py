"""Device deck, simulation, analysis and deterministic dataset commands."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .device import Device, bias_points
from .solver import Simulation, simulate
from .templates import example

TEMPLATES = (
    "pn",
    "moscap",
    "resistor",
    "planar",
    "finfet",
    "double_gate",
    "gaa",
    "stack",
    "gaa3d",
    "wire",
    "splg-gaa",
)


def load_deck(arg):
    if isinstance(arg, dict):
        return Device.from_dict(arg)
    if arg == "-":
        return Device.from_dict(json.load(sys.stdin))
    if arg == "splg-gaa":
        from .inverse import INITIAL, NAMES, structure

        return structure(0.68, **dict(zip(NAMES, INITIAL)))
    if arg in TEMPLATES:
        return example(arg)
    return Device.load(arg)


def _backend(child):
    child.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    child.add_argument(
        "--linear",
        choices=["auto", "superlu", "pardiso", "gmres", "cudss", "schur"],
        default="auto",
    )
    child.add_argument(
        "--ranks", nargs="+", help="Local cpu/cuda:0 or SSH-alias/cuda:0 for each subdomain"
    )
    child.add_argument("--split-axis", type=int, choices=(0, 1, 2), default=0)
    child.add_argument(
        "--predictor", choices=["tangent", "secant", "extrapolate", "none"], default=None
    )
    child.add_argument(
        "--closure",
        choices=["current", "balanced", "sweep", "stackdg", "stackdg-anchored"],
        default="current",
    )
    child.add_argument("--stack-guidance", choices=["none", "ramp", "sweep"], default="none")
    child.add_argument("--learned", action="store_true", help="Use the named, bounded GAA closure")


def register(commands):
    from .gaa3d.command import register as register_stack

    register_stack(commands)
    commands.add_parser("doctor", help="Check CPU, CUDA, cuDSS and optional modules")
    cert = commands.add_parser(
        "qualify", help="Compare the installed engine with independent DC and AC controls"
    )
    cert.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    inv = commands.add_parser(
        "inversion", help="Equilibrium silicon inversion-layer Schrödinger–Poisson reference"
    )
    inv.add_argument("--out", "-o", required=True)
    inv.add_argument(
        "--gate", type=float, nargs="+", dest="gate_V", default=[0.4, 0.6, 0.8, 1.0, 1.2]
    )
    inv.add_argument("--intervals", type=int, default=640)
    inv.add_argument("--states", type=int, default=32)
    inv.add_argument("--eot-nm", type=float, default=1.5)
    inv.add_argument("--depth-nm", type=float, default=160.0)
    inv.add_argument("--acceptor-cm3", type=float, default=1.0e17)
    ex = commands.add_parser("example", help="Write a complete JSON deck")
    ex.add_argument("device", choices=TEMPLATES)
    ex.add_argument("--out", "-o")
    ex.add_argument("--parameters", type=json.loads, default={})
    check = commands.add_parser(
        "validate", help="Mesh, inspect geometry and report numerical unknowns"
    )
    check.add_argument("device")
    run = commands.add_parser("run", help="Solve a built-in or JSON device")
    run.add_argument("device")
    run.add_argument("--out", "-o", required=True)
    run.add_argument("--frequencies", type=float, nargs="+", help="Linearize at each DC point, Hz")
    run.add_argument("--sweep", type=json.loads, help="JSON bias list or sweep specification")
    run.add_argument("--no-fields", action="store_true")
    run.add_argument(
        "--strict", action="store_true", help="Stop immediately if quality checks fail"
    )
    _backend(run)
    for action in ["refine", "compare"]:
        op = commands.add_parser(
            action, help="Refine a template or compare two saved runs at matched biases"
        )
        if action == "refine":
            op.add_argument("template")
            op.add_argument("--out", "-o", required=True)
            op.add_argument("--resolutions", nargs="+", type=float, default=[0.68, 1.0, 1.55])
            op.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
            op.add_argument("--frequencies", type=float, nargs="+")
            op.add_argument("--consecutive", type=int, default=1)
        else:
            op.add_argument("candidate")
            op.add_argument("reference")
        op.add_argument("--rtol", type=float, default=0.02)
        op.add_argument("--current-atol-A", dest="current_atol_A", type=float, default=1.0e-17)
        op.add_argument("--charge-atol-C", dest="charge_atol_C", type=float, default=1.0e-22)
        op.add_argument(
            "--admittance-atol-S", dest="admittance_atol_S", type=float, default=1.0e-13
        )
    rep = commands.add_parser(
        "replay", help="Recalculate recorded DC and AC voltages and check agreement"
    )
    rep.add_argument("run_id")
    rep.add_argument("--out", "-o", required=True)
    rep.add_argument("--backend", choices=["cpu", "cuda"])
    rep.add_argument("--rtol", type=float, default=1.0e-6)
    for name in ["inspect", "verify", "export"]:
        c = commands.add_parser(name)
        c.add_argument("run_id", help="Run directory")
        if name == "export":
            c.add_argument("--out", "-o", required=True)
            target = c.add_mutually_exclusive_group()
            target.add_argument("--point", type=int, default=-1)
            target.add_argument(
                "--all-points",
                action="store_true",
                help="Include every saved GAA3D bias in the offline HTML viewer",
            )
    b = commands.add_parser("batch", help="Generate a parameter dataset with resume")
    b.add_argument("manifest")
    b.add_argument("--devices", nargs="+", default=["cpu"], help="cpu, cuda:0 or SSH-alias/cuda:0")
    b.add_argument(
        "--dynamic",
        action="store_true",
        help="Dispatch each case to the first free local or SSH rank",
    )
    b.add_argument("--out", "-o", required=True)
    b.add_argument("--shards", type=int, default=1)
    b.add_argument("--shard", type=int, default=0)
    b = commands.add_parser("combine", help="Collect verified curves in CSV")
    b.add_argument("dataset")
    b.add_argument("--out", "-o", required=True)
    b.add_argument("--allow-partial", action="store_true")
    cal = commands.add_parser(
        "calibrate", help="Fit built-in DD models to current or charge measurements"
    )
    cal.add_argument("measurements")
    cal.add_argument("--out", "-o", required=True)
    cal.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    cal.add_argument("--max-evaluations", type=int, default=35)
    c = commands.add_parser("inverse", help="Run GAA constrained adjoint design and a finer check")
    c.add_argument("--out", "-o", required=True)
    c.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    c.add_argument("--resolution", type=float, default=0.68)
    c.add_argument("--verify-resolution", type=float, default=1.4)
    c.add_argument("--leakage-fraction", type=float, default=0.75)
    c.add_argument("--maxiter", type=int, default=18)
    c.add_argument("--objective", choices=["drive", "delay"], default="drive")
    c.add_argument(
        "--minimum-drive",
        type=float,
        default=1.0,
        help="Required fraction of reference Ion for delay optimization",
    )
    c.add_argument(
        "--geometry-only", action="store_true", help="Keep the initial work function fixed"
    )
    c.add_argument("--closure", choices=["current", "balanced", "sweep"], default="current")
    c.add_argument(
        "--learned", action="store_true", help="Use the GAA correction in the adjoint loop only"
    )
    s = commands.add_parser("studio", aliases=["serve"], help="Open the local device workbench")
    s.add_argument("--port", type=int, default=8767)
    s.add_argument("--root", default="torchtcad-runs")
    s.add_argument("--open", action="store_true")
    return {
        "gaa3d",
        "stack-design",
        "doctor",
        "qualify",
        "inversion",
        "example",
        "validate",
        "run",
        "refine",
        "compare",
        "replay",
        "inspect",
        "verify",
        "export",
        "batch",
        "combine",
        "calibrate",
        "inverse",
        "studio",
        "serve",
    }


def doctor():
    import importlib.metadata as m
    import platform

    from .api import citation

    rec = dict(
        citation=citation(),
        python=sys.version.split()[0],
        os=platform.system(),
        packages={},
        cuda=False,
        cudss=False,
    )
    for k in ("numpy", "numba", "scipy", "fastapi", "pypardiso", "meshio", "mcp", "h5py"):
        try:
            rec["packages"][k] = m.version(k)
        except m.PackageNotFoundError:
            rec["packages"][k] = None
    try:
        import numpy as np

        from . import cuda_driver as drv

        rec.update(drv.info())
        op = drv.Run(
            'extern "C" __global__ void solve(double *a){a[0]=sqrt(25.0);}', 1, 1, [np.empty(1)]
        )
        try:
            if op()[0] != 5.0:
                raise ArithmeticError("CUDA probe failed")
        finally:
            op.close()
        rec["cuda"] = True
        from scipy.sparse import csr_matrix

        from .sparse_gpu import Direct, library

        a = csr_matrix(np.array([[1.0, 1.0], [1.0, -1.0]]))
        ds = Direct(a)
        try:
            if not np.allclose(ds.solve(a, np.array([3.0, 1.0])), [2.0, 1.0]):
                raise ArithmeticError("cuDSS probe failed")
        finally:
            ds.close()
        rec["cudss"] = library().version
    except Exception as exc:
        rec["gpu_notice"] = str(exc)
    return rec


def design_job(
    folder,
    backend="cpu",
    resolution=0.68,
    verify_resolution=1.4,
    leakage_fraction=0.75,
    maxiter=18,
    callback=None,
    cancel=None,
    learned=False,
    closure="current",
    geometry_only=False,
    objective="drive",
    minimum_drive=1.0,
):
    from .dataset import atomic
    from .device import sweep
    from .inverse import INITIAL, NAMES, optimize, structure
    from .metrics import metrics
    from .results import save

    root = Path(folder)
    root.mkdir(parents=True, exist_ok=False)

    def progress(info):
        if callback:
            callback(dict(kind="candidate", **info))
        if cancel and cancel():
            raise InterruptedError("Cancelled")

    if verify_resolution <= resolution:
        raise ValueError("Verification needs a higher mesh resolution")
    opt = optimize(
        resolution,
        backend,
        leakage_fraction,
        maxiter,
        progress,
        learned=learned,
        closure=closure,
        geometry_only=geometry_only,
        objective=objective,
        minimum_drive=minimum_drive,
    )
    atomic(root / "optimization.json", opt)
    if not opt["chosen"]:
        raise RuntimeError("No feasible candidate. Inspect optimization.json")
    items = {}
    for label, x in [("initial", INITIAL), ("optimized", opt["chosen"]["design"])]:
        dev = structure(verify_resolution, **dict(zip(NAMES, x)))
        if callback:
            callback(dict(kind="verification", label=label))
        dev.sweep = sweep("gate", 0.0, 0.7, 29, dict(drain=0.7))
        r = simulate(dev, backend=backend, strict=True, cancel=cancel)
        save(r, root / label)
        item = metrics(r)
        item["swing_C"] = float(r.charge()[-1] - r.charge()[0])
        item["delay_proxy_s"] = item["swing_C"] / item["Ion_A"]
        items[label] = dict(parameters=dev.metadata["parameters"], metrics=item, nodes=r.mesh.n)
    initial = items["initial"]["metrics"]
    optimized = items["optimized"]["metrics"]
    ratio = optimized["Ioff_A"] / initial["Ioff_A"]
    gain = optimized["Ion_A"] / initial["Ion_A"] - 1.0
    report = dict(
        **items,
        learned=learned,
        closure=closure,
        geometry_only=geometry_only,
        coarse_resolution=resolution,
        leakage_ratio=ratio,
        drive_gain=gain,
        leakage_limit=leakage_fraction,
        verified=bool(
            ratio <= leakage_fraction
            and (
                gain > 0
                if objective == "drive"
                else (
                    gain + 1 >= minimum_drive
                    and optimized["delay_proxy_s"] < initial["delay_proxy_s"]
                )
            )
        ),
        objective=objective,
        minimum_drive=opt["minimum_drive"],
        delay_ratio=optimized["delay_proxy_s"] / initial["delay_proxy_s"],
        optimizer_converged=opt["success"],
        iterations=opt["iterations"],
        history=opt["history"],
        verification_resolution=verify_resolution,
    )
    atomic(root / "design.json", report)
    return report


def validate(d, max_nodes=2_000_000):
    if not isinstance(d, Device):
        d = load_deck(d)
    pts = bias_points(d)
    with Simulation(d, max_nodes=max_nodes, linear="superlu") as sim:
        n = len(sim.op.free)
        out = sim.mesh.info()
        out.update(
            ok=True,
            name=d.name,
            terminals=d.terminals,
            points=len(pts),
            free_dofs=n + (sim.additional.nvar if sim.additional else 0),
            base_jacobian_nnz=len(sim.op.Jpos),
            device_id=d.id,
        )
        return out


def dispatch(action, opts):
    from . import results

    a = argparse.Namespace(**opts)
    if action == "stack-design":
        from .gaa3d.command import run_design

        return run_design(a)
    if action == "gaa3d":
        from .gaa3d.command import run

        return run(a)
    if action == "doctor":
        return doctor()
    if action == "qualify":
        from .qualification import qualify

        return qualify(a.backend)
    if action == "inversion":
        from .confinement import inversion
        from .device import dumpable

        args = dict(opts)
        path = Path(args.pop("out"))
        if path.exists():
            raise FileExistsError(path)
        data = inversion(**args)
        data["provenance"] = results.metadata()
        with path.open("x", encoding="utf8") as f:
            json.dump(data, f, default=dumpable, allow_nan=False)
        end = data["points"][-1]
        return dict(
            ok=True,
            points=len(data["points"]),
            path=str(path),
            last_gate_V=end["gate_V"],
            last_charge_C_m2=end["charge_C_m2"],
            max_last_fraction=max(p["max_last_fraction"] for p in data["points"]),
        )
    if action == "example":
        d = load_deck(a.device) if not a.parameters else example(a.device, **a.parameters)
        if not a.out:
            return d.to_dict()
        if Path(a.out).exists():
            raise FileExistsError(a.out)
        d.save(a.out)
        return {"ok": True, "path": a.out, "id": d.id}
    if action == "validate":
        return validate(a.device)
    if action == "run":
        d = load_deck(a.device)
        if a.sweep is not None:
            d.sweep = a.sweep
        if Path(a.out).exists():
            raise FileExistsError(a.out)
        r = simulate(
            d,
            backend=a.backend,
            linear=a.linear,
            frequencies=a.frequencies,
            learned=a.learned or a.device == "splg-gaa",
            closure=a.closure,
            stack_guidance=a.stack_guidance,
            keep_fields=not a.no_fields,
            strict=a.strict,
            split_axis=a.split_axis,
            ranks=a.ranks or (),
            predictor=a.predictor
            or ("extrapolate" if d.metadata.get("architecture") == "gaa3d" else "tangent"),
        )
        root = r.save(a.out)
        return dict(
            ok=r.ok,
            path=str(root),
            metrics=results.metrics(r),
            dc_points=len(r.points),
            ac_points=len(r.ac),
            stats=r.stats,
            provenance=results.metadata(),
        )
    if action == "refine":
        from .convergence import template_study

        kw = dict(opts)
        return template_study(folder=kw.pop("out"), **kw)
    if action == "compare":
        from .convergence import compare

        kw = dict(opts)
        data = compare(results.load(kw.pop("candidate")), results.load(kw.pop("reference")), **kw)
        return dict(ok=data["passed"], **data)
    if action == "replay":
        return results.replay(a.run_id, a.out, a.backend, rtol=a.rtol)
    if action == "inspect":
        return results.load(a.run_id).summary()
    if action == "verify":
        return results.verify(a.run_id)
    if action == "export":
        r = results.load(a.run_id)
        if Path(a.out).exists():
            raise FileExistsError(a.out)
        if a.all_points and not a.out.endswith(".html"):
            raise ValueError("Use --all-points with GAA3D .html export")
        if a.out.endswith(".vtu"):
            results.export_vtu(r, a.out, a.point)
        elif a.out.endswith(".html"):
            from .gaa3d.snapshot import export_html

            export_html(r, a.out, None if a.all_points else a.point)
        elif a.out.endswith((".hdf5", ".h5")):
            results.export_hdf5(r, a.out)
        else:
            raise ValueError("Use .vtu, .h5 or .html (GAA3D)")
        return dict(ok=True, output=a.out)
    if action == "batch":
        from .dataset import batch

        return batch(
            json.loads(Path(a.manifest).read_text(encoding="utf-8-sig")),
            a.out,
            a.devices,
            a.shard,
            a.shards,
            dynamic=a.dynamic,
        )
    if action == "combine":
        from .dataset import combine

        return combine(a.dataset, a.out, a.allow_partial)
    if action == "calibrate":
        from .calibration import calibrate

        params = json.loads(Path(a.measurements).read_text(encoding="utf-8-sig"))
        return calibrate(params, a.out, backend=a.backend, max_evaluations=a.max_evaluations)
    if action == "inverse":
        kwargs = dict(opts)
        return design_job(kwargs.pop("out"), **kwargs)
    if action in ("studio", "serve"):
        from .studio import serve

        return serve(a.root, a.port, a.open)
    raise ValueError("Unknown command")
