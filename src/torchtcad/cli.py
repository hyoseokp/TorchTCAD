"""Standard output contains one JSON object or a requested BibTeX record."""

from __future__ import annotations

import argparse
import json
import sys

from .api import capabilities, citation, solve_moscap


def validate_example(backend="cpu"):
    """Run a learned curve and compare with a classical refinement on the CPU."""
    import numpy as np

    from .model import GATES, cpu

    result = solve_moscap(backend=backend)
    a = np.zeros((1, 4))
    fine = (4 * cpu(a, 1024, 6.0) - cpu(a, 512, 6.0)) / 3
    trial = np.array([[row["Q_div_Cox_V"], row["C_div_Cox"]] for row in result["points"]])
    errors = np.max(np.abs(fine[0, :, :2] - trial), axis=0)
    if not np.isfinite(errors).all() or errors[0] > 1.0e-4 or errors[1] > 0.001:
        raise ArithmeticError(f"Outside the demo tolerances: {errors.tolist()}")
    return {
        "ok": True,
        "backend": backend,
        "model": result["model"],
        "points": len(GATES),
        "max_abs_Q_div_Cox_V": float(errors[0]),
        "max_abs_C_div_Cox": float(errors[1]),
        "reference": "Richardson extrapolation, CPU, 512 and 1024 intervals, default synthetic case",
        "source_sha256": result["source_sha256"],
        "weights_sha256": result["weights_sha256"],
        "scope": "Installation check only. No validation against measured silicon.",
        "citation": result["citation"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="torchtcad",
        description="Finite-volume semiconductor device simulator and GAA design workbench.",
    )
    from . import __version__

    parser.add_argument("--version", action="version", version="TorchTCAD " + __version__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("capabilities", help="Supported physics, inputs and units")
    cite = commands.add_parser("cite", help="Offline citation for this software version")
    cite.add_argument("--format", choices=["json", "bibtex", "cff"], default="json")
    rank = commands.add_parser("rank", help="Numerical worker on stdio")
    rank.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    rank.add_argument("--device", type=int, default=0)
    commands.add_parser("mcp", help="Start a stdio server (install the mcp extra)")
    test = commands.add_parser("check", help="Check a curve against a refined numerical reference")
    test.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    run = commands.add_parser("moscap", help="Solve one 33-point curve and emit JSON")
    run.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    run.add_argument("--model", choices=["base128", "learned32", "learned24"], default="learned32")
    run.add_argument("--p0-cm3", type=float, default=1.0e17)
    run.add_argument("--eot-nm", type=float, default=1.8)
    run.add_argument("--enrichment", type=float, default=1.0)
    run.add_argument("--decay-debye", type=float, default=1.2)
    from .commands import dispatch, register

    device_actions = register(commands)
    args = vars(parser.parse_args(argv))
    action = args.pop("action")
    try:
        if action in device_actions:
            from .device import dumpable

            result = dispatch(action, args)
            if result is not None:
                print(json.dumps(result, indent=2, default=dumpable, allow_nan=False))
            if isinstance(result, dict) and (
                result.get("ok") is False
                or result.get("failures", 0) > 0
                or result.get("quarantined", 0) > 0
                or result.get("verified") is False
            ):
                return 2
            return 0
        if action == "rank":
            import os

            if args["backend"] == "cuda":
                os.environ["CUDA_VISIBLE_DEVICES"] = str(args["device"])
            from .distributed import worker

            worker(args["backend"])
            return 0
        if action == "mcp":
            from .mcp_server import build

            build().run()
            return 0
        if action == "cite":
            result = citation()
            if args["format"] != "json":
                from .references import reference_text

                print(reference_text(args["format"]))
                return 0
        elif action == "check":
            result = validate_example(**args)
        elif action == "capabilities":
            result = capabilities()
        else:
            result = solve_moscap(**args)
        print(json.dumps(result, allow_nan=False, indent=2))
    except (
        ArithmeticError,
        ValueError,
        ImportError,
        OSError,
        RuntimeError,
        AttributeError,
        KeyError,
        TypeError,
        IndexError,
    ) as exc:
        print(json.dumps({"ok": False, "action": action, "error": str(exc)}), file=sys.stderr)
        return 1
    return 0
