"""Reproduce the three-sheet sensitivity, timing and design experiment.

All measurements use new solves. Use one backend for each timing comparison.
The high-resolution verification and refinement stages are opt-in.
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from torchtcad import GAA3D, __version__
from torchtcad.device import dumpable
from torchtcad.gaa3d import refine_design, verify_design

STEPS = {"length_nm": 0.002, "width_nm": 0.002, "height_nm": 0.0005}
OUTPUTS = (("current", "drain"), ("charge", "gate"), ("current", "gate"), ("current", "body"))


def config(family, backend):
    if family == "bulk":
        return GAA3D(grid="coarse", leakage="both"), dict(backend=backend)
    case = GAA3D(grid="coarse", body="isolated")
    options = dict(backend=backend)
    if family != "isolated":
        options.update(learned=True, closure=family)
    return case, options


def differences(p, opts):
    """Compare residual adjoints to fully converged, cold, symmetric perturbations."""
    start = perf_counter()
    adj = p.gradients(outputs=OUTPUTS, **opts)
    seconds = perf_counter() - start
    rows, raw = [], {}
    start = perf_counter()
    for name, h in STEPS.items():
        data = []
        for sign in (-1, 1):
            case = replace(p, **{name: getattr(p, name) + sign * h})
            result = case.solve([0.0, 0.7], 0.7, **opts)
            if not result.ok or len(result.points) != 2:
                raise ArithmeticError("Rejected perturbation")
            raw.setdefault(name, []).append(result.points)
            data.append(
                np.array(
                    [
                        [r["I_A"]["drain"], r["Q_C"]["gate"], r["I_A"]["gate"], r["I_A"]["body"]]
                        for r in result.points
                    ]
                )
            )
        for point, fd in zip(adj["points"], (data[1] - data[0]) / (2 * h)):
            for target, difference in zip(point["sensitivities"], fd):
                slope = target["gradient"][name]
                error = abs(slope - difference)
                relative = error / max(abs(slope), abs(difference), 1e-60)
                rows.append(
                    dict(
                        parameter=name,
                        gate_V=point["V"]["gate"],
                        step=h,
                        kind=target["kind"],
                        terminal=target["terminal"],
                        adjoint=slope,
                        central=float(difference),
                        abs_error=float(error),
                        relative=float(relative),
                    )
                )
    return dict(
        adjoint=adj,
        controls=raw,
        comparisons=rows,
        seconds=seconds,
        central_seconds=perf_counter() - start,
        max_relative=max(v["relative"] for v in rows),
    )


def compare_runs(p, opts, repeat, goal, callback=None):
    """Alternate order, including setup, geometry and all accepted states in each search."""
    results = []
    for j in range(repeat):
        for warm in (False, True) if j % 2 == 0 else (True, False):
            tick = perf_counter()
            run = p.inverse_design(warm_start=warm, off_fraction=goal, **opts)
            elapsed = perf_counter() - tick
            if not run["success"] or not run["feasible"]:
                raise ArithmeticError("Search did not reach the requested budget")
            chosen = run["history"][run["selected"]]
            if results:
                first = results[0]["selected"]
                np.testing.assert_allclose(
                    [chosen["on_A"], chosen["off_A"]], [first["on_A"], first["off_A"]], rtol=1e-5
                )
                np.testing.assert_allclose(
                    list(chosen["geometry_nm"].values()),
                    list(first["geometry_nm"].values()),
                    atol=2e-5,
                    rtol=0,
                )
            row = dict(
                warm=warm,
                seconds=elapsed,
                evaluations=run["evaluations"],
                forward_linear_solves=sum(e["stats"]["linear_solves"] for e in run["history"]),
                adjoint_factorizations=sum(e["stats"]["adjoint_solves"] for e in run["history"]),
                fallback_count=sum(
                    int(e["stats"].get("geometry_fallback", False)) for e in run["history"]
                ),
                selected=chosen,
                optimality=run["optimality"],
            )
            results.append(row)
            if callback:
                callback(j, warm, run, row)
    cold, warm = [median(q["seconds"] for q in results if q["warm"] == k) for k in (False, True)]
    return dict(runs=results, cold_median_s=cold, warm_median_s=warm, cold_over_warm=cold / warm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--family", choices=["bulk", "isolated", "stackdg", "stackdg-anchored"], default="bulk"
    )
    parser.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--search-budget", type=float, default=0.7)
    parser.add_argument("--off-target", type=float, default=0.75)
    parser.add_argument(
        "--compare", type=int, default=0, help="Number of cold/warm pairs after a gradient check"
    )
    parser.add_argument("--gradcheck", action="store_true")
    parser.add_argument(
        "--reference-grid", choices=["intermediate", "control", "fine", "refined", "dense", "full"]
    )
    parser.add_argument(
        "--refine", action="store_true", help="Run direct adjoint optimization after verification"
    )
    parser.add_argument("--output", "-o", type=Path, required=True)
    a = parser.parse_args()
    if a.compare < 0 or (a.refine and not a.reference_grid):
        parser.error("Use a nonnegative count and specify a mesh for refinement")
    p, opts = config(a.family, a.backend)
    a.output.mkdir(parents=True, exist_ok=False)

    def save(name, obj):
        payload = json.dumps(obj, default=dumpable, allow_nan=False, indent=2)
        (a.output / (name + ".json")).write_text(payload + "\n", encoding="utf8")

    save("settings", dict(version=__version__, arguments=vars(a)))
    if a.gradcheck or a.compare:
        check = differences(p, opts)
        save("gradient", check)
        if check["max_relative"] > 1e-4:
            raise ArithmeticError("Check the measured derivative errors")
    if a.compare:

        def record(i, warm, run, row):
            save(f"trial-{i}-{'warm' if warm else 'cold'}", run)
            print(i, warm, row["seconds"], flush=True)

        save("timing", compare_runs(p, opts, a.compare, a.search_budget, record))
        r = json.loads((a.output / "trial-0-warm.json").read_text(encoding="utf8"))
    else:
        r = p.inverse_design(off_fraction=a.search_budget, **opts)
    save("search", r)
    if not r["success"]:
        raise ArithmeticError(r["message"])
    print("Selected geometry", r["history"][r["selected"]]["geometry_nm"], flush=True)
    if a.reference_grid:
        checked = verify_design(
            r, grid=a.reference_grid, backend=a.backend, off_fraction=a.off_target
        )
        save("verification", checked)
        print("Direct ratios", checked["ratio"], flush=True)
        if a.refine:
            finer = refine_design(
                r, grid=a.reference_grid, backend=a.backend, off_fraction=a.off_target
            )
            save("refined", finer)
            if not finer["success"]:
                raise ArithmeticError(finer["message"])
            print(
                "Refined geometry", finer["history"][finer["selected"]]["geometry_nm"], flush=True
            )
        elif not checked["feasible"]:
            raise ArithmeticError("The search geometry missed a finer-grid constraint")


if __name__ == "__main__":
    main()
