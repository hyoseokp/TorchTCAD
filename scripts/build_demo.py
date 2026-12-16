"""Build distributable interactive examples from accepted numerical solutions."""

import json
from pathlib import Path

import numpy as np

from torchtcad.device import canonical
from torchtcad.fields import magnitudes, vectors
from torchtcad.results import load, metrics
from torchtcad.solver import simulate
from torchtcad.studio import display, fields
from torchtcad.templates import example

root = Path("src/torchtcad/data")
if __name__ == "__main__":
    d = example("gaa")
    cfg = {
        "device": {"template": "gaa", "parameters": {}},
        "frequencies_Hz": [1.0e6],
        "options": {"backend": "cuda"},
    }
    r = simulate(d, backend="cuda", strict=True, frequencies=cfg["frequencies_Hz"])
    view = display(r, cfg)
    view["demo_fields"] = [
        {
            k: np.asarray(v, dtype="f4").astype(float).tolist()
            for k, v in {**fields(s), **magnitudes(vectors(r.mesh, s))}.items()
        }
        for s in r.fields
    ]
    view["source"] = (
        "Archived 3D n-GAA calculation. CUDA FP64. Visual fields are stored at display precision."
    )
    (root / "gaa.json").write_text(canonical(view), encoding="utf8")
    print("demo", r.ok, r.current()[[0, -1]])
    folder = Path("validation/design")
    opt = json.loads((folder / "optimization.json").read_text())
    items = {}
    for label, key in [("initial", "reference"), ("optimized", "optimized")]:
        solution = load(folder / f"dd2.25/{key}_0.7")
        items[label] = dict(
            parameters=solution.device.metadata["parameters"],
            metrics=metrics(solution),
            points=solution.points,
            nodes=solution.mesh.n,
        )
    a = items["initial"]["metrics"]
    b = items["optimized"]["metrics"]
    report = dict(
        **items,
        leakage_ratio=b["Ioff_A"] / a["Ioff_A"],
        drive_gain=b["Ion_A"] / a["Ion_A"] - 1,
        leakage_limit=0.75,
        verified=b["Ioff_A"] / a["Ioff_A"] <= 0.75 and b["Ion_A"] > a["Ion_A"],
        learned=False,
        coarse_resolution=0.68,
        optimizer_converged=opt["success"],
        iterations=opt["iterations"],
        history=opt["history"],
        verification_resolution=2.25,
        refinement=json.loads((folder / "refinement.json").read_text()),
    )
    (root / "design.json").write_text(canonical(report), encoding="utf8")
    print("design", report["drive_gain"], report["leakage_ratio"])
