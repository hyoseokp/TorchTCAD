"""Repeat selected inverse-design endpoints at three finer resolution levels."""

import argparse
from pathlib import Path

from torchtcad.dataset import atomic
from torchtcad.inverse import INITIAL, evaluate, optimize
from torchtcad.results import metadata

# Fixed before this grid study. Full search records are in the evidence archive.
SELECTED = {
    "reference": INITIAL.tolist(),
    "classical": [24.0, 4.8, -0.847666665265819, -0.0865857309323914],
    "learned": [24.0, 4.8, -1.05743027005584, -0.0868751280806114],
    "dimensions": [24.0, 4.8, -1.24822988648732, -0.08],
    "delay": [18.5436475551804, 4.8, -0.268740294138793, -0.0732887841573183],
}


def run(path, backend):
    params = dict(SELECTED)
    # Tighten both optimization margins explicitly, because the first delay
    # design is within 0.1 percentage point of its engineering limits.
    opt = optimize(
        0.68, backend, 0.70, 24, learned=True, closure="balanced", objective="delay", minimum_drive=1.01
    )
    if opt["chosen"]:
        params["margin"] = opt["chosen"]["design"]
    report = dict(
        provenance=metadata(),
        grids=[],
        margin_search=opt,
        criterion="Reference and each candidate share 40 nm extent, 90 nm² Si area and 1 nm EOT. At Vd=0.7 V compare Vg=0 and 0.7 V. The delay check uses Ion >= nominal, Ioff <= 73% of nominal, and lower delta Qg / Ion. This is a static proxy.",
    )
    path.parent.mkdir(exist_ok=True, parents=True)
    for scale in (2.25, 3.25, 4.0):
        data = {}
        for label, x in params.items():
            rec = evaluate(x, scale, backend)
            base = data["reference"] if data else rec
            rec.update(
                drive_ratio=rec["on_A"] / base["on_A"],
                leakage_ratio=rec["off_A"] / base["off_A"],
                charge_ratio=rec["swing_C"] / base["swing_C"],
                delay_ratio=rec["delay_proxy_s"] / base["delay_proxy_s"],
            )
            rec["passes_delay_constraints"] = bool(
                rec["leakage_ratio"] <= 0.73 and rec["drive_ratio"] >= 1 and rec["delay_ratio"] < 1.0
            )
            data[label] = rec
            print(
                scale,
                label,
                rec["nodes"],
                rec["drive_ratio"],
                rec["leakage_ratio"],
                rec["delay_ratio"],
                flush=True,
            )
        report["grids"].append(dict(scale=scale, results=data))
        atomic(path, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--backend", default="cuda")
    p.add_argument("--output", type=Path, default=Path("validation/refined_designs.json"))
    a = p.parse_args()
    run(a.output, a.backend)
