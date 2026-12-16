"""Reproduce the constrained GAA optimisation and terminal adjoint tests."""

import json
import sys
from pathlib import Path

import numpy as np

from torchtcad.inverse import INITIAL, evaluate, optimize

if __name__ == "__main__":
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "validation/design")
    backend = sys.argv[2] if len(sys.argv) > 2 else "cuda"
    res = float(sys.argv[3]) if len(sys.argv) > 3 else 0.68
    folder.mkdir(exist_ok=True, parents=True)

    def show(i):
        print(
            i["number"],
            np.round(i["design"], 6),
            i["on_A"] * 1e6,
            i["off_A"] * 1e12,
            "elapsed",
            i["seconds"],
            flush=True,
        )

    opt = optimize(resolution=res, backend=backend, callback=show)
    (folder / "optimization.json").write_text(json.dumps(opt, indent=2))
    print("status", opt["optimizer_message"], flush=True)
    if opt["chosen"] is None:
        raise RuntimeError("No feasible design")
    path = []
    for n in [res, 1.0, 1.4, 1.8, 2.25]:
        for label, x in [("reference", INITIAL), ("optimized", opt["chosen"]["design"])]:
            r = evaluate(x, n, backend)
            print(n, label, r["nodes"], r["on_A"] * 1e6, r["off_A"] * 1e12, r["seconds"], flush=True)
            path.append(dict(label=label, **r))
            (folder / "refinement.json").write_text(json.dumps(path, indent=2))
