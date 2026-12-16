"""Compare complete transfer and output sweeps at the selected and reference shapes."""

import json
import sys
from pathlib import Path

import numpy as np

from torchtcad.inverse import INITIAL, NAMES, structure
from torchtcad.metrics import dibl, metrics
from torchtcad.results import load, save
from torchtcad.solver import simulate


def run(folder, backend="cuda", resolution=1.4, quantum=False, learned=False, steps=29):
    dst = Path(folder)
    opt = json.loads((dst / "optimization.json").read_text())
    out = dst / ("dg" if quantum else "learned" if learned else f"dd{resolution}")
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for key, vec in [("reference", INITIAL), ("optimized", opt["chosen"]["design"])]:
        dev = structure(resolution, **dict(zip(NAMES, vec)))
        if quantum:
            dev.model["quantum"] = dict(method="dg", penetration_nm=0.45)
        results = {}
        for drain in [0.7] if learned else [0.7, 0.05]:
            path = out / f"{key}_{drain}"
            if path.exists():
                r = load(path)
                assert r.device.id == dev.id and len(r.points) == steps
            else:
                bias = [dict(gate=float(v), drain=drain) for v in np.linspace(0, 0.7, steps)]
                r = simulate(
                    dev, bias, backend=backend, learned=learned, strict=True, atol=2.0e-10, rtol=1.0e-10
                )
                save(r, path)
                check = load(path)
                np.testing.assert_array_equal(r.current(), check.current())
            results[drain] = r
            print(key, drain, metrics(r), flush=True)
        m = metrics(results[0.7])
        if not learned:
            m["dibl_mV_V"] = dibl(results[0.05], results[0.7])
        summary[key] = dict(
            metrics=m,
            model=dev.model,
            params=dev.metadata["parameters"],
            mesh=r.mesh.info(),
            stats=r.stats,
        )
        (out / "comparison.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    kind = sys.argv[1]
    run(
        "validation/design",
        sys.argv[2] if len(sys.argv) > 2 else "cuda",
        float(sys.argv[3]) if len(sys.argv) > 3 else 1.0,
        kind == "dg",
        kind == "learned",
    )
