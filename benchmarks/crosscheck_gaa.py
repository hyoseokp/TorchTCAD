"""Compare independent DEVSIM extended or FP64 curves with this package.
Report wall times as run metadata. Different precision, variable choices and
stopping conditions make these unsuitable for isolated CUDA speedup claims.
"""

import json
from pathlib import Path
from time import perf_counter

import numpy as np

from torchtcad.device import Device
from torchtcad.solver import simulate


def check(f, backend):
    raw = json.loads(f.read_text())
    dev = Device.from_dict(raw["config"])
    ref = raw["rows"]
    bias = [dict(drain=float(v), gate=0.0) for v in np.linspace(0.025, 0.7, 28)]
    bias += [dict(gate=float(r["Vg"]), drain=0.7) for r in ref]
    start = perf_counter()
    r = simulate(dev, bias, backend=backend, strict=True, atol=1.0e-10, rtol=5.0e-11)
    elapsed = perf_counter() - start
    I = np.array([rec["Id_A"] for rec in ref])
    ours = r.current()[-len(ref) :]
    rel = np.abs(ours / I - 1.0)
    stats = dict(
        source=f.name,
        devsim_version=raw["solver"],
        devsim_precision="extended" if raw.get("extended", True) else "fp64",
        devsim_wall_s=raw["cpu_wall_s"],
        torchtcad_wall_s=elapsed,
        backend=backend,
        nodes=r.mesh.n,
        max_rel_I=float(rel.max()),
        rel_L2_I=float(np.linalg.norm(ours - I) / np.linalg.norm(I)),
        npoint=len(ref),
        on_A=float(I[-1]),
        off_A=float(I[0]),
        max_kcl_A=float(max(p["kcl_A"] for p in r.points)),
        devsim_max_kcl_A=float(max(abs(rec["Id_A"] + rec["Is_A"]) for rec in ref)),
    )
    for key, var in [("phi", "phi_V"), ("n", "n_cm3"), ("p", "p_cm3")]:
        v1 = np.array([s[key] for s in ref])
        v2 = np.array([v[var] for v in r.fields[-len(ref) :]])
        stats[key + "_relative_L2"] = float(np.linalg.norm(v1 - v2) / np.linalg.norm(v1))
        if key == "phi":
            stats["phi_max_abs_V"] = float(np.max(np.abs(v1 - v2)))
    rows = [
        dict(gate_V=pt["Vg"], independent_A=float(y), current_A=float(z), relative=float(d))
        for pt, y, z, d in zip(ref, I, ours, rel)
    ]
    print(stats, flush=True)
    return dict(summary=stats, rows=rows)


if __name__ == "__main__":
    folder = Path("validation/design")
    result = [check(f, "cuda") for f in sorted(folder.glob("devsim*.json"))]
    (folder / "crosscheck.json").write_text(json.dumps(result, indent=2))
