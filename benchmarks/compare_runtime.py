"""Matched FP64 GAA decks with independent DEVSIM and TorchTCAD implementations.

The source and drain bias schedule includes all 28 ramp points plus 29 gate
points. The full cost includes mesh, equilibrium and extracting 29 sets of
potential and carrier fields. A second comparison keeps the TorchTCAD
wrapper and changes its backend. Times exclude imports, compilation, file
serialization and the Python code that computes agreement.
"""

import argparse
import os
import platform
import random
import sys
import time
from pathlib import Path
from statistics import median

import numpy as np
from devsim_gaa import ds
from devsim_gaa import run as independent

from torchtcad import simulate
from torchtcad.dataset import atomic
from torchtcad.inverse import INITIAL, NAMES, structure
from torchtcad.results import metadata

GATES = np.linspace(0.0, 0.7, 29)
RAMP = np.linspace(0.025, 0.7, 28)
SCHEDULE = [dict(gate=0.0, drain=float(v)) for v in RAMP] + [
    dict(gate=float(g), drain=0.7) for g in GATES
]


def run(dev, case):
    config = dev.to_dict()
    if case == "DEVSIM":
        ds.reset_devsim()
        t = time.perf_counter()
        data = independent(config)
        wall = time.perf_counter() - t
        assert data["extended"] is False
        rows = data["rows"]
        return dict(
            time_s=wall,
            dd_only_s=data["cpu_wall_s"],
            newton=data["newton"],
            backend="cpu",
            id_A=[v["Id_A"] for v in rows],
            kcl_A=max(abs(v["Id_A"] + v["Is_A"]) for v in rows),
            fields=np.asarray([[v[k] for v in rows] for k in ("phi", "n", "p")]),
        )
    backend = "cuda" if case == "cuDSS" else "cpu"
    t = time.perf_counter()
    result = simulate(
        config,
        SCHEDULE,
        backend=backend,
        linear=case.lower(),
        strict=True,
        atol=1.0e-10,
        rtol=5.0e-11,
        keep_fields=True,
    )
    rows = [
        dict(
            Id_A=float(r["I_A"]["drain"]),
            Is_A=float(r["I_A"]["source"]),
            phi=f["phi_V"].tolist(),
            n=f["n_cm3"].tolist(),
            p=f["p_cm3"].tolist(),
        )
        for r, f in zip(result.points[-29:], result.fields[-29:])
    ]
    wall = time.perf_counter() - t
    return dict(
        time_s=wall,
        newton=sum(s["iterations"] for s in result.steps if s.get("converged")),
        internal_steps=result.stats["internal_steps"],
        rejected=result.stats["rejected_steps"],
        linear_solves=result.stats["linear_solves"],
        backend=backend,
        gpu=result.stats.get("gpu"),
        id_A=[r["Id_A"] for r in rows],
        kcl_A=max(abs(v["Id_A"] + v["Is_A"]) for v in rows),
        fields=np.asarray([[v[k] for v in rows] for k in ("phi", "n", "p")]),
    )


def check(run, ref):
    i = np.asarray(run["id_A"])
    base = np.asarray(ref["id_A"])
    out = dict(
        max_relative_I=float(max(abs(i / base - 1.0))),
        relative_L2_I=float(np.linalg.norm(i - base) / np.linalg.norm(base)),
    )
    for key, value, target in zip(("phi", "n", "p"), run["fields"], ref["fields"]):
        out[key + "_relative_L2"] = float(np.linalg.norm(value - target) / np.linalg.norm(target))
    out["max_abs_phi_V"] = float(np.max(abs(run["fields"][0] - ref["fields"][0])))
    if out["max_relative_I"] > 1.0e-5 or out["max_abs_phi_V"] > 1.0e-7:
        raise ValueError("Non-equivalent numerical solutions")
    return out


def measure(path, scales, repeats=3):
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if "--fp64" not in sys.argv:
        sys.argv.append("--fp64")
    record = dict(
        metadata=metadata(),
        cpu=platform.processor(),
        devsim=ds.get_parameter(name="info"),
        methodology="Warm FP64, 28 explicit drain steps followed by 29 gate values. DEVSIM tetrahedra and TorchTCAD control volumes. Same voltages, doping, EOT, SRH, field saturation and 3D node coordinates. Different unknowns, convergence rules and Newton implementation.",
        threads={
            k: os.environ.get(k)
            for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS")
        },
        gate_V=GATES.tolist(),
        drain_ramp_V=RAMP.tolist(),
        repeats=repeats,
        runs=[],
    )
    randomizer = random.Random(4553)
    for scale in scales:
        dev = structure(scale, **dict(zip(NAMES, INITIAL)))
        n = dev.mesh().n
        backends = ["DEVSIM", "superlu", "pardiso", "cuDSS"]
        fixture = dict(device_id=dev.id, scale=scale, nodes=n, trials=[])
        # Warm every separate solver. Do not mix first-call costs with throughput.
        ref = run(dev, "DEVSIM")
        for tag in backends[1:]:
            check(run(dev, tag), ref)
        print("warm", n, "reference", ref["time_s"], flush=True)
        for j in range(repeats):
            order = list(backends)
            randomizer.shuffle(order)
            for tag in order:
                out = run(dev, tag)
                out.update(**check(out, ref))
                del out["fields"]
                out.update(case=tag, repeat=j)
                fixture["trials"].append(out)
                print("bench", n, j, tag, out["time_s"], out["max_relative_I"], flush=True)
        med = {
            key: median(x["time_s"] for x in fixture["trials"] if x["case"] == key) for key in backends
        }
        fixture.update(
            medians_s=med,
            ratio_independent=med["DEVSIM"] / med["cuDSS"],
            ratio_backend=min(med["superlu"], med["pardiso"]) / med["cuDSS"],
        )
        record["runs"].append(fixture)
        atomic(path.with_suffix(".partial"), record)
        print("summary", n, med, fixture["ratio_independent"], flush=True)
    atomic(path, record)
    path.with_suffix(".partial").unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("validation/devsim_runtime.json"))
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--scales", nargs="+", type=float, default=[0.68, 1.0])
    args = parser.parse_args()
    measure(args.out, args.scales, args.repeat)
