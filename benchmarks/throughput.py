"""Matched drift-diffusion benchmark. All runs include the same 29 saved bias points."""

import json
import os
import platform
import random
import time
from importlib import metadata as im
from pathlib import Path

import numpy as np

from torchtcad.inverse import INITIAL, NAMES, structure
from torchtcad.solver import simulate


def run():
    fn = Path("validation/throughput.json")
    randomizer = random.Random(630020)
    tags = [("superlu", "cpu"), ("pardiso", "cpu"), ("cudss", "cuda")]
    bias = [dict(drain=0.7, gate=float(v)) for v in np.linspace(0.0, 0.7, 29)]

    def call(d, linear, backend):
        start = time.perf_counter()
        r = simulate(d, bias, backend=backend, linear=linear, keep_fields=False, strict=True)
        wall = time.perf_counter() - start
        return r, dict(
            wall_s=wall,
            backend=backend,
            linear=linear,
            steps=r.stats["linear_solves"],
            rejected=r.stats["rejected_steps"],
            kcl_A=max(u["kcl_A"] for u in r.points),
            memory_base_buffers=r.stats.get("mesh_buffer_bytes"),
        )

    record = dict(
        cpu=platform.processor(),
        machine=platform.machine(),
        system=platform.system(),
        python=platform.python_version(),
        threads={
            k: os.getenv(k)
            for k in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS")
        },
        packages={
            k: im.version(k) for k in ("numpy", "scipy", "numba", "pypardiso", "nvidia-cudss-cu12")
        },
        sizes=[],
    )
    for res in [0.68, 1.0, 1.4, 1.8]:
        d = structure(res, **dict(zip(NAMES, INITIAL)))
        record["gpu"] = call(d, "cudss", "cuda")[0].stats["gpu"]
        ref = call(d, "superlu", "cpu")[0]
        call(d, "pardiso", "cpu")
        item = dict(
            resolution=res,
            nodes=ref.mesh.n,
            device=d.id,
            bias=bias,
            reference=ref.current().tolist(),
            runs=[],
        )
        for repeat in range(3):
            randomizer.shuffle(tags)
            for lin, be in tags:
                r, stats = call(d, lin, be)
                stats["repeat"] = repeat
                stats["max_rel_I"] = float(np.max(np.abs(r.current() / ref.current() - 1.0)))
                stats["max_abs_Q_C"] = float(np.max(np.abs(r.charge() - ref.charge())))
                print(res, lin, repeat, round(stats["wall_s"], 4), stats["max_rel_I"], flush=True)
                if stats["max_rel_I"] > 1.0e-5:
                    raise RuntimeError("DC parity failed")
                item["runs"].append(stats)
        med = {
            lin: float(np.median([v["wall_s"] for v in item["runs"] if v["linear"] == lin]))
            for lin, be in tags
        }
        item["medians_s"] = med
        item["speedup"] = min(med["superlu"], med["pardiso"]) / med["cudss"]
        print("median", res, med, item["speedup"], flush=True)
        record["sizes"].append(item)
        fn.write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    run()
