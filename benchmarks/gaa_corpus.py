"""Generate the reproducible 3D GAA refinement corpus, or a single shard."""

import json
import os
import time
from pathlib import Path

import numpy as np
from scipy.stats import qmc

from torchtcad.inverse import INITIAL, NAMES, structure
from torchtcad.solver import Simulation

RANGES = np.array([[14.0, 24.0], [4.8, 7.5], [-1.5, 1.5], [-0.17, 0.02]])
VGS = np.array([0.0, 0.14, 0.28, 0.35, 0.42, 0.56, 0.7])


def samples():
    # Each split is scrambled independently. Test inputs are withheld from the fit.
    for label, m, seed in [("train", 7, 912651), ("validation", 5, 762365), ("test", 6, 121667)]:
        for j, v in enumerate(qmc.Sobol(4, scramble=True, seed=seed).random_base2(m)):
            yield label, j, RANGES[:, 0] + (RANGES[:, 1] - RANGES[:, 0]) * v
    for j, a in enumerate(
        [
            INITIAL,
            np.array([24.0, 4.8, -0.847667, -0.086586]),
            np.array([14.0, 7.5, 1.5, -0.17]),
            np.array([24.0, 4.8, -1.5, 0.02]),
        ]
    ):
        yield "challenge", j, a


def params(v):
    return dict(zip(NAMES, map(float, v)))


def device(v, res):
    return structure(resolution=res, **params(v))


def simulate_one(v, res, backend, vg=VGS):
    st = time.perf_counter()
    dev = device(v, res)
    with Simulation(
        dev, backend=backend, keep_fields=False, strict=True, atol=2e-10, rtol=1.0e-10
    ) as s:
        curve = s.run([dict(gate=float(g), drain=0.7) for g in vg])
        if not curve.ok or np.min(curve.current()) <= 0:
            raise ArithmeticError("Invalid TCAD sweep")
        return dict(
            time_s=time.perf_counter() - st,
            nodes=s.mesh.n,
            id_A=curve.current().tolist(),
            qg_C=curve.charge().tolist(),
            kcl_A=max(r["kcl_A"] for r in curve.points),
            gauss_C=max(r["gauss_C"] for r in curve.points),
            steps=curve.stats["linear_solves"],
            gpu=curve.stats.get("gpu", "cpu"),
            deck_id=dev.id,
        )


def run(path, res, backend, shard=0, count=1, splits=None):
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    for i, (tag, j, x) in enumerate(samples()):
        if i % count != shard or (splits and tag not in splits):
            continue
        stem = p / (tag + "_" + str(j).zfill(3))
        target = stem.with_suffix(".json")
        metadata = dict(
            split=tag,
            index=j,
            design=params(x),
            Vg=VGS.tolist(),
            Vd=0.7,
            resolution=res,
            backend=backend,
        )
        if target.is_file():
            data = json.loads(target.read_text())
            if data.get("ok") and all(data.get(k) == val for k, val in metadata.items()):
                continue
        tmp = target.with_suffix(".tmp")
        try:
            result = simulate_one(x, res, backend)
            metadata.update(ok=True, **result)
            print(tag, j, result["nodes"], round(result["time_s"], 3), flush=True)
        except Exception as e:
            print(tag, j, repr(e), flush=True)
            metadata.update(ok=False, error=type(e).__name__, diagnostic=str(e))
        tmp.write_text(json.dumps(metadata, indent=2, allow_nan=False))
        os.replace(tmp, target)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("path")
    p.add_argument("--resolution", default=1.55, type=float)
    p.add_argument("--backend", default="cuda")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--splits", nargs="+")
    a = p.parse_args()
    run(a.path, a.resolution, a.backend, a.shard, a.count, a.splits)
