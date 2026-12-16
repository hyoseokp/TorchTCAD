"""Evaluate a fixed, bias-independent closure on a fresh set of devices.

DC labels at Vd=0.05 and 0.70 V trained this operator. Intermediate drain
biases and the complex 1 MHz device Jacobian were withheld. Each quantity
is compared with a direct 3311-node solve using the same physics.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from scipy.stats import qmc

from torchtcad import simulate
from torchtcad.dataset import atomic
from torchtcad.inverse import NAMES, structure
from torchtcad.results import metadata
from torchtcad.splg import MODELS, RANGES

DRAIN = [0.0, 0.05, 0.2, 0.35, 0.5, 0.7]
GATE = np.linspace(0.0, 0.7, 15)
GRID = dict(coarse=(0.68, False), learned=(0.68, True), fine=(1.55, False))
SEED = 262941


def case(x, vd, scale, learned, backend):
    d = structure(scale, **dict(zip(NAMES, map(float, x))))
    spec = [dict(drain=vd, gate=float(v)) for v in GATE]
    start = time.perf_counter()
    r = simulate(
        d,
        spec,
        frequencies=[1.0e6],
        backend=backend,
        strict=True,
        keep_fields=False,
        learned=learned,
        closure="sweep" if learned else "current",
        atol=2.0e-10,
        rtol=1.0e-10,
    )
    runtime = time.perf_counter() - start
    if not r.ok or len(r.ac) != len(GATE) or (vd > 0 and np.min(r.current()) <= 0):
        raise ArithmeticError("Invalid sweep")
    g = d.terminals.index("gate")
    dr = d.terminals.index("drain")

    def derivative(key, i, j):
        return [p[key][i][j] for p in r.ac]

    return dict(
        i=r.current().tolist(),
        q=r.charge().tolist(),
        gds=derivative("G_S", dr, dr),
        gm=derivative("G_S", dr, g),
        cgg=derivative("C_F", g, g),
        cgd=derivative("C_F", g, dr),
        max_kcl_A=max(v["kcl_A"] for v in r.points),
        max_ac_kcl_S=max(v["kcl_S"] for v in r.ac),
        nodes=r.mesh.n,
        seconds=runtime,
        gpu=r.stats.get("gpu"),
        sha256=d.id,
        weights_sha256=r.stats.get("closure", {}).get("weights_sha256"),
    )


def performance(items, tag):
    def value(k, label):
        return np.asarray([r[label][k] for r in items])

    result = {}
    for k in ("i", "q", "gds", "gm", "cgg", "cgd"):
        y0 = value(k, "fine")
        y = value(k, tag)
        norm = np.linalg.norm(y0)
        result[k + "_relL2"] = float(np.linalg.norm(y - y0) / norm) if norm > 1.0e-25 else None
    f = np.asarray([p["drain"] > 0 for p in items])
    if np.any(f):
        rel = abs(value("i", tag)[f] / value("i", "fine")[f] - 1.0)
        result.update(
            mean_abs_relative_I=float(rel.mean()),
            p95_abs_relative_I=float(np.quantile(rel, 0.95)),
            max_abs_relative_I=float(rel.max()),
            Ion_mare=float(rel[:, -1].mean()),
            Ioff_mare=float(rel[:, 0].mean()),
        )
    result.update(
        curves=len(items),
        bias_points=len(items) * len(GATE),
        nonzero_Vd_points=int(sum(f) * len(GATE)),
        max_kcl_A=float(value("max_kcl_A", tag).max()),
        max_ac_kcl_S=float(value("max_ac_kcl_S", tag).max()),
        median_speedup=float(np.median(value("seconds", "fine") / value("seconds", tag))),
    )
    return result


def run(path, backend):
    path.parent.mkdir(exist_ok=True, parents=True)
    design = qmc.Sobol(4, scramble=True, seed=SEED).random_base2(4)
    x = RANGES[:, 0] + (RANGES[:, 1] - RANGES[:, 0]) * design
    stamp = metadata()
    data = dict(
        sha256=MODELS["sweep"][2],
        metadata=stamp,
        seed=SEED,
        devices=len(x),
        Vd=DRAIN,
        Vg=GATE.tolist(),
        frequency_Hz=1.0e6,
        complete=False,
        records=[],
        protocol="Fresh Sobol set. Mean relative errors exclude Vd=0. Relative L2 uses all selected gate and drain points. Warm randomized times include DC, AC and terminal extraction but no field files.",
    )
    rng = np.random.default_rng(16629)
    for opt in GRID.values():
        case(x[0], 0.05, *opt, backend)
    for i, geom in enumerate(x):
        for vd in DRAIN:
            order = list(GRID.keys())
            rng.shuffle(order)
            row = dict(index=i, drain=vd, parameters=dict(zip(NAMES, map(float, geom))), order=order)
            for label in order:
                row[label] = case(geom, vd, *GRID[label], backend)
            data["records"].append(row)
            print(i, vd, row["fine"]["seconds"], row["learned"]["seconds"], flush=True)
        atomic(path, data)
    quality = {}
    for label in ("coarse", "learned"):
        groups = {
            "all": data["records"],
            "interior": [r for r in data["records"] if r["drain"] in (0.2, 0.35, 0.5)],
        }
        groups.update({str(v): [r for r in data["records"] if r["drain"] == v] for v in DRAIN})
        quality[label] = {k: performance(v, label) for k, v in groups.items()}
        print(label, quality[label]["all"], flush=True)
    data.update(quality=quality, complete=True)
    atomic(path, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=Path("validation/sweep_qualification.json"))
    p.add_argument("--backend", default="cuda")
    a = p.parse_args()
    run(a.output, a.backend)
