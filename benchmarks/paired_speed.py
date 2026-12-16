"""Direct end-to-end matched DC experiment. No products of speed ratios.

One pinned CPU solver, direct CUDA on the same mesh, cheaper direct levels
and learned corrections on CUDA run in shuffled order on the same host.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
from scipy.stats import qmc

from torchtcad import simulate
from torchtcad.dataset import atomic
from torchtcad.inverse import INITIAL, NAMES, structure
from torchtcad.results import core_hash, metadata
from torchtcad.splg import RANGES

SEED = 497255
GATE = np.linspace(0.0, 0.7, 29)
CONFIGS = {
    "cpu_fine": (1.55, "cpu", "pardiso", False, "tangent"),
    "cuda_fine": (1.55, "cuda", "cudss", False, "tangent"),
    "cuda_medium": (1.0, "cuda", "cudss", False, "tangent"),
    "cuda_coarse": (0.68, "cuda", "cudss", False, "tangent"),
    "cuda_balanced": (0.68, "cuda", "cudss", True, "tangent"),
    "cuda_balanced_predictor": (0.68, "cuda", "cudss", True, "extrapolate"),
}


def one(x, tag):
    scale, backend, solver, learned, pred = CONFIGS[tag]
    start = time.perf_counter()
    d = structure(scale, **dict(zip(NAMES, map(float, x))))
    curve = simulate(
        d,
        [{"gate": float(g), "drain": 0.7} for g in GATE],
        backend=backend,
        linear=solver,
        learned=learned,
        closure="balanced" if learned else "current",
        predictor=pred,
        keep_fields=False,
        strict=True,
        atol=2.0e-10,
        rtol=1.0e-10,
    )
    i, q = curve.current(), curve.charge()
    duration = time.perf_counter() - start
    if not curve.ok or len(i) != len(GATE) or np.any(i <= 0):
        raise ValueError("Unaccepted result")
    return dict(
        seconds=duration,
        id_A=i.tolist(),
        qg_C=q.tolist(),
        nodes=curve.mesh.n,
        deck=d.id,
        max_kcl_A=max(v["kcl_A"] for v in curve.points),
        max_gauss_C=max(v["gauss_C"] for v in curve.points),
        linear_solves=curve.stats["linear_solves"],
        balance_retries=curve.stats.get("balance_retries", 0),
        gpu=curve.stats.get("gpu"),
        weight=curve.stats.get("closure", {}).get("weights_sha256"),
    )


def summarize(archive):
    rows = archive["rows"]
    med = {}

    def durations(tag):
        return np.array([[run["cases"][tag]["seconds"] for run in row["trials"]] for row in rows])

    tf = durations("cpu_fine")
    tg = durations("cuda_fine")
    n = len(rows)
    config = list(CONFIGS)
    for name in config:
        times = durations(name)
        mean_time = times.mean()
        reference = np.stack([[t["cases"]["cpu_fine"]["id_A"] for t in row["trials"]] for row in rows])
        referenceQ = np.stack([[t["cases"]["cpu_fine"]["qg_C"] for t in row["trials"]] for row in rows])
        pred = np.stack([[t["cases"][name]["id_A"] for t in row["trials"]] for row in rows])
        predQ = np.stack([[t["cases"][name]["qg_C"] for t in row["trials"]] for row in rows])
        ratios = np.median(tf, axis=1) / np.median(times, axis=1)
        ratios2 = np.median(tg, axis=1) / np.median(times, axis=1)
        err = abs(pred / reference - 1.0)
        nameq = float(np.linalg.norm(predQ - referenceQ) / np.linalg.norm(referenceQ))
        med[name] = dict(
            devices=n,
            repeats=archive["repeats"],
            points=n * len(GATE),
            median_s=float(np.median(np.median(times, axis=1))),
            wall_total_s=float(times.sum()),
            median_paired_CPU=float(np.median(ratios)),
            median_paired_CUDA=float(np.median(ratios2)),
            range_CPU=[float(min(ratios)), float(max(ratios))],
            total_ratio_CPU=float(tf.sum() / times.sum()),
            total_ratio_CUDA=float(tg.sum() / times.sum()),
            current_mean=float(err.mean()),
            current_max=float(err.max()),
            current_p95=float(np.quantile(err, 0.95)),
            charge_l2=nameq,
            max_KCL_A=max(t["cases"][name]["max_kcl_A"] for row in rows for t in row["trials"]),
        )
        if name == "cuda_fine" and np.max(err) > 2.0e-6:
            raise ArithmeticError("Direct CPU and CUDA disagree")
        if not np.isfinite(mean_time):
            raise ArithmeticError("Invalid timing")
    return med


def run(out, repeats=3, n=8):
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(exist_ok=True, parents=True)
    partial = out.with_suffix(".partial")
    design = qmc.Sobol(4, scramble=True, seed=SEED).random_base2(5)[:n]
    x = RANGES[:, 0] + design * (RANGES[:, 1] - RANGES[:, 0])
    if not 1 <= n <= 32 or repeats < 1:
        raise ValueError("Invalid sample count or repeats")
    archive = dict(
        schema="torchtcad.paired/1",
        metadata=metadata(),
        cpu=platform.processor(),
        gate_V=GATE.tolist(),
        repeats=repeats,
        devices=n,
        seed=SEED,
        configs=CONFIGS,
        threads={
            k: os.getenv(k)
            for k in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "OPENBLAS_NUM_THREADS"]
        },
        scope="3,311-node direct PARDISO baseline. Every call includes deck construction, meshing, continuation, nonlinear solves and terminal readback. Imports, warm-up, compilation, writing files and training are outside the timer.",
        rows=[],
    )
    if partial.exists():
        archive = json.loads(partial.read_bytes())
        if (
            archive["metadata"]["source_sha256"] != core_hash()
            or archive["devices"] != n
            or archive["repeats"] != repeats
        ):
            raise ValueError("Changed benchmark configuration")
    for key in CONFIGS:
        one(INITIAL, key)
    rng = np.random.default_rng(43359)
    for i, z in enumerate(x):
        trials = []
        for j in range(repeats):
            order = list(CONFIGS)
            rng.shuffle(order)
            if i < len(archive["rows"]):
                continue
            results = {k: one(z, k) for k in order}
            if results["cpu_fine"]["deck"] != results["cuda_fine"]["deck"]:
                raise AssertionError("Device mismatch")
            trials.append(dict(repeat=j, order=order, cases=results))
            print(i, j, {k: round(results[k]["seconds"], 4) for k in results}, flush=True)
        if trials:
            archive["rows"].append(dict(index=i, design=dict(zip(NAMES, map(float, z))), trials=trials))
            atomic(partial, archive)
    archive["summary"] = summarize(archive)
    atomic(out, archive)
    partial.unlink(missing_ok=True)
    print(archive["summary"]["cuda_balanced_predictor"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=8)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--out", type=Path, default=Path("validation/paired_speed.json"))
    a = p.parse_args()
    run(a.out, a.repeat, a.count)
