"""Independent 50 mV labels for a single, bias-invariant operator."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import qmc

from torchtcad import simulate
from torchtcad.dataset import atomic
from torchtcad.inverse import NAMES, structure
from torchtcad.results import metadata
from torchtcad.splg import RANGES


def run(file, backend="cuda"):
    gates = [0.0, 0.14, 0.28, 0.35, 0.42, 0.56, 0.7]
    hold = dict(provenance=metadata(), Vg_V=gates, Vd_V=0.05, cases={}, complete=False)
    if file.exists():
        hold = json.loads(file.read_text(encoding="utf8"))
        if hold["provenance"]["source_sha256"] != metadata()["source_sha256"]:
            raise ValueError("Choose a new directory for changed source")
    file.parent.mkdir(exist_ok=True, parents=True)
    for split, pow2, seed in [("train", 7, 912651), ("validation", 5, 762365)]:
        for i, s in enumerate(qmc.Sobol(4, scramble=True, seed=seed).random_base2(pow2)):
            key = f"{split}_{i:03d}"
            if key in hold["cases"]:
                continue
            x = RANGES[:, 0] + s * (RANGES[:, 1] - RANGES[:, 0])
            design = dict(zip(NAMES, map(float, x)))
            dev = structure(1.55, **design)
            t = time.perf_counter()
            r = simulate(
                dev,
                [{"drain": 0.05, "gate": v} for v in gates],
                backend=backend,
                strict=True,
                keep_fields=False,
                atol=2.0e-10,
                rtol=1.0e-10,
            )
            duration = time.perf_counter() - t
            if not r.ok or np.any(r.current() <= 0):
                raise ArithmeticError("Invalid reference")
            row = dict(
                design=design,
                id_A=r.current().tolist(),
                qg_C=r.charge().tolist(),
                kcl_A=max(q["kcl_A"] for q in r.points),
                nodes=r.mesh.n,
                time_s=duration,
                GPU=r.stats.get("gpu"),
                device_sha256=dev.id,
            )
            hold["cases"][key] = row
            if i % 4 == 3:
                atomic(file, hold)
            print(key, duration, row["kcl_A"], flush=True)
    hold["complete"] = len(hold["cases"]) == 160
    atomic(file, hold)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--backend", default="cuda")
    p.add_argument("--output", type=Path, default=Path("validation/sweep_corpus.json"))
    a = p.parse_args()
    run(a.output, a.backend)
