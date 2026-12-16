"""A second independent Sobol split reserved after freezing both models."""

import argparse
import json
from pathlib import Path

import numpy as np
from gaa_corpus import INITIAL, params, samples
from gaa_dense import GRID, run_one, summarize
from scipy.stats import qmc

from torchtcad.dataset import atomic
from torchtcad.results import metadata
from torchtcad.splg import BALANCED_SHA256, RANGES, SHA256

MODES = {
    "baseline": (0.68, False, "current", "tangent"),
    "current": (0.68, True, "current", "tangent"),
    "balanced": (0.68, True, "balanced", "tangent"),
    "extrapolate": (0.68, True, "balanced", "extrapolate"),
    "training_grid": (1.55, False, "current", "tangent"),
    "refined": (2.25, False, "current", "tangent"),
}


def run(folder, backend="cuda"):
    root = Path(folder)
    params0 = json.loads((root / "settings.json").read_text(encoding="utf8"))
    n = params0["heldout_count"]
    shapes = qmc.Sobol(4, seed=params0["heldout_seed"], scramble=True).random_base2(int(np.log2(n)))
    shapes = RANGES[:, 0] + shapes * (RANGES[:, 1] - RANGES[:, 0])
    old = np.array([x for _, _, x in samples()])
    if len(shapes) != n or np.any(np.all(old[None, :, :] == shapes[:, None, :], axis=2)):
        raise ValueError("Training, validation and previous test samples must be disjoint")
    dst = root / "test32"
    dst.mkdir(exist_ok=True, parents=True)
    archive = []
    warm = False
    rng = np.random.default_rng(115773)
    for i, x in enumerate(shapes):
        file = dst / f"{backend}_{i:03d}.json"
        order = list(MODES)
        rng.shuffle(order)
        if file.is_file():
            record = json.loads(file.read_text())
            if (
                record["design"] != params(x)
                or record["cases"]["balanced"]["weights"] != BALANCED_SHA256
            ):
                raise ValueError("Invalid archived benchmark")
        else:
            if not warm:
                for res, learned, name, pred in MODES.values():
                    run_one(INITIAL, res, learned, backend, name, pred)
                warm = True
            record = dict(
                design=params(x),
                index=i,
                Vg_V=GRID.tolist(),
                Vd_V=0.7,
                order=order,
                provenance=metadata(),
                cases={},
            )
            for key in order:
                res, learned, name, pred = MODES[key]
                record["cases"][key] = run_one(x, res, learned, backend, name, pred)
            a = record["cases"]
            np.testing.assert_allclose(
                a["balanced"]["id_A"], a["extrapolate"]["id_A"], rtol=2e-6, atol=1.0e-19
            )
            if a["balanced"]["weights"] != BALANCED_SHA256 or a["current"]["weights"] != SHA256:
                raise ValueError("Inconsistent model revisions")
            print(i, {k: round(v["time_s"], 4) for k, v in record["cases"].items()}, flush=True)
            atomic(file, record)
        archive.append(record)
    report = dict(
        devices=n,
        points=n * len(GRID),
        settings=params0,
        sha256=BALANCED_SHA256,
        reference="8235-node classical DD at 0.7 V drain. New scrambled Sobol seed after the two operators were fixed.",
        report={k: summarize(archive, k) for k in MODES},
    )
    atomic(dst / f"report_{backend}.json", report)
    print(json.dumps(report["report"]["balanced"]), flush=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", nargs="?", default="validation/balanced")
    p.add_argument("--backend", choices=["cpu", "cuda"], default="cuda")
    args = p.parse_args()
    run(args.folder, args.backend)
