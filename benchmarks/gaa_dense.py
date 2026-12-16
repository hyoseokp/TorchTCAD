"""Frozen-model stress test. Full 29-point gate sweeps on finer, withheld devices.

After the weights are frozen we vary both grid density and gate voltages.
All accuracy and timing comparisons use matched devices on one backend.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from gaa_corpus import INITIAL, VGS, device, params, samples

from torchtcad import simulate
from torchtcad.dataset import atomic
from torchtcad.metrics import metrics
from torchtcad.results import metadata
from torchtcad.splg import SHA256

GRID = np.linspace(0.0, 0.7, 29)
CASES = dict(
    baseline=(0.68, False),
    learned=(0.68, True),
    medium=(1.0, False),
    training_grid=(1.55, False),
    refined=(2.25, False),
)


def run_one(x, resolution, learned, backend, closure="current", predictor="tangent"):
    start = time.perf_counter()
    dev = device(x, resolution)
    curve = simulate(
        dev,
        [dict(gate=v, drain=0.7) for v in GRID],
        backend=backend,
        learned=learned,
        keep_fields=False,
        strict=True,
        closure=closure,
        predictor=predictor,
        atol=2.0e-10,
        rtol=1.0e-10,
    )
    duration = time.perf_counter() - start
    ids = curve.current()
    if not curve.ok or ids.shape != GRID.shape or not (ids > 0).all():
        raise ValueError("Invalid sweep")
    return dict(
        time_s=duration,
        nodes=curve.mesh.n,
        metrics=metrics(curve),
        id_A=ids.tolist(),
        qg_C=curve.charge().tolist(),
        solves=int(curve.stats["linear_solves"]),
        kcl_A=max(a["kcl_A"] for a in curve.points),
        gauss_C=max(a["gauss_C"] for a in curve.points),
        balance_retries=curve.stats.get("balance_retries", 0),
        solver=curve.stats["linear_solver"],
        GPU=curve.stats.get("gpu"),
        device_sha256=dev.id,
        weights=curve.stats.get("closure", {}).get("weights_sha256"),
    )


def summarize(rows, mode, ref="refined"):
    def arr(m, k):
        return np.array([r["cases"][m][k] for r in rows])

    def stat(m, k):
        return np.array([r["cases"][m]["metrics"].get(k) for r in rows], float)

    i = arr(mode, "id_A")
    expected = arr(ref, "id_A")
    q = arr(mode, "qg_C")
    true_q = arr(ref, "qg_C")
    delta_vt = (stat(mode, "Vth_V") - stat(ref, "Vth_V")) * 1000
    dif_ss = stat(mode, "SS_mV_dec") - stat(ref, "SS_mV_dec")
    prod = np.abs(i / expected - 1.0)
    idx = ~np.isclose(GRID[:, None], VGS[None, :], atol=1.0e-9, rtol=0).any(axis=1)
    tr = arr(ref, "time_s")
    tt = arr(mode, "time_s")
    early = arr(mode, "solves")
    out = dict(
        mean_abs_relative_I=float(prod.mean()),
        max_abs_relative_I=float(prod.max()),
        p95_abs_relative_I=float(np.quantile(prod, 0.95)),
        mean_abs_relative_I_interleaved=float(prod[:, idx].mean()),
        new_bias_count=int(idx.sum()),
        mean_abs_relative_Ion=float(prod[:, -1].mean()),
        mean_abs_relative_Ioff=float(prod[:, 0].mean()),
        charge_relative_l2=float(np.linalg.norm(q - true_q) / np.linalg.norm(true_q)),
        abs_KCL_A=float(arr(mode, "kcl_A").max()),
        abs_gauss_C=float(arr(mode, "gauss_C").max()),
        n_nonmonotone=int((np.diff(i, axis=1) < 0).any(axis=1).sum()),
        median_total_solves=float(np.median(early)),
        median_curve_s=float(np.median(tt)),
        median_paired_speedup=float(np.median(tr / tt)),
        speedup_ratio_of_totals=float(tr.sum() / tt.sum()),
        speedup_q25_q75=np.quantile(tr / tt, [0.25, 0.75]).tolist(),
        nodes=int(arr(mode, "nodes")[0]),
    )
    for key, delta in [("Vth_mV", delta_vt), ("SS_mV_dec", dif_ss)]:
        v = abs(delta[np.isfinite(delta)])
        out["n_" + key] = int(len(v))
        out["max_error_" + key] = float(max(v)) if len(v) else None
        out["mae_" + key] = float(v.mean()) if len(v) else None
    return out


def run(folder, backend, count=64, refresh=False):
    root = Path(folder)
    root.mkdir(exist_ok=True, parents=True)
    specimen = metadata()
    rows = []
    random = np.random.default_rng(17821)
    warm = False
    for tag, j, x in samples():
        if tag != "test" or j >= count:
            continue
        file = root / f"{backend}_{j:03}.json"
        order = list(CASES)
        random.shuffle(order)
        if file.exists() and not refresh:
            row = json.loads(file.read_text(encoding="utf8"))
            if (
                row["design"] != params(x)
                or row["cases"]["learned"]["weights"] != SHA256
                or row["order"] != order
            ):
                raise RuntimeError("Conflicting benchmark archive")
        else:
            if not warm:
                for arguments in CASES.values():
                    run_one(INITIAL, *arguments, backend)
                warm = True
            cases = {}
            for key in order:
                cases[key] = run_one(x, *CASES[key], backend)
            row = dict(
                index=j,
                design=params(x),
                Vg_V=GRID.tolist(),
                Vd_V=0.7,
                order=order,
                backend=backend,
                cases=cases,
                provenance=specimen,
            )
            atomic(file, row)
            print(j, {k: round(v["time_s"], 3) for k, v in cases.items()}, flush=True)
        rows.append(row)
    if not rows:
        raise ValueError("No benchmark cases")
    bundle = dict(
        devices=len(rows),
        points=len(rows) * len(GRID),
        sha256=SHA256,
        reference="refined, classical drift diffusion, 8235 nodes. The reference itself has a mesh error.",
        timing="Warm. Wall time includes device construction, mesh, equilibrium, continuation and terminal readback. Excludes file I/O and fields.",
        hardware=sorted({str(r["cases"]["learned"]["GPU"]) for r in rows}),
        versions=sorted({r["provenance"]["source_sha256"] for r in rows}),
        report={k: summarize(rows, k) for k in CASES},
    )
    atomic(root / ("report_" + backend + ".json"), bundle)
    print(json.dumps(bundle["report"]["learned"]), flush=True)
    return bundle


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("folder", nargs="?", default="validation/dense")
    arg.add_argument("--backend", choices=("cuda", "cpu"), default="cuda")
    arg.add_argument("--count", type=int, default=64, choices=range(1, 65))
    arg.add_argument("--refresh", action="store_true")
    a = arg.parse_args()
    run(a.folder, a.backend, a.count, a.refresh)
