"""Re-evaluate the frozen GAA model on withheld structures, including charge and time."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from gaa_corpus import INITIAL, VGS, device, params, samples

from torchtcad.solver import simulate
from torchtcad.splg import SHA256


def trial(x, res, learned, backend):
    t = perf_counter()
    r = simulate(
        device(x, res),
        [dict(drain=0.7, gate=float(g)) for g in VGS],
        learned=learned,
        backend=backend,
        keep_fields=False,
        strict=True,
        atol=2e-10,
        rtol=1.0e-10,
    )
    elapsed = perf_counter() - t
    if not r.ok or np.min(r.current()) <= 0:
        raise ValueError("Invalid solution")
    return dict(
        id_A=r.current().tolist(),
        qg_C=r.charge().tolist(),
        seconds=elapsed,
        nodes=r.mesh.n,
        kcl_A=max(q["kcl_A"] for q in r.points),
        steps=r.stats["linear_solves"],
        linear=r.stats["linear_solver"],
        backend=r.stats["backend"],
        gpu=r.stats.get("gpu"),
        closure=r.stats.get("closure"),
    )


def summarize(cases, run):
    v = [r[run] for r in cases if run in r]
    refs = [r["reference"] for r in cases if run in r]
    i, q = [np.array([r[k] for r in v]) for k in ("id_A", "qg_C")]
    ri, rq = [np.array([r[k] for r in refs]) for k in ("id_A", "qg_C")]
    e = np.abs(i / ri - 1)
    return dict(
        devices=len(v),
        points=int(e.size),
        mean_relative=float(np.mean(e)),
        p95_relative=float(np.quantile(e, 0.95)),
        max_relative=float(np.max(e)),
        Ioff_mare=float(e[:, 0].mean()),
        Ion_mare=float(e[:, -1].mean()),
        charge_rel_l2=float(np.linalg.norm(q - rq) / np.linalg.norm(rq)),
        worst_kcl_A=max(r["kcl_A"] for r in v),
        median_s=float(np.median([r["seconds"] for r in v])),
    )


def run(folder, backend):
    out = Path(folder) / "heldout"
    out.mkdir(parents=True, exist_ok=True)
    cases = []
    specs = dict(
        coarse=(0.68, False), learned=(0.68, True), medium=(1.0, False), ref_timed=(1.55, False)
    )
    # Warm all kernels, in separate runs not timed for the report.
    for tag, (res, ml) in specs.items():
        trial(INITIAL, res, ml, backend)
    rng = np.random.default_rng(81266)
    for tag, j, x in samples():
        if tag != "test":
            continue
        src = json.loads((Path(folder) / "gaa_corpus" / f"test_{j:03d}.json").read_text())
        if not src["ok"] or src["design"] != params(x):
            raise ValueError("Reference missing")
        path = out / f"{backend}_{j:03d}.json"
        order = list(specs) if j < 12 else ["coarse", "learned"]
        rng.shuffle(order)
        if path.exists():
            holder = json.loads(path.read_text())
            if holder.get("hash") == SHA256 and all(k in holder for k in order):
                cases.append(holder)
                continue
        item = dict(index=j, design=params(x), reference=src, hash=SHA256)
        for key in order:
            item[key] = trial(x, *specs[key], backend)
        print(j, item["coarse"]["seconds"], item["learned"]["seconds"], flush=True)
        path.write_text(json.dumps(item, indent=2, allow_nan=False))
        cases.append(item)
    report = {k: summarize(cases, k) for k in specs}
    report["paired12"] = {k: summarize(cases[:12], k) for k in specs}
    for key in ["coarse", "learned", "medium"]:
        ratio = [r["ref_timed"]["seconds"] / r[key]["seconds"] for r in cases[:12]]
        report["paired12"][key]["median_speed_vs_fine"] = float(np.median(ratio))
        report["paired12"][key]["ratio_of_total_times"] = float(
            sum(r["ref_timed"]["seconds"] for r in cases[:12])
            / sum(r[key]["seconds"] for r in cases[:12])
        )
    report["note"] = (
        "Reference is a classical DD solve at 3311 nodes, not measurement or grid limit. Seven gate points at 0.7 V drain. Timed calls include setup and host readback after warm-up."
    )
    print(
        "held-out",
        json.dumps(report["learned"]),
        report["paired12"]["learned"]["median_speed_vs_fine"],
        flush=True,
    )
    (out / f"report_{backend}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "cuda")
