"""Geometry-only GAA transfer dataset. All labels are direct drift-diffusion results.

No fitted current model, neural closure or inferred process parameter varies
across the designs. Each design owns both drain-bias curves in one split.
The saved raw cases can be resumed independently and exported as CSV.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import qmc

from torchtcad import example, simulate
from torchtcad.dataset import atomic
from torchtcad.device import digest
from torchtcad.metrics import metrics
from torchtcad.results import core_hash, metadata

RANGES = {
    "length_nm": (14.0, 24.0),
    "width_nm": (10.0, 21.0),
    "height_nm": (4.8, 7.5),
    "extension_nm": (8.0, 13.0),
    "underlap_nm": (-1.0, 1.0),
}
SEED = 147923
VG = np.linspace(0.0, 0.7, 29)
VD = (0.05, 0.7)
SCALES = (1.55, 2.25)


def designs():
    bounds = np.array(list(RANGES.values()))
    values = qmc.Sobol(len(RANGES), seed=SEED, scramble=True).random_base2(8)
    order = np.random.default_rng(SEED + 1).permutation(len(values))
    for i, (v, rank) in enumerate(zip(values, order)):
        geom = dict(zip(RANGES, map(float, bounds[:, 0] + v * (bounds[:, 1] - bounds[:, 0]))))
        split = "train" if rank < 192 else "validation" if rank < 224 else "test"
        yield dict(
            index=i,
            design_id=f"gaa_{i:03d}",
            split=split,
            geometry=geom,
            check_mesh=bool(rank >= 240),
            geometry_sha256=digest(geom),
        )


def deck(geometry, res, vd):
    d = example(
        "gaa",
        **geometry,
        resolution=res,
        steps=29,
        channel_intervals=8,
        eot_nm=1.0,
        workfunction_V=-0.08,
        sd_cm3=1.0e19,
        channel_cm3=1.0e16,
        junction_nm=1.5,
        supply_V=0.7,
    )
    d.sweep = [dict(gate=float(g), drain=vd, source=0.0) for g in VG]
    return d


def solve(geometry, res, vd, backend):
    d = deck(geometry, res, vd)
    start = time.perf_counter()
    r = simulate(
        d,
        backend=backend,
        keep_fields=False,
        frequencies=[1.0e6],
        strict=True,
        atol=2.0e-10,
        rtol=1.0e-10,
        predictor="extrapolate",
    )
    wall = time.perf_counter() - start
    if not r.ok or len(r.ac) != len(VG) or np.min(r.current()) <= 0 or "closure" in r.stats:
        raise ArithmeticError("Incomplete direct solve")
    g = d.terminals.index("gate")
    j = d.terminals.index("drain")

    def port(name, a, b):
        return [c[name][a][b] for c in r.ac]

    return dict(
        device_sha256=d.id,
        resolution=res,
        nodes=r.mesh.n,
        Vd_V=vd,
        Vg_V=VG.tolist(),
        Id_A=r.current().tolist(),
        Is_A=r.current("source").tolist(),
        Qg_C=r.charge().tolist(),
        Qd_C=r.charge("drain").tolist(),
        Qs_C=r.charge("source").tolist(),
        gm_S=port("G_S", j, g),
        gds_S=port("G_S", j, j),
        Cgg_F=port("C_F", g, g),
        Cgd_F=port("C_F", g, j),
        Cgs_F=port("C_F", g, d.terminals.index("source")),
        kcl_A=[v["kcl_A"] for v in r.points],
        gauss_C=[v["gauss_C"] for v in r.points],
        ac_kcl_S=[v["kcl_S"] for v in r.ac],
        metrics=metrics(r),
        gpu=r.stats.get("gpu"),
        wall_s=wall,
        linear_solves=r.stats["linear_solves"],
        balance_retries=r.stats.get("balance_retries", 0),
        accepted=True,
    )


def case(row, backend):
    result = {
        **row,
        "provenance": metadata(),
        "backend": backend,
        "frequency_Hz": 1.0e6,
        "direct": True,
    }
    result["curves"] = [solve(row["geometry"], SCALES[0], v, backend) for v in VD]
    if row["check_mesh"]:
        result["finer"] = [solve(row["geometry"], SCALES[1], v, backend) for v in VD]
    return result


def generate(folder, backend, shards=1, shard=0, start=0, stop=256, skip=()):
    if not 0 <= shard < shards or not 0 <= start < stop <= 256:
        raise ValueError("Invalid split bounds")
    folder.mkdir(exist_ok=True, parents=True)
    for row in designs():
        j = row["index"]
        if j % shards != shard or not start <= j < stop or j in skip:
            continue
        file = folder / (row["design_id"] + ".json")
        if file.exists():
            saved = json.loads(file.read_bytes())
            if (
                not all(saved.get(k) == v for k, v in row.items())
                or saved["provenance"]["source_sha256"] != core_hash()
                or not all(c["accepted"] for c in saved["curves"])
            ):
                raise ValueError("Incompatible cached case " + str(j))
            continue
        data = case(row, backend)
        atomic(file, data)
        print(
            "case", j, round(sum(c["wall_s"] for c in data["curves"]), 4), row["check_mesh"], flush=True
        )


def table(path, rows):
    with path.open("x", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def collect(folder, output):
    meta = []
    data = []
    metrics_rows = []
    checks = []
    seen = set()
    engines = set()
    hardware = set()
    for row in designs():
        key = row["design_id"]
        t = json.loads((folder / (key + ".json")).read_bytes())
        if any(t[k] != v for k, v in row.items()) or not t.get("direct"):
            raise ValueError("Invalid case " + key)
        if t["geometry_sha256"] in seen:
            raise ValueError("Duplicate geometry")
        seen.add(t["geometry_sha256"])
        engines.add(t["provenance"]["source_sha256"])
        k = dict(design_id=key, split=t["split"], **row["geometry"])
        meta.append({**k, "geometry_sha256": t["geometry_sha256"], "check_mesh": row["check_mesh"]})
        curves = t["curves"]
        if len(curves) != 2 or [c["Vd_V"] for c in curves] != list(VD):
            raise ValueError("Missing curve")
        for v in curves:
            hardware.add(v["gpu"] or "cpu")
            if v["nodes"] != 3311 or not v["accepted"] or v["Vg_V"] != VG.tolist():
                raise ValueError("Incomplete sweep")
            bias = v["Vd_V"]
            columns = [
                "Vg_V",
                "Id_A",
                "Is_A",
                "Qg_C",
                "Qd_C",
                "Qs_C",
                "gm_S",
                "gds_S",
                "Cgg_F",
                "Cgd_F",
                "Cgs_F",
                "kcl_A",
                "gauss_C",
                "ac_kcl_S",
            ]
            arr = np.array([v[q] for q in columns])
            if not np.isfinite(arr).all() or np.min(v["Id_A"]) <= 0:
                raise ValueError("Invalid observable")
            if (np.abs(arr[1] + arr[2]) > 1.0e-18 + 1.0e-6 * (abs(arr[1]) + abs(arr[2]))).any():
                raise ArithmeticError("Bad KCL")
            for idx in range(len(VG)):
                data.append(
                    {**k, "Vd_V": bias, "point": idx, **{name: v[name][idx] for name in columns}}
                )
            m = v["metrics"]
            metrics_rows.append(
                {
                    **k,
                    "Vd_V": bias,
                    **{
                        name: m.get(name)
                        for name in (
                            "Ioff_A",
                            "Ion_A",
                            "Vth_V",
                            "SS_mV_dec",
                            "gm_peak_S",
                            "on_off_ratio",
                        )
                    },
                    "issues": " / ".join(m.get("issues", [])),
                }
            )
        if row["check_mesh"]:
            if len(t.get("finer", [])) != 2:
                raise ValueError("Missing refinement")
            for v, r in zip(curves, t["finer"]):
                if (
                    not r["accepted"]
                    or r["nodes"] != 8235
                    or r["Vd_V"] != v["Vd_V"]
                    or r["Vg_V"] != v["Vg_V"]
                ):
                    raise ValueError("Refinement pairing error")
                p = dict(design_id=key, Vd_V=r["Vd_V"])
                for name in ("Id_A", "Qg_C", "Cgg_F", "gm_S", "gds_S"):
                    a, b = np.asarray(v[name]), np.asarray(r[name])
                    p[name + "_relative_L2"] = float(np.linalg.norm(a - b) / np.linalg.norm(b))
                    if name == "Id_A":
                        p.update(
                            current_mare=float(np.mean(abs(a / b - 1))),
                            current_max_relative=float(max(abs(a / b - 1))),
                        )
                checks.append(p)
    if not all([len(engines) == 1, len(seen) == 256, len(data) == 14848, len(checks) == 32]):
        raise ValueError("Incomplete collection or mixed engines")
    output.mkdir(parents=True, exist_ok=False)
    table(output / "geometry.csv", meta)
    table(output / "curves.csv", data)
    table(output / "metrics.csv", metrics_rows)
    table(output / "refinement.csv", checks)
    deck({k: meta[0][k] for k in RANGES}, 1.55, 0.7).save(output / "example_device.json")
    stats = dict(
        schema="torchtcad.geometry_dataset/1",
        geometry_count=256,
        bias_points=len(data),
        curves=len(metrics_rows),
        seed=SEED,
        distribution="Sobol scramble, independent design split. No family crosses splits.",
        ranges_nm=RANGES,
        labels="Direct 3311-node Si GAA Boltzmann DD with 1 MHz AC. No learned corrections. Synthetic, no process calibration.",
        gate_V=VG.tolist(),
        drain_V=VD,
        EOT_nm=1.0,
        source_V=0.0,
        temperature_K=300.0,
        workfunction_V=-0.08,
        splits={z: sum(t["split"] == z for t in meta) for z in ("train", "validation", "test")},
        hardware=sorted(hardware),
        source_sha256=next(iter(engines)),
        refinement_devices=16,
        mean_mesh_current_error=float(np.mean([t["current_mare"] for t in checks])),
        worst_mesh_current_error=max(t["current_max_relative"] for t in checks),
        max_kcl_A=max(t["kcl_A"] for t in data),
        max_ac_kcl_S=max(t["ac_kcl_S"] for t in data),
        missing_thresholds=sum(t["Vth_V"] is None for t in metrics_rows),
        sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(output.iterdir())},
    )
    atomic(output / "dataset.json", stats)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["generate", "collect"])
    p.add_argument("--folder", type=Path, default=Path("validation/geometry_cases"))
    p.add_argument("--out", type=Path, default=Path("validation/geometry_dataset"))
    p.add_argument("--backend", default="cuda")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=256)
    a = p.parse_args()
    if a.action == "generate":
        generate(a.folder, a.backend, a.shards, a.shard, a.start, a.stop)
    else:
        collect(a.folder, a.out)
