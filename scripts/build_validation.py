"""Collect numerical validation data for the interactive benchmark viewer.

All run directories and measured data used here are verified separately
in the evidence archive. This file creates a small read-only subset.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from torchtcad.device import canonical
from torchtcad.results import load
from torchtcad.splg import BALANCED_SHA256, SHA256, SWEEP_SHA256


def read(f):
    return json.loads(Path(f).read_text(encoding="utf8"))


def build(base=Path("validation"), destination=Path("src/torchtcad/data"), preview=False):
    destination.mkdir(exist_ok=True, parents=True)
    for study, filename in [
        ("learned_design", "learned"),
        ("dimensions", "dimensions"),
        ("delay", "delay"),
    ]:
        root = base / study
        opt = read(root / "design.json")
        for name in ("initial", "optimized"):
            r = load(root / name)
            if not r.ok or "closure" in r.stats:
                raise ValueError("Need accepted runs with correction disabled")
            opt[name]["points"] = r.points
        if not opt.get("learned"):
            raise ValueError("Unexpected search method")
        (destination / (filename + ".json")).write_text(canonical(opt), encoding="utf8")
    timing = read(base / "throughput_5880.json")
    if timing["exit_code"]:
        raise RuntimeError("Invalid GPU timings")
    table = []
    for rec in timing["sizes"]:
        med = rec["medians_s"]
        assert len(rec["runs"]) == 9
        cpu = min(med["superlu"], med["pardiso"])
        table.append(
            dict(
                nodes=rec["nodes"],
                cpu=cpu,
                cuda=med["cudss"],
                speedup=cpu / med["cudss"],
                error=max(r["max_rel_I"] for r in rec["runs"]),
                **med,
            )
        )
    physical = read(base / "ihp_test.json")
    for k in physical:
        if "measured" not in k:
            raise ValueError(k)
    for i, row in enumerate(physical):
        row["calibration"] = bool(i < 2)
    dg = base / "dense"
    inputs = [read(f) for f in sorted(dg.glob("cuda_*.json"))]
    if not preview and len(inputs) != 64:
        raise ValueError("The 64-structure experiment is incomplete")
    curves = []
    for row in inputs:
        if row["cases"]["learned"]["weights"] != SHA256:
            raise ValueError("Invalid model digest")
        curves.append(
            dict(
                index=row["index"],
                parameters=row["design"],
                Vg_V=row["Vg_V"],
                cases={
                    name: dict(id_A=v["id_A"], qg_C=v["qg_C"], seconds=v["time_s"], nodes=v["nodes"])
                    for name, v in row["cases"].items()
                },
            )
        )

    def summary(key):
        error = []
        speed = []
        q = []
        qref = []
        for row in curves:
            a = row["cases"][key]
            b = row["cases"]["refined"]
            error.extend(abs(np.asarray(a["id_A"]) / b["id_A"] - 1))
            q.extend(a["qg_C"])
            qref.extend(b["qg_C"])
            speed.append(b["seconds"] / a["seconds"])
        return dict(
            mare=float(np.mean(error)),
            maximum=float(np.max(error)),
            p95=float(np.percentile(error, 95)),
            q_l2=float(np.linalg.norm(np.subtract(q, qref)) / np.linalg.norm(qref)),
            speed=float(np.median(speed)),
            nodes=curves[0]["cases"][key]["nodes"],
        )

    results = dict(
        weights_sha256=SHA256,
        timing=table,
        hardware=timing["gpu"],
        curves=curves,
        measurements=physical,
        source="IHP Open PDK SG13G2. Copyright 2025 IHP PDK Authors. Apache-2.0. Excerpted and interpolated. See IHP-LICENSE.txt.",
        license_url="https://github.com/IHP-GmbH/IHP-Open-PDK/blob/5e6d592e4002946a4616f798c357f0f3c06cf3b6/LICENSE",
        current_model="Synthetic GAA n-channel, seven-bias training, held-out 29-point verification, Vd = 0.7 V.",
        summary={k: summary(k) for k in curves[0]["cases"]},
    )
    paired = base / "balanced" / "test32"
    balanced = [read(f) for f in sorted(paired.glob("cuda_*.json"))]
    if len(balanced) != 32:
        raise ValueError("Missing independent test curves")
    curves = []
    aliases = dict(balanced="learned", current="original")
    for sample in balanced:
        if sample["cases"]["balanced"]["weights"] != BALANCED_SHA256:
            raise ValueError("Unexpected balanced weights")
        curves.append(
            dict(
                index=sample["index"],
                parameters=sample["design"],
                Vg_V=sample["Vg_V"],
                cases={
                    aliases.get(k, k): dict(
                        id_A=v["id_A"], qg_C=v["qg_C"], seconds=v["time_s"], nodes=v["nodes"]
                    )
                    for k, v in sample["cases"].items()
                },
            )
        )
    results["balanced"] = dict(
        curves=curves,
        weights_sha256=BALANCED_SHA256,
        summary={k: summary(k) for k in curves[0]["cases"]},
    )
    multi = read(base / "sweep_qualification.json")
    if not multi["complete"] or multi["sha256"] != SWEEP_SHA256:
        raise ValueError("Invalid bias study")
    results["sweep"] = multi
    results["family"] = read(base / "ihp_family" / "scores.json")
    results["ihp_license"] = (destination / "IHP-LICENSE.txt").read_text(encoding="utf8")
    results["stack"] = [
        dict(
            nodes=k["mesh"]["nodes"],
            dofs=k["free_dofs"],
            Ion=k["metrics"]["Ion_A"],
            Ioff=k["metrics"]["Ioff_A"],
            time=k["seconds"],
            q=bool(k["config"]["model"].get("quantum")),
            kcl=max(r["kcl_A"] for r in k["points"]),
            vg=[p["V"]["gate"] for p in k["points"]],
            ids=[p["I_A"]["drain"] for p in k["points"]],
        )
        for k in read(base / "stack_5880.json")["cases"]
    ]
    if (base / "stack_large.json").exists():
        large = read(base / "stack_large.json")
        if large.get("exit_code", 0) != 0:
            raise ValueError("Large case was incomplete")
        for k in large["cases"]:
            results["stack"].append(
                dict(
                    nodes=k["mesh"]["nodes"],
                    dofs=k["free_dofs"],
                    Ion=k["metrics"]["Ion_A"],
                    Ioff=k["metrics"]["Ioff_A"],
                    time=k["seconds"],
                    q=False,
                    kcl=max(r["kcl_A"] for r in k["points"]),
                    vg=[p["V"]["gate"] for p in k["points"]],
                    ids=[p["I_A"]["drain"] for p in k["points"]],
                )
            )
    results["stack"].sort(key=lambda k: (k["q"], k["nodes"]))
    results["farm"] = read(base / "farm_network.json")["medians_s"]
    independent = read(
        base
        / ("devsim_repeat.json" if (base / "devsim_repeat.json").exists() else "devsim_runtime.json")
    )
    results["reference"] = [
        dict(
            nodes=row["nodes"],
            times=row["medians_s"],
            ratio=row["ratio_independent"],
            max_error=max(t["max_relative_I"] for t in row["trials"]),
        )
        for row in independent["runs"]
    ]
    results["reference_version"] = independent["devsim"]["version"]
    results["complementary"] = {}
    for polarity in ("nmos", "pmos"):
        path = base / ("ihp_" + polarity + "_final")
        measured = read(path / "evaluation.json")
        report = read(path / "calibration.json")
        if not report["ok"] or not report["complete"]:
            raise ArithmeticError("Unfinished measured-data calibration")
        groups = {}
        for key in ("other_transfer", "output_curves"):
            records = []
            for r in measured["rows"][key]:
                if "error" in r:
                    raise ValueError("An evaluation case failed")
                drain = key == "output_curves"
                records.append(
                    dict(
                        name=r["name"],
                        measured=r["target"],
                        prediction=r["prediction"],
                        err=r["relative_L2"],
                        length=r["length_um"] if drain else r["L_um"],
                        fixed=r["gate"] if drain else r["bias"][0]["drain"],
                        volts=r["voltage"] if drain else [v["gate"] for v in r["bias"]],
                    )
                )
            groups[key] = records
        results["complementary"][polarity] = dict(
            groups=groups, summary=measured["summary"], bounds=report["near_bounds"]
        )
    ref = read(base / "confined.json")
    results["confinement"] = {"errors": ref["comparisons"], "curves": {}}
    for name in ("SP1280k56", "classical", "dg_dense"):
        data = ref["sweeps"][name]
        index = [i for i, x in enumerate(data["x_nm"]) if x <= 12.0]
        results["confinement"]["curves"][name] = [
            dict(
                gate=p["gate_V"],
                charge=p["charge_C_m2"],
                centroid=p["centroid_nm"],
                density=[p["n_cm3"][i] for i in index],
                x=[data["x_nm"][i] for i in index],
            )
            for p in data["points"]
        ]
    wire = base / "wire"
    if (wire / "summary_1.0.json").exists():
        full = read(wire / "curves_1.0.json")
        stats = read(wire / "summary_1.0.json")
        thermal = read(wire / "summary_0.55.json")
        if stats.get("failures") or thermal.get("failures"):
            raise ValueError("Review incomplete nanowire benchmark")
        shapes = []
        for diam in (5, 6, 7):
            for length in (15, 20, 30, 50):
                prefix = f"D{diam}_L{length}_T300_"
                direct = full["results"][prefix + "default"]
                fit = full["results"][prefix + "fitted"]
                cv = full["results"][prefix + "cv"]
                vd = full["results"][prefix + "output"]

                def pack(row):
                    return dict(
                        x=row["grid"],
                        current=row["id_A"],
                        cgg=row["Cgg_F"],
                        id_error=row.get("error", {}).get("relative_L2"),
                        charge_error=row.get("cap_error", {}).get("relative_L2"),
                    )

                shapes.append(
                    dict(
                        diameter=diam,
                        length=length,
                        nodes=fit["results"]["sat"]["nodes"],
                        calibration=fit["split"] == "fit_geometry",
                        raw=pack(direct["results"]["sat"]),
                        adapted=pack(fit["results"]["sat"]),
                        zero=pack(cv["results"]["cv"]),
                        lin=pack(fit["results"]["lin"]),
                        output=pack(vd["results"]["idvd"]),
                    )
                )
        results["wire"] = dict(
            shapes=shapes,
            source_revision=full["commit"],
            source_url="https://github.com/sosapio/gaa-nanowire-bsimcmg/tree/"
            + full["commit"]
            + "/characterization",
            summary=stats,
            temperature=thermal,
        )
    paired = {}
    for key, file in [("workstation", "paired_speed.json"), ("server", "paired_5880.json")]:
        if not (base / file).exists():
            continue
        archive = read(base / file)
        if archive.get("exit_code", 0) or archive["repeats"] != 3 or len(archive["rows"]) != 8:
            raise ValueError("Incomplete paired measurements")
        rows = []
        for record in archive["rows"]:
            values = {}
            for name in archive["configs"]:
                trials = [r["cases"][name] for r in record["trials"]]
                if len(trials) != 3:
                    raise ValueError("Paired trials missing")
                times = [t["seconds"] for t in trials]
                middle = int(np.argsort(times)[1])
                values[name] = dict(
                    seconds=times,
                    median=times[middle],
                    current=trials[middle]["id_A"],
                    gate_C=trials[middle]["qg_C"],
                    nodes=trials[middle]["nodes"],
                )
            rows.append(dict(index=record["index"], design=record["design"], methods=values))
        paired[key] = dict(summary=archive["summary"], rows=rows, Vg=archive["gate_V"])
    if len(paired) == 2:
        if [p["design"] for p in paired["server"]["rows"]] != [
            p["design"] for p in paired["workstation"]["rows"]
        ]:
            raise ValueError("Shape samples must match")
        results["paired"] = paired
    (destination / "validation.json").write_text(canonical(results), encoding="utf8")
    print(
        "Exported",
        len(results["curves"]),
        len(curves),
        "held-out GAA sweeps and",
        len(physical),
        "measured-data comparisons",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--preview", action="store_true")
    opt = p.parse_args()
    build(preview=opt.preview)
