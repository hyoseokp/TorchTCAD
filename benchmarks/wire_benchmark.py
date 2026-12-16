"""Reproduce a geometry-matched numerical comparison to published nanowire data.

Reads public CSV tables only. No third-party program is executed. The raw
curves and target vectors are not redistributed in the release archive.
This is not a measured-silicon validation or a run of a commercial executable.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
import urllib.request
from pathlib import Path

import numpy as np

from torchtcad import calibrate, example, simulate
from torchtcad.dataset import atomic
from torchtcad.results import metadata

REV = "add66117c462e282263a5fc1de8eb959d16f1738"
BASE = "https://raw.githubusercontent.com/sosapio/gaa-nanowire-bsimcmg/" + REV + "/characterization/"
SHA = dict(
    iv="47ed223d045a7174869a5a09aad4b7a7bc743c03a8170743c6422e63fe4b6589",
    cv="989ff9b90bfb3b9df82a23f9803b77df298d833be6d442acf8e59939b5168e06",
)
GEOMS = [(d, l) for d in (5, 6, 7) for l in (15, 20, 30, 50)]
FIT = {(5, 15), (7, 15), (5, 50), (7, 50)}
GATES = np.linspace(0.0, 0.70, 15)
TRAIN_GATE = np.linspace(0.0, 0.70, 8)
VD = (0.025, 0.7)


def fetch(folder):
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for key in ("iv", "cv"):
        target = folder / (key + ".csv")
        if not target.is_file():
            with urllib.request.urlopen(BASE + f"dataset_{key}.csv", timeout=30) as r:
                raw = r.read(4_000_000)
            if hashlib.sha256(raw).hexdigest() != SHA[key]:
                raise ValueError("Changed public reference")
            target.write_bytes(raw)
        if hashlib.sha256(target.read_bytes()).hexdigest() != SHA[key]:
            raise ValueError("Checksum mismatch")
        with target.open(encoding="utf8") as f:
            table = list(csv.DictReader(f))
        if len(table) != {"iv": 13428, "cv": 1740}[key]:
            raise ValueError("Unexpected characterization count")
        rows.extend(table)
    return rows


def curve(rows, geometry, kind, voltage, T=300):
    key = "VD" if kind.startswith("idvd") else "VG"
    target = "Cgg_F" if kind.startswith("cv") else "ID_A"
    values = [
        (float(r[key]), float(r[target]))
        for r in rows
        if r["curve"] == kind and int(r["T_K"]) == T and (int(r["D_nm"]), int(r["L_nm"])) == geometry
    ]
    values.sort()
    X, Y = np.asarray(values).T
    if np.any(np.diff(X) <= 0) or min(voltage) < X[0] - 1e-8 or max(voltage) > X[-1] + 1e-8:
        raise ValueError(("Reference voltage mismatch", geometry, kind, X[0], X[-1]))
    return np.interp(voltage, X, Y)


def variable(lo, start, hi):
    return dict(min=lo, initial=start, max=hi)


def inputs(rows):
    config = dict(
        parameters=dict(
            offset=variable(-0.40, -0.247, -0.075),
            gamma=variable(0.14, 1.0, 2.3),
            penetration=variable(0.10, 0.85, 4.0),
            mobility=variable(0.22, 0.78, 2.0),
            saturation=variable(0.4, 0.9, 2.1),
        ),
        curves=[],
    )
    for d, l in sorted(FIT):
        for tag, drain in zip(("lin", "sat"), VD):
            sampled = curve(rows, (d, l), tag, TRAIN_GATE)
            config["curves"].append(
                dict(
                    name=f"D{d}_L{l}_{tag}",
                    diameter=d,
                    length=l,
                    target=sampled.tolist(),
                    floor=1.0e-13,
                    terminal="drain",
                    kind="current",
                    point_weights=(1.0 + 2.0 * (TRAIN_GATE / 0.7) ** 2).tolist(),
                    bias=[dict(gate=float(v), drain=drain) for v in TRAIN_GATE],
                )
            )
    return config


def build(p, case):
    d = example(
        "wire",
        diameter_nm=case["diameter"],
        length_nm=case["length"],
        workfunction_V=p["offset"],
        resolution=case.get("resolution", 0.55),
    )
    d.temperature_K = case.get("T", 300.0)
    d.model["quantum"] = dict(
        method="bqp",
        alpha_n=0.30,
        gamma_n=p["gamma"],
        gamma_p=0.0,
        mass_n=0.26,
        mass_p=0.49,
        axes="y",
        penetration_nm=p["penetration"],
    )
    d.model["mu_n_scale"] = p["mobility"]
    d.materials["Si"] = dict(vsat_n_cm_s=p["saturation"] * 1.0e7)
    d.metadata.pop("template", None)
    d.metadata["description"] = (
        "Effective model for public nanowire data. No stress or tunneling calibration."
    )
    return d


def fit(rows, folder, backend, max_calls, continuation=None):
    inp = inputs(rows)
    if continuation:
        old = json.loads(continuation.read_bytes())
        for k, v in old["parameters"].items():
            inp["parameters"][k]["initial"] = v
    path = folder / "fit.json"
    if path.exists():
        raise FileExistsError("Choose a fresh output path")
    log = []

    def monitor(info):
        log.append(info)
        atomic(folder / "history.json", log)
        print(
            "eval",
            len(log),
            round(info["rms_residual"], 6),
            round(info["elapsed_s"], 3),
            info["parameters"],
            flush=True,
        )

    out = calibrate(
        inp,
        builder=build,
        backend=backend,
        linear="cudss" if backend == "cuda" else "superlu",
        max_evaluations=max_calls,
        callback=monitor,
        ftol=1.0e-5,
        loss="soft_l1",
    )
    out.update(
        commit=REV,
        source_digests=SHA,
        geometries=sorted(FIT),
        method="Effective input fit to four simulated geometries at 300 K. No measured data.",
    )
    atomic(path, out)
    print(out["parameters"], out["ok"], out["near_bounds"], flush=True)


def compare(observed, expected):
    observed = np.array(observed)
    expected = np.array(expected)
    q = dict(
        relative_L2=float(np.linalg.norm(observed - expected) / np.linalg.norm(expected)),
        on_relative=float(observed[-1] / expected[-1] - 1.0),
        max_abs=float(max(abs(observed - expected))),
    )
    if np.min(observed) > 0.0 and np.min(expected) > 0.0:
        q.update(
            rms_dec=float(np.mean(np.log10(observed / expected) ** 2) ** 0.5),
            off_relative=float(observed[0] / expected[0] - 1.0),
        )
    return q


def solve_sample(dev, drain, backend, grid, ac):
    if drain is not None:
        path = [dict(gate=float(v), drain=drain) for v in grid]
    else:
        path = [dict(gate=0.7, drain=float(v)) for v in grid]
    r = simulate(
        dev,
        path,
        frequencies=[1.0e6] if ac else None,
        backend=backend,
        keep_fields=False,
        strict=True,
        predictor="extrapolate",
    )
    if not r.ok:
        raise ValueError("Unaccepted curve")
    gate = r.device.terminals.index("gate")
    return dict(
        id_A=r.current().tolist(),
        gate_C=r.charge().tolist(),
        grid=grid.tolist(),
        Cgg_F=[q["C_F"][gate][gate] for q in r.ac],
        nodes=r.mesh.n,
        KCL_A=max(p["kcl_A"] for p in r.points),
        device_id=dev.id,
        backend=backend,
    )


def evaluate(rows, folder, backend, resolution, stages):
    params = json.loads((folder / "fit.json").read_bytes())["parameters"]
    reportfile = folder / f"curves_{resolution}.json"
    if reportfile.exists():
        data = json.loads(reportfile.read_bytes())
        if data["parameters"] != params:
            raise ValueError("Calibration changed")
    else:
        data = dict(
            provenance=metadata(), parameters=params, commit=REV, source_digests=SHA, results={}
        )
    for d, l in GEOMS:
        scope = "fit_geometry" if (d, l) in FIT else "other_geometry"
        for stage in stages:
            temps = [250, 398] if stage == "temperature" else [300]
            for T in temps:
                tag = f"D{d}_L{l}_T{T}_{stage}"
                if tag in data["results"] and data["results"][tag]["ok"]:
                    continue
                task = dict(diameter=d, length=l, T=T, resolution=resolution)
                dev = build(params, task)
                if stage == "default":
                    dev = example("wire", diameter_nm=d, length_nm=l, resolution=resolution)
                row = dict(**task, stage=stage, split=scope, results={}, ok=False)
                start = time.perf_counter()
                try:
                    if stage in ("default", "fitted", "temperature"):
                        for curve_type, vd in zip(("lin", "sat"), VD):
                            r = solve_sample(dev, vd, backend, GATES, T == 300 and vd == 0.7)
                            target = curve(rows, (d, l), curve_type, GATES, T)
                            r["error"] = compare(r["id_A"], target)
                            if r["Cgg_F"]:
                                r["cap_error"] = compare(
                                    r["Cgg_F"], curve(rows, (d, l), "cv_vd0p7", GATES)
                                )
                            row["results"][curve_type] = r
                    if stage == "output":
                        grid = np.linspace(0.02, 0.70, 18)
                        r = solve_sample(dev, None, backend, grid, False)
                        r["error"] = compare(r["id_A"], curve(rows, (d, l), "idvd_vg0p7", grid))
                        row["results"]["idvd"] = r
                    if stage == "cv":
                        grid = np.linspace(0.05, 0.7, 14)
                        r = solve_sample(dev, 0.0, backend, grid, True)
                        r["cap_error"] = compare(r["Cgg_F"], curve(rows, (d, l), "cv_vd0", grid))
                        row["results"]["cv"] = r
                    row.update(ok=True, seconds=time.perf_counter() - start)
                except Exception as exc:
                    row.update(error=str(exc), error_type=type(exc).__name__)
                data["results"][tag] = row
                atomic(reportfile, data)
                print(
                    tag,
                    row["ok"],
                    row.get("error", ""),
                    round(time.perf_counter() - start, 2),
                    flush=True,
                )
    summarize(folder, resolution)


def summarize(folder, res):
    rows = json.loads((folder / f"curves_{res}.json").read_bytes())["results"]
    summary = {}
    for k, r in rows.items():
        prefix = f"{r['stage']}_{r['T']}_{r['split']}"
        if not r["ok"]:
            summary.setdefault("failures", []).append([k, r["error"]])
            continue
        for tag, info in r["results"].items():
            for key, metric in [("error", "Id"), ("cap_error", "Cgg")]:
                if key not in info:
                    continue
                dest = summary.setdefault(prefix + "_" + tag + "_" + metric, dict(values=[], dec=[]))
                dest["values"].append(info[key]["relative_L2"])
                dest["dec"].append(info[key].get("rms_dec"))
    for k, v in summary.items():
        if k == "failures":
            continue
        v.update(
            median=float(np.median(v["values"])), max=float(max(v["values"])), curves=len(v["values"])
        )
        print(k, round(v["median"], 5), round(v["max"], 5), flush=True)
    atomic(folder / f"summary_{res}.json", summary)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["fetch", "fit", "evaluate", "summarize"])
    p.add_argument("--backend", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--folder", type=Path, default=Path("validation/wire"))
    p.add_argument("--source", type=Path, default=Path("benchmarks/wire_cache"))
    p.add_argument("--resolution", type=float, default=0.55)
    p.add_argument("--max-calls", type=int, default=25)
    p.add_argument("--continue-from", type=Path)
    p.add_argument(
        "--stages",
        nargs="+",
        default=["default", "fitted", "output", "cv", "temperature"],
        choices=["default", "fitted", "output", "cv", "temperature"],
    )
    a = p.parse_args()
    a.folder.mkdir(exist_ok=True, parents=True)
    if a.action == "summarize":
        return summarize(a.folder, a.resolution)
    rows = fetch(a.source)
    if a.action == "fit":
        fit(rows, a.folder, a.backend, a.max_calls, a.continue_from)
    elif a.action == "evaluate":
        evaluate(rows, a.folder, a.backend, a.resolution, a.stages)
    else:
        print("Verified reference rows", len(rows))


if __name__ == "__main__":
    main()
