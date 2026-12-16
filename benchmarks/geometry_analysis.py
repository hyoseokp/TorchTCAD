"""Descriptive rank-based associations for the synthetic GAA benchmark."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from geometry_dataset import RANGES, designs
from scipy.stats import rankdata

from torchtcad.dataset import atomic

OUTPUTS = ("Ion", "Ioff", "Vth", "SS", "gm", "Cgg", "delay", "DIBL")
COLUMNS = (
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
)


def residual(x, controls):
    return x - controls @ np.linalg.lstsq(controls, x, rcond=None)[0]


def ranks(X, y):
    valid = np.isfinite(y) & np.isfinite(X).all(axis=1)
    if valid.sum() < len(RANGES) + 3:
        return None
    xx = rankdata(X[valid], axis=0)
    yy = rankdata(y[valid])
    partial = []
    rho = []
    for j in range(xx.shape[1]):
        Z = np.column_stack([np.ones(len(xx)), np.delete(xx, j, axis=1)])
        q = residual(xx[:, j], Z)
        r = residual(yy, Z)
        partial.append(float(np.corrcoef(q, r)[0, 1]))
        rho.append(float(np.corrcoef(xx[:, j], yy)[0, 1]))
    return dict(count=int(valid.sum()), spearman=rho, partial=partial)


def analysis(folder, preview=False):
    data = []
    errors = []
    for expected in designs():
        f = folder / (expected["design_id"] + ".json")
        if preview and not f.exists():
            continue
        sample = json.loads(f.read_bytes())
        if not all(sample.get(k) == v for k, v in expected.items()):
            raise ValueError("Mismatched device")
        rec = dict(
            id=sample["design_id"],
            split=sample["split"],
            geometry=[sample["geometry"][k] for k in RANGES],
            refined=sample["check_mesh"],
            records=[],
        )
        curves = sample["curves"]
        low, high = [v["metrics"]["Vth_V"] for v in curves]
        dibl = (low - high) * 1000.0 / 0.65 if low is not None and high is not None else None
        for i, r in enumerate(curves):
            if not r["accepted"] or not sample["direct"]:
                raise ValueError("Unaccepted or indirect data")
            m = r["metrics"]
            y = [
                1.0e6 * r["Id_A"][-1],
                1.0e12 * r["Id_A"][0],
                m["Vth_V"],
                m["SS_mV_dec"],
                1.0e6 * m["gm_peak_S"],
                r["Cgg_F"][-1] * 1.0e18,
                1.0e12 * (r["Qg_C"][-1] - r["Qg_C"][0]) / r["Id_A"][-1],
                dibl,
            ]
            q = dict(voltage=r["Vd_V"], series=[r[k] for k in COLUMNS], metrics=y)
            if sample["check_mesh"]:
                delta = np.abs(np.asarray(r["Id_A"]) / sample["finer"][i]["Id_A"] - 1.0)
                q.update(mare=float(delta.mean()), maximum=float(delta.max()))
                errors.extend(delta)
            rec["records"].append(q)
        data.append(rec)
    if not preview and len(data) != 256:
        raise ValueError("Incomplete dataset")
    corr = {}
    for split in ["all", "train", "validation", "test"]:
        part = [r for r in data if split == "all" or r["split"] == split]
        if len(part) <= len(RANGES) + 3:
            continue
        X = np.array([r["geometry"] for r in part])
        corr[split] = []
        for i in (0, 1):
            Y = np.array([r["records"][i]["metrics"] for r in part], float)
            corr[split].append({k: ranks(X, Y[:, j]) for j, k in enumerate(OUTPUTS)})
    info = dict(
        inputs=list(RANGES),
        ranges=RANGES,
        outputs=OUTPUTS,
        units=["µA", "pA", "V", "mV/dec", "µS", "aF", "ps", "mV/V"],
        columns=COLUMNS,
        correlations=corr,
        n=len(data),
        n_fine=sum(a["refined"] for a in data),
        split_sizes={k: sum(a["split"] == k for a in data) for k in ("train", "validation", "test")},
        mesh_mare=float(np.mean(errors)) if errors else None,
        mesh_max=float(np.max(errors)) if errors else None,
        method="Signed Spearman and partial rank correlations. Other four input ranks and an intercept are regressed out of both the selected input rank and the response rank. DIBL uses the two fixed drain biases. The static delay proxy is a gate-charge swing divided by high-gate current.",
    )
    return dict(**info, data=data)


def save(bundle, dest):
    dest.mkdir(parents=True, exist_ok=True)
    atomic(dest / "associations.json", {k: v for k, v in bundle.items() if k != "data"})
    with (dest / "associations.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "Vd_V", "metric", "predictor", "samples", "spearman", "partial_rank"])
        for split, curves in bundle["correlations"].items():
            for vd, metrics in zip((0.05, 0.7), curves):
                for k, r in metrics.items():
                    if not r:
                        continue
                    for idx, name in enumerate(RANGES):
                        w.writerow(
                            [split, vd, k, name, r["count"], r["spearman"][idx], r["partial"][idx]]
                        )
    base = Path(__file__).with_name("geometry_template.html").read_text(encoding="utf8")
    raw = json.dumps(bundle, separators=(",", ":"), ensure_ascii=False, allow_nan=False).replace(
        "<", "\\u003c"
    )
    file = dest / "GAA_Explorer.html"
    file.write_text(base.replace("/*INSERT_DATA*/null", raw), encoding="utf8")
    print("archive", file.name, file.stat().st_size, flush=True)
    for label in ("Ion", "Ioff", "SS", "Cgg", "delay"):
        values = bundle["correlations"]["train"][1][label]["partial"]
        print(label, dict(zip(RANGES, np.round(values, 3).tolist())))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=Path("validation/geometry_cases"))
    p.add_argument("--out", type=Path, default=Path("validation/geometry_dataset"))
    p.add_argument("--preview", action="store_true")
    a = p.parse_args()
    save(analysis(a.folder, a.preview), a.out)
