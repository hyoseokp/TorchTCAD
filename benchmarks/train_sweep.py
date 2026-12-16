"""Fit one fixed operator per geometry. No voltage dependence of weights.

Each of the two drain settings uses the same positive weights. This allows
the linearized model to use the same physical Jacobian at small signal.
Keep the bias-interpolation experiment disjoint from the training split.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from gaa_corpus import VGS, params, samples
from gaa_train import probe, train

from torchtcad.dataset import atomic
from torchtcad.splg import LIMITS, predict

NAME = "gaa-dd-sweep-1"
CONFIG = dict(
    model=NAME,
    Vd_V=[0.05, 0.7],
    Vg_V=VGS.tolist(),
    hidden=24,
    regularization=0.000036,
    charge_weight=3.0,
    trust=[0.0015, 0.0002, 0.00005],
    audit_seed=262941,
    audit_count=16,
    test_drains=[0.0, 0.05, 0.20, 0.35, 0.50, 0.70],
    test_VG_points=15,
    ac_Hz=[1.0e6],
    scope="One shared operator per geometry. No test or small-signal labels enter the fit.",
)


def database(folder, root, stage, phase, low):
    location = folder / f"pass{stage}"
    location.mkdir(exist_ok=True)
    weights = None
    if stage:
        with np.load(folder / f"weights{stage - 1}.npz", allow_pickle=False) as db:
            weights = dict(db)
    result = []
    for split, j, x in samples():
        if split != phase:
            continue
        key = f"{split}_{j:03d}"
        high = json.loads((root / "gaa_corpus" / (key + ".json")).read_bytes())
        first = low["cases"][key]
        if (
            not high["ok"]
            or first["design"] != params(x)
            or high["design"] != params(x)
            or high["Vg"] != VGS.tolist()
            or low["Vg_V"] != VGS.tolist()
            or low["Vd_V"] != 0.05
            or high["Vd"] != 0.7
            or high["nodes"] != 3311
            or first["nodes"] != 3311
        ):
            raise RuntimeError("Incompatible input " + key)
        path = location / (key + ".npz")
        theta = predict(weights, x) if stage else np.zeros(len(LIMITS))
        if not path.exists():
            t = time.perf_counter()
            need_jac = split == "train" and stage < len(CONFIG["trust"])
            d0 = probe(x, theta, derivatives=need_jac, drain=0.05)
            d1 = probe(x, theta, derivatives=need_jac, drain=0.7)
            combo = {k: np.concatenate((d0[k], d1[k])) for k in ("current", "q", "jac", "dq")}
            combo.update(theta=theta, x=x, max_kcl_A=max(d0["max_kcl_A"], d1["max_kcl_A"]))
            tmp = path.with_suffix(".part.npz")
            np.savez(tmp, **combo)
            tmp.replace(path)
            print(stage, key, round(time.perf_counter() - t, 3), flush=True)
        with np.load(path, allow_pickle=False) as pair:
            if not np.allclose(pair["theta"], theta, atol=1.0e-13, rtol=1.0e-12):
                raise ValueError("Changed training state")
            result.append(
                dict(dict(pair), refI=first["id_A"] + high["id_A"], refQ=first["qg_C"] + high["qg_C"])
            )
    return {k: np.array([r[k] for r in result]) for k in result[0]}


def scores(db):
    err = abs(db["current"] / db["refI"] - 1)
    return dict(
        devices=len(err),
        I_mean=float(err.mean()),
        I_max=float(err.max()),
        I_p95=float(np.quantile(err, 0.95)),
        low_drain_mean=float(err[:, :7].mean()),
        high_drain_mean=float(err[:, 7:].mean()),
        charge_l2=float(np.linalg.norm(db["q"] - db["refQ"]) / np.linalg.norm(db["refQ"])),
        max_kcl_A=float(db["max_kcl_A"].max()),
    )


def run(root):
    folder = root / "sweep"
    folder.mkdir(parents=True, exist_ok=True)
    low = json.loads((root / "sweep_corpus.json").read_bytes())
    if not low["complete"]:
        raise ValueError("Generate low-drain labels first")
    atomic(folder / "settings.json", CONFIG)
    history = []
    for step in range(len(CONFIG["trust"]) + 1):
        training = database(folder, root, step, "train", low)
        validation = database(folder, root, step, "validation", low)
        record = dict(stage=step, train=scores(training), validation=scores(validation))
        print("accuracy", json.dumps(record), flush=True)
        if step < len(CONFIG["trust"]):
            target = folder / f"weights{step}.npz"
            if not target.exists():
                fit = train(
                    folder,
                    step,
                    CONFIG["regularization"],
                    hidden=CONFIG["hidden"],
                    charge_weight=CONFIG["charge_weight"],
                    trust_scale=CONFIG["trust"][step],
                    name=NAME,
                    db=training,
                )
                if not fit.success and fit.nit < 799:
                    raise RuntimeError(fit.message)
                record.update(loss=fit.fun, iterations=int(fit.nit), training_message=str(fit.message))
            record["output_sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
        history.append(record)
        atomic(folder / "training.json", history)
    return history


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", nargs="?", type=Path, default=Path("validation"))
    a = p.parse_args()
    run(a.root)
