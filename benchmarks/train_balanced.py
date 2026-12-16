"""Alternative current-and-charge fit. Use the training and validation splits only.

The fixed three stages progressively relax the trust region. A fresh set
of test devices is reserved for the comparison after the final stage.
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from gaa_train import metrics, prepare, train

from torchtcad.dataset import atomic


def balanced(folder):
    storage = folder / "balanced"
    for name in ("gaa_corpus", "pass0"):
        out = storage / name
        out.mkdir(exist_ok=True, parents=True)
        for file in (folder / name).iterdir():
            if file.stem.startswith(("train_", "validation_")):
                shutil.copyfile(file, out / file.name)
    if len(list((storage / "pass0").glob("train_*.npz"))) != 128:
        raise ValueError("Prepare pass0 first")
    settings = dict(
        name="gaa-dd-balanced-1",
        charge_weight=3.0,
        hidden=24,
        regularization=0.000036,
        trust=[0.0015, 0.0002, 0.00005],
        heldout_seed=410839,
        heldout_count=32,
        method="Three successive local log-current and gate-charge fits. Stage 3 is fixed before the fresh evaluation.",
    )
    atomic(storage / "settings.json", settings)
    history = []
    for j, trust in enumerate(settings["trust"]):
        target = storage / f"weights{j}.npz"
        if not target.exists():
            fit = train(
                storage,
                j,
                settings["regularization"],
                hidden=settings["hidden"],
                charge_weight=settings["charge_weight"],
                trust_scale=trust,
                name=settings["name"],
            )
            if not fit.success and fit.nit < 799:
                raise RuntimeError(fit.message)
        prepare(storage, j + 1, "cpu", ["train", "validation"])
        result = dict(
            stage=j,
            train=metrics(storage, j + 1, "train"),
            validation=metrics(storage, j + 1, "validation"),
            sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        )
        print("validation metrics", json.dumps(result), flush=True)
        history.append(result)
        atomic(storage / "training.json", history)
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, nargs="?", default=Path("validation"))
    a = parser.parse_args()
    balanced(a.folder)
