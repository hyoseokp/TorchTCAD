"""Exercise the bundled decks end to end, including a reload and consensus checks."""

import argparse
import json
import sys
import time
from importlib import resources
from pathlib import Path

import numpy as np

from torchtcad import Device, simulate
from torchtcad.convergence import compare
from torchtcad.dataset import atomic
from torchtcad.device import bias_points
from torchtcad.metrics import metrics
from torchtcad.results import load, metadata, save, verify

NAMES = ["diode", "custom", "moscap", "planar", "finfet", "gaa", "idvd", "stack", "wire"]


def run(dir, backend):
    dir.mkdir(parents=True, exist_ok=True)
    report = {"metadata": metadata(), "backend": backend, "examples": {}}
    for key in NAMES:
        start = time.perf_counter()
        desc = (
            resources.files("torchtcad")
            .joinpath("examples")
            .joinpath(key + ".json")
            .read_text(encoding="utf-8")
        )
        d = Device.from_dict(json.loads(desc))
        item = {}
        try:
            out = dir / key
            freq = [1.0e6]
            expected = len(bias_points(d))
            if out.exists():
                if verify(out)["source_sha256"] != report["metadata"]["source_sha256"]:
                    raise ValueError("Stale example")
                result = load(out)
            else:
                result = simulate(d, frequencies=freq, backend=backend, strict=True)
                save(result, out)
            if verify(out)["status"] != "accepted":
                raise ValueError("Quarantined")
            check = load(out)
            assert len(check.points) == len(check.ac) == len(check.fields) == expected
            assert check.stats["backend"] == backend
            assert compare(check, result, rtol=1.0e-10)["passed"]
            if key in ["gaa", "finfet", "planar", "stack"]:
                sign = 1.0 if key != "planar" else -1.0
                assert np.all(sign * result.current() > 0)
                assert abs(result.current()[-1]) > abs(result.current()[0])
            item = dict(
                ok=True,
                nodes=result.mesh.n,
                points=expected,
                metrics=metrics(result),
                max_current_imbalance=max(t["kcl_A"] for t in result.points),
                max_ac_KCL_S=max(t["kcl_S"] for t in result.ac),
                device_sha256=result.device.id,
                manifest=verify(out)["sha256"],
                seconds=time.perf_counter() - start,
            )
            print(key, item["nodes"], expected, "accepted", item["seconds"], flush=True)
        except Exception as e:
            item = dict(ok=False, error=str(e), exception=type(e).__name__)
            print("FAILED", key, item, flush=True)
        report["examples"][key] = item
        atomic(dir / "index.json", report)
    return all(t["ok"] for t in report["examples"].values())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("validation/examples"))
    p.add_argument("--backend", choices=["cpu", "cuda"], default="cuda")
    a = p.parse_args()
    sys.exit(0 if run(a.out, a.backend) else 2)
