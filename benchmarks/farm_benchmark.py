"""Warm throughput for two distinct independent workers with repeated cases.

Use --devices cuda:0 other-host/cuda:0. The second machine must have the
same package on PATH and use a trusted preconfigured SSH host alias.
"""

import argparse
import json
import random
import tempfile
import time
from pathlib import Path
from statistics import median

import numpy as np

from torchtcad import batch
from torchtcad.dataset import atomic, combine
from torchtcad.distributed import ChildRank


class Borrow:
    """Use an already provisioned rank without shutting it down."""

    def __init__(self, rank):
        self.r = rank
        self.meta = rank.meta
        self.sent = 0
        self.received = 0

    def request(self, method, payload):
        a, b = self.r.sent, self.r.received
        data = self.r.request(method, payload)
        self.sent += self.r.sent - a
        self.received += self.r.received - b
        return data

    def close(self):
        pass


def bench(workers, output, repeat=3, resolution=1.4, devices=12):
    if len(workers) != 2 or repeat <= 0 or devices < 2:
        raise ValueError("Provide two distinct workers and multiple cases")
    output = Path(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".farm-") as session:
        root = Path(session)

        def trial(tags, idx, count):
            path = root / str(idx)
            start = time.perf_counter()
            manifest = dict(
                template="gaa",
                parameters=dict(steps=15, resolution=resolution, channel_intervals=8),
                grid=dict(length_nm=np.linspace(14.0, 24.0, count).tolist()),
            )
            report = batch(
                manifest, path, devices=tags, connect=lambda name: Borrow(workers[name]), dynamic=True
            )
            saved = combine(path, path / "all.csv")
            wall = time.perf_counter() - start
            if (
                saved["devices"] != count
                or report["accepted"] != count
                or saved["exported_rows"] != count * 15
            ):
                raise ValueError(report)
            transfer = []
            for row in report["records"]:
                result = json.loads((path / row["id"] / "result.json").read_bytes())
                transfer.append([v["I_A"]["drain"] for v in result["points"]])
            return dict(
                t_s=wall,
                n=count,
                solved=[r["cases"] for r in report["slots"]],
                tx=sum(r["bytes_sent"] for r in report["slots"]),
                rx=sum(r["bytes_received"] for r in report["slots"]),
                nodes=result["mesh"]["nodes"],
                id_A=transfer,
            )

        tags = list(workers)
        settings = dict(first=tags[:1], second=tags[1:], both=tags)
        # Separate warm-up on each machine, including a complete sweep and file checks.
        for i, t in enumerate(tags):
            trial([t], "warm" + str(i), 2)
        out = dict(
            workers=[w.meta for w in workers.values()],
            repeats=repeat,
            structures=devices,
            bias_points=15,
            raw=[],
            resolution=resolution,
            method="Warm ranks. Full grid construction and solve, central file transfer, checksum validation and CSV included. Worker start and environment installation excluded.",
        )
        rng = random.Random(25122)
        reference = None
        for j in range(repeat):
            order = list(settings)
            rng.shuffle(order)
            for key in order:
                run = trial(settings[key], j * 3 + order.index(key), devices)
                ids = np.asarray(run.pop("id_A"))
                if reference is None:
                    reference = ids
                    out["reference_id_A"] = ids.tolist()
                mismatch = float(np.max(np.abs(ids / reference - 1)))
                if mismatch > 1.0e-6:
                    raise ValueError("Current mismatch")
                out["raw"].append(dict(assignment=key, repeat=j, max_rel_I=mismatch, **run))
                print(j, key, run["solved"], round(run["t_s"], 4), mismatch, flush=True)
                atomic(output.with_suffix(".partial"), out)
        t = {k: median(v["t_s"] for v in out["raw"] if v["assignment"] == k) for k in settings}
        out.update(
            medians_s=t,
            speed_vs_faster_single=min(t["first"], t["second"]) / t["both"],
            samples_per_hour={k: devices * 3600 / v for k, v in t.items()},
        )
        print(t, out["speed_vs_faster_single"], flush=True)
        atomic(output, out)
        output.with_suffix(".partial").unlink()
        return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--devices", nargs=2, required=True)
    p.add_argument("--output", default="validation/farm_network.json")
    p.add_argument("--count", type=int, default=12)
    p.add_argument("--resolution", type=float, default=1.4)
    p.add_argument("--repeat", type=int, default=3)
    a = p.parse_args()
    pool = {}
    try:
        for j, t in enumerate(a.devices):
            pool["rank" + str(j) + "/cuda:0"] = ChildRank(t)
        bench(pool, a.output, a.repeat, a.resolution, a.count)
    finally:
        for worker in pool.values():
            worker.close()
