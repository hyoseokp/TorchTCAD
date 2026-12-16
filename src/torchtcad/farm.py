"""Independent DC/AC cases over authenticated local or SSH stdio ranks.

The coordinator retains all run directories. A worker only receives a
resolved numeric device deck and built-in solver options. Paths, Python
callbacks and pickled objects are never sent.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Queue

import numpy as np

from .device import Device, canonical
from .results import core_hash, save, verify
from .solver import Options, simulate

_FILES = {
    "manifest.json",
    "result.json",
    "dc.csv",
    "ac.csv",
    "fields.npz",
    "newton.json",
    "device.json",
}


def solve_payload(backend, values):
    if set(values) != {"deck"}:
        raise ValueError("Expected one case")
    body = json.loads(values["deck"].tobytes().decode("utf8"))
    if set(body) != {"device", "options", "frequencies", "engine"}:
        raise ValueError("Unexpected request fields")
    if body["engine"] != core_hash():
        raise ValueError("Mismatched coordinator and worker source")
    dev = Device.from_dict(body["device"])
    options = Options(backend=backend, **body["options"])
    result = simulate(dev, frequencies=body["frequencies"], options=options)
    with tempfile.TemporaryDirectory(prefix="torchtcad-job-") as scratch:
        out = save(result, Path(scratch) / "run")
        manifest = verify(out)
        names = set(manifest["sha256"]) | {"manifest.json"}
        files = {k: np.frombuffer((out / k).read_bytes(), np.uint8) for k in sorted(names)}
        if sum(x.size for x in files.values()) > 1_900_000_000:
            raise ValueError(
                "Remote case exceeds transfer budget. Use a file-system shard or disable field export."
            )
        return files


def _receive(folder, response, case):
    if not set(response) <= _FILES or "manifest.json" not in response:
        raise ValueError("Invalid run packet")
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".incoming-") as tmp:
        root = Path(tmp) / "run"
        root.mkdir()
        for name, array in response.items():
            if array.ndim != 1 or array.dtype != np.uint8:
                raise ValueError("Invalid payload")
            (root / name).write_bytes(array.tobytes())
        index = verify(root)
        if set(response) != set(index["sha256"]) | {"manifest.json"}:
            raise ValueError("File count mismatch")
        if index["source_sha256"] != core_hash() or index["device_id"] != case["device_id"]:
            raise ValueError("Worker result mismatch")
        info = json.loads((root / "result.json").read_text(encoding="utf8"))
        if len(info["points"]) != case["points"]:
            raise ValueError("Missing DC result")
        if folder.exists():
            raise FileExistsError(folder)
        os.rename(root, folder)
        return info, index


def schedule(root, cases, devices, opts, frequencies, *, connect=None):
    """One persistent rank per slot. The first available rank takes the next case."""
    from .dataset import atomic
    from .distributed import ChildRank

    root = Path(root)
    connect = connect or ChildRank
    pending = Queue()
    cached = []
    for i, case in cases:
        key = case["id"]
        path = root / key
        if not path.exists():
            pending.put((i, case))
            continue
        row = dict(index=i, id=key, worker="cache", slot=None, status="failed")
        try:
            doc = verify(path)
            data = json.loads((path / "result.json").read_text(encoding="utf8"))
            if doc["device_id"] != case["device_id"] or doc["source_sha256"] != core_hash():
                raise ValueError("Incompatible run")
            if len(data["points"]) != case["points"]:
                raise ValueError("Incomplete cache entry")
            row.update(status=doc["status"], metrics=data["metrics"], cached=True)
        except Exception as e:
            row.update(error=str(e), exception=type(e).__name__)
        cached.append(row)
    if pending.empty():
        return cached, []

    def process(slot, worker):
        rank = None
        accepted = []
        information = dict(slot=slot, worker=worker, cases=0)
        try:
            rank = connect(worker)
            information.update(engine=rank.meta)
            if rank.meta.get("source_sha256") != core_hash():
                raise ValueError("Use identical TorchTCAD sources on all workers")
            while True:
                try:
                    i, case = pending.get_nowait()
                except Empty:
                    break
                key = case["id"]
                start = time.perf_counter()
                receipt = dict(index=i, id=key, worker=worker, slot=slot, status="failed", cached=False)
                try:
                    deck = Device.from_dict(case["device"]).to_dict()
                    msg = canonical(
                        dict(device=deck, options=opts, frequencies=frequencies, engine=core_hash())
                    ).encode("utf-8")
                    answer = rank.request("sweep", {"deck": np.frombuffer(msg, np.uint8)})
                    content, doc = _receive(root / key, answer, case)
                    receipt.update(
                        status=doc["status"],
                        metrics=content["metrics"],
                        steps=content["stats"]["linear_solves"],
                    )
                except Exception as e:
                    receipt.update(error=str(e), exception=type(e).__name__)
                receipt["elapsed_s"] = time.perf_counter() - start
                atomic(root / "receipts" / (key + ".json"), receipt)
                accepted.append(receipt)
                information["cases"] += 1
                if receipt.get("exception") in ("BrokenPipeError", "EOFError", "ConnectionError"):
                    break
        except Exception as exc:
            information["error"] = str(exc)
        finally:
            if rank:
                information.update(bytes_received=rank.received, bytes_sent=rank.sent)
                rank.close()
        return accepted, information

    slots = []
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        jobs = [pool.submit(process, j, d) for j, d in enumerate(devices)]
        for job in jobs:
            items, info = job.result()
            cached.extend(items)
            slots.append(info)
    while not pending.empty():
        i, row = pending.get_nowait()
        cached.append(
            dict(
                index=i,
                id=row["id"],
                worker=None,
                slot=None,
                status="failed",
                error="No available rank",
            )
        )
    return cached, slots
