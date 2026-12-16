"""Independent device scheduling with immutable cases, sharding and resume.

Use separate worker processes for CUDA contexts. Receipts are written atomically.
Workers only create new runs, never replace an existing result.
"""

from __future__ import annotations

import csv
import itertools
import json
import multiprocessing
import os
import time
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from .device import Device, canonical, digest
from .results import core_hash, metrics, save, verify
from .solver import Options, simulate


def expand(manifest):
    if not isinstance(manifest, dict):
        raise ValueError("Batch manifest must be an object")
    if "cases" in manifest:
        cases = manifest["cases"]
        if "grid" in manifest:
            raise ValueError("Choose explicit cases or a grid")
        if not cases:
            raise ValueError("Empty cases")
        for case in cases:
            yield case
    else:
        base = manifest["template"]
        grid = manifest.get("grid", {})
        if not isinstance(grid, dict) or any(not isinstance(v, list) or not v for v in grid.values()):
            raise ValueError("Each grid axis needs a list")
        for row in itertools.product(*grid.values()):
            params = {**manifest.get("parameters", {}), **dict(zip(grid, row))}
            case = dict(template=base, parameters=params)
            for key in ("model", "temperature_K", "sweep"):
                if key in manifest:
                    case[key] = manifest[key]
            yield case


def atomic(path, obj):
    temp = path.with_name("." + uuid.uuid4().hex + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False), encoding="utf8")
    for trial in range(10):
        try:
            os.replace(temp, path)
            return
        except PermissionError:
            if trial == 9:
                temp.unlink(missing_ok=True)
                raise
            time.sleep(min(0.01 * 2**trial, 0.25))


def _execute(arg):
    root, slot, worker, rows, opts, frequencies = arg
    root = Path(root)
    if worker.startswith("cuda:"):
        os.environ["CUDA_VISIBLE_DEVICES"] = worker.split(":", 1)[1]
    backend = "cpu" if worker == "cpu" else "cuda"
    summary = []
    for i, case in rows:
        start = time.perf_counter()
        receipt = dict(index=i, status="failed", id=case["id"], worker=worker, slot=slot)
        key = case["id"]
        path = root / key
        try:
            if path.exists():
                manifest = verify(path)
                if (
                    manifest["device_id"] != case["device_id"]
                    or manifest["source_sha256"] != core_hash()
                ):
                    raise ValueError("Incompatible saved case")
                status = manifest["status"]
                metrics0 = json.loads((path / "result.json").read_text(encoding="utf8"))["metrics"]
                receipt.update(status=status, cached=True, metrics=metrics0)
            else:
                d = Device.from_dict(case["device"])
                result = simulate(d, backend=backend, frequencies=frequencies, **opts)
                if len(result.points) != case["points"]:
                    raise ValueError("Incomplete bias sweep")
                save(result, path)
                receipt.update(
                    status=verify(path)["status"],
                    cached=False,
                    metrics=metrics(result),
                    steps=result.stats["linear_solves"],
                )
        except Exception as exc:
            receipt.update(error=str(exc), exception=type(exc).__name__)
        receipt.update(elapsed_s=time.perf_counter() - start)
        atomic(root / "receipts" / (key + ".json"), receipt)
        summary.append(receipt)
    return summary


def batch(
    manifest, directory, devices=None, shard=0, shards=1, callback=None, *, dynamic=False, connect=None
):
    """Each new case is confined to a hash-derived directory under directory."""
    from .device import bias_points

    if not 0 <= shard < shards:
        raise ValueError("Invalid shard rank")
    devices = devices or ["cpu"]
    import re

    if not all(
        re.fullmatch(r"(?:[A-Za-z0-9][A-Za-z0-9_-]*/)?(?:cpu|cuda(?::[0-9]+)?)", v) for v in devices
    ):
        raise ValueError("Use cpu, cuda:N or SSH-alias/cuda:N")
    dynamic = dynamic or connect is not None or any("/" in v for v in devices)
    root = Path(directory).resolve()
    root.mkdir(parents=True, exist_ok=True)
    (root / "receipts").mkdir(exist_ok=True)
    opts = dict(manifest.get("options", {}))
    if "backend" in opts:
        raise ValueError("Select backends with devices")
    opts.setdefault("keep_fields", False)
    Options(**opts)
    frequencies = manifest.get("frequencies_Hz")
    cfg = digest(dict(manifest=manifest, source_sha256=core_hash()))
    lock = root / "dataset.json"
    signature = dict(schema="torchtcad.dataset/1", id=cfg, source_sha256=core_hash(), manifest=manifest)
    if lock.exists():
        if json.loads(lock.read_text(encoding="utf8"))["id"] != cfg:
            raise ValueError("Changed deck or engine. Choose a new dataset folder.")
    else:
        staging = root / ("." + uuid.uuid4().hex + ".json")
        atomic(staging, signature)
        try:
            os.link(staging, lock)
        except FileExistsError:
            pass
        finally:
            staging.unlink(missing_ok=True)
        if json.loads(lock.read_text(encoding="utf8"))["id"] != cfg:
            raise ValueError("Concurrent incompatible dataset")
    cases = []
    invalid = []
    known = set()
    dups = 0
    for i, case in enumerate(expand(manifest)):
        try:
            device = Device.from_dict(case)
            key = digest(dict(ds=cfg, device_id=device.id))[:24]
            if key in known:
                dups += 1
                continue
            known.add(key)
            if i % shards != shard:
                continue
            cases.append(
                (i, dict(id=key, device_id=device.id, device=case, points=len(bias_points(device))))
            )
        except Exception as exc:
            if i % shards == shard:
                invalid.append(dict(index=i, id=digest(case)[:24], status="failed", error=str(exc)))
    begin = time.perf_counter()
    rows = list(invalid)
    args = [
        (str(root), slot, name, cases[slot :: len(devices)], opts, frequencies)
        for slot, name in enumerate(devices)
        if cases[slot :: len(devices)]
    ]
    slots = []
    if dynamic and args:
        from .farm import schedule

        completed, slots = schedule(root, cases, devices, opts, frequencies, connect=connect)
        rows += completed
    elif len(args) == 1 and args[0][2] in ("cpu", "cuda"):
        rows += _execute(args[0])
    elif args:
        # A one-process pool per device prevents GPU context reuse across devices.
        pools = [
            ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"))
            for _ in args
        ]
        try:
            fs = [p.submit(_execute, a) for p, a in zip(pools, args)]
            for f in as_completed(fs):
                rows += f.result()
        finally:
            for p in pools:
                p.shutdown(wait=True, cancel_futures=True)
    rows.sort(key=lambda r: r["index"])
    report = dict(
        id=cfg,
        shard=shard,
        shards=shards,
        slots=slots,
        dynamic=bool(dynamic),
        cases=len(rows),
        duplicate_inputs=dups,
        wall_s=time.perf_counter() - begin,
        accepted=sum(r["status"] == "accepted" for r in rows),
        quarantined=sum(r["status"] == "quarantined" for r in rows),
        failures=sum(r["status"] == "failed" for r in rows),
        cache_hits=sum(r.get("cached", False) for r in rows),
        records=rows,
    )
    atomic(root / f"report-{shard}-of-{shards}.json", report)
    if callback:
        callback(report)
    return report


def combine(directory, output, allow_partial=False):
    """Only independently verified and accepted curves are eligible for training."""
    root = Path(directory)
    ds = json.loads((root / "dataset.json").read_text(encoding="utf8"))
    report = []
    missing = []
    seen = set()
    for i, case in enumerate(expand(ds["manifest"])):
        try:
            dev = Device.from_dict(case)
            key = digest(dict(ds=ds["id"], device_id=dev.id))[:24]
            if key in seen:
                continue
            seen.add(key)
            path = root / key
            m = verify(path)
            if (
                m["status"] != "accepted"
                or m["device_id"] != dev.id
                or m["source_sha256"] != ds["source_sha256"]
            ):
                raise ValueError("Rejected or inconsistent run")
            with (path / "dc.csv").open(encoding="utf8") as f:
                table = list(csv.DictReader(f))
            if not table or not all(p["accepted"] == "True" for p in table):
                raise ValueError("Unverified bias point")
            for point in table:
                report.append(
                    dict(case_id=key, parameters=canonical(dev.metadata.get("parameters", {})), **point)
                )
        except (ValueError, FileNotFoundError, TypeError, KeyError) as err:
            missing.append([i, str(err)])
    if missing and not allow_partial:
        raise ValueError(f"Rejected or missing {len(missing)} cases. Example: {missing[0]}")
    if not report:
        raise ValueError("No accepted results")
    with Path(output).open("x", encoding="utf8", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(itertools.chain.from_iterable(r.keys() for r in report)))
        )
        w.writeheader()
        w.writerows(report)
    return dict(exported_rows=len(report), devices=len({r["case_id"] for r in report}), skipped=missing)
