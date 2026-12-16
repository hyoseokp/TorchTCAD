"""Check pinned IHP public MDM sources, Python 3.10+, standard library.
Source list originally located via ACMmodel/ACM-MOSFET-models,
colab/ACM3_Parameter_Extraction.ipynb (ihp_examples.json).
Run: python ihp_audit.py [optional-cache-directory]
Creates ihp_catalog.csv beside the script. No simulation or curve fitting.
"""

import csv
import hashlib
import math
import re
import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

base = Path(__file__).resolve().parent
prefix = (
    "https://raw.githubusercontent.com/IHP-GmbH/IHP-Open-PDK/"
    "5e6d592e4002946a4616f798c357f0f3c06cf3b6/ihp-sg13g2/libs.doc/meas/MOS/"
)
cache = Path(sys.argv[1]) if len(sys.argv) > 1 else None
if cache:
    cache.mkdir(exist_ok=True, parents=True)


def read_file(meta):
    url = meta["raw_url"]
    digest = meta["sha256"]
    if not url.startswith(prefix) or not re.fullmatch("[a-f0-9]{64}", digest):
        raise ValueError("Unexpected data source")
    path = cache / (digest + ".mdm") if cache else None
    for trial in range(4):
        try:
            if path and path.is_file():
                data = path.read_bytes()
            else:
                with urllib.request.urlopen(url, timeout=16) as response:
                    data = response.read(4000000)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("SHA-256 mismatch")
            if path and not path.exists():
                path.write_bytes(data)
            return data.decode("latin-1")
        except OSError:
            if trial == 3:
                raise
            time.sleep(1.5**trial)


def to_um(s):
    m = re.fullmatch(r"([-+0-9.eE]+)([unm]?)", s)
    return float(m[1]) * dict(u=1, n=0.001, m=1000).get(m[2], 1e6)


def inspect(meta):
    data = read_file(meta)
    header = data.split("END_HEADER")[0]
    values = dict(re.findall(r'^\s*(\S+)\s+"([^"]*)"', header, re.M))
    issues = []
    for name in ("W", "L"):
        if not math.isclose(to_um(values["MAIN." + name]), float(meta[name + "_um"]), rel_tol=1e-7):
            issues.append(name)
    setup = values["MASTER_SETUP_TYPE"].strip("~")
    is_vth = meta["sweep"] == "dc_idvd_vth"
    expected = "dc_idvd" if is_vth else meta["sweep"]
    if setup != expected:
        issues.append("setup")
    if is_vth and not values.get("LISTVT_VALUE", "").strip():
        issues.append("vth_tag")
    axis = "vg" if expected == "dc_idvg" else "vd"
    if float(values["TEMP"]) != 27:
        issues.append("temperature")
    if float(values["TYPE"]) != {"nmos": 1, "pmos": -1}[meta["polarity"]]:
        issues.append("polarity")
    blocks = re.findall(r"BEGIN_DB(.*?)END_DB", data, re.S)
    if not blocks or len(blocks) != data.count("BEGIN_DB"):
        issues.append("blocks")
    n = 0
    for block in blocks:
        cols = None
        count = 0
        for line in block.strip().splitlines():
            line = line.strip()
            if not line or line.startswith(("ICCAP_", "!")):
                continue
            if line.startswith("#"):
                cols = line[1:].split()
                if cols[0] != axis or "id" not in cols:
                    issues.append("id")
                continue
            row = line.split()
            if cols is None or len(row) != len(cols) or not all(math.isfinite(float(x)) for x in row):
                issues.append("row")
            count += 1
        if count == 0:
            issues.append("empty")
        n += count
    return dict(
        polarity=meta["polarity"],
        W_um=meta["W_um"],
        L_um=meta["L_um"],
        sweep=meta["sweep"],
        header_setup=setup,
        axis=axis,
        temperature_C=float(values["TEMP"]),
        blocks=len(blocks),
        rows=n,
        check="|".join(sorted(set(issues))) or "OK",
        url=meta["raw_url"]
        .replace("raw.githubusercontent.com", "github.com")
        .replace("/5e6d59", "/blob/5e6d59"),
        sha256=meta["sha256"],
    )


if __name__ == "__main__":
    with (base / "ihp_sources.csv").open(encoding="utf-8-sig") as f:
        items = list(csv.DictReader(f))
    assert len({r["sha256"] for r in items}) == len(items) == 228
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(inspect, items))
    temp_file = base / "ihp_catalog.tmp"
    with temp_file.open("w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(results[0]))
        wr.writeheader()
        wr.writerows(results)
    temp_file.replace(base / "ihp_catalog.csv")
    print("File checks:", Counter(r["check"] for r in results))
    for kind in sorted({r["sweep"] for r in results}):
        batch = [r for r in results if r["sweep"] == kind]
        print(kind, len(batch), sum(r["blocks"] for r in batch), sum(r["rows"] for r in batch))
    if any(r["check"] != "OK" for r in results):
        sys.exit(1)
