"""Extract held-out output curves from the separately pinned Id–Vd files."""

import csv
import hashlib
import json
import re
import sys
from pathlib import Path


def outputs(input_dir):
    rows = []
    with (input_dir / "ihp_catalog.csv").open(encoding="utf8") as f:
        for rec in csv.DictReader(f):
            if (
                rec["sweep"] != "dc_idvd"
                or float(rec["W_um"]) != 10
                or float(rec["L_um"]) not in [0.13, 0.15, 0.18, 0.5, 1.2, 2.0, 5.0, 10.0]
            ):
                continue
            filename = input_dir / "temp/ihp" / (rec["sha256"] + ".mdm")
            data = filename.read_bytes()
            if hashlib.sha256(data).hexdigest() != rec["sha256"]:
                raise ValueError("Checksum error")
            for section in re.findall(r"BEGIN_DB(.*?)END_DB", data.decode("latin-1"), flags=re.S):
                params = {k: float(v) for k, v in re.findall(r"ICCAP_VAR\s+(\w+)\s+(\S+)", section)}
                if params.get("vs", 0.0) or params.get("vb", 0.0):
                    continue
                table = [
                    list(map(float, z.split()))
                    for z in section.splitlines()
                    if z.strip() and z.strip()[0] in "0123456789-+."
                ]
                rows.append(
                    dict(
                        polarity=rec["polarity"],
                        W_um=float(rec["W_um"]),
                        L_um=float(rec["L_um"]),
                        vgate=params["vg"],
                        drain=[r[0] for r in table],
                        id_A=[r[1] for r in table],
                        source=rec["url"],
                        sha256=rec["sha256"],
                    )
                )
    return rows


if __name__ == "__main__":
    data = outputs(Path(sys.argv[1]))
    Path("validation/ihp_output_curves.json").write_text(json.dumps(data, indent=2))
    print(len(data), len(data[0]["id_A"]))
