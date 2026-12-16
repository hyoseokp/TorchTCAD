import csv
import re
import sys
from pathlib import Path

import numpy as np

folder = Path(sys.argv[1])


def read(d):
    body = (folder / "temp/ihp" / (d["sha256"] + ".mdm")).read_text(encoding="latin-1")
    for bl in re.findall(r"BEGIN_DB(.*?)END_DB", body, flags=re.S):
        vars = dict((k, float(v)) for k, v in re.findall(r"ICCAP_VAR\s+(\w+)\s+(\S+)", bl))
        if vars.get("vb", 0) == 0 and vars.get("vs", 0) == 0:
            table = np.array(
                [
                    list(map(float, line.split()))
                    for line in bl.splitlines()
                    if len(line.split()) and line.strip()[0] in "0123456789-+."
                ]
            )
            yield vars, table


def main():
    catalog = list(csv.DictReader((folder / "ihp_catalog.csv").open()))
    rows = []
    for d in catalog:
        if (
            d["sweep"] != "dc_idvg"
            or float(d["W_um"]) != 10
            or float(d["L_um"]) not in [0.13, 0.15, 0.18, 0.5, 1.2, 2.0, 5.0, 10.0]
        ):
            continue
        for v, t in read(d):
            for r in t:
                rows.append(
                    dict(
                        W_um=d["W_um"],
                        L_um=d["L_um"],
                        polarity=d["polarity"],
                        Vd=v["vd"],
                        Vg=float(r[0]),
                        Id=float(r[1]),
                        temperature_C=d["temperature_C"],
                        source=d["url"],
                        sha256=d["sha256"],
                    )
                )
    with open("validation/ihp_extract.csv", "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(len(rows))


if __name__ == "__main__":
    main()
