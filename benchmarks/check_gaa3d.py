"""Cold bulk OFF solve followed by full nonlinear corrections with tunneling.

Run from an installed wheel. Pick full explicitly on a large workstation.
The control values are numerical regression cases.
"""

from __future__ import annotations
import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from torchtcad import GAA3D, citation, load
from torchtcad.device import dumpable
from torchtcad.results import verify

OFF = {
    "control": [3.66818573437e-11, 8.93580468888e-11],
    "full": [3.31981478110e-11, 8.35847717901e-11],
}


def run(folder, grid, backend):
    folder.mkdir(parents=True, exist_ok=False)
    records = {}
    base = GAA3D(grid=grid, body="bulk")
    seed = None
    for leakage, ref in zip(("off", "both"), OFF[grid]):
        t = perf_counter()
        r = replace(base, leakage=leakage).solve(
            0.0, drain_V=0.70, backend=backend, keep_fields=True, seed=seed
        )
        elapsed = perf_counter() - t
        row = r.points[0]
        if not r.ok or not np.isclose(r.current()[0], ref, rtol=1e-5, atol=1e-21):
            raise RuntimeError(f"OFF regression failed for {leakage}")
        root = r.save(folder / leakage)
        verify(root)
        records[leakage] = dict(
            seconds=elapsed,
            restarted=seed is not None,
            Id_A=row["I_A"]["drain"],
            Igate_A=row["I_A"]["gate"],
            Ibackside_A=row["I_A"]["body"],
            Ilateral_A=row["body_cut_A"],
            I_sheet_A=row["sheet_A"],
            pair_generation_equivalent_A=row["pair_gen_A"],
            kcl_A=row["kcl_A"],
            cut_error_A=row["cut_error_A"],
            unknowns=r.stats["gaa3d"]["degrees_of_freedom"],
        )
        print(leakage, records[leakage], flush=True)
        if leakage == "off":
            del r
            seed = load(root)
        else:
            r.export_html(folder / "gate-and-body.html")
    data = dict(
        backend=backend, grid=grid, gate_V=0.0, drain_V=0.70, citation=citation(), cases=records
    )
    (folder / "checks.json").write_text(
        json.dumps(data, default=dumpable, allow_nan=False, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--backend", choices=["cpu", "cuda"], default="cuda")
    cli.add_argument("--grid", choices=["control", "full"], default="control")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(args.out, args.grid, args.backend)
