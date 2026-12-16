"""Independent DEVSIM comparison for a full I-V and two AC frequencies."""

import json
import sys
from pathlib import Path

import numpy as np

from torchtcad.solver import simulate
from torchtcad.templates import pn


def compare(ref, backend="cpu"):
    d = pn(intervals=ref["n_cells"])
    r = simulate(d, backend=backend, frequencies=[1000.0, 1.0e6])
    A = d.area_nm2 * 1.0e-14
    rows = []
    for i, row in enumerate(ref["rows"]):
        v = r.points[i]["V"]["anode"]
        if not abs(v - row["V"]) < 1.0e-10:
            raise ValueError("Bias mismatch")
        j = r.current("anode")[i] / A
        rowout = {"V": v, "J": j, "ref_J": row["J_a_A_cm2"], "KCL_A": r.points[i]["kcl_A"]}
        for k, s in enumerate(row["ac"]):
            y = r.ac[2 * i + k]
            rowout.update(
                {
                    f"C{k}": y["C_F"][0][0] / A,
                    f"ref_C{k}": s["C_F_cm2"],
                    f"G{k}": y["G_S"][0][0] / A,
                    f"ref_G{k}": s["G_S_cm2"],
                    f"KCL_S{k}": y["kcl_S"],
                }
            )
        rows.append(rowout)
    diff = {}
    for name in ["J", "C0", "C1", "G0", "G1"]:
        x, y = np.array([[row[name], row["ref_" + name]] for row in rows]).T
        diff[name] = dict(
            max_abs=float(abs(x - y).max()),
            max_relative=float(np.max(abs((x[y != 0] - y[y != 0]) / y[y != 0]))),
            rel_l2=float(np.linalg.norm(x - y) / np.linalg.norm(y)),
        )
    return dict(ref_version=ref["version"], backend=backend, errors=diff, rows=rows)


if __name__ == "__main__":
    ref = json.loads(Path(sys.argv[1]).read_text())
    result = compare(ref, sys.argv[3] if len(sys.argv) > 3 else "cpu")
    print(json.dumps(result["errors"], indent=2))
    print("sample", result["rows"][-1])
    Path(sys.argv[2]).write_text(json.dumps(result, indent=2), encoding="utf8")
