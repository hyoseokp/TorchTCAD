import json

import numpy as np

from torchtcad.small_signal import admittance
from torchtcad.solver import Simulation
from torchtcad.templates import example

results = []
for k, point in [
    ("pn", {"anode": -0.3}),
    ("pn", {"anode": 0.0}),
    ("pn", {"anode": 0.55}),
    ("moscap", {"gate": 0.32}),
    ("planar", {"gate": 0.5, "drain": 0.2}),
    ("gaa", {"gate": 0.3, "drain": 0.15}),
]:
    dev = example(k)
    with Simulation(dev, linear="superlu", atol=5e-11, rtol=1e-11) as s:
        s.solve_bias(point)
        y = admittance(s, [0, 1000, 1e6])
        data = {"device": k, "V": point, "dc": s.record(), "Y0": y[0], "KCL": y[-1]["kcl_S"]}
        I = []
        C = []
        for term in s.op.terminals:
            h = 1.0e-5
            base = s.state.copy()
            for sign in (-1, 1):
                s.state = base.copy()
                s.solve_bias({**point, term: point.get(term, 0.0) + sign * h})
                cur, q = s.op.terminal(s.state.x)
                if sign == -1:
                    c1 = cur
                    q1 = q
                else:
                    I.append((cur - c1) / (2 * h))
                    C.append((q - q1) / (2 * h))
            s.state = base
        for name, vec, mat in [("I", I, y[0]["G_S"]), ("Q", C, y[0]["dQ_dV_F"])]:
            vv = np.array(vec).T
            data[name + "_fd"] = vv.tolist()
            data[name + "_error"] = float(np.linalg.norm(vv - mat) / (np.linalg.norm(mat) + 1e-30))
        print(
            k,
            point,
            "I",
            data["I_error"],
            "Q",
            data["Q_error"],
            "KCL",
            data["KCL"],
            "G",
            y[0]["G_S"][0][0],
            I[0][0],
            flush=True,
        )
        results.append(data)
open("validation/ac_fd.json", "w").write(json.dumps(results, indent=2))
