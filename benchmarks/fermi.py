import json

import numpy as np
from scipy.integrate import quad
from scipy.special import expit

from torchtcad import example, simulate
from torchtcad.statistics import excess, log_fd

check = []
for e in (-25, -12.1225, -0.35, 0.0, 1.33, 12.175, 42.95, 57.729):
    exact = quad(
        lambda x: 4.0 / np.sqrt(np.pi) * x**2 * expit(e - x * x), 0, 12.0, epsabs=1e-28, epsrel=1.0e-12
    )[0]
    check.append([e, float(np.exp(log_fd(e)) / exact - 1), float(excess(log_fd(e))[0] + log_fd(e) - e)])
trials = {}
for label in ["resistor", "pn", "moscap", "gaa"]:
    d = example(label, resolution=0.51)
    d.model["statistics"] = "fermi"
    p = (
        [{"anode": 0.15}]
        if label == "pn"
        else [dict(gate=0.5)]
        if label == "moscap"
        else [dict(drain=0.12, gate=0.6)]
        if label == "gaa"
        else [dict(drain=0.1)]
    )
    if label == "gaa":
        d.model["quantum"] = dict(method="dg", penetration_nm=0.45)
    s = simulate(d, p, frequencies=[1e4], linear="superlu")
    print(label, s.ok, s.points[0]["I_A"], s.ac[0]["relative_kcl"], flush=True)
    trials[label] = dict(points=s.points, kcl=s.ac[0]["relative_kcl"])
open("validation/fermi.json", "w").write(json.dumps(dict(integrals=check, cases=trials), indent=2))
