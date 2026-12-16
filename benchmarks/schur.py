import json

import numpy as np

from torchtcad.distributed import Subdomain
from torchtcad.solver import simulate
from torchtcad.templates import example


def run(d, p, ranks):
    a = simulate(d, p, ranks=ranks)
    b = simulate(d, p)
    info = a.stats["domain"]
    info["rel_current"] = float(np.linalg.norm(a.current() - b.current()) / np.linalg.norm(b.current()))
    info["field_abs_V"] = float(np.max(abs(a.fields[-1]["phi_V"] - b.fields[-1]["phi_V"])))
    info["drain_A"] = a.current().tolist()
    info["accepted"] = a.ok
    print(info, flush=True)
    assert info["rel_current"] < 2e-6 and info["field_abs_V"] < 1.0e-7 and a.ok
    return info


if __name__ == "__main__":
    p = [dict(drain=0.08, gate=v) for v in (0.1, 0.3)]
    d = example("gaa", resolution=0.5)
    result = []
    for workers in [[Subdomain(), Subdomain()], ["cpu", "cpu"], ["cpu", "cuda:0"]]:
        result.append(run(d, p, workers))
    open("validation/schur.json", "w").write(json.dumps(result, indent=2))
