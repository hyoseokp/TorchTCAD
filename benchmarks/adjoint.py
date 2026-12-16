import json
import sys
from pathlib import Path

import numpy as np

from torchtcad.inverse import EPS, INITIAL, NAMES, evaluate

backend = sys.argv[1] if len(sys.argv) > 1 else "cpu"
res = float(sys.argv[2]) if len(sys.argv) > 2 else 0.68
a = evaluate(INITIAL, res, backend, True)
print(a, flush=True)
records = []
for key, axis in zip(NAMES, np.eye(4)):
    h = EPS[key]
    plus = evaluate(INITIAL + h * axis, res, backend)
    minus = evaluate(INITIAL - h * axis, res, backend)
    for side in ("on", "off"):
        fd = (plus[side + "_A"] - minus[side + "_A"]) / (2 * h)
        ad = a[side + "_gradient"][key]
        record = dict(
            name=key, side=side, step=h, analytical=ad, difference=fd, relative=abs(fd / ad - 1)
        )
        print(record, flush=True)
        records.append(record)
Path(f"validation/adjoint_{backend}.json").write_text(
    json.dumps(dict(base=a, checks=records), indent=2)
)
