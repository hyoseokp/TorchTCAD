"""Resolve a small body-current slope with independent DC states."""

from __future__ import annotations

import argparse
import json

from torchtcad import GAA3D, Simulation


def check(backend):
    p = GAA3D(grid="coarse", leakage="both")
    gate, drain = 0.33, 0.7
    ref = p.gradients(
        gate,
        drain,
        backend=backend,
        outputs=(("current", "body"),),
        variables=("gate_shift_V", "drain_shift_V", "source_shift_V", "body_shift_V"),
    )
    jac = ref["points"][0]["sensitivities"][0]["gradient"]
    analytic = jac["body_shift_V"]
    checks = []
    # Construct a new session for BOTH signs. An inherited DC state
    # can dominate a response on the scale of attoamperes.
    for step in [2e-4, 1e-4, 2e-5]:
        pair = []
        for sign in (-1, 1):
            with Simulation(p.device(), backend=backend, strict=True, keep_fields=False) as s:
                s.solve_bias(dict(gate=gate, drain=drain, body=sign * step))
                point = s.record()
                if not point["accepted"]:
                    raise ArithmeticError("Unaccepted voltage perturbation")
                pair.append(point["I_A"]["body"])
        direct = (pair[1] - pair[0]) / (2 * step)
        checks.append(
            dict(
                step_V=step, currents_A=pair, central_S=direct, relative=abs(direct / analytic - 1)
            )
        )
    extrapolated = (4 * checks[1]["central_S"] - checks[0]["central_S"]) / 3
    return dict(
        gate_V=gate,
        drain_V=drain,
        adjoint_S=analytic,
        checks=checks,
        richardson_S=extrapolated,
        relative=abs(extrapolated / analytic - 1),
        gauge_error=abs(sum(jac.values())) / max(abs(v) for v in jac.values()),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    result = check(ap.parse_args().backend)
    print(json.dumps(result, allow_nan=False, indent=2))
    if result["relative"] > 1e-4 or result["gauge_error"] > 1e-7:
        raise SystemExit(2)
