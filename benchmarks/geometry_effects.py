"""Local physical-geometry intervention study without any neural correction."""

from __future__ import annotations

import argparse
from pathlib import Path

from geometry_dataset import RANGES, deck

from torchtcad.dataset import atomic
from torchtcad.results import metadata
from torchtcad.sensitivity import perturb, terminal_gradient
from torchtcad.solver import Simulation


def solve(geometry, res, backend, sensitivity=False):
    def build(**values):
        return deck(values, res, 0.7)

    d = build(**geometry)
    if sensitivity:
        ops = perturb(build, geometry, {name: 1.0e-4 * (hi - lo) for name, (lo, hi) in RANGES.items()})
    rec = dict(geometry=geometry, device_id=d.id, observables={}, adjoints={}, residuals={})
    with Simulation(
        d, backend=backend, keep_fields=False, strict=True, atol=2.0e-10, rtol=1.0e-10
    ) as s:
        rec.update(nodes=s.mesh.n, backend=backend, gpu=s.stats.get("gpu"), bias=[])
        for vg, name in [(0.0, "off"), (0.7, "on")]:
            s.solve_bias({"drain": 0.7, "gate": vg})
            r = s.record()
            if not r["accepted"]:
                raise RuntimeError(r)
            rec["bias"].append(r)
            for field, t, quantity in [("I_A", "drain", "current"), ("Q_C", "gate", "charge")]:
                label = ("I" if field == "I_A" else "Q") + name
                rec["observables"][label] = r[field][t]
                if sensitivity:
                    grad = terminal_gradient(s, t, ops, kind=quantity)
                    rec["adjoints"][label] = grad["gradient"]
                    rec["residuals"][label] = grad["adjoint_residual"]
    y = rec["observables"]
    y["swing"] = y["Qon"] - y["Qoff"]
    y["delay"] = y["swing"] / y["Ion"]
    if sensitivity:
        g = rec["adjoints"]
        g["swing"] = {k: g["Qon"][k] - g["Qoff"][k] for k in RANGES}
        g["delay"] = {
            k: y["delay"] * (g["swing"][k] / y["swing"] - g["Ion"][k] / y["Ion"]) for k in RANGES
        }
    return rec


def calculate(path, backend):
    path.parent.mkdir(exist_ok=True, parents=True)
    center = {k: (hi + lo) * 0.5 for k, (lo, hi) in RANGES.items()}
    data = dict(
        metadata=metadata(),
        base=center,
        range_nm=RANGES,
        checks=[],
        scope="Static local derivatives at center and a finite design change. One input at a time. Vd=0.70 V. No learned terms.",
    )
    for scale in [1.55, 2.25]:
        base = solve(center, scale, backend, True)
        out = dict(scale=scale, baseline=base, parameters={})
        for k, (lo, hi) in RANGES.items():
            item = {}
            for key, span in [("fd", 0.0002), ("variation", 0.05)]:
                h = (hi - lo) * span
                minus, plus = (solve({**center, k: center[k] + f * h}, scale, backend) for f in (-1, 1))
                metrics = {}
                for target in ["Ion", "Ioff", "swing", "delay"]:
                    a, b = minus["observables"][target], plus["observables"][target]
                    adj = base["adjoints"][target][k]
                    y = base["observables"][target]
                    slope = (b - a) / (2 * h)
                    metrics[target] = dict(
                        lower=a,
                        upper=b,
                        change_percent=100.0 * (b - a) / y,
                        adjoint_per_nm=adj,
                        central_per_nm=slope,
                        normalized_abs_derivative_error=float(abs(slope - adj) * (hi - lo) / y),
                    )
                item[key] = dict(
                    delta_nm=h, lower_id=minus["device_id"], upper_id=plus["device_id"], metrics=metrics
                )
            out["parameters"][k] = item
            print(
                scale,
                k,
                {
                    key: round(col["change_percent"], 5)
                    for key, col in item["variation"]["metrics"].items()
                },
                flush=True,
            )
        data["checks"].append(out)
        atomic(path, data)
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--out", type=Path, default=Path("validation/geometry_effects.json"))
    args = p.parse_args()
    calculate(args.out, args.backend)
