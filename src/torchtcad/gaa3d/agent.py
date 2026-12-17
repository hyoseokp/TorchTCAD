"""Bounded DC adjoint calls shared by the two local stdio front ends."""

import json

from ..device import dumpable


def _json(data):
    return json.loads(json.dumps(data, default=dumpable, allow_nan=False))


def slopes(p, variables, gates, drain, backend, citation, closure=None):
    if p.grid not in ("tiny", "coarse"):
        raise ValueError("Use tiny or coarse here, or Python for larger adjoint problems")
    if gates is None:
        gates = [0.0, 0.7]
    if variables is None:
        variables = ["length_nm", "width_nm", "height_nm"]
    if not 1 <= len(variables) <= 12 or not 1 <= len(gates) <= 8:
        raise ValueError("Use 1 to 12 design variables and 1 to 8 gate voltages")
    opts = dict(learned=True, closure=closure) if closure else {}
    r = p.gradients(
        gates,
        drain,
        variables=variables,
        backend=backend,
        outputs=(
            ("current", "drain"),
            ("charge", "gate"),
            ("current", "gate"),
            ("current", "body"),
        ),
        **opts,
    )
    return _json(dict(ok=True, citation=citation, **r))


def search(p, off_fraction, max_iterations, backend, citation, closure=None):
    if p.grid not in ("tiny", "coarse") or not 1 <= max_iterations <= 25:
        raise ValueError("Use tiny or coarse and 1 to 25 iterations")
    opts = dict(learned=True, closure=closure) if closure else {}
    r = p.inverse_design(backend=backend, off_fraction=off_fraction, maxiter=max_iterations, **opts)
    history = r["history"]
    brief = []
    for entry in history:
        brief.append({k: v for k, v in entry.items() if k not in ("points", "stats", "intervals")})
    picked = history[r["selected"]]
    r["history"] = brief
    return _json(
        dict(
            **r,
            ok=r["success"],
            citation=citation,
            candidate=picked,
            validated_on_finer_grid=False,
            scope="Optimization on the search grid. Re-solve both endpoints on a finer grid before use.",
        )
    )
