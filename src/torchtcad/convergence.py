"""Numerical convergence studies for terminal observables.

The thresholds are chosen by the user. A pass means agreement between
specified discrete solves and gives no bound on error to a real process.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .dataset import atomic
from .device import Device
from .metrics import metrics
from .results import metadata
from .solver import simulate


def _compare(a, b, atol, rtol):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.size == 0 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Incompatible or nonfinite observable")
    delta = abs(a - b)
    scaled = delta / (atol + rtol * abs(b))
    norm = float(np.linalg.norm(b))
    return dict(
        passed=bool(scaled.max() <= 1.0),
        max_abs=float(delta.max()),
        reference_L2=float(norm),
        relative_L2=float(np.linalg.norm(delta) / norm) if norm else None,
        worst_index=[int(i) for i in np.unravel_index(scaled.argmax(), a.shape)],
        worst_multiple_of_tolerance=float(scaled.max()),
        atol=float(atol),
        rtol=float(rtol),
    )


def compare(
    candidate,
    reference,
    *,
    rtol=0.02,
    current_atol_A=1.0e-17,
    charge_atol_C=1.0e-22,
    admittance_atol_S=1.0e-13,
):
    """Compare two accepted solves at the same ordered DC biases and AC excitations."""
    for v in (rtol, current_atol_A, charge_atol_C, admittance_atol_S):
        if not np.isfinite(v) or v <= 0:
            raise ValueError("Use positive finite acceptance thresholds")
    if not candidate.ok or not reference.ok:
        raise ValueError("Conservation or convergence failure")
    if candidate.device.terminals != reference.device.terminals:
        raise ValueError("Electrode order differs")
    if len(candidate.points) != len(reference.points) or len(candidate.ac) != len(reference.ac):
        raise ValueError("Different number of DC or AC points")
    obs = {}
    for term in candidate.device.terminals:
        if not np.allclose(candidate.voltage(term), reference.voltage(term), atol=1.0e-12, rtol=0):
            raise ValueError("Different bias points")
        obs[term + "_A"] = _compare(
            candidate.current(term), reference.current(term), current_atol_A, rtol
        )
        obs[term + "_C"] = _compare(candidate.charge(term), reference.charge(term), charge_atol_C, rtol)
    if candidate.ac:

        def Y(r):
            return np.array([p["G_S"] for p in r.ac]) + 1j * np.array([p["B_S"] for p in r.ac])

        for a, b in zip(candidate.ac, reference.ac):
            if any(a[k] != b[k] for k in ("point", "frequency_Hz", "terminals")):
                raise ValueError("Different AC excitations")
        obs["Y_S"] = _compare(Y(candidate), Y(reference), admittance_atol_S, rtol)
    return dict(
        passed=all(o["passed"] for o in obs.values()),
        observables=obs,
        candidate_id=candidate.device.id,
        reference_id=reference.device.id,
    )


def refinement(
    factory,
    resolutions,
    *,
    folder=None,
    backend="cpu",
    spec=None,
    frequencies=None,
    rtol=0.02,
    current_atol_A=1.0e-17,
    charge_atol_C=1.0e-22,
    admittance_atol_S=1.0e-13,
    consecutive=1,
    **solver_options,
):
    """Call factory(scale) once per ordered scale. Keep the same physics and sweep.

    A factory may construct any Device, including a family of imported meshes.
    No interpolation or reordering of the bias points is performed.
    """
    levels = list(map(float, resolutions))
    if len(levels) < 2 or not np.isfinite(levels).all() or levels[0] <= 0 or min(np.diff(levels)) <= 0:
        raise ValueError("Supply at least two positive, increasing mesh scales")
    if not isinstance(consecutive, int) or not 1 <= consecutive < len(levels):
        raise ValueError("consecutive must be in [1, number of levels - 1]")
    out = Path(folder) if folder is not None else None
    if out:
        out.mkdir(parents=True, exist_ok=False)
    report = dict(
        schema="torchtcad.refinement/1",
        provenance=metadata(),
        levels=[],
        comparisons=[],
        required_consecutive=consecutive,
        complete=False,
        ok=False,
        scope="Agreement of terminal observables on successive grids. No process qualification.",
    )
    solver_options.setdefault("keep_fields", False)
    solver_options.setdefault("strict", True)
    if solver_options.get("learned"):
        raise ValueError("Refinement requires a model defined on all grids")
    previous = None
    for index, scale in enumerate(levels):
        d = factory(scale)
        if not isinstance(d, Device):
            raise TypeError("The refinement factory must return a Device")
        r = simulate(d, spec, frequencies=frequencies, backend=backend, **solver_options)
        if not r.ok:
            raise ValueError("Quarantined level")
        if previous is not None:
            if r.mesh.n <= previous.mesh.n:
                raise ValueError("Each level must add nodes")
            report["comparisons"].append(
                compare(
                    previous,
                    r,
                    rtol=rtol,
                    current_atol_A=current_atol_A,
                    charge_atol_C=charge_atol_C,
                    admittance_atol_S=admittance_atol_S,
                )
            )
        report["levels"].append(
            dict(
                scale=scale,
                device_id=d.id,
                nodes=r.mesh.n,
                metrics=metrics(r),
                max_KCL_A=max(a["kcl_A"] for a in r.points),
                max_gauss_C=max(a["gauss_C"] for a in r.points),
            )
        )
        if out:
            r.save(out / f"level_{index:02d}")
            atomic(out / "refinement.json", report)
        previous = r
    report.update(complete=True, ok=all(p["passed"] for p in report["comparisons"][-consecutive:]))
    if out:
        atomic(out / "refinement.json", report)
    return report


def template_study(template, resolutions, **kwargs):
    from .commands import TEMPLATES

    if isinstance(template, str):
        if template in TEMPLATES:
            template = {"template": template}
        else:
            template = json.loads(Path(template).read_text(encoding="utf-8-sig"))
    if (
        not isinstance(template, dict)
        or "template" not in template
        or template["template"] == "splg-gaa"
    ):
        raise ValueError("Use a parameterized template or supply a custom Python refinement factory")

    def make(scale):
        par = {**template.get("parameters", {}), "resolution": scale}
        return Device.from_dict({**template, "parameters": par})

    return refinement(make, resolutions, **kwargs)
