"""Optional activation of leakage from an accepted, matching DC field."""

from dataclasses import replace
from time import perf_counter as now

import numpy as np
from scipy.sparse.linalg import spsolve

from ..solver import NotConverged, State, _add
from .compact import Compact
from .device import configuration


def positive_prediction(s, z, npasses=2):
    """Precondition minority-carrier turn-on with decoupled activity solves.
    No estimate from this stage is ever used as a solution or as the reported current.
    """
    tic = now()
    t = s.op
    t.set_bias(z.bias)
    t.enforce(z.x, z.lo)
    if not hasattr(s, "compact"):
        s.compact = Compact(s)
        s.stats["compact_nnz"] = s.compact.A.nnz
    plan = s.compact
    sweeps = []
    ids = s.additional.free
    for repeat in range(npasses):
        s._evaluate(z)
        M, r = plan.assemble(s, z)
        inc = np.zeros_like(z.x)
        stats = []
        for eq in (1, 2):
            sel = plan.start[ids] + eq
            A = M[sel][:, sel].tocsr()
            b = -r[sel]
            if s.linear == "cudss":
                A.sort_indices()
                x = s._cuda.factor("activity", A, 1).solve(A, b)
            else:
                x = spsolve(A, b)
            if not np.isfinite(x).all():
                raise NotConverged("Nonfinite activity predictor")
            err = np.linalg.norm(A @ x - b) / max(np.linalg.norm(b), 1e-300)
            # At fixed effective potential, changing carrier activity by a
            # relative fraction du corresponds to a log update log(1+du).
            # Clip only trial values, never the electrochemical potentials
            # or residual used by the final coupled Newton solve.
            dx = np.clip(np.log1p(np.maximum(x, -0.99)), -4.0, 50.0)
            if err > 1e-5 or not np.isfinite(err):
                dx *= 0.0
            inc[ids, eq] = dx
            stats.append(
                dict(
                    iter=repeat,
                    carrier=eq,
                    min=float(dx.min()),
                    max=float(dx.max()),
                    rel_residual=float(err if np.isfinite(err) else 1.0e30),
                )
            )
        peak = abs(inc).max()
        _add(z.x, z.lo, inc)
        sweeps.append(stats)
        if peak < 0.1:
            break
    s.stats.setdefault("activity_s", 0.0)
    s.stats["activity_s"] += now() - tic
    return sweeps


def start_from(sim, seed, point=0):
    """Use only the state as a seed and converge again with the coupled sources."""
    if sim.state is not None or not sim.config.connected or sim.config.leakage == "off":
        raise ValueError("Restart requires a new connected GAA3D leakage session")
    if not seed.ok or not seed.fields or seed.options.learned or not 0 <= point < len(seed.points):
        raise ValueError("Restart needs accepted, uncorrected fields for the selected point")
    if configuration(seed.device) != replace(sim.config, leakage="off"):
        raise ValueError("Restart source must be the same GAA3D device without tunneling")
    if seed.mesh.diagnostics["operator_sha256"] != sim.mesh.diagnostics["operator_sha256"]:
        raise ValueError("Different mesh or doping in restart source")
    f = seed.fields[point]
    t = sim.op
    tick = now()
    x = np.column_stack([f["phi_V"], -f["Fn_V"], f["Fp_V"]]) / t.vt
    z = State(x, np.zeros_like(x), np.array([seed.points[point]["V"][k] for k in t.terminals]))
    sim.additional.factor = 1.0
    z.extra = (np.column_stack([f["Qn_V"], f["Qp_V"]])[sim.additional.free].T / t.vt).ravel()
    t.set_bias(z.bias)
    t.enforce(z.x, z.lo)
    sim._evaluate(z)
    den = np.column_stack([f["n_cm3"], f["p_cm3"]])[: t.m.s]
    if not np.allclose(t.np[: t.m.s] * 1.0e18, den, rtol=1e-11, atol=0.0):
        raise ValueError("Inconsistent seed density")
    trace = positive_prediction(sim, z, 3)
    info = sim._newton(z, False)
    sim.state = z
    sim._log(z, "coupled-restart", tick, info)
    sim._refine_balance()
    if not sim.record()["accepted"]:
        raise NotConverged("Rejected restart")
    sim.stats["restart"] = dict(
        source_device=seed.device.id,
        point=point,
        bias=seed.points[point]["V"],
        predictor=trace,
        activation_s=now() - tick,
    )
