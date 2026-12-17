"""Discrete terminal adjoints, including contact dependencies and geometry changes."""

from __future__ import annotations

import numpy as np
import scipy.sparse.linalg as sla

from .solver import _row_scale
from .transport import Transport


def compatible(a, b):
    return (
        a.terminals == b.terminals
        and a.m.n == b.m.n
        and np.array_equal(a.m.edges, b.m.edges)
        and np.array_equal(a.pin, b.pin)
        and len(a.gate) == len(b.gate)
        and all(np.array_equal(x[1], y[1]) and x[0] == y[0] for x, y in zip(a.gate, b.gate))
    )


def terminal_gradient(sim, terminal, perturbations, kind="current"):
    """One transpose solve and centred residual derivatives at a fixed state.

    perturbations maps a name to (device_minus, device_plus, difference).
    The denominator is the full step, in the same units as the parameter.
    The design path must preserve the discrete topology.
    """
    if getattr(sim, "_is_gaa3d", False):
        from .gaa3d.adjoint import terminal_jacobian

        return terminal_jacobian(sim, [(kind, terminal)], perturbations)[0]
    t = sim.op
    if not sim.state:
        raise ValueError("Need a converged DC solution")
    from .quantum import DensityGradient

    aux = sim.additional
    if t.hooks or t.sch or (aux is not None and not isinstance(aux, DensityGradient)):
        raise ValueError("This adjoint requires built-in transport models and ideal contacts.")
    st = sim.state
    free = t.free
    # With a shared Fermi level and no generation the carrier activities
    # are constant. The equilibrium response to passive material parameters
    # then follows from Poisson alone, even in deep depletion.
    contacts = np.unique(t.pin[t.pin[:, 1] >= 0, 1])
    equilibrium = (
        kind == "charge"
        and (len(contacts) == 0 or np.ptp(st.bias[contacts]) < 1.0e-14)
        and not np.any(t.P[:, 9])
    )
    if equilibrium:
        free = t.poisson * 3
        for pair in perturbations.values():
            for desc in pair[:2]:
                model = desc.dev.model if isinstance(desc, Transport) else desc.model
                if np.any(model.get("generation_cm3_s", 0.0)):
                    equilibrium = False
                    free = t.free
    t.set_bias(st.bias)
    sim._evaluate(st)
    k = t.terminals.index(terminal)
    J = t.matrix()
    if aux is not None:
        _, J, _ = aux.matrices(st, J)
        free = np.concatenate((free, np.arange(st.x.size, J.shape[0])))
    g = np.zeros_like(st.x)

    def weighted_rows():
        weight = g.ravel()
        if aux is not None:
            weight = np.pad(weight, (0, aux.nvar))
        return np.asarray(J.T @ weight)

    if kind == "current":
        g[t.pin[:, 1] == k, 2] = t.i0
        g[t.pin[:, 1] == k, 1] = -t.i0
        rhs = weighted_rows()[free]
        idx = 0
    elif kind == "charge":
        g[t.pin[:, 0] == k, 0] = t.q0
        row = weighted_rows()
        for kk, ids, cap, offset in t.gate:
            if kk == k:
                row[3 * ids] -= cap * t.q0
        rhs = row.ravel()[free]
        idx = 1
    else:
        raise ValueError("Expected current or charge")
    A = J[free, :][:, free].tocsr() if equilibrium or aux is not None else t.reduced()
    A.sum_duplicates()
    A.sort_indices()
    sc = _row_scale(A) if len(free) else np.empty(0)
    A.data *= np.repeat(sc, np.diff(A.indptr))
    A = A.T.tocsr()
    if not len(free):
        lam = np.empty(0)
    elif sim.linear == "cudss":
        solve = sim._cuda.factor("adjoint", A, 1)
        lam = solve.solve(A, rhs)
    else:
        lam = sla.spsolve(A, rhs)
    check = float(np.linalg.norm(A @ lam - rhs) / max(1.0e-35, np.linalg.norm(rhs)))
    if not np.isfinite(lam).all() or check > 1.0e-6:
        raise ArithmeticError(f"Adjoint residual {check}")

    def partial(dev):
        tp = dev if isinstance(dev, Transport) else Transport(dev, dev.mesh())
        if not compatible(t, tp):
            raise ValueError("Topology changed during sensitivity evaluation")
        u = st.copy()
        model = tp.dev.model
        coupled = model.get("statistics") == "fermi" or model.get("quantum") not in (
            None,
            False,
            "off",
            "classical",
        )
        if (aux is not None) != coupled:
            raise ValueError("The perturbation changed the set of state equations")
        if coupled:
            if not hasattr(tp, "_sensitivity_aux"):
                tp._sensitivity_aux = DensityGradient(tp)
            pert = tp._sensitivity_aux
            if pert.nvar != aux.nvar or not np.array_equal(pert.free, aux.free):
                raise ValueError("Perturbed band variables changed")
        tp.set_bias(st.bias)
        tp.enforce(u.x, u.lo)
        if coupled:
            pert.prepare(u)
        tp.evaluate(u.x, u.lo)
        residual = tp.R.ravel()
        if coupled:
            residual = np.r_[residual, pert.matrices(u, None, residual_only=True)]
        r = residual[free].copy()
        value = tp.terminal(u.x)[idx][k]
        return value, r

    gradients = {}
    for name, (minus, plus, delta) in perturbations.items():
        fm, rm = partial(minus)
        fp, rp = partial(plus)
        gradients[name] = float(((fp - fm) - lam @ (sc * (rp - rm))) / delta)
    return dict(
        value=float(t.terminal(st.x)[idx][k]),
        gradient=gradients,
        adjoint_residual=check,
        system="augmented" if aux is not None else "equilibrium" if equilibrium else "coupled",
    )


def perturb(builder, x, steps):
    """Prepare fixed-connectivity material derivatives for repeated objectives."""
    from .gaa3d.device import is_stack

    out = {}
    for key, h in steps.items():
        v = x[key]
        ops = []
        for z in (v - h, v + h):
            dev = builder(**{**x, key: z})
            ops.append(dev if is_stack(dev) else Transport(dev, dev.mesh()))
        out[key] = (ops[0], ops[1], 2 * h)
    return out
