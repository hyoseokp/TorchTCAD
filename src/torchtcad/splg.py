"""Positive, conservative coarse-grid closures for a bounded GAA family.

Weights affect the common face operators or Robin capacitance before the
Newton solve. No modification is made to the drain current after solving.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from .inverse import NAMES, structure

RANGES = np.array([[14.0, 24.0], [4.8, 7.5], [-1.5, 1.5], [-0.17, 0.02]])
LIMITS = np.array([0.18, 0.20, 0.20, 0.22, 0.22, 0.28, 0.22])
N_COEFF = len(LIMITS)
SHA256 = "f6a0b1173a688ac56d964cf10c2abefe027cae3f69a452e3faf6a474bd9c8edf"
MODEL_NAME = "gaa-dd-1"
BALANCED_SHA256 = "0b0da7fd92c0d17ad6ef92ca32cf445ddc5961cb3b4e6a17f595a87934a6ed37"
BALANCED_NAME = "gaa-dd-balanced-1"
SWEEP_NAME = "gaa-dd-sweep-1"
SWEEP_SHA256 = "6f2abdf251b9f0c69b2c16d63380e6d1ed6db5ba869ee4da5b51dd9e9745ec3d"
MODELS = {
    "current": (MODEL_NAME, "gaa_dd.npz", SHA256),
    "balanced": (BALANCED_NAME, "gaa_balanced.npz", BALANCED_SHA256),
    "sweep": (SWEEP_NAME, "gaa_sweep.npz", SWEEP_SHA256),
}
COARSE = 0.68


def window(closure, bias, frequencies=None):
    """Guard requested outputs. Bias ramp points remain internal to the solve."""
    vd = float(bias.get("drain", 0.0))
    if (
        abs(float(bias.get("source", 0.0))) > 1.0e-12
        or not 0.0 <= float(bias.get("gate", 0.0)) <= 0.700000001
    ):
        raise ValueError("The learned family needs grounded source and Vg in [0, 0.7] V")
    if closure == "sweep":
        if not 0 <= vd <= 0.700000001:
            raise ValueError("The sweep operator needs Vd in [0, 0.7] V")
        if frequencies is not None and not np.all(np.isin(np.atleast_1d(frequencies), [1.0e6])):
            raise ValueError("The sweep operator currently supports AC at 1 MHz")
    elif frequencies is not None or abs(vd - 0.7) > 1.0e-10:
        raise ValueError("Use Vd=0.7 V and DC for this operator, or choose the sweep operator")


def operator_basis(t):
    """Axial and transverse electrostatic, transport and gate-patch weights."""
    dev = t.dev
    if dev.metadata.get("architecture") != "gaa":
        raise ValueError("GAA closure needs a rectangular nanosheet")
    a = dev.metadata["channel_start_nm"]
    b = dev.metadata["channel_end_nm"]
    m = t.m
    i, j = m.edges.T
    x = m.points
    middle = (x[i] + x[j]) * 0.5
    longitudinal = (np.abs(x[i, 0] - x[j, 0]) > 1.0e-9).astype(float)
    dist = np.minimum(middle[:, 0] - a, b - middle[:, 0])
    edge = np.exp(-0.5 * (dist / 2.5) ** 2)
    channel = 0.5 * (np.tanh(dist / 1.4) + 1.0)
    rel = middle / x.max(axis=0)
    shell = np.max(abs(rel[:, 1:] * 2.0 - 1.0), axis=1) ** 2
    f = np.zeros((m.nedges, N_COEFF))
    h = np.zeros_like(f)
    f[:, 0] = longitudinal * edge
    f[:, 1] = (1.0 - longitudinal) * channel
    f[:, 2] = longitudinal * channel
    h[:, 3] = longitudinal * channel
    h[:, 4] = longitudinal * (1.0 - channel)
    h[:, 5] = longitudinal * channel * (shell - 0.5)
    gates = []
    for _, nodes, _, _ in t.gate:
        z = np.zeros((len(nodes), N_COEFF))
        z[:, 6] = 1.0
        gates.append(z)
    return f, h, gates


def apply_coefficients(sim, theta):
    if sim.state is not None or "closure" in sim.stats:
        raise ValueError("Set the operator once, before equilibrium")
    t = sim.op
    theta = np.asarray(theta, float)
    if (
        theta.shape != (N_COEFF,)
        or np.any(np.abs(theta) > LIMITS + 1e-12)
        or not np.isfinite(theta).all()
    ):
        raise ValueError("Coefficients outside the admitted box")
    f, h, gs = operator_basis(t)
    a = np.exp(f @ theta)
    b = np.exp(h @ theta)
    t.E[:, 0] *= a
    t.E[:, 1:3] *= b[:, None]
    new = []
    for (term, nodes, c, v), g in zip(t.gate, gs):
        u = c * np.exp(g @ theta)
        t.P[nodes, 11] += u - c
        new.append((term, nodes, u, v))
    t.gate = new
    t.set_bias(t.bias)
    sim.stats["closure"] = dict(
        theta=theta.tolist(),
        min_coupling=float(min(a.min(), b.min())),
        max_coupling=float(max(a.max(), b.max())),
        method="positive_edge_and_gate",
    )


def response_derivatives(sim, basis=None):
    """Implicit derivatives of Id and Qg, with respect to log edge metrics."""
    from scipy.sparse.linalg import splu

    from .solver import _row_scale

    t = sim.op
    if t.hooks or t.sch or np.any(t.quantum):
        raise ValueError("Only classical GAA decks are covered")
    n = t.m.n
    f, h, gates = basis if basis is not None else operator_basis(t)
    dr = np.zeros((n, 3, N_COEFF))
    i, j = t.ed.T
    for k, W in enumerate([f, h, h]):
        d = t.F[:, k, None] * W
        np.add.at(dr[:, k], i, d)
        np.add.at(dr[:, k], j, -d)
    dg = np.zeros(N_COEFF)
    for (term, nodes, cap, vref), g in zip(t.gate, gates):
        v = t.bias[term] / t.vt + vref
        z = (cap * (sim.state.x[nodes, 0] - v))[:, None] * g
        dr[nodes, 0] += z
        dg -= z.sum(0)
    A = t.reduced()
    scale = _row_scale(A)
    A.data *= np.repeat(scale, np.diff(A.indptr))
    dx = np.zeros((3 * n, N_COEFF))
    B = -dr.reshape(-1, N_COEFF)[t.free] * scale[:, None]
    dx[t.free] = splu(A.tocsc()).solve(B)
    full = dr + (t.matrix() @ dx).reshape(n, 3, N_COEFF)
    drain = t.pin[:, 1] == t.terminals.index("drain")
    dI = t.i0 * (full[drain, 2] - full[drain, 1]).sum(axis=0)
    for _, nodes, cap, vref in t.gate:
        dg -= cap @ dx[3 * nodes]
    return dI, t.q0 * dg


def normalized(x):
    return 2.0 * (np.asarray(x) - RANGES[:, 0]) / (RANGES[:, 1] - RANGES[:, 0]) - 1.0


def predict(weights, x):
    a = normalized(x)
    if not np.isfinite(a).all() or np.max(abs(a)) > 1.00000001:
        raise ValueError("Outside the trained GAA geometry range")
    return LIMITS * np.tanh(
        np.tanh(a @ weights["U"] + weights["bias"]) @ weights["W"] + weights["offset"]
    )


def attach(sim, checkpoint=None):
    dev = sim.device
    if dev.metadata.get("template") != "gaa":
        raise ValueError("Only the calibrated GAA family is supported")
    options = dev.metadata["parameters"]
    if not set(NAMES) <= set(options):
        raise ValueError("Provide all four GAA design parameters")
    x = np.array([options[name] for name in NAMES], float)
    expected = structure(resolution=COARSE, **dict(zip(NAMES, x)))
    d, r = dev.to_dict(), expected.to_dict()
    for v in (d, r):
        for k in ("name", "sweep", "metadata"):
            v.pop(k, None)
    if (
        d != r
        or sim.op.hooks
        or sim.additional is not None
        or sim.mesh.n != 270
        or any(
            dev.metadata.get(k) != expected.metadata.get(k)
            for k in ("channel_start_nm", "channel_end_nm", "architecture")
        )
    ):
        raise ValueError("Unrecognized GAA deck. Use the supported 270-node design family")
    target = expected.mesh()
    if any(
        not np.array_equal(getattr(sim.mesh, k), getattr(target, k))
        for k in ("points", "edges", "transport", "dielectric", "doping", "active_volume")
    ):
        raise ValueError("A modified mesh is outside the learned operator family")
    name, filename, expected_hash = MODELS[sim.options.closure]
    path = Path(checkpoint) if checkpoint else Path(__file__).with_name("weights") / filename
    if not checkpoint and hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
        raise ValueError("Invalid calibrated checkpoint")
    with np.load(path, allow_pickle=False) as f:
        if str(f["model"]) != name:
            raise ValueError("Unknown model revision")
        theta = predict(f, x)
    apply_coefficients(sim, theta)
    sim.stats["closure"].update(
        model=name,
        variant=sim.options.closure,
        weights_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        scope=(
            "synthetic Si GAA, Vd and Vg in [0,0.7] V, grounded source, 300 K. Exploratory AC at 1 MHz"
            if sim.options.closure == "sweep"
            else "synthetic designs, Vd=0.7 V, Vg in [0,0.7] V, zero source at 300 K"
        ),
    )
    return sim


def learned_device(parameters):
    """Construct an admitted coarse GAA geometry."""
    if set(parameters) != set(NAMES):
        raise ValueError(f"Provide {NAMES}")
    return structure(resolution=COARSE, **parameters)
