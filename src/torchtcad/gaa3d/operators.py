"""Frozen geometry-dependent StackDG operators for the isolated coarse mesh."""

from __future__ import annotations

import io
from dataclasses import replace
from hashlib import sha256
from importlib.resources import files

import numpy as np

from ..splg import LIMITS, N_COEFF
from .device import GAA3D

MODELS = {
    "stackdg": ("stackdg.npz", "c259d20526b333338795837ca8441ba9fbd2d8f37fe06883bdd6e4272857a2c8"),
    "stackdg-anchored": (
        "stackdg_anchored.npz",
        "9a0bea3a0649653811e81f5857287025ccc5310123a31febd1c0a4039e021569",
    ),
}
CENTER = np.array([12.0, 15.0, 5.0])
SPAN = np.array([1.25, 1.75, 0.5])
METHOD = "splgtcad-stackdg-exp-1"
NAMES = (
    "junction_perm",
    "shell_perm",
    "channel_perm",
    "channel_transport",
    "extension_transport",
    "dg_laplacian",
    "dg_boundary",
)


def xyz(p):
    return (np.array([p.length_nm, p.width_nm, p.height_nm]) - CENTER) / SPAN


def device_features(p):
    dx = xyz(p)
    if not np.isfinite(dx).all() or np.max(abs(dx)) > 1.00000001:
        raise ValueError("Unsupported stack geometry")
    return np.r_[1.0, np.tanh(dx), np.tanh([dx[0] * dx[2], dx[1] * dx[2]])]


def operator(sim, p):
    if sim.device.metadata.get("sheets") != 3 or not sim.additional or not sim.additional.dg:
        raise ValueError("Only the explicit three-sheet DG reconstruction is supported")
    if p.grid != "coarse":
        raise ValueError("Do not modify the full-grid equation")
    m = sim.mesh
    x, y, z = m.points.T
    i, j = m.edges.T
    xpos = 0.5 * (x[i] + x[j])
    ypos = 0.5 * (y[i] + y[j])
    si = m.transport > 0
    top = ypos >= 0.0
    longitudinal = abs(x[i] - x[j]) > 1.0e-8
    dist = np.minimum(xpos - p.extension_nm, p.extension_nm + p.length_nm - xpos)
    band = top * np.exp(-0.5 * (dist / 2.8) ** 2)
    channel = top * (0.5 + 0.5 * np.tanh(dist / 1.5))
    phi = np.zeros((len(i), N_COEFF))
    transport = np.zeros_like(phi)
    phi[:, 0] = longitudinal * band
    phi[:, 1] = (~longitudinal) * channel * (~si)
    phi[:, 2] = (~longitudinal) * channel * si
    transport[:, 3] = longitudinal * channel * si
    transport[:, 4] = longitudinal * (top - channel) * si
    return phi, transport, top[si], (y >= 0.0)


def validate_family(p):
    # All material, temperature, doping and interface settings remain frozen.
    if replace(p, length_nm=12.0, width_nm=15.0, height_nm=5.0, grid="coarse") != GAA3D(
        grid="coarse", body="isolated"
    ):
        raise ValueError(
            "StackDG requires the isolated three-sheet family with its original materials and no leakage"
        )
    device_features(p)


def check_point(point):
    if (
        abs(point.get("source", 0.0)) > 1.0e-12
        or abs(point.get("body", 0.0)) > 1.0e-12
        or not (0.0 <= point.get("gate", 0.0) <= 1.5)
    ):
        raise ValueError("StackDG needs grounded source/body and Vg in [0,1.5] V")
    if not any(abs(point.get("drain", 0.0) - v) < 1.0e-10 for v in (0.05, 0.70)):
        raise ValueError("StackDG was evaluated only at Vd=0.05 or 0.70 V")


def coefficients(p, closure):
    validate_family(p)
    if closure not in MODELS:
        raise ValueError("Expected stackdg or stackdg-anchored")
    filename, expected = MODELS[closure]
    data = files("torchtcad").joinpath("weights", filename).read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError("StackDG weight checksum mismatch")
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        if (
            archive["method"].item() != METHOD
            or archive["level"].item() != "a"
            or list(archive["features"]) != list(NAMES)
            or not np.array_equal(archive["limits"], LIMITS)
        ):
            raise ValueError("Wrong StackDG operator definition")
        W = archive["weights"]
        if W.shape != (6, 7) or not np.isfinite(W).all():
            raise ValueError("Invalid StackDG network")
        return dict(
            closure=closure,
            operator=METHOD,
            coefficient_names=NAMES,
            weights_sha256=expected,
            coefficient_matrix_sha256=sha256(W.tobytes()).hexdigest(),
            training_reference_sha256=str(archive["trained_from"].item()),
            theta=(LIMITS * np.tanh(device_features(p) @ W)).tolist(),
        )


def apply(sim, theta):
    p = sim.config
    validate_family(p)
    if sim.state is not None or hasattr(sim, "compact") or "stackdg" in sim.stats:
        raise ValueError("Apply StackDG once before equilibrium")
    theta = np.asarray(theta, dtype=float)
    if (
        theta.shape != (N_COEFF,)
        or np.any(np.abs(theta) > LIMITS + 1.0e-12)
        or not np.isfinite(theta).all()
    ):
        raise ValueError("Invalid operator coefficients")
    basis = operator(sim, p)
    phi, drift, axial, surface = basis
    t = sim.op
    q = sim.additional
    vp = np.exp(phi @ theta)
    vi = np.exp(drift @ theta)
    vk = np.exp(axial * theta[5])
    vw = np.exp(surface * theta[6])
    t.E[:, 0] *= vp
    t.E[:, 1:3] *= vi[:, None]
    q.groups = [(i, j, k * vk, lam) for i, j, k, lam in q.groups]
    q.wall *= vw
    check = np.concatenate([vp, vi, vk, vw])
    if np.min(check) <= 0:
        raise ArithmeticError("Negative coupling")
    sim.stats["stackdg"] = dict(
        theta=theta.tolist(),
        coefficient_names=NAMES,
        positivity_min=float(np.min(check)),
        positivity_max=float(np.max(check)),
    )
    return basis


def attach(sim):
    meta = coefficients(sim.config, sim.options.closure)
    apply(sim, meta["theta"])
    sim.stats["stackdg"].update(meta)
    sim.stats["weights_sha256"] = meta["weights_sha256"]
