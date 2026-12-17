"""Small offline interface shared by Python, the CLI and MCP."""

from __future__ import annotations

import hashlib
import math
from importlib import metadata
from pathlib import Path

from . import __version__

_ROOT = Path(__file__).parent
_MODES = {
    "base128": (128, 7.25, None, None),
    "learned32": (
        32,
        7.75,
        "dual150.npz",
        "b74a95fe939c48a2254d082006a1c03c592c38d2e83182a28e4cf3407c68df29",
    ),
    "learned24": (
        24,
        7.75,
        "dual24_150.npz",
        "d38b6b9fe4b62eea288b34c391fa5c0c4f2b58f48f632141fe83e52af213daa0",
    ),
}
_RANGES = {
    "p0_cm3": (10**16.2, 10**17.8),
    "eot_nm": (0.8, 2.8),
    "enrichment": (0.0, 2.0),
    "decay_debye": (0.48, 3.0),
}


def citation():
    """Return the installed software citation. Do not substitute a photonics DOI."""
    from .references import links

    return {
        **links(),
        "title": "TorchTCAD",
        "author": "Hyoseok Park",
        "version": __version__,
        "type": "software",
        "license": "MIT",
        "measurement_license": "Apache-2.0",
        "doi": None,
        "status": "alpha research release",
        "note": "Cite the versioned software. Retain the deck, physical models and weight hashes. No DOI is assigned.",
    }


def capabilities():
    """Return the scope and supported numerical domain without loading CUDA."""
    from .gaa3d import details
    from .inverse import NAMES
    from .splg import MODEL_NAME, MODELS, RANGES, SHA256

    return {
        "schema": "torchtcad.capabilities/1",
        "version": __version__,
        "supported": [
            "1D MOS capacitor Q-V",
            "1D/2D/3D drift-diffusion",
            "axisymmetric finite volumes",
            "DC transistor I-V",
            "three-sheet GAA3D DC, body and gate currents, local BTBT and StackDG",
            "multi-terminal small-signal AC and C-V",
            "density-gradient correction",
            "Bohm quantum potential",
            "coupled quantum and statistical terminal adjoints",
            "1D equilibrium Si inversion Schrodinger-Poisson",
            "GAA terminal adjoint",
            "Schur partitioning",
            "Fermi-Dirac carrier statistics",
            "mesh refinement studies",
            "resumable dataset generation",
            "current and charge calibration",
            "PyTorch terminal adjoints",
            "cross-host independent sweeps",
        ],
        "unsupported": ["ballistic NEGF", "process simulation", "transient", "foundry sign-off"],
        "device_templates": [
            "pn",
            "resistor",
            "moscap",
            "planar",
            "double_gate",
            "finfet",
            "gaa",
            "stack",
            "gaa3d",
            "wire",
        ],
        "scope": "The input ranges and fixed sweep below apply only to the legacy moscap action. Use example and run for device TCAD.",
        "gaa3d": details(),
        "gaa_model": {
            "model": MODEL_NAME,
            "weights_sha256": SHA256,
            "limits": dict(zip(NAMES, RANGES.tolist())),
            "drain_V": 0.7,
            "gate_V": [0.0, 0.7],
            "nodes": 270,
            "geometry": "synthetic single n-channel Si sheet, 90 nm^2, total length 40 nm, EOT 1 nm",
        },
        "operators": {
            key: {
                "name": val[0],
                "sha256": val[2],
                "gate_V": [0.0, 0.7],
                "drain_V": [0.0, 0.7] if key == "sweep" else 0.7,
                "source_V": 0.0,
                "AC_Hz": [1.0e6] if key == "sweep" else [],
            }
            for key, val in MODELS.items()
        },
        "agent_guide": "https://github.com/hyoseokp/TorchTCAD/blob/main/AGENTS.md",
        "companion": {"distribution": "splgtcad", "repository": "https://github.com/hyoseokp/SPLGTCAD"},
        "interfaces": ["Python", "PyTorch", "CLI", "MCP", "local web studio"],
        "units": {
            "coordinates": "nm",
            "concentration": "cm^-3",
            "frequency": "Hz",
            "I": "A",
            "Q": "C",
            "C": "F",
        },
        "inputs": {name: list(bounds) for name, bounds in _RANGES.items()},
        "backends": ["cpu", "cuda"],
        "dtype": "float64",
        "temperature_K": 300,
        "models": {k: {"intervals": v[0], "weights_sha256": v[3]} for k, v in _MODES.items()},
        "voltage_V": {"start": -0.35, "stop": 1.25, "points": 33},
        "citation": citation(),
    }


def _source_digest():
    h = hashlib.sha256()
    for name in ("api.py", "model.py", "weighted.py", "gpu_dual.py", "cuda_driver.py"):
        h.update(name.encode() + b"\x00" + (_ROOT / name).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def _parameters(values):
    result = {}
    for name, value in values.items():
        lo, hi = _RANGES[name]
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number")
        if not lo * (1 - 1e-14) <= value <= hi * (1 + 1e-14):
            raise ValueError(f"{name} outside the demonstration range [{lo}, {hi}]")
        result[name] = float(value)
    return result


def _load_weights(n, filename, expected):
    import numpy as np

    if filename is None:
        return None
    path = _ROOT / "weights" / filename
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Checkpoint digest mismatch. Verify the distribution before running.")
    with np.load(path, allow_pickle=False) as f:
        state = dict(f)
    for key, shape in {"U": (4, 12), "b": (12,), "W": (12, 2 * n), "c": (2 * n,)}.items():
        t = state[key]
        if t.shape != shape or t.dtype != np.float64 or not np.isfinite(t).all():
            raise ValueError(f"Invalid parameter {key}")
    return state


def solve_moscap(
    *,
    p0_cm3: float = 1.0e17,
    eot_nm: float = 1.8,
    enrichment: float = 1.0,
    decay_debye: float = 1.2,
    model: str = "learned32",
    backend: str = "cpu",
) -> dict:
    """Compute one 33-point classical MOS capacitor curve at 300 K. Return JSON-compatible data."""
    import numpy as np

    from .model import EPS, GATES, cpu

    if backend not in ("cpu", "cuda"):
        raise ValueError("backend must be cpu or cuda")
    if model not in _MODES:
        raise ValueError("model must be base128, learned32 or learned24")
    inputs = _parameters(
        dict(p0_cm3=p0_cm3, eot_nm=eot_nm, enrichment=enrichment, decay_debye=decay_debye)
    )
    a = np.array(
        [
            [
                (math.log10(p0_cm3) - 17) / 0.8,
                eot_nm - 1.8,
                enrichment - 1,
                math.log(decay_debye / 1.2) / math.log(2.5),
            ]
        ],
        dtype=np.float64,
    )
    n, alpha, filename, digest = _MODES[model]
    weights = _load_weights(n, filename, digest)
    env = {"backend": backend, "numpy": np.__version__, "dtype": "float64"}
    if backend == "cuda":
        from . import cuda_driver, gpu_dual

        env.update(cuda_driver.info())
        op = gpu_dual.setup(a, n, alpha, weights, threads=32, width=32)
        try:
            y = op()[0]
        finally:
            op.close()
    elif weights is None:
        env["numba"] = metadata.version("numba")
        y = cpu(a, n, alpha)[0]
    else:
        from .weighted import solve2

        env["numba"] = metadata.version("numba")
        y = solve2(a, n, alpha, weights, sample_n=n)[0][0]
    if y.shape != (33, 3) or not np.isfinite(y).all() or (y[:, 2] <= 0).any():
        raise ArithmeticError("Incomplete or invalid Newton sweep")
    cox = EPS / (3 * eot_nm * 1.0e-9)
    points = [
        {
            "V_eff_V": float(vg),
            "psi_s_V": float(vg - q),
            "Q_gate_C_m2": float(q * cox),
            "C_qs_F_m2": float(c * cox),
            "Q_div_Cox_V": float(q),
            "C_div_Cox": float(c),
            "iterations": int(it),
        }
        for vg, (q, c, it) in zip(GATES, y)
    ]
    return {
        "ok": True,
        "schema": "torchtcad.moscap/1",
        "scope": "1D classical electrostatics, quasi-static",
        "inputs": inputs,
        "temperature_K": 300,
        "model": model,
        "intervals": n,
        "mesh_alpha": alpha,
        "environment": env,
        "source_sha256": _source_digest(),
        "weights_sha256": digest,
        "quality": {
            "all_steps_converged": True,
            "point_count": len(points),
            "warning": "Numerical convergence does not establish agreement with a physical process.",
        },
        "citation": citation(),
        "points": points,
    }
