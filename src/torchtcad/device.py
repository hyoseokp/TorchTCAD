"""JSON device decks. Geometry is in nm, density in cm^-3, voltage in V."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

Q = 1.602176634e-19
KB = 1.380649e-23
EPS0 = 8.8541878128e-12
H = 1e-9
NREF = 1e24
MU = 0.1

MATERIALS = {
    "Si": dict(
        eps=11.7,
        kind="semiconductor",
        ni_cm3=1.0e10,
        mu_n=1350.0,
        mu_p=480.0,
        tau_n_s=1e-6,
        tau_p_s=1e-6,
    ),
    "SiO2": dict(eps=3.9, kind="dielectric"),
    "HfO2": dict(eps=22.0, kind="dielectric"),
    "Si3N4": dict(eps=7.5, kind="dielectric"),
    "vacuum": dict(eps=1.0, kind="dielectric"),
}


def finite(x, label, positive=False):
    x = float(x)
    if not math.isfinite(x) or (positive and x <= 0):
        raise ValueError(f"{label} must be finite" + (" and positive" if positive else ""))
    return x


def dumpable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(f"Not serializable: {type(x).__name__}")


def canonical(v):
    return json.dumps(v, default=dumpable, sort_keys=True, allow_nan=False, separators=(",", ":"))


def digest(v):
    return hashlib.sha256(canonical(v).encode()).hexdigest()


def axis(*segments):
    """axis(x0, (end_nm, intervals), (end_nm, intervals, last_over_first), ...)."""
    result = [float(segments[0])]
    for item in segments[1:]:
        stop = float(item[0])
        n = int(item[1])
        ratio = finite(item[2] if len(item) > 2 else 1.0, "axis grading", True)
        if stop <= result[-1] or n < 1 or n != item[1] or n > 1000000:
            raise ValueError("Invalid mesh segment")
        widths = np.geomspace(1.0, ratio, n)
        result.extend((result[-1] + (stop - result[-1]) * np.cumsum(widths) / widths.sum()).tolist())
        result[-1] = stop
    return result


def box(name, material, bounds, doping_cm3=0.0):
    return dict(name=name, material=material, bounds=bounds, doping_cm3=doping_cm3)


def contact(name, kind, face, window=None, **kw):
    return dict(name=name, kind=kind, face=face, window=window, **kw)


@dataclass
class Device:
    """Editable device. A later region replaces an earlier region in their overlap."""

    name: str
    axes: list
    regions: list
    contacts: list
    doping: list = field(default_factory=list)
    materials: dict = field(default_factory=dict)
    model: dict = field(default_factory=dict)
    temperature_K: float = 300.0
    width_nm: float = 1000.0
    area_nm2: float = 1e6
    metadata: dict = field(default_factory=dict)
    graph: dict | None = None
    sweep: dict = field(default_factory=dict)
    schema: str = "torchtcad.device/1"
    coordinate_system: str = "cartesian"

    def to_dict(self):
        record = asdict(self)
        if self.coordinate_system == "cartesian":
            record.pop("coordinate_system")  # Preserve existing Cartesian deck identities.
        return json.loads(canonical(record))

    def copy(self):
        return Device.from_dict(self.to_dict())

    @classmethod
    def from_dict(cls, v):
        if not isinstance(v, dict):
            raise ValueError("Expected a device object")
        if "template" in v:
            from .templates import example

            extra = set(v) - {"template", "parameters", "model", "temperature_K", "sweep"}
            if extra:
                raise ValueError("Unknown template keys: " + str(sorted(extra)))
            dev = example(v["template"], **v.get("parameters", {}))
            dev.model.update(v.get("model", {}))
            if "temperature_K" in v:
                dev.temperature_K = v["temperature_K"]
            if "sweep" in v:
                dev.sweep = v["sweep"]
            return dev
        if v.get("schema", "torchtcad.device/1") != "torchtcad.device/1":
            raise ValueError("Unsupported device schema")
        try:
            return cls(**json.loads(canonical(v)))
        except TypeError as exc:
            raise ValueError(str(exc)) from exc

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8-sig")))

    def save(self, path):
        Path(path).write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    @property
    def id(self):
        return digest(self.to_dict())

    @property
    def terminals(self):
        return tuple(dict.fromkeys(c["name"] for c in self.contacts))

    def mesh(self, **kwargs):
        from .mesh import build

        return build(self, **kwargs)

    def resolve_materials(self):
        allm = {k: dict(v) for k, v in MATERIALS.items()}
        for k, v in self.materials.items():
            b = v.get("base", k)
            if b != k and b not in allm:
                raise ValueError(f"Unknown material base {b}")
            allm[k] = {**allm.get(b, {}), **v}
        for name, m in allm.items():
            if m.get("kind") not in ("semiconductor", "dielectric"):
                raise ValueError(f"Material {name} must specify kind")
            finite(m["eps"], name + ".eps", True)
            if m["kind"] == "semiconductor":
                for key in ("ni_cm3", "mu_n", "mu_p", "tau_n_s", "tau_p_s"):
                    finite(m.get(key, 0), name + "." + key, True)
        return allm


def sweep(term="gate", start=0.0, stop=0.8, points=17, fixed=None):
    if int(points) != points or not 1 <= points <= 100000:
        raise ValueError("points must be an integer in [1,100000]")
    return dict(
        terminal=term,
        values=np.linspace(float(start), float(stop), int(points)).tolist(),
        fixed=dict(fixed or {}),
    )


def bias_points(device, spec=None):
    spec = spec if spec is not None else device.sweep
    if not spec:
        spec = [{}]
    if isinstance(spec, dict) and "terminal" in spec:
        term = spec["terminal"]
        fixed = spec.get("fixed", {})
        if term in fixed:
            raise ValueError("Swept terminal cannot also be fixed")
        spec = [{**fixed, term: v} for v in spec["values"]]
    if isinstance(spec, dict):
        spec = [spec]
    if not spec:
        raise ValueError("Empty sweep")
    result = []
    for point in spec:
        if not isinstance(point, dict) or set(point) - set(device.terminals):
            raise ValueError(f"Expected biases for named contacts {device.terminals}")
        result.append({k: finite(point.get(k, 0.0), "voltage " + k) for k in device.terminals})
    return result
