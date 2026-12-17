"""A generated four-terminal silicon three-sheet DC device, in nm and cm^-3."""

from __future__ import annotations

import math
import numbers
from dataclasses import asdict, dataclass, field, fields

import numpy as np

from ..device import Device, box, contact

GENERATOR = "torchtcad.gaa3d/1"
LEVELS = ("tiny", "coarse", "intermediate", "control", "fine", "refined", "dense", "full")
LEAKAGE = ("off", "gate", "btbt", "both")
CLOSURES = ("stackdg", "stackdg-anchored")


def _real(name, value):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, numbers.Real)
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite real number")
    return float(value)


@dataclass(frozen=True)
class GateBarrier:
    """Electron supply and two-layer WKB test inputs, not process calibration."""

    si_mass: float = 0.19
    Nc_cm3: float = 2.80e19
    oxide_offset_eV: float = 3.1
    oxide_mass: float = 0.40
    hk_offset_eV: float = 1.10
    hk_mass: float = 0.20
    order: int = 16
    nline: int = 8

    def __post_init__(self):
        for f in fields(self):
            k = f.name
            v = getattr(self, k)
            if k in ("order", "nline"):
                if type(v) is not int or not 2 <= v <= 64:
                    raise ValueError(f"{k} must be an integer in [2,64]")
            else:
                x = _real(k, v)
                if not 0 < x <= (1.0e23 if k == "Nc_cm3" else 10.0):
                    raise ValueError(f"Invalid gate barrier parameter {k}")
                object.__setattr__(self, k, x)


@dataclass(frozen=True)
class Hurkx:
    """Local interband recombination. Field in V/cm, rate in cm^-3 s^-1."""

    A: float = 4.0e14
    B: float = 1.9e7
    gamma: float = 2.5

    def __post_init__(self):
        for f in fields(self):
            k = f.name
            x = _real(k, getattr(self, k))
            if x <= 0 or (k == "gamma" and x > 5.0):
                raise ValueError(f"Invalid BTBT parameter {k}")
            object.__setattr__(self, k, x)


@dataclass(frozen=True)
class GAA3D:
    """Three chamfered Si nanosheets sharing a source, drain and gate at 300 K.

    The bulk body has a fourth ohmic contact and optional surface implant.
    The isolated body is separated by buried oxide. The exposed geometry is
    a numerical example, not a foundry process. Use device() for native
    decks. solve() returns a regular torchtcad.Result.
    """

    length_nm: float = 12.0
    width_nm: float = 15.0
    height_nm: float = 5.0
    grid: str = "tiny"
    body: str = "bulk"
    leakage: str = "off"
    pts_cm3: float | None = None
    pitch_nm: float = 15.0
    extension_nm: float = 12.0
    spacer_nm: float = 4.0
    il_nm: float = 0.5
    highk_nm: float = 2.5
    eps_highk: float = 24.0
    bevel_nm: float = 1.0
    substrate_nm: float = 50.0
    box_nm: float = 4.0
    channel_cm3: float = 1.0e15
    sd_cm3: float = 2.0e20
    bulk_cm3: float = 8.199e15
    base_cm3: float = 3.0e18
    junction_nm: float = 1.5
    underlap_nm: float = 2.22
    workfunction_V: float = 0.013
    mu_n: float = 970.0
    mu_p: float = 400.0
    mass_n: float = 0.26
    mass_p: float = 0.49
    penetration_nm: float = 0.18
    pts_depth_nm: float = 12.0
    pts_sigma_nm: float = 3.0
    sde_depth_nm: float = 1.6
    sde_sigma_nm: float = 1.0
    barrier: GateBarrier = field(default_factory=GateBarrier)
    hurkx: Hurkx = field(default_factory=Hurkx)

    def __post_init__(self):
        if (
            self.grid not in LEVELS
            or self.body not in ("bulk", "isolated")
            or self.leakage not in LEAKAGE
        ):
            raise ValueError(
                f"Expected grid in {LEVELS}, body bulk/isolated and leakage in {LEAKAGE}"
            )
        if self.pts_cm3 is None:
            object.__setattr__(self, "pts_cm3", 6.0e18 if self.connected else 0.0)
        for f in fields(self):
            key = f.name
            val = getattr(self, key)
            if key in ("grid", "body", "leakage"):
                continue
            if key in ("barrier", "hurkx"):
                cls = GateBarrier if key == "barrier" else Hurkx
                if isinstance(val, dict):
                    try:
                        val = cls(**val)
                    except TypeError as e:
                        raise ValueError(f"Invalid {key} inputs") from e
                if not isinstance(val, cls):
                    raise ValueError(f"Expected {cls.__name__} for {key}")
                object.__setattr__(self, key, val)
                continue
            x = _real(key, val)
            if (
                key
                not in ("workfunction_V", "underlap_nm", "pts_cm3", "sde_depth_nm", "channel_cm3")
                and x <= 0.0
            ):
                raise ValueError(f"{key} must be positive")
            object.__setattr__(self, key, x)
        if not self.connected and (self.pts_cm3 or self.leakage != "off"):
            raise ValueError("PTS and leakage require the connected bulk body")
        if not 0.0 <= self.pts_cm3 <= 2.0e19 or self.channel_cm3 < 0 or self.sde_depth_nm < 0:
            raise ValueError("Invalid PTS concentration, channel doping or junction depth")
        if not (
            self.highk_nm > 1.0
            and self.substrate_nm > 1.0
            and 2.0 * self.bevel_nm < min(self.width_nm, self.height_nm)
            and abs(self.underlap_nm) <= self.spacer_nm < self.extension_nm
            and self.pitch_nm > self.height_nm + 2.0 * (self.il_nm + self.highk_nm)
        ):
            raise ValueError("Invalid GAA3D layer dimensions, pitch, bevel or spacer clearance")

    @property
    def connected(self):
        return self.body == "bulk"

    def device(self, *, gate_V=(0.0,), drain_V=0.70):
        """Build a serializable torchtcad.device/1 deck without allocating a mesh."""
        if isinstance(gate_V, (numbers.Real, np.number)):
            gate_V = [gate_V]
        if isinstance(gate_V, (str, bytes, dict)) or not hasattr(gate_V, "__iter__"):
            raise ValueError("Expected gate voltages in V")
        gates = [_real("gate_V", v) for v in gate_V]
        if not gates:
            raise ValueError("Empty gate sweep")
        d = _real("drain_V", drain_V)
        contacts = [
            contact("source", "ohmic", "x-"),
            contact("drain", "ohmic", "x+"),
            contact("gate", "metal", "y+", workfunction_V=self.workfunction_V),
            contact("body", "ohmic", "y-"),
        ]
        names = [
            "sheet",
            "SD",
            "handle",
            "IL",
            "high_k",
            "spacer",
            "lower_gate_oxide" if self.connected else "buried_oxide",
        ]
        kinds = ["Si", "Si", "Si", "SiO2", "HK", "Si3N4", "SiO2"]
        return Device(
            "Three-sheet GAA nFET with " + self.body + " body",
            [],
            [box(n, k, None) for n, k in zip(names, kinds)],
            contacts,
            materials={
                "HK": dict(kind="dielectric", eps=self.eps_highk),
                "Si": dict(base="Si", mu_n=self.mu_n, mu_p=self.mu_p, vsat_n_cm_s=1.07e7),
            },
            model=dict(
                mobility="constant",
                vsat=False,
                srh=True,
                quantum=dict(
                    method="dg",
                    mass_n=self.mass_n,
                    mass_p=self.mass_p,
                    axes="xyz",
                    penetration_nm=self.penetration_nm,
                ),
            ),
            graph=dict(generator=GENERATOR, parameters=asdict(self)),
            metadata=dict(
                template="gaa3d",
                architecture="gaa3d",
                sheets=3,
                polarity="n",
                length_nm=self.length_nm,
                width_nm=self.width_nm,
                height_nm=self.height_nm,
                pitch_nm=self.pitch_nm,
                channel_start_nm=self.extension_nm,
                channel_end_nm=self.extension_nm + self.length_nm,
                body=self.body,
                grid=self.grid,
                leakage=self.leakage,
                supply_V=0.7,
            ),
            sweep=dict(terminal="gate", values=gates, fixed=dict(drain=d)),
        )

    def mesh(self, *, max_nodes=2_000_000):
        return self.device().mesh(max_nodes=max_nodes)

    def gradients(self, gate_V=(0.0, 0.7), drain_V=0.70, **options):
        """Differentiate accepted DC terminal currents and charges at fixed bias."""
        from .design import gradients

        return gradients(self, gate_V, drain_V, **options)

    def inverse_design(self, **options):
        """Run the constrained three-variable adjoint demo at Vd=0.7 V."""
        from .design import inverse_design

        return inverse_design(self, **options)

    def solve(
        self,
        gate_V=(0.0,),
        drain_V=0.70,
        *,
        backend="cpu",
        keep_fields=False,
        strict=True,
        seed=None,
        seed_point=0,
        **kwargs,
    ):
        """DC solve. Set keep_fields=True to retain all volume fields for export."""
        from ..solver import Simulation

        kwargs.setdefault("predictor", "extrapolate")
        if seed is None and seed_point != 0:
            raise ValueError("Specify a seed for seed_point")
        progress = kwargs.pop("progress", None)
        cancel = kwargs.pop("cancel", None)
        with Simulation(
            self.device(gate_V=gate_V, drain_V=drain_V),
            backend=backend,
            strict=strict,
            keep_fields=keep_fields,
            **kwargs,
        ) as sim:
            if seed is not None:
                sim.start_from(seed, seed_point)
            return sim.run(progress=progress, cancel=cancel)


def is_stack(device):
    if isinstance(device, dict):
        if device.get("template") == "gaa3d":
            return True
        graph = device.get("graph")
    else:
        graph = getattr(device, "graph", None)
    return isinstance(graph, dict) and graph.get("generator") == GENERATOR


def _matches(a, b):
    # A JSON round trip through a JS client can turn 300.0 into 300.
    if isinstance(b, dict):
        return (
            isinstance(a, dict)
            and a.keys() == b.keys()
            and all(_matches(a[k], v) for k, v in b.items())
        )
    if isinstance(b, list):
        return (
            isinstance(a, list) and len(a) == len(b) and all(_matches(x, y) for x, y in zip(a, b))
        )
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    return a == b


def configuration(device):
    """Keep the analytic geometry synchronized with the public deck."""
    if not is_stack(device):
        raise ValueError("Expected a GAA3D device")
    try:
        p = GAA3D(**device.graph["parameters"])
    except (TypeError, KeyError) as e:
        raise ValueError("Invalid GAA3D parameters") from e
    ref = p.device()
    for attr in (
        "axes",
        "regions",
        "contacts",
        "doping",
        "model",
        "materials",
        "temperature_K",
        "graph",
        "coordinate_system",
        "width_nm",
        "area_nm2",
    ):
        if not _matches(getattr(device, attr), getattr(ref, attr)):
            raise ValueError(
                f"Inconsistent GAA3D {attr}. Regenerate the deck with GAA3D or example()."
            )
    for attr, value in ref.metadata.items():
        if device.metadata.get(attr) != value:
            raise ValueError(f"Inconsistent GAA3D metadata {attr}")
    return p


def template(gate_V=(0.0,), drain_V=0.70, **params):
    return GAA3D(**params).device(gate_V=gate_V, drain_V=drain_V)
