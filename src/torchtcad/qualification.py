"""Small installed-package controls against a fixed independent solver."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .device import Device
from .fields import cut_current
from .results import metadata
from .solver import simulate
from .templates import example, pn


def relative_l2(values, target):
    ref = np.asarray(target, dtype=float)
    trial = np.asarray(values, dtype=float)
    if ref.shape != trial.shape or not np.all(np.isfinite(trial)):
        raise ValueError("Invalid comparison data")
    if np.linalg.norm(ref) == 0:
        raise ValueError("Cannot normalize by a zero reference")
    return float(np.linalg.norm(trial - ref) / np.linalg.norm(ref))


def qualify(backend="cpu"):
    start = perf_counter()
    payload = Path(__file__).with_name("data").joinpath("controls.json").read_bytes()
    data = json.loads(payload)
    checks = []

    def test(name, value, limit):
        checks.append(
            dict(test=name, value=float(value), limit=float(limit), passed=bool(value <= limit))
        )

    diode = data["pn"]
    d = pn(intervals=diode["n_cells"])
    r = simulate(d, backend=backend, frequencies=[1.0e3, 1.0e6], keep_fields=False, strict=True)
    area = d.area_nm2 * 1.0e-14
    if not np.allclose(r.voltage("anode"), [t["V"] for t in diode["rows"]], rtol=0, atol=1.0e-12):
        raise ValueError("Diode bias mismatch")
    test(
        "diode_J_relL2",
        relative_l2(r.current("anode") / area, [q["J_a_A_cm2"] for q in diode["rows"]]),
        1.0e-5,
    )
    for j, frequency in enumerate([1000, 1000000]):
        for key, unit, limit in [("C", "F", 1.0e-5), ("G", "S", 5.0e-5)]:
            vals = [a[key + "_" + unit][0][0] / area for a in r.ac[j::2]]
            target = [q["ac"][j][key + "_" + unit + "_cm2"] for q in diode["rows"]]
            test("diode_" + key + "_" + str(frequency) + "Hz_relL2", relative_l2(vals, target), limit)
    config = data["gaa"]
    dev = Device.from_dict(config["device"])
    path = [dict(drain=float(v), gate=0.0) for v in np.linspace(0.025, 0.7, 28)]
    path.extend(dict(drain=0.7, gate=float(v)) for v in config["gate_V"])
    r = simulate(dev, path, backend=backend, strict=True, atol=1.0e-10, rtol=5.0e-11)
    count = len(config["gate_V"])
    I = r.current()[-count:]
    test("gaa_max_rel_I", np.max(abs(I / config["drain_A"] - 1)), 1.0e-5)
    test(
        "gaa_max_abs_phi_V",
        np.max(abs(np.asarray([q["phi_V"] for q in r.fields[-count:]]) - config["potential_V"])),
        1.0e-6,
    )
    test("gaa_cut_current_relL2", relative_l2(-cut_current(r, 20.0)["total_A"][-count:], I), 1.0e-6)
    for name in ["planar", "finfet", "stack"]:
        t = simulate(
            example(name, resolution=0.48),
            [dict(gate=0.2, drain=0.2), dict(gate=0.6, drain=0.2)],
            frequencies=[1.0e6],
            backend=backend,
            strict=True,
        )
        if not 0 < t.current()[0] < t.current()[1]:
            raise ArithmeticError("Wrong polarity or drive trend")
        test(name + "_max_ac_kcl_S", max(a["kcl_S"] for a in t.ac), 1.0e-12)
    from .device import EPS0, axis, box, contact

    capacitor = Device(
        "Coaxial oxide",
        [axis(0.0, (40.0, 4)), axis(3.0, (8.0, 64))],
        [box("oxide", "SiO2", None)],
        [contact("core", "metal", "y-"), contact("shell", "metal", "y+")],
        coordinate_system="axisymmetric",
    )
    coax = simulate(capacitor, [{"core": 0.2}], frequencies=[1.0e6], backend=backend, strict=True)
    analytical = 2.0 * np.pi * 3.9 * EPS0 * 40.0e-9 / np.log(8.0 / 3.0)
    test("coaxial_C_relative", abs(coax.ac[0]["C_F"][0][0] / analytical - 1.0), 6.0e-5)
    wire = example("wire", resolution=0.55)
    wire.model["quantum"].update(method="bqp", alpha_n=0.3, gamma_n=0.65, gamma_p=0.0)
    testwire = simulate(wire, [dict(gate=0.55, drain=0.35)], backend=backend, strict=True)
    test(
        "cylinder_flux_relL2",
        relative_l2(-cut_current(testwire, 26.0)["total_A"], testwire.current()),
        1.0e-6,
    )
    return dict(
        schema="torchtcad.qualification/1",
        ok=all(v["passed"] for v in checks),
        backend=backend,
        checks=checks,
        linear=r.stats["linear_solver"],
        gpu=r.stats.get("gpu"),
        provenance=metadata(),
        reference=data["reference"],
        reference_version=data["version"],
        reference_sha256=hashlib.sha256(payload).hexdigest(),
        scope="Independent diode and GAA numerical controls, plus conservation and trend checks. No foundry acceptance.",
        seconds=perf_counter() - start,
    )
