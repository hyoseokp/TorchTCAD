"""Axisymmetric silicon nanowire with an explicit gate stack.

x is the source-to-drain axis and y the radius. Default physical dimensions
enable comparison with a public numerical benchmark. See docs/NANOWIRE.md.
"""

from __future__ import annotations

import math

from .device import Device, axis, box, contact, finite, sweep


def wire(
    *,
    length_nm=20.0,
    diameter_nm=6.0,
    il_nm=0.4,
    highk_nm=2.82,
    shell_nm=0.5,
    eps_highk=22.0,
    eps_spacer=9.5,
    workfunction_V=-0.21,
    channel_cm3=1.0e15,
    resolution=1.0,
    steps=15,
    supply_V=0.7,
    polarity="n",
    quantum=True,
):
    if polarity not in ("n", "p"):
        raise ValueError("Use n or p")
    if type(quantum) != bool:
        raise ValueError("quantum must be a boolean")
    k = finite(resolution, "resolution", True)
    if not 0.2 <= k <= 8:
        raise ValueError("Use a radial mesh scale between .2 and 8")

    def count(n):
        return max(1, int(round(n * k)))

    g = finite(length_nm, "length_nm", True)
    R = 0.5 * finite(diameter_nm, "diameter_nm", True)
    if not 2 <= g <= 2000 or not 0.4 <= R <= 500:
        raise ValueError("Dimensions outside the wire template range")
    s = 1.0 if polarity == "n" else -1.0
    I = R + finite(il_nm, "il_nm", True)
    K = I + finite(highk_nm, "highk_nm", True)
    S = K + finite(shell_nm, "shell_nm", True)
    a = 16.0
    b = a + g
    end = b + 16.0
    x = axis(
        0.0,
        (10.0, count(6), 0.7),
        (12.0, count(3)),
        (15.5, count(6), 0.4),
        (a, count(2)),
        (a + g / 2, count(max(5, math.ceil(g / 1.8))), 2.8),
        (b, count(max(5, math.ceil(g / 1.8))), 1.0 / 2.8),
        (b + 2.0, count(5)),
        (b + 4.0, count(4)),
        (b + 5.5, count(3)),
        (b + 6.5, count(3)),
        (end, count(7), 2.0),
    )
    r = axis(
        0.0,
        (R, count(max(5, math.ceil(R / 0.47))), 0.35),
        (I, count(2)),
        (K, count(5), 1.5),
        (S, count(1)),
    )
    # Junctions use cell-wise concentrations; the control volume supplies
    # the radial and axial integration weights at a doping discontinuity.
    segments = [
        (0.0, 15.5, 2.0e20),
        (15.5, a, 1.0e20),
        (a, b, 0.0),
        (b, b + 2.0, 2.0e18),
        (b + 2.0, b + 4.0, 5.0e18),
        (b + 4.0, b + 5.5, 2.0e19),
        (b + 5.5, b + 6.5, 1.0e20),
        (b + 6.5, end, 2.0e20),
    ]
    base = finite(channel_cm3, "channel_cm3", True)
    regions = [
        box("Si_" + str(j), "Si", [[left, right], [0.0, R]], s * (doping - base))
        for j, (left, right, doping) in enumerate(segments)
    ]
    regions.extend(
        [
            box("outer_source", "SiO2", [[0.0, a - 4.0], [R, S]]),
            box("spacer_source", "spacer", [[a - 4.0, a], [R, S]]),
            box("interface", "SiO2", [[a, b], [R, I]]),
            box("high_k", "high_k", [[a, b], [I, K]]),
            box("spacer_drain", "spacer", [[b, b + 4.0], [R, S]]),
            box("outer_drain", "SiO2", [[b + 4.0, end], [R, S]]),
        ]
    )
    wf = s * finite(workfunction_V, "workfunction_V")
    contacts = [
        contact("source", "ohmic", "x-", [None, [0.0, R]], at_nm=0.0),
        contact("drain", "ohmic", "x+", [None, [0.0, R]], at_nm=end),
        contact("gate", "metal", "y+", [[a, b], None], at_nm=K, region="high_k", workfunction_V=wf),
        contact(
            "gate", "metal", "x+", [None, [K, S]], at_nm=a, region="spacer_source", workfunction_V=wf
        ),
        contact(
            "gate", "metal", "x-", [None, [K, S]], at_nm=b, region="spacer_drain", workfunction_V=wf
        ),
    ]
    model = dict(
        statistics="fermi", mobility="doping", srh=True, auger=True, vsat=True, driving="electric"
    )
    if quantum:
        model["quantum"] = dict(method="dg", mass_n=0.26, mass_p=0.49, penetration_nm=0.45, axes="y")
    materials = {
        "high_k": dict(kind="dielectric", eps=finite(eps_highk, "eps_highk", True)),
        "spacer": dict(kind="dielectric", eps=finite(eps_spacer, "eps_spacer", True)),
    }
    v = finite(supply_V, "supply_V", True)
    return Device(
        "Cylindrical Si GAA " + polarity.upper() + "FET",
        [x, r],
        regions,
        contacts,
        model=model,
        materials=materials,
        coordinate_system="axisymmetric",
        metadata=dict(
            architecture="wire",
            supply_V=v,
            polarity=polarity,
            channel_start_nm=a,
            channel_end_nm=b,
            gate_length_nm=g,
            diameter_nm=2.0 * R,
            radial_gate_nm=K,
            il_nm=il_nm,
            highk_nm=highk_nm,
            scope="Explicit insulator and spacer cells. Forward-only asymmetric contacts. No strain, tunnelling or process calibration.",
        ),
        sweep=sweep("gate", 0.0, s * v, steps, dict(drain=s * v)),
    )
