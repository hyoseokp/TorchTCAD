"""Parametric reference structures. Dimensions in nm. Positive doping means donors."""

import math

from .device import Device, axis, box, contact, sweep


def _res(x):
    k = float(x)
    if not 0.1 <= k <= 12:
        raise ValueError("resolution must be in [0.1,12]")
    return lambda n: max(1, round(k * n))


def pn(
    length_nm=2000.0,
    doping_cm3=1e17,
    transition_nm=10.0,
    intervals=501,
    area_nm2=1.0e6,
    resolution=1.0,
    dim=1,
    width_nm=100.0,
    height_nm=60.0,
    polarity=1,
):
    n = _res(resolution)(intervals)
    if not 1 <= int(dim) <= 3 or n > 300000:
        raise ValueError("Invalid diode dimension or intervals")
    s = 1 if polarity > 0 else -1
    axes = [axis(0, (length_nm, n))]
    if dim > 1:
        axes.append(axis(0, (height_nm, 2)))
    if dim > 2:
        axes.append(axis(0, (width_nm, 2)))
    return Device(
        f"{dim}D Si PN junction",
        axes,
        [box("bulk", "Si", None, -s * doping_cm3)],
        [contact("anode", "ohmic", "x-"), contact("cathode", "ohmic", "x+")],
        doping=[
            dict(
                type="tanh",
                value_cm3=2 * s * doping_cm3,
                axis="x",
                center_nm=length_nm * 0.5,
                width_nm=2 * transition_nm,
            )
        ],
        model=dict(mobility="constant", srh=True),
        area_nm2=area_nm2,
        width_nm=width_nm,
        materials={"Si": dict(mu_n=400.0, mu_p=200.0, tau_n_s=1e-5, tau_p_s=1e-5, eps=11.1)},
        sweep=sweep("anode", -0.3 * s, 0.55 * s, 18),
    )


def resistor(length_nm=500.0, width_nm=100.0, height_nm=60.0, dim=3, doping_cm3=1e17, resolution=1.0):
    n = _res(resolution)
    axes = [axis(0, (length_nm, n(14))), axis(0, (height_nm, n(4))), axis(0, (width_nm, n(5)))][:dim]
    return Device(
        f"{dim}D Si resistor",
        axes,
        [box("bulk", "Si", None, doping_cm3)],
        [contact("source", "ohmic", "x-"), contact("drain", "ohmic", "x+")],
        model=dict(mobility="constant", srh=True),
        width_nm=width_nm,
        area_nm2=width_nm * height_nm,
        sweep=sweep("drain", 0.0, 0.2, 5),
    )


def moscap(
    eot_nm=1.8,
    doping_cm3=-1e17,
    depth_nm=400.0,
    area_nm2=1.0e6,
    resolution=1.0,
    workfunction_V=0.0,
    explicit=False,
):
    n = _res(resolution)
    x = axis(0, (depth_nm, n(96), 200.0))
    regions = [box("silicon", "Si", None, doping_cm3)]
    if explicit:
        x = axis(-eot_nm, (0, n(3)))[:-1] + x
        regions += [box("oxide", "SiO2", [[-eot_nm, 0]])]
    return Device(
        "MOS capacitor",
        [x],
        regions,
        [
            contact(
                "gate",
                "metal" if explicit else "gate",
                "x-",
                eot_nm=eot_nm,
                workfunction_V=workfunction_V,
            ),
            contact("bulk", "ohmic", "x+"),
        ],
        model=dict(mobility="constant", srh=True),
        area_nm2=area_nm2,
        sweep=sweep("gate", -0.8, 1.2, 21),
    )


def transistor(
    kind="gaa",
    length_nm=20.0,
    height_nm=None,
    width_nm=None,
    eot_nm=1.0,
    extension_nm=10.0,
    junction_nm=1.5,
    channel_cm3=1e16,
    sd_cm3=1.0e19,
    workfunction_V=-0.08,
    supply_V=0.7,
    polarity="n",
    resolution=1.0,
    sheets=1,
    pitch_nm=14.0,
    underlap_nm=0.0,
    depth_nm=None,
    steps=15,
    channel_intervals=None,
):
    """Horizontal x, height y, transverse z. Gate work function relative to intrinsic Si."""
    if kind not in ("gaa", "planar", "finfet", "double_gate"):
        raise ValueError("Unknown transistor")
    if polarity not in ("n", "p"):
        raise ValueError("polarity must be n or p")
    if int(sheets) != sheets or not 1 <= sheets <= 16 or (sheets != 1 and kind != "gaa"):
        raise ValueError("Only GAA supports 1-16 sheets")
    sheets = int(sheets)
    n = _res(resolution)
    sg = 1.0 if polarity == "n" else -1.0
    typ = {
        "planar": (32.0, 1000.0),
        "double_gate": (6.0, 1000.0),
        "finfet": (22.0, 7.0),
        "gaa": (6.0, 15.0),
    }
    h = float(height_nm if height_nm is not None else typ[kind][0])
    w = float(width_nm if width_nm is not None else typ[kind][1])
    dim = 3 if kind in ("finfet", "gaa") else 2
    l = float(length_nm)
    ext = float(extension_nm)
    if (
        min(h, w, l, eot_nm, junction_nm, sd_cm3, supply_V) <= 0
        or channel_cm3 < 0
        or abs(underlap_nm) >= min(ext, l / 2)
        or ext <= 0
    ):
        raise ValueError("Check positive dimensions, doping and underlap")
    if sheets > 1 and pitch_nm <= h + 2 * eot_nm:
        raise ValueError("Choose enough vertical pitch to isolate sheets")
    x0 = ext
    x1 = x0 + l
    end = x1 + ext
    delta = min(l / 4, ext * 0.4, 2 * float(junction_nm))
    x = axis(
        0,
        (x0 - delta, n(3), 0.4),
        (x0, n(3)),
        (x0 + delta, n(3)),
        (x1 - delta, n(channel_intervals or max(4, math.ceil(l / 3)))),
        (x1, n(3)),
        (x1 + delta, n(3)),
        (end, n(3), 2.5),
    )
    y = []
    regions = []
    for j in range(sheets):
        a = j * float(pitch_nm)
        if kind == "planar":
            y.extend(axis(0, (h, n(18), 0.05)))
        else:
            yy = axis(
                a,
                (a + h / 2, n(4 if kind == "finfet" else 2), 2.0),
                (a + h, n(4 if kind == "finfet" else 2), 0.5),
            )
            y.extend(yy)
        bounds = [None, [a, a + h]] + ([None] if dim == 3 else [])
        regions.append(box("Si" + str(j + 1), "Si", bounds, -sg * channel_cm3))
    axes = [x, y]
    if dim == 3:
        v = 3 if kind == "gaa" else 2
        axes += [axis(0, (w * 0.5, n(v), 2.0), (w, n(v), 0.5))]
    contacts = []
    profiles = []
    for j in range(sheets):
        a = j * float(pitch_nm)
        win = [None, [a, a + h]] + ([None] if dim == 3 else [])
        reg = "Si" + str(j + 1)
        ends = [("source", "x-"), ("drain", "x+")]
        for label, face in ends:
            window = win.copy()
            if kind == "planar":
                window[1] = [h - 0.22 * h, h]
            contacts.append(contact(label, "ohmic", face, window, region=reg))
        faces = dict(
            gaa=["y-", "y+", "z-", "z+"],
            finfet=["y+", "z-", "z+"],
            planar=["y+"],
            double_gate=["y-", "y+"],
        )[kind]
        for face in faces:
            window = win.copy()
            window[0] = [x0, x1]
            contacts.append(
                contact(
                    "gate",
                    "gate",
                    face,
                    window,
                    region=reg,
                    eot_nm=eot_nm,
                    workfunction_V=sg * workfunction_V,
                )
            )
        if kind == "planar":
            contacts.append(contact("bulk", "ohmic", "y-"))
        a_sd = dict(
            region=reg,
            type="erfc",
            value_cm3=sg * (sd_cm3 + channel_cm3),
            axis="x",
            width_nm=junction_nm,
        )
        if kind == "planar":
            # The implant is tapered toward the substrate and does not reach the body contact.
            a_sd["depth_axis"] = "y"
            a_sd["surface_nm"] = h
            a_sd["depth_nm"] = depth_nm if depth_nm is not None else h * 0.26
        profiles.extend(
            [
                dict(a_sd, center_nm=x0 - underlap_nm, direction=-1),
                dict(a_sd, center_nm=x1 + underlap_nm, direction=1),
            ]
        )
    return Device(
        f"{polarity.upper()} {kind.replace('_', ' ').upper()}",
        axes,
        regions,
        contacts,
        doping=profiles,
        model=dict(mobility="doping", srh=True, vsat=True),
        width_nm=w,
        metadata=dict(
            architecture=kind,
            channel_start_nm=x0,
            channel_end_nm=x1,
            polarity=polarity,
            gate_length_nm=l,
            height_nm=h,
            width_nm=w,
            eot_nm=eot_nm,
            sheets=sheets,
            supply_V=supply_V,
            scope="ideal gate EOT, isolated Si bodies, no parasitic interconnect",
        ),
        sweep=sweep("gate", 0.0, sg * supply_V, steps, dict(drain=sg * supply_V)),
    )


def example(name="gaa", **kwargs):
    if name == "pn":
        dev = pn(**kwargs)
    elif name == "resistor":
        dev = resistor(**kwargs)
    elif name == "wire":
        from .nanowire import wire

        dev = wire(**kwargs)
    elif name == "gaa3d":
        from .gaa3d.device import template
        dev=template(**kwargs)
    elif name == "stack":
        from .stack import nanosheet_stack

        dev = nanosheet_stack(**kwargs)
    elif name == "moscap":
        dev = moscap(**kwargs)
    elif name in ("planar", "gaa", "finfet", "double_gate"):
        dev = transistor(name, **kwargs)
    else:
        raise ValueError(f"Unknown device template {name}")
    dev.metadata["template"] = name
    dev.metadata["parameters"] = kwargs.copy()
    return dev
