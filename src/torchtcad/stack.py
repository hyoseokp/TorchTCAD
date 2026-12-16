"""Stacked nanosheets with a shared source and drain and two explicit dielectrics."""

from __future__ import annotations

from .device import Device, axis, box, contact, sweep


def nanosheet_stack(
    length_nm=20.0,
    height_nm=5.0,
    width_nm=14.0,
    extension_nm=10.0,
    spacer_nm=4.0,
    il_nm=0.5,
    highk_nm=2.5,
    eps_highk=20.0,
    pitch_nm=14.0,
    sheets=3,
    junction_nm=1.5,
    channel_cm3=1.0e16,
    sd_cm3=1.0e19,
    workfunction_V=-0.08,
    polarity="n",
    underlap_nm=0.0,
    supply_V=0.7,
    steps=15,
    resolution=1.0,
):
    """An ideal conductor clamps all external faces of the high-k stack.
    The void between each source/drain block and the gate is insulating.
    """
    if not 1 <= sheets <= 10 or sheets != int(sheets):
        raise ValueError("Choose 1 to 10 sheets")
    sheets = int(sheets)
    if polarity not in ("n", "p"):
        raise ValueError("polarity must be n or p")
    s = 1.0 if polarity == "n" else -1.0
    n = lambda x: max(1, round(resolution * x))
    if not 0.1 <= resolution <= 6.0:
        raise ValueError("Invalid stack resolution")
    E = extension_nm
    L = length_nm
    S = spacer_nm
    H = height_nm
    W = width_nm
    I = il_nm
    K = highk_nm
    P = pitch_nm
    D = I + K
    T = 2 * E + L
    if min(L, H, W, I, K, eps_highk, channel_cm3, sd_cm3, S, E - S, junction_nm, supply_V) <= 0 or (
        sheets > 1 and P <= H + 2 * D
    ):
        raise ValueError("Check geometry, doping, positive margins and sheet pitch")
    if abs(underlap_nm) > S:
        raise ValueError("Overlap limited to spacer length")
    slab = (sheets - 1) * P + 2 * D + H
    side = W + 2 * D
    x = axis(0, (E - S, n(3), 0.5), (E, n(3)), (E + L, n(12)), (E + L + S, n(3)), (T, n(3), 2.0))

    def across(a, h, N):
        return axis(
            a,
            (a + K, n(1)),
            (a + D, n(1)),
            (a + D + h / 2, n(N), 2.0),
            (a + D + h, n(N), 0.5),
            (a + D + h + I, n(1)),
            (a + 2 * D + h, n(1)),
        )

    y = []
    z = across(0.0, W, 3)

    def bounds(x0, x1, y0, y1, z0, z1):
        return [[x0, x1], [y0, y1], [z0, z1]]

    regions = [
        box("raised_source", "Si", bounds(0.0, E - S, 0.0, slab, 0.0, side)),
        box("raised_drain", "Si", bounds(T - E + S, T, 0.0, slab, 0.0, side)),
    ]
    contacts = [
        contact("source", "ohmic", "x-", [None, None, None], at_nm=0.0),
        contact("drain", "ohmic", "x+", [None, None, None], at_nm=T),
    ]
    for j in range(sheets):
        a = j * P
        y.extend(across(a, H, 2))
        hk = f"outer{j}"
        regions.extend(
            [
                box(hk, "high_k", bounds(E, E + L, a, a + H + 2 * D, 0.0, side)),
                box(f"interface{j}", "SiO2", bounds(E, E + L, a + K, a + 2 * D + H - K, K, side - K)),
                box(f"sheet{j}", "Si", bounds(E - S, E + L + S, a + D, a + D + H, D, side - D)),
            ]
        )
        for face in ("y-", "y+", "z-", "z+"):
            contacts.append(
                contact("gate", "metal", face, region=hk, workfunction_V=s * workfunction_V)
            )
    doping = [dict(type="constant", value_cm3=-s * channel_cm3)]
    for center, sign in ((E - underlap_nm, -1), (E + L + underlap_nm, 1)):
        doping.append(
            dict(
                type="erfc",
                axis="x",
                value_cm3=s * (sd_cm3 + channel_cm3),
                direction=sign,
                center_nm=center,
                width_nm=junction_nm,
            )
        )
    return Device(
        f"{sheets}-sheet Si / SiO2 / high-k GAA",
        [x, y, z],
        regions,
        contacts,
        doping,
        materials={"high_k": dict(kind="dielectric", eps=eps_highk)},
        model=dict(mobility="doping", vsat=True, srh=True),
        metadata=dict(
            architecture="stack",
            sheets=sheets,
            channel_start_nm=E,
            channel_end_nm=E + L,
            height_nm=H,
            width_nm=W,
            pitch_nm=P,
            stack_offset_nm=D,
            il_nm=I,
            highk_nm=K,
            spacer_nm=S,
            eot_nm=I + K * 3.9 / eps_highk,
            polarity=polarity,
            supply_V=supply_V,
            scope="explicit Si, SiO2 and high-k, ideal metal, insulating spacer void, shared contacts",
        ),
        sweep=sweep("gate", 0.0, s * supply_V, steps, dict(drain=s * supply_V)),
    )
