import csv
import time

import numpy as np

from torchtcad.solver import simulate
from torchtcad.templates import axis, example


def make(
    L=500.0,
    wf=-0.285,
    D=2e17,
    mu=0.48,
    eot=2.8,
    thickness=300.0,
    slope=1.0,
    resolution=1.0,
    sd=1e19,
    polarity="n",
):
    ext = 80.0
    h = thickness
    d = example(
        "planar",
        polarity=polarity,
        length_nm=L,
        height_nm=h,
        width_nm=10000.0,
        eot_nm=eot,
        extension_nm=ext,
        junction_nm=11.0,
        channel_cm3=D,
        sd_cm3=sd,
        workfunction_V=wf,
        supply_V=1.2,
        depth_nm=55.0,
        channel_intervals=12,
    )
    a = ext
    b = ext + L
    n = lambda x: max(1, round(x * resolution))
    hs = axis(
        0.0, (a - 25.0, n(3), 0.4), (a, n(4)), (a + 22.0, n(4)), (a + L / 2, n(6), max(2.0, L / 85.0))
    )
    d.axes = [
        hs + [a + b - x for x in hs[-2::-1]],
        axis(0.0, (h - 80.0, n(5), 0.5), (h - 30.0, n(5)), (h - 4.0, n(6), 0.3), (h, n(6), 0.35)),
    ]
    for p in d.contacts:
        if p["name"] in ("source", "drain"):
            p["window"][1] = [h - 25.0, h]
    d.temperature_K = 300.15
    d.model.update({"mu_" + polarity + "_scale": mu}, vsat=True)
    return d


def measured(l=0.5, polarity="nmos", vd=0.05):
    raw = list(csv.DictReader(open("validation/ihp_extract.csv", encoding="utf8")))
    vg = np.array(
        [
            float(x["Vg"])
            for x in raw
            if float(x["L_um"]) == l and x["polarity"] == polarity and float(x["Vd"]) == vd
        ]
    )
    arr = np.array(
        [
            float(x["Id"])
            for x in raw
            if float(x["L_um"]) == l and x["polarity"] == polarity and float(x["Vd"]) == vd
        ]
    )
    i = np.argsort(vg)
    return vg[i], arr[i]


def compute(L=0.5, Vd=0.05, backend="cuda", gate=np.arange(0.0, 1.20001, 0.1), **p):
    d = make(L=L * 1000, **p)
    t = time.perf_counter()
    r = simulate(
        d, [dict(gate=g, drain=Vd) for g in gate], backend=backend, strict=False, keep_fields=False
    )
    x, y = measured(L, vd=Vd)
    target = np.interp(gate, x, y)
    print(
        p,
        "shape",
        r.mesh.n,
        "steps",
        r.stats["linear_solves"],
        "time",
        round(time.perf_counter() - t, 3),
        "KCL",
        r.ok,
    )
    print(np.array2string(np.array([gate, target, r.current(), r.current() / target]).T, precision=4))


if __name__ == "__main__":
    compute()
