"""Mesh and subband-cutoff studies of a (100) silicon inversion layer."""

import argparse
from pathlib import Path

import numpy as np

from torchtcad import example, simulate
from torchtcad.confinement import inversion
from torchtcad.dataset import atomic
from torchtcad.device import axis
from torchtcad.results import metadata

VOLTAGES = np.array([0.4, 0.55, 0.7, 0.85, 1.0, 1.15, 1.2])


def dd(nc, quantum, scale=1.0):
    d = example("moscap", explicit=False, eot_nm=1.5, depth_nm=160.0, doping_cm3=-1e17)
    d.axes = [
        axis(
            0.0,
            (6.0, int(100 * scale), 4.0),
            (25.0, int(42 * scale), 3.0),
            (160.0, int(100 * scale), 2.0),
        )
    ]
    d.materials["Si"] = {"Nc_cm3": nc}
    d.model["statistics"] = "fermi"
    if quantum:
        d.model["quantum"] = {
            "method": "dg",
            "mass_n": 1.0 / 3.0,
            "mass_p": 1.0e6,
            "penetration_nm": 0.10,
        }
    r = simulate(d, [dict(gate=v) for v in VOLTAGES], frequencies=[0.0], strict=True, linear="superlu")
    w = r.mesh.active_volume / d.area_nm2
    rows = []
    for j, v in enumerate(VOLTAGES):
        y = r.fields[j]
        sheet = (y["n_cm3"] * w).sum()
        pos = r.mesh.points[:, 0]
        rows.append(
            dict(
                gate_V=float(v),
                surface_V=float(y["phi_V"][0]),
                charge_C_m2=r.charge()[j] * 1.0e12,
                electrons_cm2=float(sheet * 1.0e-7),
                centroid_nm=float((pos * w * y["n_cm3"]).sum() / sheet),
                charge_derivative_F_m2=r.ac[j]["dQ_dV_F"][0][0] * 1.0e12,
                n_cm3=y["n_cm3"].tolist(),
                phi_V=y["phi_V"].tolist(),
            )
        )
    return dict(points=rows, x_nm=pos.tolist(), model=d.model, nodes=r.mesh.n)


def compare(values, ref):
    def array(curve, k):
        return np.asarray([p[k] for p in curve["points"]])

    out = {}
    for key in ("charge_C_m2", "electrons_cm2", "centroid_nm", "surface_V"):
        a = array(values, key)
        b = array(ref, key)
        out[key] = dict(
            relative_l2=float(np.linalg.norm(a - b) / np.linalg.norm(b)),
            max_abs=float(max(abs(a - b))),
            maximum_relative=float(max(abs(a / b - 1))),
        )
    return out


def run(path):
    report = dict(
        metadata=metadata(),
        sweeps={},
        comparisons={},
        description="300 K (100) inversion, uniform acceptors 1e17 per cm3. Fermi statistics. Self-consistent effective-mass finite-difference electrons and local holes. DG has a 0.10 nm extrapolation length. Operators and contacts differ at the barrier.",
    )
    path.parent.mkdir(exist_ok=True, parents=True)
    sweeps = report["sweeps"]
    for n, s in [(320, 36), (640, 36), (1280, 36), (1280, 56)]:
        r = inversion(VOLTAGES, intervals=n, states=s, profiles=True)
        sweeps[f"SP{n}k{s}"] = r
        print(n, s, r["points"][-1]["charge_C_m2"], r["points"][-1]["centroid_nm"], flush=True)
        atomic(path, report)
    ref = sweeps["SP1280k56"]
    for code, q, res in [("classical", False, 1.0), ("dg", True, 1.0), ("dg_dense", True, 2.0)]:
        sweeps[code] = dd(ref["Nc_cm3"], q, res)
        print(
            code,
            sweeps[code]["points"][-1]["charge_C_m2"],
            sweeps[code]["points"][-1]["centroid_nm"],
            flush=True,
        )
    for key, obj in sweeps.items():
        if obj is not ref:
            report["comparisons"][key] = compare(obj, ref)
    report["dg_refinement"] = compare(sweeps["dg"], sweeps["dg_dense"])
    atomic(path, report)
    print("DG error", report["comparisons"]["dg_dense"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("validation/confined.json"))
    run(p.parse_args().out)
