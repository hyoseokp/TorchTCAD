"""A public, multi-length process calibration and interleaved holdout.

This is an effective drift-diffusion deck. Its length-dependent channel
doping is a smooth proxy for short-channel threshold shifts. No physical
implant or confidential process parameters can be inferred from this fit.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from ihp_device import make, measured

from torchtcad import calibrate
from torchtcad.dataset import atomic

LENGTHS = (0.13, 0.15, 0.18, 0.50, 1.2, 2.0, 5.0, 10.0)
TRAIN = (0.13, 0.50, 2.0, 10.0)
DRAINS = (0.05, 0.6, 1.2)


def bounds(lo, x, hi):
    return dict(min=lo, initial=x, max=hi)


def measurements():
    inputs = dict(
        parameters={
            "wf_V": bounds(-0.85, -0.675, -0.34),
            "eot_nm": bounds(1.8, 3.94, 5.0),
            "base_1e17": bounds(1.2, 4.85, 8.0),
            "boost_1e17": bounds(0.01, 3.0, 15.0),
            "length_scale_nm": bounds(12.0, 150.0, 2000.0),
            "mu_factor": bounds(0.5, 1.50, 2.2),
            "vsat_1e7": bounds(0.42, 1.08, 1.8),
            "sd_log10": bounds(18.75, 19.0, 20.0),
            "junction_nm": bounds(4.0, 11.0, 22.0),
        },
        curves=[],
    )
    for length in LENGTHS:
        for vd in DRAINS:
            fit = length in TRAIN and vd in (0.05, 1.2)
            vg = np.linspace(0.0, 1.2, 13 if fit else 25)
            vin, y = measured(length, vd=vd)
            if len(vin) != 38 or np.any(y <= 0) or vg[0] < vin[0] or vg[-1] > vin[-1]:
                raise ValueError("Bad measurement")
            data = np.interp(vg, vin, y)
            inputs["curves"].append(
                dict(
                    name=f"L{length}_VD{vd}",
                    W_um=10.0,
                    L_um=length,
                    Vd_V=vd,
                    kind="current",
                    terminal="drain",
                    split="fit" if fit else "test",
                    floor=3.0e-10,
                    bias=[dict(drain=vd, gate=float(v)) for v in vg],
                    target=data.tolist(),
                )
            )
    return inputs


def build(p, c):
    L = c["L_um"] * 1e3
    D = (p["base_1e17"] + p["boost_1e17"] / (1.0 + L / p["length_scale_nm"])) * 1e17
    dev = make(
        L=L,
        wf=p["wf_V"],
        D=D,
        mu=p["mu_factor"],
        eot=p["eot_nm"],
        resolution=c.get("resolution", 1.0),
        sd=10.0 ** p["sd_log10"],
    )
    dev.materials["Si"] = dict(vsat_n_cm_s=p["vsat_1e7"] * 1.0e7)
    for profile in dev.doping:
        profile["width_nm"] = p["junction_nm"]
    dev.metadata.pop("template", None)
    dev.metadata.update(effective_profile=p, channel_doping_cm3=D)
    dev.metadata["parameters"]["junction_nm"] = p["junction_nm"]
    dev.sweep = c["bias"]
    return dev


def report(folder, out, inputs):
    items = []
    for rec, c in zip(out["curves"], inputs["curves"]):
        y = rec["prediction"]
        ref = c["target"]
        items.append(
            dict(
                L_um=c["L_um"],
                W_um=c["W_um"],
                Vd=c["Vd_V"],
                measured=ref,
                prediction=y,
                Vg=[u["gate"] for u in c["bias"]],
                relative_l2=rec["relative_L2"],
                rms_dec=rec.get("rms_dec"),
                ion_error=float(y[-1] / ref[-1] - 1),
                fit=c["split"] == "fit",
                split=c["split"],
                unseen_length=c["L_um"] not in TRAIN,
                name=c["name"],
            )
        )
    result = dict(
        rows=items,
        method="Effective length-dependent doping, 9 global parameters, 104 fit points at 4 lengths. Transfer checks are exploratory.",
    )
    for label, cond in [
        ("fit", lambda x: x["fit"]),
        ("test", lambda x: not x["fit"]),
        ("unseen_length", lambda x: x["unseen_length"]),
    ]:
        part = [q for q in items if cond(q)]
        result[label] = dict(
            curve_count=len(part),
            points=sum(len(v["Vg"]) for v in part),
            median_relative_l2=float(np.median([r["relative_l2"] for r in part])),
            max_relative_l2=max(r["relative_l2"] for r in part),
            median_rms_dec=float(np.median([r["rms_dec"] for r in part])),
        )
        print(label, result[label], flush=True)
    atomic(folder / "scores.json", result)


def main():
    args = argparse.ArgumentParser()
    args.add_argument("folder", type=Path, nargs="?", default=Path("validation/ihp_family"))
    args.add_argument("--backend", default="cpu")
    args.add_argument("--max-evaluations", type=int, default=36)
    args.add_argument("--evaluate", action="store_true")
    a = args.parse_args()
    inputs = measurements()

    def see(x):
        print(
            x["evaluation"],
            x["rms_residual"],
            x["elapsed_s"],
            {k: round(v, 4) for k, v in x["parameters"].items()},
            flush=True,
        )

    if a.evaluate:
        out = json.loads((a.folder / "calibration.json").read_text(encoding="utf8"))
    else:
        out = calibrate(
            inputs,
            a.folder,
            builder=build,
            backend=a.backend,
            callback=see,
            max_evaluations=a.max_evaluations,
            linear="superlu" if a.backend == "cpu" else "cudss",
            ftol=1e-5,
        )
    if out["complete"]:
        report(a.folder, out, inputs)
        for c in inputs["curves"]:
            dev = build(out["parameters"], c)
            dev.save(a.folder / (c["name"] + ".json"))


if __name__ == "__main__":
    main()
