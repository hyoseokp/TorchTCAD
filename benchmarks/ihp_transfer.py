"""Complementary silicon calibration, with independent output-curve checks.

The full fitting objective and parameter ranges are stored before solving.
This exploratory study follows inspection of the earlier single-NMOS and
family fit. The independent Id-Vd records do not enter parameter fitting.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from ihp_device import make, measured
from ihp_family import DRAINS, LENGTHS, TRAIN, bounds

from torchtcad import calibrate, simulate
from torchtcad.dataset import atomic


def make_inputs(mos):
    pmos = mos == "pmos"
    sign = -1.0 if pmos else 1.0
    inputs = dict(
        polarity=mos,
        parameters={
            "wf_V": bounds(-0.89, -0.51 if pmos else -0.68, -0.15),
            "eot_nm": bounds(1.9, 3.4, 4.9),
            "base_1e17": bounds(0.6, 3.4, 10.0),
            "boost_1e17": bounds(0.01, 7.0, 25.0),
            "length_scale_nm": bounds(20.0, 120.0, 800.0),
            "mu_factor": bounds(0.18, 0.93 if pmos else 1.18, 2.35),
            "vsat_1e7": bounds(0.35, 0.78 if pmos else 1.0, 2.25),
            "sd_log10": bounds(18.4, 19.1, 20.0),
            "junction_nm": bounds(3.1, 7.0, 21.0),
            "nref_log10": bounds(16.0, 17.7, 19.4),
            "deltaL_nm": bounds(-15.0, 0.0, 36.0),
        },
        curves=[],
    )
    for length in LENGTHS:
        for vd in DRAINS:
            fit = length in TRAIN and vd in (0.05, 1.2)
            vg = sign * np.linspace(0.0, 1.2, 13 if fit else 25)
            vin, y = measured(length, polarity=mos, vd=vd * sign)
            if (
                len(vin) != 38
                or np.any(sign * y[vin * sign >= 0.0] <= 0)
                or min(vg) < vin[0] - 1.0e-8
                or max(vg) > vin[-1] + 1.0e-8
            ):
                raise ValueError("Bad measurement")
            inputs["curves"].append(
                dict(
                    name=f"L{length}_VD{vd}",
                    polarity=mos,
                    W_um=10.0,
                    L_um=length,
                    Vd_V=vd * sign,
                    kind="current",
                    terminal="drain",
                    split="fit" if fit else "test",
                    floor=3.0e-10,
                    point_weights=(1.0 + 5.0 * (vg / 1.2) ** 2).tolist(),
                    bias=[dict(drain=vd * sign, gate=float(v)) for v in vg],
                    target=np.interp(vg, vin, y).tolist(),
                )
            )
    return inputs


def build(p, c):
    kind = c["polarity"][0]
    L = c["L_um"] * 1.0e3 + p["deltaL_nm"]
    D = (p["base_1e17"] + p["boost_1e17"] / (1.0 + L / p["length_scale_nm"])) * 1e17
    d = make(
        L=L,
        wf=p["wf_V"],
        D=D,
        mu=p["mu_factor"],
        eot=p["eot_nm"],
        resolution=c.get("resolution", 1.0),
        sd=10.0 ** p["sd_log10"],
        polarity=kind,
    )
    d.materials["Si"] = {
        "vsat_" + kind + "_cm_s": p["vsat_1e7"] * 1.0e7,
        "nref_" + kind: 10.0 ** p["nref_log10"],
    }
    for profile in d.doping:
        profile["width_nm"] = p["junction_nm"]
    d.metadata.pop("template", None)
    d.metadata["parameters"]["junction_nm"] = p["junction_nm"]
    d.metadata.update(effective_parameters=p, channel_doping_cm3=D, drawn_length_um=c["L_um"])
    if "bias" in c:
        d.sweep = c["bias"]
    return d


def summarize(rows):
    summary = {}
    for group, items in rows.items():
        good = [v for v in items if v.get("relative_L2") is not None]
        failed = [v["name"] for v in items if v.get("relative_L2") is None]
        if not good:
            raise RuntimeError(group)
        err = [r["relative_L2"] for r in good]
        summary[group] = dict(
            curves=len(items),
            accepted=len(good),
            failed=failed,
            median=float(np.median(err)),
            maximum=float(max(err)),
            p90=float(np.percentile(err, 90)),
        )
    return summary


def evaluate(config, case, evidence, folder, backend):
    params = evidence["parameters"]
    measurements = json.loads(Path("validation/ihp_output_curves.json").read_text())
    rows = {"training": [], "other_transfer": [], "output_curves": []}
    for pred, src in zip(evidence["curves"], case["curves"]):
        rec = dict(**pred, bias=src["bias"], target=src["target"], L_um=src["L_um"])
        rows["training" if pred["split"] == "fit" else "other_transfer"].append(rec)
        deck = build(params, src)
        deck.save(folder / (rec["name"] + ".json"))
    for j, m in enumerate(measurements):
        if m["polarity"] != config:
            continue
        d = build(params, m)
        d.sweep = [dict(drain=v, gate=m["vgate"]) for v in m["drain"]]
        item = dict(
            name=f"IdVd_{j:02d}",
            length_um=m["L_um"],
            geometry_in_fit=m["L_um"] in TRAIN,
            measurement_index=j,
            voltage=m["drain"],
            gate=m["vgate"],
            target=m["id_A"],
        )
        try:
            s = simulate(d, backend=backend, strict=True, keep_fields=False)
            y = s.current()
            norm = np.linalg.norm(item["target"])
            item.update(
                prediction=y.tolist(),
                relative_L2=float(np.linalg.norm(y - item["target"]) / norm),
                KCL_A=max(p["kcl_A"] for p in s.points),
            )
        except (ValueError, ArithmeticError, RuntimeError) as exc:
            item.update(error=str(exc))
        rows["output_curves"].append(item)
        print(config, j, "output error", item.get("relative_L2", item.get("error")), flush=True)
    report = dict(
        summary=summarize(rows),
        polarity=config,
        near_bounds=evidence["near_bounds"],
        rows=rows,
        fit_scope="W 10 um, 27 deg C. Effective calibration with extra weight on higher gate voltages. No Id-Vd labels used for fitting.",
    )
    atomic(folder / "evaluation.json", report)
    print("summary", config, report["summary"], flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("device", choices=["nmos", "pmos"])
    p.add_argument("--backend", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--folder", type=Path)
    p.add_argument("--max-evaluations", type=int, default=32)
    p.add_argument(
        "--continue-from", type=Path, help="Warm-start the same training split in a new destination"
    )
    a = p.parse_args()
    dest = a.folder if a.folder else Path("validation") / ("ihp_" + a.device)
    desc = make_inputs(a.device)
    if a.continue_from:
        prior = json.loads((a.continue_from / "calibration.json").read_bytes())
        saved = json.loads((a.continue_from / "measurements.json").read_bytes())
        if saved.get("polarity") != a.device or saved["curves"] != desc["curves"]:
            raise ValueError("Prior split or polarity does not match")
        if dest.resolve() == a.continue_from.resolve():
            raise ValueError("Use a new folder for continuation")
        for k, param in desc["parameters"].items():
            param["initial"] = prior["parameters"][k]
        desc["warm_start_from"] = prior["input_sha256"]
    if not dest.exists():

        def record(x):
            print(
                a.device,
                x["evaluation"],
                x["rms_residual"],
                x["elapsed_s"],
                x["parameters"],
                flush=True,
            )

        out = calibrate(
            desc,
            dest,
            builder=build,
            backend=a.backend,
            callback=record,
            max_evaluations=a.max_evaluations,
            linear="superlu" if a.backend == "cpu" else "cudss",
            ftol=1.0e-5,
        )
    else:
        out = json.loads((dest / "calibration.json").read_bytes())
        if not out["complete"] or json.loads((dest / "measurements.json").read_bytes()) != desc:
            raise ValueError("Prior run incompatible")
    evaluate(a.device, desc, out, dest, a.backend)


if __name__ == "__main__":
    main()
