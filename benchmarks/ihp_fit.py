"""Fit an effective planar Si deck. No private process profiles required."""

import json
import time
from pathlib import Path

import numpy as np
from ihp_device import make, measured
from scipy.optimize import least_squares

from torchtcad.sensitivity import terminal_gradient
from torchtcad.solver import Simulation


def par(x):
    return dict(wf=float(x[0]), D=float(1.0e17 * 10.0 ** x[1]), mu=float(x[2]), eot=float(x[3]))


def make_deck(x, L, res):
    return make(L=L * 1.0e3, resolution=res, **par(x))


def perform(x, L, vg, Vd=0.05, res=1.0, backend="cuda", gradient=False):
    dev = make_deck(x, L, res)
    pert = {}
    if gradient:
        for i, unit in enumerate(np.eye(len(x))):
            h = 1.0e-5
            ops = []
            for delta in (-h, h):
                d = make_deck(x + unit * delta, L, res)
                from torchtcad.transport import Transport

                ops.append(Transport(d, d.mesh()))
            pert[str(i)] = (*ops, 2 * h)
    curr = []
    jac = []
    kcl = []
    st = time.perf_counter()
    with Simulation(dev, backend=backend, keep_fields=False, strict=True) as sim:
        for g in vg:
            sim.solve_bias(dict(drain=Vd, gate=float(g)))
            rec = sim.record()
            if not rec["accepted"]:
                raise ValueError("Invalid KCL")
            jet = rec["I_A"]["drain"]
            if jet <= 0:
                raise ValueError("Nonpositive current")
            curr.append(jet)
            kcl.append(rec["kcl_A"])
            if gradient:
                out = terminal_gradient(sim, "drain", pert)
                jac.append(np.array(list(out["gradient"].values())) / jet)
    return np.array(curr), np.array(jac), max(kcl), time.perf_counter() - st


def fit():
    vg = np.arange(0.0, 1.201, 0.1)
    target = np.interp(vg, *measured(0.5))
    prev = []
    start = time.perf_counter()

    def fun(x):
        if not prev or np.any(prev[-1]["x"] != x):
            y, j, g, t = perform(x, 0.5, vg, gradient=True)
            e = np.log(y / target)
            data = dict(
                x=x.tolist(), value=y.tolist(), residual=e.tolist(), jac=j.tolist(), kcl=g, time=t
            )
            prev.append(data)
            print("fit", len(prev), np.linalg.norm(e), par(x), t, flush=True)
        return prev[-1]

    z = least_squares(
        lambda x: np.array(fun(x)["residual"]),
        np.array([-0.43, 0.3, 0.72, 2.8]),
        jac=lambda x: np.array(fun(x)["jac"]),
        bounds=([-0.7, -0.4, 0.1, 1.7], [-0.06, 1.0, 1.5, 4.5]),
        max_nfev=25,
        ftol=5e-6,
    )
    record = dict(
        parameters=par(z.x),
        x=z.x.tolist(),
        evaluations=prev,
        message=z.message,
        train_VG=vg.tolist(),
        target=target.tolist(),
        time=time.perf_counter() - start,
        scope="Effective electrostatic and mobility fit on one measured planar device at Vd=0.05 V. Unknown process parameters. No validation for GAA.",
    )
    Path("validation/ihp_fit.json").write_text(json.dumps(record, indent=2))
    return z.x


def verify(x):
    result = []
    for length, res, vd in [
        (0.5, 1.0, 0.05),
        (0.5, 1.55, 0.05),
        (1.2, 1.0, 0.05),
        (2.0, 1.0, 0.05),
        (0.18, 1.0, 0.05),
        (0.5, 1.0, 0.6),
        (0.5, 1.0, 1.2),
    ]:
        vg = np.arange(0.0, 1.201, 0.05)
        target = np.interp(vg, *measured(length, vd=vd))
        try:
            y, j, k, t = perform(x, length, vg, vd, res)
            row = dict(
                L_um=length,
                W_um=10.0,
                resolution=res,
                Vd=vd,
                Vg=vg.tolist(),
                prediction=y.tolist(),
                measured=target.tolist(),
                max_kcl_A=k,
                relative_l2=float(np.linalg.norm(y - target) / np.linalg.norm(target)),
                rms_dec=float(np.sqrt(np.mean(np.log10(y / target) ** 2))),
                ion_error=float(y[-1] / target[-1] - 1.0),
                time=t,
            )
            print(length, res, vd, row["relative_l2"], row["rms_dec"], row["ion_error"], flush=True)
        except Exception as exc:
            row = dict(L_um=length, resolution=res, Vd=vd, error=str(exc))
            print(row, flush=True)
        result.append(row)
        Path("validation/ihp_test.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    x = fit()
    verify(x)
