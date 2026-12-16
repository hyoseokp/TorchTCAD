"""Learn GAA operators with implicit responses. Do not use the test split to fit.
Run gaa_corpus.py first. The coarse responses do not require fine labels.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from gaa_corpus import VGS, device, params, samples
from scipy.optimize import minimize

from torchtcad.solver import Simulation
from torchtcad.splg import (
    COARSE,
    LIMITS,
    MODEL_NAME,
    apply_coefficients,
    normalized,
    operator_basis,
    predict,
    response_derivatives,
)


def probe(x, theta, backend="cpu", derivatives=True, vg=VGS, drain=0.7):
    v = device(x, COARSE)
    current = []
    q = []
    jac = []
    dq = []
    begin = time.perf_counter()
    with Simulation(
        v,
        backend=backend,
        strict=True,
        linear="cudss" if backend == "cuda" else "superlu",
        keep_fields=False,
        atol=2.0e-10,
        rtol=1.0e-10,
    ) as s:
        if theta is not None:
            apply_coefficients(s, theta)
        ops = operator_basis(s.op)
        kcl = 0.0
        for g in vg:
            s.solve_bias(dict(gate=g, drain=drain))
            rec = s.record()
            if not rec["accepted"] or rec["I_A"]["drain"] <= 0:
                raise ArithmeticError("Charge balance or current sign")
            current.append(rec["I_A"]["drain"])
            q.append(rec["Q_C"]["gate"])
            kcl = max(kcl, rec["kcl_A"])
            if derivatives:
                vi, vq = response_derivatives(s, ops)
                jac.append(vi / current[-1])
                dq.append(vq)
        return dict(
            x=x,
            theta=theta if theta is not None else np.zeros(len(LIMITS)),
            current=current,
            q=q,
            jac=jac,
            dq=dq,
            max_kcl_A=kcl,
            linear_solves=s.stats["linear_solves"],
            seconds=time.perf_counter() - begin,
        )


def prepare(folder, rounds=0, backend="cpu", splits=None):
    folder = Path(folder)
    path = folder / f"pass{rounds}"
    path.mkdir(exist_ok=True, parents=True)
    weights = None if rounds == 0 else dict(np.load(folder / f"weights{rounds - 1}.npz"))
    for tag, j, x in samples():
        if splits and tag not in splits:
            continue
        fn = path / f"{tag}_{j:03d}.npz"
        if fn.is_file():
            continue
        try:
            data = probe(x, predict(weights, x) if weights else None, backend, tag == "train")
            np.savez(fn, **data)
            print(tag, j, data["seconds"], data["max_kcl_A"], flush=True)
        except Exception as e:
            print(tag, j, "FAILED", repr(e), flush=True)
            raise


def read(folder, stage, tag):
    folder = Path(folder)
    pairs = []
    for label, j, x in samples():
        if tag != label:
            continue
        fn = f"{label}_{j:03d}"
        high = json.loads((folder / "gaa_corpus" / (fn + ".json")).read_text())
        if not high["ok"] or high["design"] != params(x) or high["Vg"] != VGS.tolist():
            raise ValueError(fn)
        with np.load(folder / f"pass{stage}" / (fn + ".npz"), allow_pickle=False) as f:
            pairs.append(dict(dict(f), refI=high["id_A"], refQ=high["qg_C"], fine_time=high["time_s"]))
    return {k: np.array([r[k] for r in pairs]) for k in pairs[0]}


def train(
    folder, stage, penalty, hidden=20, *, charge_weight=0.25, trust_scale=None, name=MODEL_NAME, db=None
):
    folder = Path(folder)
    if db is None:
        db = read(folder, stage, "train")
    X = normalized(db["x"])
    N = len(X)
    Qscale = 1.0e-17
    # Log-current and gate-charge residuals. Labels are not used at inference.
    wI = np.tile(np.array([1.0, 1.0, 1.0, 1.0, 1.1, 1.3, 1.6]), db["current"].shape[1] // len(VGS))
    wQ = charge_weight
    mat = np.concatenate([db["jac"] * wI[None, :, None], db["dq"] * (wQ / Qscale)], axis=1)
    err = np.column_stack(
        [np.log(db["current"] / db["refI"]) * wI[None, :], (db["q"] - db["refQ"]) * (wQ / Qscale)]
    )
    rng = np.random.default_rng(1151)
    if stage == 0:
        initial = dict(
            U=rng.normal(0, 0.28, (4, hidden)),
            bias=np.zeros(hidden),
            W=rng.normal(0, 0.002, (hidden, len(LIMITS))),
            offset=np.zeros(len(LIMITS)),
        )
    else:
        w0 = dict(np.load(folder / f"weights{stage - 1}.npz"))
        initial = {k: w0[k] for k in ("U", "bias", "W", "offset")}
    split = np.cumsum([x.size for x in initial.values()])[:-1]

    def unpack(p):
        return {k: c.reshape(v.shape) for (k, v), c in zip(initial.items(), np.split(p, split))}

    def pack(p):
        return np.concatenate([p[k].ravel() for k in initial])

    prev = db["theta"]

    def loss(p):
        w = unpack(p)
        h = np.tanh(X @ w["U"] + w["bias"])
        s = np.tanh(h @ w["W"] + w["offset"])
        delta = LIMITS * s - prev
        e = err + np.einsum("bki,bi->bk", mat, delta)
        rate = penalty
        reg = 1.0e-7
        # A local trust region controls response linearisation error.
        trust = (0.0015 if stage == 0 else 0.0006) if trust_scale is None else trust_scale
        val = (
            np.sum(e * e) + rate * np.sum(s * s) + trust * np.sum((delta / LIMITS) ** 2)
        ) / N + reg * (p @ p)
        dy = (
            (2 / N)
            * (np.einsum("bki,bk->bi", mat, e) * LIMITS + rate * s + trust * delta / LIMITS)
            * (1.0 - s * s)
        )
        dh = dy @ w["W"].T * (1 - h * h)
        g = pack(dict(U=X.T @ dh, bias=dh.sum(0), W=h.T @ dy, offset=dy.sum(0))) + 2 * reg * p
        return val, g

    start = pack(initial)
    fit = minimize(
        loss,
        start,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 800, "ftol": 1e-13, "maxcor": 32, "gtol": 1e-10},
    )
    print("stage", stage, "loss", loss(start)[0], fit.fun, fit.nit, fit.message, flush=True)
    np.savez(
        folder / f"weights{stage}.npz", **unpack(fit.x), model=name, stage=stage, regularization=penalty
    )
    return fit


def metrics(folder, stage, label):
    data = read(folder, stage, label)
    r = data["refI"]
    y = data["current"]
    e = np.abs(y / r - 1.0)
    sq = np.abs(data["q"] - data["refQ"])
    return dict(
        split=label,
        stage=stage,
        devices=len(r),
        median_relative=float(np.median(e)),
        mean_relative=float(e.mean()),
        p95_relative=float(np.quantile(e, 0.95)),
        max_relative=float(e.max()),
        log_current_rms_dec=float(np.sqrt(np.mean(np.log10(y / r) ** 2))),
        Ion_MARE=float(e[:, -1].mean()),
        Ioff_MARE=float(e[:, 0].mean()),
        charge_rel_L2=float(np.linalg.norm(sq) / np.linalg.norm(data["refQ"])),
        worst_KCL_A=float(data["max_kcl_A"].max()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path")
    p.add_argument("command", choices=["prepare", "train", "metrics", "verify"])
    p.add_argument("--stage", type=int, default=0)
    p.add_argument("--splits", nargs="+", default=["train", "validation"])
    p.add_argument("--penalty", type=float, default=0.00015)
    p.add_argument("--backend", default="cpu")
    a = p.parse_args()
    if a.command == "prepare":
        prepare(a.path, a.stage, a.backend, a.splits)
    if a.command == "train":
        train(a.path, a.stage, a.penalty)
    if a.command == "metrics":
        for tag in a.splits:
            print(json.dumps(metrics(a.path, a.stage, tag)))
    if a.command == "verify":
        x = next(samples())[-1]
        p = probe(x, None)
        v = np.random.default_rng(839).normal(size=len(LIMITS))
        low = probe(x, -v * 1e-5, derivatives=False)
        hi = probe(x, v * 1e-5, derivatives=False)
        for label, k in [("current", "jac"), ("q", "dq")]:
            fd = (np.asarray(hi[label]) - low[label]) / (2e-5)
            if k == "jac":
                fd /= p["current"]
            est = np.array(p[k]) @ v
            diff = np.linalg.norm(fd - est) / np.linalg.norm(fd)
            print(label, diff)
            if diff > 1e-5:
                raise ValueError("Invalid gradient")
