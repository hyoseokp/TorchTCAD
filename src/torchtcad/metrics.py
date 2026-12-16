"""Bias-aware electrical metrics. All reported currents are per simulated device."""

from __future__ import annotations

import numpy as np


def transfer_metrics(
    gate, current, *, polarity="n", threshold_A=1.0e-7, ss_window_A=(1.0e-12, 1.0e-9), supply_V=None
):
    """Constant-current threshold with log-current interpolation and fitted SS."""
    if polarity not in ("n", "p"):
        raise ValueError("polarity must be n or p")
    sign = -1.0 if polarity == "p" else 1.0
    x = np.asarray(gate, dtype=float) * sign
    y = abs(np.asarray(current, float))
    if len(x) != len(y) or len(x) < 2 or not np.isfinite(np.r_[x, y]).all():
        raise ValueError("Expected at least two finite samples")
    if not 0 < ss_window_A[0] < ss_window_A[1] or threshold_A <= 0:
        raise ValueError("Invalid extraction bounds")
    order = np.argsort(x)
    x = x[order]
    y = y[order]
    if np.any(np.diff(x) <= 1.0e-12):
        raise ValueError("Keep drain and body voltage fixed and use distinct gate steps")
    positive = y > 0
    gm = np.gradient(y, x, edge_order=2 if len(x) > 2 else 1)
    out = dict(
        Ion_A=None,
        Ioff_A=None,
        on_off_ratio=None,
        Vth_V=None,
        gm_peak_S=float(np.max(gm)),
        SS_mV_dec=None,
        threshold_A=float(threshold_A),
        ss_window_A=list(ss_window_A),
        issues=[],
    )
    vdd = float(supply_V) if supply_V is not None else float(x[-1])

    def at(v):
        hits = np.flatnonzero(np.isclose(x, v, atol=1.0e-9, rtol=0))
        return float(y[hits[0]]) if len(hits) else None

    out.update(Ioff_A=at(0.0), Ion_A=at(vdd), abs_Vg_on_V=vdd)
    if out["Ioff_A"] and out["Ion_A"] is not None:
        out["on_off_ratio"] = out["Ion_A"] / out["Ioff_A"]
    if not positive.all():
        out["issues"].append("Nonpositive magnitude excluded from log extraction")
    if np.any(np.diff(y) < 0):
        out["issues"].append("Nonmonotone curve. Threshold uses the first upward crossing.")
    if positive.sum() >= 2:
        lp = np.log10(y[positive])
        xp = x[positive]
        target = np.log10(threshold_A)
        hit = np.flatnonzero((lp[1:] >= target) & (lp[:-1] < target))
        if len(hit):
            i = hit[0]
            out["Vth_V"] = float(
                sign * (xp[i] + (target - lp[i]) * (xp[i + 1] - xp[i]) / (lp[i + 1] - lp[i]))
            )
        elif lp[0] == target:
            out["Vth_V"] = float(sign * xp[0])
        ss = (y[positive] >= ss_window_A[0]) & (y[positive] <= ss_window_A[1])
        out["ss_samples"] = int(ss.sum())
        if ss.sum() >= 3 and np.ptp(lp[ss]) > 0.5:
            k, b = np.polyfit(xp[ss], lp[ss], 1)
            if k > 0:
                out["SS_mV_dec"] = float(1.0e3 / k)
                out["ss_r2"] = float(
                    1.0
                    - np.sum((lp[ss] - k * xp[ss] - b) ** 2) / np.sum((lp[ss] - np.mean(lp[ss])) ** 2)
                )
    if out["Vth_V"] is None:
        out["issues"].append("Threshold not bracketed")
    if out["SS_mV_dec"] is None:
        out["issues"].append("Need >=3 samples spanning >0.5 decade inside the SS window")
    return out


def metrics(result, **kw):
    ts = result.device.terminals
    if not {"drain", "gate"} <= set(ts) or len(result.points) < 2:
        return {}
    if any(np.ptp(result.voltage(k)) > 1.0e-10 for k in ts if k != "gate"):
        return {}
    if not result.ok:
        return {"issues": ["Rejected bias point: extraction suppressed"]}
    if np.any(np.diff(np.sort(result.voltage())) <= 1.0e-12):
        return {"issues": ["Repeated gate bias. Select a single sweep branch for metric extraction."]}
    kw.setdefault("polarity", result.device.metadata.get("polarity", "n"))
    kw.setdefault("supply_V", result.device.metadata.get("supply_V"))
    return transfer_metrics(result.voltage(), result.current(), **kw)


def dibl(low, high, **kw):
    """DIBL in mV/V using the magnitudes of the two drain biases."""
    a, b = metrics(low, **kw), metrics(high, **kw)
    if a.get("Vth_V") is None or b.get("Vth_V") is None:
        raise ValueError("Missing threshold crossing")
    dv = abs(high.voltage("drain")[0]) - abs(low.voltage("drain")[0])
    if dv <= 0:
        raise ValueError("Expected the lower drain magnitude first")
    return float((abs(a["Vth_V"]) - abs(b["Vth_V"])) * 1000.0 / dv)
