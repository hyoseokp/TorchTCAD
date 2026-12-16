"""Publication figures from stored numerical solutions. No hand-entered curve data."""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import PercentFormatter

root = Path("validation")
folder = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "figures"
folder.mkdir(parents=True, exist_ok=True)
navy = "#112B45"
slate = "#516984"
teal = "#007F73"
blue = "#285FA5"
orange = "#C56B24"
grid = "#DCE5ED"
pale = "#F1F6FA"
plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.edgecolor": grid,
        "axes.labelcolor": slate,
        "axes.linewidth": 0.85,
        "figure.dpi": 140,
        "text.color": navy,
        "xtick.color": slate,
        "ytick.color": slate,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.axisbelow": True,
        "mathtext.fontset": "dejavusans",
        "svg.hashsalt": "TorchTCAD2026",
        "svg.fonttype": "path",
    }
)


def load(name):
    return json.loads((root / name).read_bytes())


def text(f, x, y, s, sz=11, col=navy, bold=False, align="left"):
    return f.text(
        x, y, s, fontsize=sz, color=col, fontweight="bold" if bold else "normal", ha=align, va="center"
    )


def rule(f, y, start=0.05, end=0.95, c=grid):
    f.lines.append(Line2D([start, end], [y, y], color=c, linewidth=0.85, transform=f.transFigure))


def title(f, name, subtitle, ribbon):
    text(f, 0.049, 0.948, "TorchTCAD    /    SPLGTCAD", 11, teal, True)
    text(f, 0.952, 0.948, ribbon, 10, slate, True, "right")
    rule(f, 0.918)
    text(f, 0.049, 0.866, name, 23, navy, True)
    text(f, 0.05, 0.819, subtitle, 11, slate)


def style(ax, x, y, title):
    ax.set_title(title, loc="left", fontweight="bold", pad=13, color=navy, fontsize=13)
    ax.set_xlabel(x, labelpad=7)
    ax.set_ylabel(y, labelpad=7)
    ax.grid(axis="y", color=grid, linewidth=0.7)
    ax.tick_params(axis="both", labelsize=9.8, pad=6)


def save(f, name):
    f.savefig(folder / (name + ".png"), dpi=166, facecolor="white")
    f.savefig(folder / (name + ".svg"), metadata={"Date": None})
    plt.close(f)


def study(name):
    desc = load(f"{name}/design.json")
    d = {}
    for which in ("initial", "optimized"):
        pts = load(f"{name}/{which}/result.json")["points"]
        arr = np.array([[q["V"]["gate"], q["I_A"]["drain"], q["Q_C"]["gate"]] for q in pts])
        x, y, q = arr.T
        assert len(x) == 29 and np.all(y > 0)
        d[which] = dict(
            x=x,
            id=y,
            ion=y[-1],
            off=y[0],
            charge=q[-1] - q[0],
            delay=(q[-1] - q[0]) / y[-1],
            p=desc[which]["parameters"],
        )
    return d


def designs():
    studies = [study(key) for key in ("learned_design", "dimensions", "delay")]
    a = studies[0]["initial"]
    rows = [a] + [item["optimized"] for item in studies]
    labels = ["Initial", "Drive + gate offset", "Geometry only", "Charge / current"]
    colors = [slate, blue, teal, orange]
    f = plt.figure(figsize=(12.5, 8.65))
    title(
        f,
        "Drive current and gate charge favor different shapes",
        "Single Si nanosheet   ·   40 nm total length   ·   90 nm² cross-section   ·   1 nm EOT   ·   300 K   ·   Drain bias 0.70 V",
        "GAA    /    INVERSE DESIGN",
    )
    ax = f.add_axes([0.096, 0.438, 0.372, 0.275])
    bx = f.add_axes([0.585, 0.438, 0.354, 0.275])
    style(ax, "Gate voltage (V)", "Drain current (µA)", "Transfer curves at fixed drain bias")
    style(bx, "Gate voltage (V)", "Change in drain current (%)", "Change relative to the initial shape")
    for k, (r, c, label) in enumerate(zip(rows, colors, labels)):
        ax.plot(r["x"], r["id"] * 1.0e6, color=c, lw=2.0, ls="--" if not k else "-", label=label)
        if k:
            bx.plot(r["x"], 100 * (r["id"] / a["id"] - 1), color=c, lw=2.0)
    bx.axhline(0, color=slate, ls="--", lw=1.0)
    ax.set_ylim(0, 14.25)
    for t in (ax, bx):
        t.set_xlim(0.0, 0.7)
        t.set_xticks(np.arange(0.0, 0.7001, 0.1))
        t.tick_params(axis="both", labelsize=9.5)
    ax.legend(loc="upper left", frameon=False, fontsize=9.4, handlelength=2.6)
    rule(f, 0.338)
    for j, (s, x) in enumerate(
        zip(
            [
                "Objective",
                "Gate L",
                "H × W",
                "Underlap",
                "Offset",
                "Drive",
                "Leakage",
                "ΔQ gate",
                "ΔQ / Ion",
            ],
            [0.052, 0.270, 0.392, 0.484, 0.581, 0.666, 0.757, 0.849, 0.945],
        )
    ):
        text(f, x, 0.307, s, 10, slate, True, "left" if j == 0 else "right")
    for j, (r, c, label) in enumerate(zip(rows, colors, labels)):
        y = 0.262 - j * 0.048
        if j % 2 == 0:
            f.patches.append(
                FancyBboxPatch(
                    (0.045, y - 0.023),
                    0.915,
                    0.046,
                    boxstyle="round,pad=0.001,rounding_size=0.004",
                    facecolor=pale,
                    edgecolor="none",
                    transform=f.transFigure,
                    zorder=-1,
                )
            )
        text(f, 0.052, y, label, 9.6, c, True)
        p = r["p"]
        for x, v in [
            (0.270, f"{p['length_nm']:.2f} nm"),
            (0.392, f"{p['height_nm']:.1f} × {p['width_nm']:.2f} nm"),
            (0.484, f"{p['underlap_nm']:.3f} nm"),
            (0.581, f"{p['workfunction_V'] * 1e3:.1f} mV"),
        ]:
            text(f, x, y, v.replace("-", "−"), 9.8, navy, False, "right")
        for lab, x, unit, base in [
            ("ion", 0.666, "µA", 1e6),
            ("off", 0.757, "pA", 1e12),
            ("charge", 0.849, "aC", 1e18),
            ("delay", 0.945, "ps", 1e12),
        ]:
            value = f"{r[lab] * base:.3f} {unit}" if j == 0 else f"{100 * (r[lab] / a[lab] - 1):+.2f}%"
            benefit = lab == "ion" and r[lab] > a[lab] or lab != "ion" and r[lab] < a[lab]
            text(
                f,
                x,
                y,
                value.replace("-", "−"),
                10,
                navy if not j else teal if benefit else orange,
                bool(j),
                "right",
            )
    rule(f, 0.081)
    text(
        f,
        0.05,
        0.055,
        "Independent 8,235-node drift–diffusion checks with learning disabled. All changes use the same initial device.",
        9.5,
        slate,
    )
    text(
        f,
        0.05,
        0.028,
        "ΔQ is the gate charge change between 0 and 0.7 V. The static ΔQ / Ion estimate excludes circuit loads, parasitics and transients.",
        9.5,
        slate,
    )
    save(f, "TorchTCAD_GAA_tradeoffs")


def performance():
    blind = load("balanced/test32/report_cuda.json")["report"]
    hw = load("throughput_5880.json")["sizes"]
    f = plt.figure(figsize=(12.5, 8.5))
    title(
        f,
        "Coarse-grid accuracy and CUDA sweep time",
        "Three operators share a 270-node grid on 32 unseen devices. Each gate sweep has 29 voltage points.",
        "GAA    /    NUMERICAL VALIDATION",
    )
    ax = f.add_axes([0.094, 0.442, 0.373, 0.271])
    bx = f.add_axes([0.584, 0.442, 0.356, 0.271])
    methods = ["baseline", "current", "balanced"]
    xs = np.arange(3)
    for off, key, label, c in [
        (-0.17, "mean_abs_relative_I", "Current MARE", blue),
        (0.17, "charge_relative_l2", "Charge L2", teal),
    ]:
        vals = np.array([100 * blind[k][key] for k in methods])
        b = ax.bar(xs + off, vals, width=0.30, color=c, label=label, zorder=3)
        ax.bar_label(b, labels=[f"{x:.2f}%" for x in vals], fontsize=9, padding=4, color=c)
    ax.set_ylim(0, 5.1)
    ax.set_xticks(xs, ["Coarse DD", "Current fit", "Balanced fit"])
    ax.set_title(
        "Error against 8,235 nodes", loc="left", fontweight="bold", pad=13, color=navy, fontsize=13
    )
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.grid(axis="y", color=grid, lw=0.7)
    ax.legend(loc="upper right", fontsize=9.2, frameon=False)
    style(bx, "Nodes on the same grid", "Time for 29 DC points (s)", "CPU and CUDA on one workstation")
    labels = [str(r["nodes"]) for r in hw]
    for c, key, label in [(slate, "cpu", "Best CPU"), (teal, "cuda", "RTX 5880 Ada")]:
        series = [
            min(r["medians_s"]["superlu"], r["medians_s"]["pardiso"])
            if key == "cpu"
            else r["medians_s"]["cudss"]
            for r in hw
        ]
        bx.plot(np.arange(4), series, "o-", color=c, lw=2.25, label=label, markersize=6)
        for k, v in enumerate(series):
            if k == 0 or (k == 1 and key == "cuda"):
                continue
            bx.annotate(
                f"{v:.2f}",
                (k, v),
                xytext=(0, 7 if key == "cpu" else -15),
                textcoords="offset points",
                ha="center",
                size=9,
                color=c,
            )
    bx.set_xticks(range(4), labels)
    bx.set_xlim(-0.14, 3.23)
    bx.set_ylim(0.0, 11.9)
    bx.set_yticks([0, 2, 4, 6, 8, 10])
    bx.legend(loc="upper left", frameon=False, fontsize=9.5)
    rule(f, 0.333)
    rows = [
        ["Comparison", "Hardware", "Observable", "Test scope", "Median ratio"],
        [
            "CPU / CUDA",
            "RTX 5880 Ada",
            "Full DC sweep",
            "4,455 nodes · 3 runs",
            f"{hw[-1]['speedup']:.2f}×",
        ],
        [
            "Fine / balanced",
            "RTX 3060",
            "Full DC sweep",
            "32 devices · 928 points",
            f"{blind['balanced']['median_paired_speedup']:.2f}×",
        ],
        [
            "Fine / balanced + predictor",
            "RTX 3060",
            "Full DC sweep",
            "32 devices · 928 points",
            f"{blind['extrapolate']['median_paired_speedup']:.2f}×",
        ],
        [
            "Fine / variable drain",
            "RTX 5880 Ada",
            "DC and 1 MHz AC",
            "16 devices · 1,440 points",
            f"{load('sweep_qualification.json')['quality']['learned']['all']['median_speedup']:.2f}×",
        ],
    ]
    for j, row in enumerate(rows):
        y = 0.3 - 0.044 * j
        for k, (x, c) in enumerate(zip([0.055, 0.335, 0.501, 0.676, 0.945], row)):
            text(
                f,
                x,
                y,
                c,
                10,
                slate if j == 0 else teal if k == 4 else navy,
                j == 0 or k == 4,
                "right" if k == 4 else "left",
            )
    rule(f, 0.088)
    text(
        f,
        0.05,
        0.06,
        "Separate experiments. The matched-grid benchmark and the learned-grid ratios cannot be multiplied. Compilation and disk writes are excluded.",
        9.4,
        slate,
    )
    text(
        f,
        0.05,
        0.03,
        "Direct baselines contain 8,235 nodes for the DC comparison and 3,311 for DC and AC. None of these tests establishes process accuracy.",
        9.4,
        slate,
    )
    save(f, "TorchTCAD_Validation_summary")


if __name__ == "__main__":
    designs()
    performance()
