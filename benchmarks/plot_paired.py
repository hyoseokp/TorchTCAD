"""Draw paired runtime and accuracy from archived, directly timed workloads."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter

INK = "#142f49"
SLATE = "#506983"
TEAL = "#00796e"
BLUE = "#2866ae"
LIGHT = "#e2e9f0"
GOLD = "#bd6d1b"
plt.rcParams.update(
    {
        "text.color": INK,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": LIGHT,
        "font.family": "DejaVu Sans",
        "xtick.color": SLATE,
        "ytick.color": SLATE,
        "axes.axisbelow": True,
        "axes.labelcolor": SLATE,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "font.size": 10.5,
        "svg.hashsalt": "paired-torchtcad-2026",
        "svg.fonttype": "path",
    }
)
LABELS = {
    "cpu_fine": "CPU  ·  PARDISO",
    "cuda_fine": "CUDA  ·  same grid",
    "cuda_medium": "CUDA  ·  medium",
    "cuda_coarse": "CUDA  ·  coarse",
    "cuda_balanced": "CUDA  ·  SPLG",
    "cuda_balanced_predictor": "CUDA  ·  SPLG + predictor",
}
MAIN = ["cpu_fine", "cuda_fine", "cuda_balanced_predictor"]


def load(path):
    r = json.loads(path.read_bytes())
    if len(r["rows"]) != 8 or any(len(z["trials"]) != 3 for z in r["rows"]):
        raise RuntimeError("Incomplete matched benchmark")
    if "exit_code" in r and r["exit_code"]:
        raise RuntimeError("Failed paired measurement")
    return r


def seconds(data, method):
    return np.array(
        [[trial["cases"][method]["seconds"] for trial in p["trials"]] for p in data["rows"]]
    )


def plot(folder, output):
    one = load(folder / "paired_speed.json")
    two = load(folder / "paired_5880.json")
    assert one["configs"] == two["configs"] and all(
        x["design"] == y["design"] for x, y in zip(one["rows"], two["rows"])
    )
    fig = plt.figure(figsize=(12.4, 9.4))

    def note(x, y, v, size=10.5, color=INK, bold=False, align="left"):
        return fig.text(
            x,
            y,
            v,
            color=color,
            fontsize=size,
            fontweight="bold" if bold else "normal",
            va="center",
            ha=align,
        )

    def hr(y):
        fig.lines.append(
            Line2D([0.045, 0.955], [y, y], linewidth=0.8, color=LIGHT, transform=fig.transFigure)
        )

    note(0.045, 0.953, "TorchTCAD     /     SPLGTCAD", 11, TEAL, True)
    note(0.955, 0.953, "FULL GAA SWEEPS     ·     FP64", 10, SLATE, True, "right")
    hr(0.927)
    note(0.045, 0.876, "Time to solve the same 29 gate biases", 23, INK, True)
    note(
        0.045,
        0.834,
        "Eight new device geometries. Each dot shows the median of three warm runs on that geometry. Shorter times are better.",
        11,
        SLATE,
    )
    for x, c, msg in [
        (0.046, SLATE, "CPU · 3,311 nodes"),
        (0.272, BLUE, "CUDA · 3,311 nodes"),
        (0.51, TEAL, "CUDA · 270 nodes, learned coefficients and predictor"),
    ]:
        note(x, 0.787, "●", 13, c)
        note(x + 0.017, 0.787, msg, 10.2, INK)
    for left, d, title in [
        (0.092, one, "Core i7-12700 and RTX 3060"),
        (0.57, two, "Xeon w3-2435 and RTX 5880 Ada"),
    ]:
        ax = fig.add_axes([left, 0.475, 0.368, 0.235])
        a = [np.median(seconds(d, k), axis=1) for k in MAIN]
        ax.set_title(title, fontweight="bold", color=INK, pad=12, loc="left", fontsize=12.3)
        ax.set_xscale("log")
        y = np.arange(8)
        ax.hlines(y, a[2], a[0], color="#cad6df", linewidth=1.7, zorder=1)
        for v, c in zip(a, [SLATE, BLUE, TEAL]):
            ax.scatter(v, y, s=48, color=c, edgecolor="white", zorder=2, linewidths=0.7)
        ax.set_yticks(y, ["D" + str(i + 1).zfill(2) for i in y], fontsize=9.0)
        ax.set_ylim(7.65, -0.65)
        ax.set_xlim(0.06, 110.0)
        ax.set_xticks([0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0])
        ax.xaxis.set_major_formatter(
            FuncFormatter(lambda v, _: str(float(v)) if v < 1.0 else str(int(v)))
        )
        ax.minorticks_off()
        ax.grid(True, axis="x", color=LIGHT, linewidth=0.75)
        ax.tick_params(pad=5, labelsize=9.2)
        ax.set_xlabel("Sweep time (s, logarithmic scale)", labelpad=6)
    hr(0.399)
    x = [0.055, 0.315, 0.43, 0.536, 0.647, 0.755, 0.853, 0.948]
    cols = ["Mode", "Nodes", "3060 host", "CPU / run", "5880 host", "CPU / run", "Id MARE", "Qg L2"]
    for i, label in enumerate(cols):
        note(x[i], 0.374, label, 9.8, SLATE, True, "right" if i else "left")
    for row, (key, name) in enumerate(LABELS.items()):
        yy = 0.333 - row * 0.039
        if row % 2 == 0:
            fig.patches.append(
                Rectangle(
                    (0.045, yy - 0.019),
                    0.91,
                    0.038,
                    facecolor="#f2f6fa",
                    edgecolor="none",
                    transform=fig.transFigure,
                    zorder=-1,
                )
            )
        s = one["summary"][key]
        t = two["summary"][key]
        nodes = one["rows"][0]["trials"][0]["cases"][key]["nodes"]

        def pct(k):
            value = max(s[k], t[k]) * 100
            return "ref." if key == "cpu_fine" else "< 0.001%" if value < 0.001 else f"{value:.3f}%"

        values = [
            name,
            f"{nodes:,}",
            f"{s['median_s']:.3f} s",
            f"{s['median_paired_CPU']:.2f}×",
            f"{t['median_s']:.3f} s",
            f"{t['median_paired_CPU']:.2f}×",
            pct("current_mean"),
            pct("charge_l2"),
        ]
        for j, v in enumerate(values):
            bold = row == len(LABELS) - 1
            note(x[j], yy, v, 9.7, TEAL if bold else INK, bold, "right" if j else "left")
    hr(0.103)
    note(
        0.046,
        0.075,
        "CPU / run is the median of per-device time ratios on each host. The error columns show the larger of the two host aggregates.",
        9.4,
        SLATE,
    )
    note(
        0.046,
        0.048,
        "The coarse-grid methods solve fewer unknowns. Electrical errors are relative to the direct numerical solution on the matching host.",
        9.4,
        SLATE,
    )
    note(
        0.046,
        0.021,
        "Mesh generation, equilibrium, continuation and terminal readback are included. Imports, JIT compilation, training and file writes are excluded.",
        9.4,
        SLATE,
    )
    output.mkdir(exist_ok=True, parents=True)
    for ext in ["png", "svg"]:
        fig.savefig(
            output / ("TorchTCAD_Paired." + ext),
            dpi=165,
            metadata={"Date": None} if ext == "svg" else {},
        )
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=Path("validation"))
    p.add_argument("--out", type=Path, default=Path("validation/figures"))
    a = p.parse_args()
    plot(a.folder, a.out)
