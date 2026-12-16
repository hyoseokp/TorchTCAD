"""Generate device figures strictly from archived numerical results."""

import json
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import NullLocator

folder = Path("validation")
d = folder / "design"
out = Path(sys.argv[1]) if len(sys.argv) > 1 else folder
out.mkdir(exist_ok=True, parents=True)
label = ["Initial", "Optimized"]
keys = ["reference", "optimized"]
colors = ["#53658C", "#007D70"]
ink = "#16283C"
mid = "#48617A"
rule = "#DFE7EC"
teal = colors[1]
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.color": ink,
        "axes.labelcolor": mid,
        "xtick.color": mid,
        "ytick.color": mid,
        "font.size": 10,
        "axes.linewidth": 0.7,
        "axes.edgecolor": rule,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": rule,
        "grid.linewidth": 0.65,
        "axes.labelpad": 6,
        "legend.frameon": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 5,
        "ytick.major.pad": 5,
    }
)


def txt(f, x, y, t, size=10, col=ink, heavy=False, **more):
    f.text(x, y, t, fontsize=size, color=col, weight="bold" if heavy else "normal", va="center", **more)


def line(f, y):
    f.add_artist(Line2D([0.045, 0.955], [y, y], lw=0.8, color=rule, transform=f.transFigure))


def openj(p):
    return json.loads(p.read_text(encoding="utf-8"))


def curve(model, key, vd):
    data = np.genfromtxt(d / model / (key + "_" + str(vd)) / "dc.csv", delimiter=",", names=True)
    return data["gate_V"], data["drain_I_A"]


def emit(fig, name):
    fig.savefig(out / (name + ".png"), dpi=158, facecolor="white")
    fig.savefig(out / (name + ".svg"), facecolor="white")
    plt.close(fig)


def gaa():
    a = openj(d / "dd2.25" / "comparison.json")
    m = [a[k]["metrics"] for k in keys]
    z = [a[k]["params"] for k in keys]
    gain = (m[1]["Ion_A"] / m[0]["Ion_A"] - 1.0) * 100
    leak = (1.0 - m[1]["Ioff_A"] / m[0]["Ioff_A"]) * 100
    f = plt.figure(figsize=(13.4, 8.25))
    txt(
        f,
        0.043,
        0.948,
        "TorchTCAD     /     DEVICE DESIGN                                               3D N–GAA     •     CUDA FP64",
        10,
        teal,
        True,
    )
    txt(
        f,
        0.043,
        0.885,
        "GAA inverse design increases drive current while reducing leakage",
        18.5,
        ink,
        True,
    )
    txt(
        f,
        0.043,
        0.832,
        "Constrained adjoint optimization on 270 nodes. Independent mesh refinement to 8,235 nodes per device.",
        11,
        mid,
    )
    line(f, 0.79)
    txt(f, 0.044, 0.745, "A    Sheet cross-section", 12, ink, True)
    txt(f, 0.353, 0.745, "B    Transfer curves", 12, ink, True)
    txt(f, 0.686, 0.745, "C    Subthreshold region", 12, ink, True)
    ax = f.add_axes([0.042, 0.349, 0.235, 0.361])
    ax.set_xlim(-14, 14)
    ax.set_ylim(0, 31)
    ax.set_aspect("equal")
    ax.set_axis_off()
    for j, (k, c) in enumerate(zip(keys, colors)):
        center = 22 - 15 * j
        w = z[j]["width_nm"]
        h = z[j]["height_nm"]
        ax.text(-12.2, center + 6.6, label[j], fontsize=10.5, weight="bold", color=c, va="center")
        for margin, col, fc in [(1.65, "#94A4B2", "#9CADBB"), (1.0, "#E5EBEE", "#E5EBEE"), (0, c, c)]:
            ax.add_patch(
                FancyBboxPatch(
                    (-w / 2 - margin, center - h / 2 - margin),
                    w + 2 * margin,
                    h + 2 * margin,
                    boxstyle="round,pad=0.0,rounding_size=0.16",
                    facecolor=fc,
                    edgecolor=col,
                    lw=0.7,
                )
            )
        ax.text(
            0,
            center,
            f"{w:g} × {h:g} nm",
            ha="center",
            va="center",
            color="white",
            fontsize=10,
            weight="bold",
        )
    for j, x in enumerate((0.35, 0.683)):
        a1 = f.add_axes([x, 0.389, 0.265, 0.302])
        for ind, key in enumerate(keys):
            v, i = curve("dd2.25", key, 0.7)
            a1.plot(
                v,
                i * 1e6 if not j else i,
                color=colors[ind],
                lw=2.25,
                ls="--" if ind == 0 else "-",
                label=label[ind],
            )
        a1.set_xlabel("Gate voltage (V)")
        if j == 0:
            a1.set_ylabel("Drain current (µA)")
            a1.set_xlim(0, 0.7)
            a1.set_ylim(0, 14)
            a1.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
            a1.legend(loc="upper left", fontsize=9)
        else:
            a1.set_xlim(0, 0.35)
            a1.set_xticks([0, 0.1, 0.2, 0.3, 0.35])
            a1.set_yscale("log")
            a1.set_ylim(1.0e-13, 6e-7)
            a1.set_ylabel("Drain current (A)")
            a1.yaxis.set_minor_locator(NullLocator())
            a1.scatter(
                [0, 0], [m[0]["Ioff_A"], m[1]["Ioff_A"]], s=20, c=colors, clip_on=False, zorder=5
            )
    txt(
        f,
        0.35,
        0.298,
        f"ON     {m[0]['Ion_A'] * 1e6:.2f}  →  {m[1]['Ion_A'] * 1e6:.2f} µA     (+{gain:.1f}%)",
        11.5,
        teal,
        True,
    )
    txt(
        f,
        0.683,
        0.298,
        f"OFF    {m[0]['Ioff_A'] * 1e12:.3f}  →  {m[1]['Ioff_A'] * 1e12:.3f} pA    (−{leak:.1f}%)",
        11.5,
        teal,
        True,
    )
    txt(f, 0.044, 0.298, "Si area fixed at 90 nm²", 10.5, mid, True)
    line(f, 0.261)
    for j, (what, content) in enumerate(
        [
            ("Gate length", f"{z[0]['length_nm']:g} → {z[1]['length_nm']:g} nm"),
            ("Junction underlap", f"0 → {z[1]['underlap_nm']:.3f} nm"),
            ("Gate offset", f"−80.0 → −{abs(z[1]['workfunction_V'] * 1000):.1f} mV"),
            ("Threshold at 100 nA", f"{m[0]['Vth_V'] * 1000:.1f} → {m[1]['Vth_V'] * 1000:.1f} mV"),
            ("DIBL", f"{m[0]['dibl_mV_V']:.1f} → {m[1]['dibl_mV_V']:.1f} mV/V"),
        ]
    ):
        xx = [0.044, 0.218, 0.397, 0.57, 0.805][j]
        txt(f, xx, 0.219, what, 9, mid)
        txt(f, xx, 0.179, content, 11.4, ink, True)
    line(f, 0.142)
    txt(
        f,
        0.044,
        0.099,
        "One sheet, 300 K, 40 nm total length, 1 nm EOT.  ON at Vg = Vd = 0.70 V, OFF at Vg = 0 V and Vd = 0.70 V.  DIBL uses Vd = 0.05 and 0.70 V.",
        9.8,
        mid,
    )
    txt(
        f,
        0.044,
        0.058,
        "Classical drift–diffusion on a synthetic device. Gate stack shown schematically. The optimized leakage limit was 75% of the initial coarse-grid value.",
        9.8,
        mid,
    )
    emit(f, "TorchTCAD_GAA_inverse")


def splg():
    z = openj(folder / "heldout" / "report_cuda.json")
    paired = z["paired12"]
    cases = [openj(p) for p in sorted((folder / "heldout").glob("cuda_*.json"))]
    f = plt.figure(figsize=(13.4, 7.4))
    txt(
        f,
        0.044,
        0.944,
        "SPLG–TCAD     /     NUMERICAL VALIDATION                                             GAA     •     NVIDIA RTX 3060",
        10,
        teal,
        True,
    )
    txt(
        f,
        0.044,
        0.871,
        "Learned edge corrections reduce current error on a 270-node grid",
        19,
        ink,
        True,
    )
    txt(
        f,
        0.044,
        0.813,
        "64 unseen nanosheets, 7 gate voltages each. The reference uses the same classical drift–diffusion model on 3,311 nodes.",
        11,
        mid,
    )
    line(f, 0.764)
    txt(f, 0.044, 0.701, "A    Relative error across 448 bias points", 12, ink, True)
    txt(f, 0.57, 0.701, "B    Time for a seven-point sweep", 12, ink, True)
    ax = f.add_axes([0.10, 0.278, 0.374, 0.357])
    for j, (k, col) in enumerate(zip(["coarse", "learned"], colors)):
        values = (
            np.concatenate(
                [np.abs(np.array(c[k]["id_A"]) / np.array(c["reference"]["id_A"]) - 1.0) for c in cases]
            )
            * 100
        )
        values = np.sort(values)
        ax.plot(
            100 * (np.arange(len(values)) + 0.5) / len(values),
            values,
            color=col,
            lw=2.5,
            label=["Classical", "Learned"][j],
        )
    ax.set_ylabel("Absolute relative error (%)")
    ax.set_xlabel("Percentile (%)")
    ax.set_ylim(0, None)
    ax.set_xlim(0, 100)
    ax.legend(loc="upper left")
    ax = f.add_axes([0.689, 0.278, 0.237, 0.357])
    methods = ["ref_timed", "medium", "coarse", "learned"]
    vals = [paired[k]["median_s"] for k in methods]
    ax.set_yticks(np.arange(4), ["3,311 nodes", "945 nodes", "270 nodes", "270 learned"], fontsize=9.5)
    ax.set_xlim(0, 2.58)
    ax.set_ylim(3.6, -0.6)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="y", visible=False)
    ax.barh(np.arange(4), vals, height=0.42, color=["#26394E", "#8094AF", colors[0], teal])
    for k, x in enumerate(vals):
        ax.text(
            x + 0.045,
            k,
            f"{x:.3f} s",
            va="center",
            weight="bold",
            fontsize=10.2,
            color=teal if k == 3 else ink,
        )
    ax.set_xlabel("Elapsed time (s)")
    txt(
        f,
        0.055,
        0.178,
        f"Mean error     {100 * z['coarse']['mean_relative']:.2f}%  →  {100 * z['learned']['mean_relative']:.3f}%",
        12,
        teal,
        True,
    )
    txt(
        f,
        0.58,
        0.178,
        f"Median paired speedup     {paired['learned']['median_speed_vs_fine']:.2f}×",
        12,
        teal,
        True,
    )
    line(f, 0.141)
    txt(
        f,
        0.044,
        0.093,
        "Timing uses the first 12 held-out designs, including setup and readback after warm-up. Training and reference generation are excluded.",
        9.7,
        mid,
    )
    txt(
        f,
        0.044,
        0.051,
        f"Vd = 0.70 V. Maximum current error {z['learned']['max_relative'] * 100:.2f}%. Gate charge relative L2 error {z['learned']['charge_rel_l2'] * 100:.2f}%. Accuracy is relative to a finite numerical reference, not measured silicon.",
        9.7,
        mid,
    )
    emit(f, "SPLGTCAD_GAA")


if __name__ == "__main__":
    gaa()
    splg()
