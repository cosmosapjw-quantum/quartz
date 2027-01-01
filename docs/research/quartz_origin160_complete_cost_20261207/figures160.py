#!/usr/bin/env python3
"""Origin160 figures from FIGDATA160.json.

Standalone use (plain matplotlib settings): figures160.py FIGDATA160.json OUTDIR
The published PNGs were drawn by the same functions from a recorded compute cell that first
loaded the claude-science figure-style helpers and passed them in as `helpers`
(apply_figure_style, panel_letter); without them the same marks are drawn with the plain
settings of `style()`.

fig160_1_package_v.png  (a) CPU ratio V off / V on at N = 128 by family, R01 prediction and the
                        pre-registered band; (b) typed-regret change at equal CPU, widths 2 and 32
fig160_2_learning.png   held-out loss against training rows, widths 2/8/32, fixed 200 epochs vs
                        calibration early stopping
fig160_3_frontier.png   typed-regret difference (width h - width 32) on test roots at N = 32 and 128,
                        early-stopped students at 2,048 and 4,096 rows and the Origin159 fixed-epoch values
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FAMILIES = ["chess", "connect4", "go", "gomoku", "hex", "tictactoe"]
MEASURED = "#2b6cb0"
PREDICTED = "0.62"
MARGIN = "#b5651d"
WIDTH_COLOURS = {2: "#c05621", 8: "#2f855a", 32: "#2b6cb0"}


def style():
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "legend.fontsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "savefig.dpi": 400,
            "savefig.bbox": "tight",
            "axes.titlelocation": "left",
            "pdf.fonttype": 42,
        }
    )


def letters(axes, helpers):
    if helpers and "panel_letter" in helpers:
        for ax, letter in zip(axes, "abcdef"):
            helpers["panel_letter"](ax, letter)


def ci_bar(ax, x, value, lo, hi, **kw):
    ax.errorbar([x], [value], yerr=[[value - lo], [hi - value]], capsize=2, lw=1, **kw)


def figure_package_v(d, helpers=None):
    f = d["figure1"]
    fig, axes = plt.subplots(
        1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1.45, 1], wspace=0.45)
    )
    ax = axes[0]
    k = f["kappa"]
    x = np.arange(len(FAMILIES))
    vals = [k["families"][fam] for fam in FAMILIES]
    pred = [f["predicted_family"][fam] for fam in FAMILIES]
    ax.axhspan(
        f["band"][0],
        f["band"][1],
        color="0.92",
        zorder=0,
        label="pre-registered macro band",
    )
    ax.bar(x - 0.19, vals, width=0.36, color=MEASURED, label="measured, family mean")
    ax.bar(x + 0.19, pred, width=0.36, color=PREDICTED, label="R01 prediction")
    ax.axhline(1.0, color="0.3", lw=0.6)
    ax.axhline(
        k["ratio"],
        color=MEASURED,
        lw=0.8,
        ls="--",
        label=f"measured macro {k['ratio']:.2f} [{k['ci95'][0]:.2f}, {k['ci95'][1]:.2f}]",
    )
    ax.set_xticks(x, FAMILIES, rotation=30, ha="right")
    ax.set_ylabel("query CPU, V off / V on (N = 128)")
    ax.set_ylim(0, max(vals + pred) * 1.12)
    ax.set_title("Package V lowers query CPU in every family")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=2)
    ax = axes[1]
    keys = ["w2_N32", "w2_N128", "w32_N32", "w32_N128"]
    for i, key in enumerate(keys):
        e = f["equal_cpu"][key]
        ci_bar(
            ax, i, e["value"], e["ci95"][0], e["ci95"][1], fmt="o", ms=4, color=MEASURED
        )
    ax.axhline(0, color="0.3", lw=0.6)
    ax.set_xticks(
        range(len(keys)),
        [
            "width 2\nN = 32",
            "width 2\nN = 128",
            "width 32\nN = 32",
            "width 32\nN = 128",
        ],
    )
    ax.set_ylabel("typed regret, V on − V off")
    ax.set_title("Equal CPU: only width 2, N = 32 resolved")
    ax.margins(x=0.12, y=0.08)
    letters(axes, helpers)
    return fig


def figure_learning(d, helpers=None):
    from matplotlib.lines import Line2D

    f = d["figure2"]
    fig, ax = plt.subplots(figsize=(3.5, 3.2))
    for w in (2, 8, 32):
        for stop, ls, mfc in (("fixed200", "--", "white"), ("es", "-", None)):
            pts = f[f"w{w}_{stop}"]
            ax.plot(
                [p["rows"] for p in pts],
                [p["test_loss"] for p in pts],
                ls,
                marker="o",
                ms=3.5,
                color=WIDTH_COLOURS[w],
                mfc=mfc or WIDTH_COLOURS[w],
            )
    ax.set_xscale("log", base=2)
    ax.set_xticks([512, 1024, 2048, 4096], ["512", "1,024", "2,048", "4,096"])
    ax.minorticks_off()
    ax.set_xlabel("training rows per lane")
    ax.set_ylabel("held-out loss (CE + MSE)")
    ax.set_title("Early stopping removes the width-32 overfit")
    ax.margins(0.05)
    widths = [
        Line2D([], [], color=WIDTH_COLOURS[w], lw=2, label=f"width {w}")
        for w in (2, 8, 32)
    ]
    stops = [
        Line2D(
            [],
            [],
            color="0.3",
            ls="--",
            marker="o",
            ms=3.5,
            mfc="white",
            label="fixed 200 epochs",
        ),
        Line2D([], [], color="0.3", ls="-", marker="o", ms=3.5, label="early stopped"),
    ]
    first = ax.legend(
        handles=widths, loc="upper left", bbox_to_anchor=(0.0, -0.2), ncol=1
    )
    ax.add_artist(first)
    ax.legend(handles=stops, loc="upper left", bbox_to_anchor=(0.45, -0.2), ncol=1)
    return fig


def figure_frontier(d, helpers=None):
    f = d["figure3"]
    fig, axes = plt.subplots(
        1, 2, figsize=(7.2, 3.0), sharey=True, gridspec_kw=dict(wspace=0.12)
    )
    titles = {
        32: "N = 32: early-stopped\nsmall widths are worse",
        128: "N = 128: early-stopped\nwidths do not differ",
    }
    for ax, n in zip(axes, (32, 128)):
        series = (
            (f"r2048_N{n}", "#2f855a", -0.18, "o", None, "early stopped, 2,048 rows"),
            (f"r4096_N{n}", MEASURED, 0.0, "o", None, "early stopped, 4,096 rows"),
            (
                None,
                "0.45",
                0.18,
                "s",
                "white",
                "Origin159: fixed 200 epochs, 2,048 rows",
            ),
        )
        for key, colour, dx, marker, mfc, label in series:
            pts = f[key] if key else f["origin159_fixed2048"][f"N{n}"]
            xs = [np.log2(p["width"]) + dx for p in pts]
            ax.errorbar(
                xs,
                [p["value"] for p in pts],
                yerr=[
                    [p["value"] - p["ci95"][0] for p in pts],
                    [p["ci95"][1] - p["value"] for p in pts],
                ],
                fmt=marker,
                color=colour,
                mfc=mfc or colour,
                capsize=2,
                ms=3.5,
                lw=1,
                label=label,
            )
        ax.axhline(0, color="0.3", lw=0.6)
        ax.axhline(0.010, color=MARGIN, lw=0.9, ls=":", label="margin δ = 0.010")
        ax.set_xticks([1, 2, 3, 4], ["2", "4", "8", "16"])
        ax.set_xlabel("student width h")
        ax.set_title(titles[n])
        ax.margins(x=0.08)
    axes[0].set_ylabel("typed regret, width h − width 32")
    axes[0].set_ylim(-0.0125, 0.0165)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2)
    letters(axes, helpers)
    return fig


FIGURES = (
    ("fig160_1_package_v.png", figure_package_v),
    ("fig160_2_learning.png", figure_learning),
    ("fig160_3_frontier.png", figure_frontier),
)


def main(path, outdir, helpers=None):
    d = json.loads(Path(path).read_text())
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    if helpers and "apply_figure_style" in helpers:
        helpers["apply_figure_style"](sizes=(9, 8, 7))
    else:
        style()
    made = {}
    for name, draw in FIGURES:
        fig = draw(d, helpers)
        fig.savefig(out / name)
        made[name] = fig
    return made


if __name__ == "__main__":
    for fig in main(sys.argv[1], sys.argv[2]).values():
        plt.close(fig)
    print("FIGURES160", sorted(p.name for p in Path(sys.argv[2]).glob("fig160_*.png")))
