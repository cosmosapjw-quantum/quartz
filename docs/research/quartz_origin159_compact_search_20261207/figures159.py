#!/usr/bin/env python3
"""Origin159 figures from FIGDATA159.json.

Standalone use (plain matplotlib settings): figures159.py FIGDATA159.json OUTDIR
The published PNGs were drawn by the same functions from a recorded compute cell that first
loaded the claude-science figure-style helpers and passed them in as `helpers`
(apply_figure_style, panel_letter, goodness_arrow); without them the same marks are drawn
with the plain settings of `style()`.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

WIDTHS = (2, 4, 8, 16, 32)
BUDGETS = (8, 22, 32, 90, 128, 358, 512)
RAMP = plt.cm.Blues(np.linspace(0.38, 0.95, len(WIDTHS)))  # ordinal: width
INHERITED = "#7a4b8c"  # inherited h = 32 model
MARGIN = "#b5651d"  # pre-registered margins
GREY = "0.55"


def style():
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "legend.fontsize": 8,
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


def ci(ax, x, v, color, marker="o", ms=4, mfc=None):
    ax.errorbar(
        x,
        v[0],
        yerr=[[v[0] - v[1]], [v[2] - v[0]]],
        fmt=marker,
        ms=ms,
        color=color,
        capsize=2,
        lw=1,
        mfc=mfc or color,
    )


def family(lane):
    if lane.startswith("chess"):
        return "chess"
    if lane.startswith("gomoku") or lane == "rapfi15":
        return "gomoku"
    if lane.startswith("go"):
        return "go"
    return lane


def letters(axes, helpers):
    if helpers and "panel_letter" in helpers:
        for ax, letter in zip(axes, "abcdef"):
            helpers["panel_letter"](ax, letter)


def figure_width_family(F, out, helpers=None):
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(7.2, 2.7),
        gridspec_kw=dict(width_ratios=[1.3, 1, 1], wspace=0.62),
    )
    ax = axes[0]
    for i, w in enumerate(WIDTHS):
        y = [F["levels"][f"({w}, 'F')"][str(n)][0] for n in BUDGETS]
        ax.plot(BUDGETS, y, marker="o", ms=2.5, lw=1.1, color=RAMP[i], label=f"h = {w}")
    y = [F["levels"]["frozen32"][str(n)][0] for n in BUDGETS]
    ax.plot(
        BUDGETS,
        y,
        marker="s",
        ms=2.5,
        lw=1.1,
        ls="--",
        color=INHERITED,
        label="inherited h = 32",
    )
    ax.set_xscale("log")
    ax.set_xticks([8, 32, 128, 512], ["8", "32", "128", "512"])
    ax.minorticks_off()
    ax.set_xlabel("Search iterations per move")
    ax.set_ylabel("Typed regret (value units)")
    ax.set_title("Regret falls with search")
    ax.set_ylim(top=0.165)
    ax.legend(loc="upper right", handlelength=1.4, fontsize=7, labelspacing=0.3)
    ax.margins(0.04)
    ax = axes[1]
    for n, marker, off in (("32", "o", -0.14), ("128", "s", 0.14)):
        for k, w in enumerate((2, 4, 8, 16)):
            ci(ax, k + off, F["m1"][f"w{w}"][n], RAMP[k], marker=marker)
    ax.axhline(0, color=GREY, lw=0.7)
    ax.axhline(0.010, color=MARGIN, lw=1, ls=":")
    ax.text(3.3, 0.0096, "margin δ", color=MARGIN, fontsize=7, ha="right", va="top")
    ax.set_xticks(range(4), ["2", "4", "8", "16"])
    ax.set_xlabel("Student width h")
    ax.set_ylabel("Regret minus h = 32 student")
    ax.set_title("Inside the margin")
    ax.legend(
        handles=[
            Line2D([], [], marker="o", ls="", color="0.3", ms=4, label="N = 32"),
            Line2D([], [], marker="s", ls="", color="0.3", ms=4, label="N = 128"),
        ],
        loc="lower left",
        ncol=2,
        columnspacing=0.8,
        handlelength=1,
    )
    ax.margins(0.06)
    ax.set_ylim(-0.0135, 0.0125)
    ax = axes[2]
    if F.get("games"):
        for k, w in enumerate((2, 4, 8, 16)):
            ci(ax, k, F["games"][f"w{w}_F_vs_w32_F"][:3], RAMP[k])
        for j, key in enumerate(("w8_F_vs_frozen32", "w32_F_vs_frozen32")):
            ci(ax, 4.7 + j, F["games"][key][:3], INHERITED, marker="D", mfc="white")
        ax.axhline(0.5, color=GREY, lw=0.7)
        ax.axhline(0.45, color=MARGIN, lw=1, ls=":")
        ax.set_xticks([0, 1, 2, 3, 4.7, 5.7], ["2", "4", "8", "16", "8", "32"])
        ax.set_ylim(0.43, 0.665)
        ax.text(
            5.2,
            0.652,
            "vs inherited",
            ha="center",
            va="center",
            fontsize=7,
            color=INHERITED,
        )
        ax.set_xlabel("Student width h")
        ax.set_ylabel("Score rate vs h = 32 student")
        ax.set_title("Game score holds at every width")
        ax.set_xlim(-0.5, 6.2)
    letters(axes, helpers)
    if helpers and "goodness_arrow" in helpers:
        helpers["goodness_arrow"](axes[1], "lower = better", loc="upper left")
    fig.savefig(out / "fig1_width_family.png")
    return fig


def figure_cost(F, out, helpers=None):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw=dict(wspace=0.62))
    ax = axes[0]
    if "timing_kernel" in F:
        r = F["timing_kernel"]["ratio"]["log_ratio_slope"]
        for k, name in enumerate(("reference159", "transposed159")):
            ci(ax, k, r[name], ["0.45", "#1f5fa8"][k])
        ax.axhline(1, color=GREY, lw=0.7)
        ax.set_xticks([0, 1], ["inherited\narithmetic", "transposed\nkernel"])
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylabel("CPU per iteration / Origin158 binary")
        ax.set_title("Same decisions, less CPU")
    ax = axes[1]
    if "timing_width" in F:
        r = F["timing_width"]["ratio"]["log_ratio_slope"]
        fam = {}
        for lane, s in F["forward_share"].items():
            fam.setdefault(family(lane), []).append(s)
        sf = float(np.mean([np.mean(v) for v in fam.values()]))
        for k, w in enumerate((2, 4, 8, 16)):
            ci(ax, k, r[f"w{w}"], RAMP[k])
            ax.plot(
                k + 0.25,
                1 - sf * (1 - w / 32),
                marker="D",
                ms=4,
                mfc="white",
                color="0.3",
                ls="",
            )
        ax.axhline(1, color=GREY, lw=0.7)
        ax.set_xticks(range(4), ["2", "4", "8", "16"])
        ax.set_xlabel("Student width h")
        ax.set_ylabel("CPU per iteration / h = 32 student")
        ax.set_title("Width saves no CPU")
        ax.set_ylim(0.90, 1.065)
        ax.text(
            1.5,
            0.909,
            "\u25c7 R01 prediction",
            ha="center",
            va="center",
            fontsize=7,
            color="0.3",
        )
    ax = axes[2]
    if "timing_width" in F:
        pts = F["timing_width"]["bind_bytes"]
        for k, w in enumerate(WIDTHS):
            sel = [p for p in pts if p[1] == f"w{w}" and p[3]]
            ax.scatter(
                [p[2] for p in sel],
                [p[3] / 1e3 for p in sel],
                s=8,
                color=RAMP[k],
                label=f"h = {w}",
                lw=0,
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Model file size (bytes)")
        ax.set_ylabel("Bind CPU (µs)")
        ax.set_title("Bind cost grows with bytes")
        ax.set_ylim(top=9e3)
        ax.legend(
            loc="upper left",
            ncol=3,
            handlelength=1,
            markerscale=1.5,
            columnspacing=0.6,
            fontsize=7,
        )
    letters(axes, helpers)
    fig.savefig(out / "fig2_cost.png")
    return fig


def figure_fd(F, out, helpers=None):
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    eps = ["0.01", "0.001", "0.0001", "1e-05"]
    x = [float(e) for e in eps]
    for name, ls, label in (
        ("FD_GATE159", "-", "ReLU"),
        ("FD_GATE159_softplus", "--", "softplus"),
    ):
        for h, color in (("4", "#1f5fa8"), ("96", MARGIN)):
            worst = [max(max(F[name][lane][h][e]) for lane in F[name]) for e in eps]
            ax.plot(
                x,
                worst,
                ls=ls,
                marker="o",
                ms=3,
                lw=1.1,
                color=color,
                label=f"{label}, T = {h}",
            )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Central-difference step ε")
    ax.set_ylabel("Worst |JVP − FD| / |JVP|")
    ax.set_title("ReLU paths: exact slope, kinked loss")
    ax.margins(0.05)
    ax.set_ylim(top=1e3)
    ax.legend(loc="upper center", ncol=2, fontsize=7, handlelength=2, columnspacing=1.0)
    fig.savefig(out / "fig3_fd_gate.png")
    return fig


def main():
    F = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    style()
    for f in (figure_width_family, figure_cost, figure_fd):
        plt.close(f(F, out))


if __name__ == "__main__":
    main()
