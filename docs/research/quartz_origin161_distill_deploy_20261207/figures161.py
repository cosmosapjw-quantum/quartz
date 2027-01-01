#!/usr/bin/env python3
"""Origin161 figures from FIGDATA161.json.

Standalone use (plain matplotlib settings): figures161.py FIGDATA161.json OUTDIR
The published PNGs are drawn by the same functions from a recorded compute cell that first loads the
claude-science figure-style helpers and passes them in as `helpers` (apply_figure_style, panel_letter); without
them the same marks are drawn with the plain settings of `style()`.

fig161_1_budget_tail.png   queries whose CPU exceeds x times the budget, V2 vs the Origin160 configuration
                           (same session) and the Origin160 C08 records (C06)
fig161_2_students.png      (a) typed regret of LW, KS, KSW minus L at the same width, N = 32 and 128;
                           (b) every arm and width minus L-w32, including L at widths 64 and 128 (C07)
fig161_3_deploy.png        (a) query CPU V / V2 by family at N = 32 and 128 (C05); (b) per-stage judgments
fig161_4_decision_rule.png (a) go5_cn V2-vs-V score with 1, 8, 16 simultaneous copies; (b) per-lane visit ties at
                           N = 32 and 128 (C09 diagnosis)
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FAMILIES = ["chess", "connect4", "go", "gomoku", "hex", "tictactoe"]
ARM_COLOURS = {"L": "#2b6cb0", "LW": "#c05621", "KS": "#2f855a", "KSW": "#6b46c1"}
REGIME_COLOURS = {"V2": "#2b6cb0", "V_rm": "#c05621", "O160": "0.55"}
MARGIN = "#b5651d"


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


def figure_budget_tail(d, helpers=None):
    f = d["figure1"]
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    grid = [g for g in f["grid"] if g >= 1.1]
    x = np.arange(len(grid))
    labels = {
        "V2": "V2 bundle",
        "V_rm": "Origin160 configuration, same session",
        "O160": "Origin160 C08 records",
    }
    top = 0
    for i, arm in enumerate(("V2", "V_rm", "O160")):
        counts = [f["count_above"][arm][f["grid"].index(g)] for g in grid]
        top = max(top, max(counts))
        bars = ax.bar(
            x + (i - 1) * 0.27,
            counts,
            width=0.25,
            color=REGIME_COLOURS[arm],
            label=labels[arm],
        )
        for b, c in zip(bars, counts):
            ax.text(
                b.get_x() + b.get_width() / 2,
                c + 0.8,
                str(c),
                ha="center",
                va="bottom",
                fontsize=7,
            )
    ax.set_xticks(x, [f"> {g:g}×" for g in grid])
    ax.set_xlim(-0.6, len(grid) - 0.4)
    ax.set_ylim(0, top * 1.45)
    ax.set_xlabel("query CPU / budget")
    ax.set_ylabel(f"queries (of {f['queries']['V2']:,} per arm)")
    ax.set_title("The robust deadline nearly removes the overshoot tail")
    ax.legend(loc="upper center", ncol=3)
    return fig


def figure_students(d, helpers=None):
    f = d["figure2"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(wspace=0.32))
    ax = axes[0]
    widths = (2, 4, 8, 16, 32)
    for k, (arm, n, dx) in enumerate(
        [
            (a, n, dx)
            for n, dx0 in ((32, -0.12), (128, 0.12))
            for a, dx in (("LW", dx0 - 0.08), ("KS", dx0), ("KSW", dx0 + 0.08))
        ]
    ):
        pts = [f["contrasts"][f"{arm}_w{h}_N{n}"] for h in widths]
        xs = [np.log2(h) + dx for h in widths]
        ax.errorbar(
            xs,
            [p["value"] for p in pts],
            yerr=[
                [p["value"] - p["ci95"][0] for p in pts],
                [p["ci95"][1] - p["value"] for p in pts],
            ],
            fmt="o" if n == 32 else "s",
            mfc=ARM_COLOURS[arm] if n == 32 else "white",
            color=ARM_COLOURS[arm],
            capsize=1.5,
            ms=3,
            lw=0.8,
            label=f"{arm} − L, N = {n}",
        )
    ax.axhline(0, color="0.3", lw=0.6)
    ax.set_xticks([1, 2, 3, 4, 5], ["2", "4", "8", "16", "32"])
    ax.set_xlabel("student width")
    ax.set_ylabel("typed regret, arm − L (same width)")
    ax.set_title("Native search erases the arm differences")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax = axes[1]
    for arm, dx in (("L", -0.12), ("LW", -0.04), ("KS", 0.04), ("KSW", 0.12)):
        hs = (2, 4, 8, 16, 64, 128) if arm == "L" else (2, 4, 8, 16)
        pts = [f["gaps"][f"{arm}_w{h}_N32"] for h in hs]
        xs = [np.log2(h) + dx for h in hs]
        ax.errorbar(
            xs,
            [p["value"] for p in pts],
            yerr=[
                [p["value"] - p["ci95"][0] for p in pts],
                [p["ci95"][1] - p["value"] for p in pts],
            ],
            fmt="o",
            color=ARM_COLOURS[arm],
            capsize=1.5,
            ms=3,
            lw=0.8,
            label=arm,
        )
    ax.axhline(0, color="0.3", lw=0.6)
    ax.axhline(0.010, color=MARGIN, lw=0.9, ls=":", label="margin δ = 0.010")
    ax.set_xticks([1, 2, 3, 4, 6, 7], ["2", "4", "8", "16", "64", "128"])
    ax.set_xlabel("width")
    ax.set_ylabel("typed regret − L-w32 (N = 32)")
    ax.set_title("Gap to width 32 at N = 32")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    letters(axes, helpers)
    return fig


def figure_deploy(d, helpers=None):
    f = d["figure3"]
    fig, axes = plt.subplots(
        1, 2, figsize=(7.2, 4.2), gridspec_kw=dict(width_ratios=[1, 1.35], wspace=0.35)
    )
    ax = axes[0]
    x = np.arange(len(FAMILIES))
    for n, dx, colour in (("32", -0.15, "#2f855a"), ("128", 0.15, "#2b6cb0")):
        b = f["bundle"][n]
        ax.plot(
            x + dx,
            [b["families"][fam] for fam in FAMILIES],
            "o",
            color=colour,
            ms=4,
            label=f"N = {n}: macro {b['ratio']:.3f} [{b['ci95'][0]:.3f}, {b['ci95'][1]:.3f}]",
        )
    ax.axhline(1.0, color="0.3", lw=0.6)
    ax.set_xticks(x, FAMILIES, rotation=30, ha="right")
    ax.set_ylabel("query CPU, V / V2 (same decisions)")
    ax.set_title("V2 bundle against package V")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)
    ax.margins(y=0.15)
    ax = axes[1]
    rows = ("novelty", "significance", "deploy", "convergence")
    levels = {
        "novelty": ["N0", "N1", "N2", "N3"],
        "significance": ["S0", "S1", "S2", "S3"],
        "deploy": ["D0", "D1", "D2", "D3"],
        "convergence": ["exploring", "narrowing", "converging", "converged"],
    }
    stages = [j["stage"] for j in f["judgments"]]
    grid = np.array(
        [[levels[r].index(j[r]) for r in rows] for j in f["judgments"]], dtype=float
    )
    ax.imshow(grid, cmap="Blues", vmin=-0.6, vmax=3.4, aspect="auto")
    for k, j in enumerate(f["judgments"]):
        for i, r in enumerate(rows):
            ax.text(
                i,
                k,
                j[r],
                ha="center",
                va="center",
                fontsize=7,
                color="white" if grid[k, i] >= 2.5 else "0.1",
            )
    ax.set_yticks(range(len(stages)), stages)
    ax.set_xticks(range(len(rows)), rows)
    ax.set_title("Per-stage judgments")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    letters(axes, helpers)
    return fig


def figure_diagnosis(d, helpers=None):
    f = d["figure4"]
    fig, axes = plt.subplots(
        1, 2, figsize=(7.2, 3.2), gridspec_kw=dict(width_ratios=[1, 2.7], wspace=0.38)
    )
    ax = axes[0]
    copies = sorted(f["concurrency"], key=int)
    rng = np.random.default_rng(161)
    for i, k in enumerate(copies):
        c = f["concurrency"][k]
        s = np.array(c["v2_scores"], dtype=float)
        ax.plot(
            i + rng.uniform(-0.13, 0.13, len(s)),
            s,
            "o",
            color="#2b6cb0",
            ms=3,
            alpha=0.7,
            mew=0,
        )
        ax.plot([i - 0.24, i + 0.24], [c["v2_score_mean"]] * 2, color="0.15", lw=1.4)
    ax.axhline(0.5, color="0.3", lw=0.6, ls=":")
    ax.text(
        len(copies) - 0.45,
        0.515,
        "parity",
        ha="right",
        va="bottom",
        fontsize=7,
        color="0.3",
    )
    ax.set_xticks(
        range(len(copies)),
        [
            f"{k}\n{f['concurrency'][k]['entry_over_budget_median']['V2']:.1f}×"
            for k in copies
        ],
    )
    ax.set_xlim(-0.6, len(copies) - 0.4)
    ax.set_ylim(0, 0.62)
    ax.set_xlabel("copies at once (32 games each);\nmedian entry CPU / budget")
    ax.set_ylabel("V2 score against package V (go5_cn)")
    ax.set_title("Losses grow with load")
    ax = axes[1]
    t = f["ties"]
    lanes = t["lanes"]
    x = np.arange(len(lanes))
    for n, dx, colour in (("32", -0.2, "#c05621"), ("128", 0.2, "#2b6cb0")):
        ax.bar(
            x + dx,
            t["tied"][n],
            width=0.38,
            color=colour,
            alpha=0.4,
            label=f"N = {n}, tied",
        )
        ax.bar(
            x + dx,
            t["one_visit_full"][n],
            width=0.38,
            color=colour,
            label=f"N = {n}, one visit each",
        )
    tot = t["totals"]
    ax.text(
        0.99,
        0.97,
        "lowest-prior edge chosen:\n"
        f"{tot['32']['chosen_lowest_prior_in_tie']} of {tot['32']['tied']} ties at N = 32\n"
        f"{tot['128']['chosen_lowest_prior_in_tie']} of {tot['128']['tied']} at N = 128",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7,
        color="0.2",
    )
    ax.set_xticks(x, lanes, rotation=60, ha="right")
    ax.set_xlim(-0.7, len(lanes) - 0.3)
    ax.set_ylim(0, 48)
    ax.set_ylabel(f"positions (of {t['positions_per_lane']} per lane)")
    ax.set_title("Top visit counts often tie at N = 32 and 128")
    ax.legend(loc="upper left", ncol=1)
    letters(axes, helpers)
    return fig


FIGURES = (
    ("fig161_1_budget_tail.png", figure_budget_tail),
    ("fig161_2_students.png", figure_students),
    ("fig161_3_deploy.png", figure_deploy),
    ("fig161_4_decision_rule.png", figure_diagnosis),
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
    print("FIGURES161", sorted(p.name for p in Path(sys.argv[2]).glob("fig161_*.png")))
