#!/usr/bin/env python3
"""Origin162 figures from FIGDATA162.json.

Standalone use (plain matplotlib settings): figures162.py FIGDATA162.json OUTDIR
The published PNGs are drawn by the same functions from a recorded compute cell that first loads the
claude-science figure-style helpers and passes them in as `helpers` (apply_figure_style, panel_letter); without
them the same marks are drawn with the plain settings of `style()`.

fig162_1_rules.png      (a) six-family macro of rule − engine move typed regret on calibration roots (R02 pilot) and
                        test roots (C06, engine move as baseline), N = 32 and 128, with the C06 estimate as published;
                        (b) per-family hybrid and prior effects on test roots
fig162_2_value_side.png (a) raw root value of the data-generating search against the visit-target concentration per
                        lane and side (C03); (b) tie shares and hybrid − engine regret on the favoured and the other
                        side, mean of the seven lanes (C04)
fig162_3_entry.png      (a) touched buckets per lane against the R03 model; (b) complete query CPU V2 / lazy by family
                        (C05); (c) 1 ns entry medians with 1, 8 and 16 processes (C05)
fig162_4_games.png      (a) L-wh − L-w32 under the engine rule and under the hybrid rule (C07); (b) equal-CPU game
                        scores per matchup with family points (C09)
fig162_5_judgments.png  per-stage judgments R01-C10
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FAMILIES = ["chess", "connect4", "go", "gomoku", "hex", "tictactoe"]
RULE_COLOURS = {"prior": "#c05621", "q": "#6b46c1", "hybrid": "#2b6cb0"}
SIDE_COLOURS = {"favoured": "#2f855a", "other": "#c05621"}
ARM_COLOURS = {"V2": "#c05621", "lazy": "#2b6cb0"}
GREY = "0.45"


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


def err(points):
    return [
        [p["value"] - p["ci95"][0] for p in points],
        [p["ci95"][1] - p["value"] for p in points],
    ]


def figure_rules(d, helpers=None):
    f = d["figure1"]
    fig, axes = plt.subplots(
        1, 2, figsize=(7.2, 3.1), gridspec_kw=dict(width_ratios=[1, 1.3], wspace=0.34)
    )
    ax = axes[0]
    for i, rule in enumerate(("prior", "q", "hybrid")):
        for j, (n, marker) in enumerate(((32, "o"), (128, "s"))):
            x0 = i + (j - 0.5) * 0.36
            cal, test = f["calibration"][f"{rule}_N{n}"], f["test"][f"{rule}_N{n}"]
            ax.errorbar(
                [x0 - 0.06],
                [cal["value"]],
                yerr=err([cal]),
                fmt=marker,
                mfc="white",
                color=RULE_COLOURS[rule],
                ms=3.5,
                capsize=1.5,
                lw=0.8,
            )
            ax.errorbar(
                [x0 + 0.06],
                [test["value"]],
                yerr=err([test]),
                fmt=marker,
                color=RULE_COLOURS[rule],
                ms=3.5,
                capsize=1.5,
                lw=0.8,
            )
            pub = f.get("test_as_published_C06", {}).get(f"{rule}_N{n}")
            if pub is not None and rule == "hybrid":
                ax.plot([x0 + 0.06], [pub["value"]], "x", color=GREY, ms=4, mew=0.9)
    ax.axhline(0, color="0.3", lw=0.6)
    ax.set_xticks(range(3), ["prior", "q", "hybrid"])
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylabel("typed regret, rule − engine move")
    ax.set_title("Every rule beats the engine's tie rule")
    ax.plot(
        [], [], "o", mfc="white", color="0.3", ms=3.5, label="calibration roots (R02)"
    )
    ax.plot([], [], "o", color="0.3", ms=3.5, label="test roots (C06, corrected)")
    ax.plot(
        [],
        [],
        "o",
        color="0.55",
        ms=3.5,
        ls="none",
        label="circle N = 32, square N = 128",
    )
    ax.plot([], [], "x", color=GREY, ms=4, label="hybrid as published at C06")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    ax = axes[1]
    x = np.arange(len(FAMILIES))
    bars = (
        ("hybrid", 32, -0.3),
        ("prior", 32, -0.1),
        ("hybrid", 128, 0.1),
        ("prior", 128, 0.3),
    )
    for rule, n, dx in bars:
        vals = [f["test_families"][f"{rule}_N{n}"][fam] for fam in FAMILIES]
        ax.bar(
            x + dx,
            vals,
            width=0.19,
            color=RULE_COLOURS[rule],
            alpha=1.0 if n == 32 else 0.45,
            label=f"{rule}, N = {n}",
        )
    ax.axhline(0, color="0.3", lw=0.6)
    ax.axhline(0.002, color=GREY, lw=0.8, ls=":")
    ax.text(
        -0.45,
        0.0035,
        "no-loss bound +0.002",
        ha="left",
        va="bottom",
        fontsize=6.5,
        color=GREY,
    )
    ax.set_xticks(x, FAMILIES, rotation=30, ha="right")
    ax.set_ylabel("typed regret, rule − engine move")
    ax.set_title("The prior rule loses where visited edges tie")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2)
    letters(axes, helpers)
    return fig


def figure_value_side(d, helpers=None):
    f = d["figure2"]
    fig, axes = plt.subplots(
        1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.34)
    )
    ax = axes[0]
    for seven, colour, label in (
        (False, "0.6", "other lanes"),
        (True, "#c05621", "seven flat-prior lanes"),
    ):
        pts = [p for p in f["points"] if p["seven"] == seven]
        ax.scatter(
            [p["raw_value"] for p in pts],
            [p["concentration"] for p in pts],
            s=14,
            color=colour,
            edgecolor="white",
            linewidth=0.4,
            label=label,
            zorder=3 if seven else 2,
        )
    ax.set_yscale("log")
    ax.set_xlabel("median raw root value of the data search (by side)")
    ax.set_ylabel("visit-target concentration")
    ax.set_title("The value head splits the seven lanes by side")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax.margins(0.06)
    ax = axes[1]
    s = f["sides"]
    groups = (("tied share", "tied_share"), ("one-visit ties", "one_visit_tie_share"))
    x = np.arange(len(groups))
    for side, dx in (("favoured", -0.2), ("other", 0.2)):
        vals = [s[f"seven_mean_{side}_N32"][key] for _, key in groups]
        gain = s[f"seven_mean_{side}_N32"]["hybrid_minus_last"]
        ax.bar(
            x + dx,
            vals,
            width=0.36,
            color=SIDE_COLOURS[side],
            label=f"{side} side (hybrid − engine {gain:+.4f})",
        )
    ax.set_xticks(x, [g[0] for g in groups])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("share of calibration roots (N = 32)")
    ax.set_title("Ties sit on the disfavoured side")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
    letters(axes, helpers)
    return fig


def figure_entry(d, helpers=None):
    f = d["figure3"]
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(7.2, 2.9),
        gridspec_kw=dict(width_ratios=[1.2, 1.05, 0.95], wspace=0.62),
    )
    ax = axes[0]
    lanes = sorted(f["buckets"], key=lambda l: f["buckets"][l]["32"])
    x = np.arange(len(lanes))
    ax.plot(
        x,
        [f["buckets"][l]["32"] for l in lanes],
        "o",
        color="#c05621",
        ms=3,
        label="N = 32",
    )
    ax.plot(
        x,
        [f["buckets"][l]["128"] for l in lanes],
        "s",
        color="#2b6cb0",
        ms=3,
        mfc="white",
        label="N = 128",
    )
    for n, colour in (("32", "#c05621"), ("128", "#2b6cb0")):
        ax.axhline(f["model"][n]["model_B_at_N_plus_1"], color=colour, lw=0.8, ls=":")
    ax.plot([], [], color="0.4", lw=0.8, ls=":", label="R03 model B(N+1)")
    ax.axhline(256, color="0.3", lw=0.6)
    ax.text(0, 258, "256 buckets", va="bottom", fontsize=6.5, color="0.3")
    ax.set_xticks([])
    ax.set_xlabel("lanes (sorted)")
    for k, lane in enumerate(lanes[:3]):
        ax.annotate(
            lane,
            (k, f["buckets"][lane]["32"]),
            xytext=(5, -2),
            textcoords="offset points",
            fontsize=6.5,
            color="0.3",
            va="top",
        )
    ax.set_ylim(0, 285)
    ax.set_title("R03 model undercounts")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=1)
    ax = axes[1]
    xf = np.arange(len(FAMILIES))
    for n, dx, colour, marker in (
        ("32", -0.14, "#c05621", "o"),
        ("128", 0.14, "#2b6cb0", "s"),
    ):
        t = f["timing"][f"lazy_process_N{n}"]
        ax.plot(
            xf + dx,
            [t["families"][fam] for fam in FAMILIES],
            marker,
            color=colour,
            ms=3.5,
            label=f"N = {n}: {t['ratio']:.2f} [{t['ci95'][0]:.2f}, {t['ci95'][1]:.2f}]",
        )
    ax.axhline(1, color="0.3", lw=0.6)
    ax.set_yscale("log")
    ax.set_yticks([0.8, 1, 1.5, 2, 3], ["0.8", "1", "1.5", "2", "3"])
    ax.set_xticks(xf, FAMILIES, rotation=30, ha="right")
    ax.set_ylabel("query CPU, V2 / lazy")
    ax.set_title("Small boards gain")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=1)
    ax = axes[2]
    copies = (1, 8, 16)
    for arm, key in (("V2", "_v2_c"), ("lazy", "_lazy_c")):
        ax.plot(
            copies,
            [f["probe"][f"{key}{c}"]["entry_median_ns"] / 1e3 for c in copies],
            "o-",
            color=ARM_COLOURS[arm],
            ms=3.5,
            lw=1,
            label=arm,
        )
    ax.axhline(800, color=GREY, lw=0.8, ls=":", label="go5_cn move budget")
    ax.set_yscale("log")
    ax.set_xticks(copies)
    ax.set_xlabel("processes at once")
    ax.set_ylabel("entry median (µs, 1 ns budget)")
    ax.set_title("Entry under load")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=1)
    letters(axes, helpers)
    return fig


def figure_games(d, helpers=None):
    f = d["figure4"]
    fig, axes = plt.subplots(
        1, 2, figsize=(7.2, 3.1), gridspec_kw=dict(width_ratios=[1.2, 1], wspace=0.34)
    )
    ax = axes[0]
    widths = (2, 4, 8, 16, 64, 128)
    for rule, dx, colour in (("last", -0.09, "#c05621"), ("hybrid", 0.09, "#2b6cb0")):
        for n, marker in ((32, "o"), (128, "s")):
            pts = [f["gaps"][f"{rule}_w{h}_N{n}"] for h in widths]
            xs = [np.log2(h) + dx + (0.03 if n == 128 else -0.03) for h in widths]
            ax.errorbar(
                xs,
                [p["value"] for p in pts],
                yerr=err(pts),
                fmt=marker,
                color=colour,
                mfc=colour if n == 32 else "white",
                ms=3,
                capsize=1.5,
                lw=0.8,
                label=f"{'engine rule' if rule == 'last' else 'hybrid'}, N = {n}",
            )
    ax.axhline(0, color="0.3", lw=0.6)
    ax.set_xticks([1, 2, 3, 4, 6, 7], ["2", "4", "8", "16", "64", "128"])
    ax.set_xlabel("L width")
    ax.set_ylabel("typed regret − L-w32")
    ax.set_title("Width ranking survives the rule")
    ax.legend(loc="upper right", ncol=1)
    ax = axes[1]
    order = [
        k
        for k in (
            "V3_vs_V2_frozen32",
            "V2hybrid_vs_V2_frozen32",
            "student_V3_vs_L_w32_V3",
        )
        if k in f["games"]
    ]
    labels = {
        "V3_vs_V2_frozen32": "V3 vs V2",
        "V2hybrid_vs_V2_frozen32": "hybrid rule\nalone vs V2",
        "student_V3_vs_L_w32_V3": "student vs\nL-w32 (V3)",
    }
    rng = np.random.default_rng(162)
    for i, k in enumerate(order):
        g = f["games"][k]
        fam = [g["families"][x] for x in FAMILIES if x in g["families"]]
        ax.plot(
            i + rng.uniform(-0.12, 0.12, len(fam)), fam, "o", color="0.65", ms=3, mew=0
        )
        ax.errorbar(
            [i],
            [g["score"]],
            yerr=[[g["score"] - g["ci95"][0]], [g["ci95"][1] - g["score"]]],
            fmt="D",
            color="#2b6cb0",
            ms=4.5,
            capsize=2,
            lw=1,
        )
    ax.axhline(0.5, color="0.3", lw=0.6)
    ax.axhline(0.45, color=GREY, lw=0.8, ls=":")
    ax.text(
        -0.5, 0.452, "margin 0.45", ha="left", va="bottom", fontsize=6.5, color=GREY
    )
    ax.set_xticks(range(len(order)), [labels[k] for k in order])
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_ylabel("score at equal CPU per move")
    ax.set_title("Games (diamond: six-family macro)")
    ax.margins(y=0.12)
    letters(axes, helpers)
    return fig


def figure_judgments(d, helpers=None):
    f = d["figure4"]
    fig, ax = plt.subplots(figsize=(3.5, 4.6))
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
                fontsize=6.5,
                color="white" if grid[k, i] >= 2.5 else "0.1",
            )
    ax.set_yticks(range(len(stages)), stages)
    ax.set_xticks(range(len(rows)), ["novelty", "signif.", "deploy", "convergence"])
    ax.set_title("Per-stage judgments")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    return fig


FIGURES = (
    ("fig162_1_rules.png", figure_rules),
    ("fig162_2_value_side.png", figure_value_side),
    ("fig162_3_entry.png", figure_entry),
    ("fig162_4_games.png", figure_games),
    ("fig162_5_judgments.png", figure_judgments),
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
    print("FIGURES162", sorted(p.name for p in Path(sys.argv[2]).glob("fig162_*.png")))
