#!/usr/bin/env python3
"""Draw the three Origin160 figures from FIGDATA160.json (run where the figure-style helpers exist).

usage: figures160.py FIGDATA160.json OUTDIR
fig160_1_package_v.png      complete per-iteration CPU ratio of package V by family (paired timing),
                            R01 prediction and the pre-registered band; equal-CPU regret differences
fig160_2_learning.png       held-out loss against training rows, widths 2/8/32, fixed vs early stopping
fig160_3_frontier.png       typed-regret difference (width h - width 32) on test roots, N = 32 and 128
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FAMILIES = ["chess", "connect4", "go", "gomoku", "hex", "tictactoe"]


def style():
    try:
        apply_figure_style(sizes=(9, 8, 7))          # noqa: F821  (helpers loaded by the caller)
    except NameError:
        plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                             "savefig.dpi": 400, "savefig.bbox": "tight"})


def figure1(d, out):
    f = d["figure1"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1.35, 1]))
    ax = axes[0]
    k = f["kappa"]
    x = np.arange(len(FAMILIES))
    vals = [k["families"].get(fam, np.nan) for fam in FAMILIES]
    pred = [f["predicted_family"].get(fam, np.nan) for fam in FAMILIES]
    ax.axhspan(f["band"][0], f["band"][1], color="0.92", zorder=0, label="pre-registered band")
    ax.bar(x - 0.18, vals, width=0.36, color="#2b6cb0", label="measured (N = 128)")
    ax.bar(x + 0.18, pred, width=0.36, color="0.65", label="R01 prediction")
    ax.axhline(1.0, color="0.3", lw=0.6)
    ax.set_xticks(x, FAMILIES, rotation=30, ha="right")
    ax.set_ylabel("CPU ratio, V off / V on")
    ax.set_title(f"Package V: macro {k['ratio']:.3f} [{k['ci95'][0]:.3f}, {k['ci95'][1]:.3f}]", loc="left")
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    ax.margins(y=0.05)
    ax = axes[1]
    keys = [kk for kk in ("w2_N32", "w2_N128", "w32_N32", "w32_N128") if kk in f["equal_cpu"]]
    for i, kk in enumerate(keys):
        e = f["equal_cpu"][kk]
        ax.errorbar([i], [e["value"]], yerr=[[e["value"] - e["ci95"][0]], [e["ci95"][1] - e["value"]]],
                    fmt="o", color="#2b6cb0", capsize=3)
    ax.axhline(0, color="0.3", lw=0.6)
    ax.set_xticks(range(len(keys)), [kk.replace("_", ", ") for kk in keys], rotation=30, ha="right")
    ax.set_ylabel("typed regret, V on − V off")
    ax.set_title("Equal CPU: decision effect", loc="left")
    ax.margins(x=0.15)
    fig.savefig(out / "fig160_1_package_v.png")
    plt.close(fig)


def figure2(d, out):
    f = d["figure2"]
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    colours = {2: "#c05621", 8: "#2f855a", 32: "#2b6cb0"}
    for w in (2, 8, 32):
        for stop, ls in (("fixed200", "--"), ("es", "-")):
            pts = f[f"w{w}_{stop}"]
            ax.plot([p["rows"] for p in pts], [p["test_loss"] for p in pts], ls, marker="o", ms=3, color=colours[w],
                    label=f"width {w}, {'fixed 200 ep' if stop == 'fixed200' else 'early stop'}")
    ax.set_xscale("log", base=2)
    ax.set_xticks([512, 1024, 2048, 4096], ["512", "1,024", "2,048", "4,096"])
    ax.set_xlabel("training rows per lane")
    ax.set_ylabel("held-out loss (CE + MSE)")
    ax.set_title("Early stopping removes the width-32 overfit", loc="left")
    ax.legend(frameon=False, fontsize=6, ncol=1, loc="upper right")
    ax.margins(0.05)
    fig.savefig(out / "fig160_2_learning.png")
    plt.close(fig)


def figure3(d, out):
    f = d["figure3"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for ax, n in zip(axes, (32, 128)):
        for key, colour, dx, label in ((f"r2048_N{n}", "#2f855a", -0.2, "early stop, 2,048 rows"),
                                       (f"r4096_N{n}", "#2b6cb0", 0.0, "early stop, 4,096 rows")):
            pts = f[key]
            ax.errorbar([np.log2(p["width"]) + dx for p in pts], [p["value"] for p in pts],
                        yerr=[[p["value"] - p["ci95"][0] for p in pts], [p["ci95"][1] - p["value"] for p in pts]],
                        fmt="o", color=colour, capsize=2, ms=3, label=label)
        pts = f["origin159_fixed2048"][f"N{n}"]
        ax.errorbar([np.log2(p["width"]) + 0.2 for p in pts], [p["value"] for p in pts],
                    yerr=[[p["value"] - p["ci95"][0] for p in pts], [p["ci95"][1] - p["value"] for p in pts]],
                    fmt="s", color="0.55", capsize=2, ms=3, label="Origin159 fixed 200 ep, 2,048 rows")
        ax.axhline(0, color="0.3", lw=0.6)
        ax.axhline(0.010, color="#c05621", lw=0.8, ls=":", label="margin δ = 0.010")
        ax.set_xticks([1, 2, 3, 4], ["2", "4", "8", "16"])
        ax.set_xlabel("student width h")
        ax.set_title(f"N = {n}", loc="left")
    axes[0].set_ylabel("typed regret, width h − width 32")
    axes[1].legend(frameon=False, fontsize=6, loc="upper right")
    fig.savefig(out / "fig160_3_frontier.png")
    plt.close(fig)


def main(path, outdir):
    d = json.loads(Path(path).read_text())
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    style()
    figure1(d, out)
    figure2(d, out)
    figure3(d, out)
    print("FIGURES160", sorted(p.name for p in out.glob("fig160_*.png")))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
