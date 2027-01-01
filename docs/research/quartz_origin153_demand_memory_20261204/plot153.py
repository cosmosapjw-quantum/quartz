#!/usr/bin/env python3
"""Scientific summary figure from the exact recorded153 aggregate data."""

from pathlib import Path
import hashlib, json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

D = Path(__file__).resolve().parent
source = D / "plot_data153.json"
data = json.loads(source.read_text())
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": "#263345",
        "text.color": "#263345",
        "xtick.color": "#455268",
        "ytick.color": "#455268",
        "svg.hashsalt": "quartz-origin153",
    }
)
fig, (ax, bx) = plt.subplots(
    1, 2, figsize=(12.6, 4.9), gridspec_kw={"width_ratios": [1, 1.18]}
)
fig.subplots_adjust(left=0.075, right=0.97, bottom=0.24, top=0.76, wspace=0.33)
fig.suptitle(
    "Origin153: cost savings and learning gains are different claims",
    x=0.075,
    y=0.97,
    ha="left",
    fontsize=16,
    fontweight="bold",
)
fig.text(
    0.075,
    0.885,
    "Three serial timing windows  |  Six game families  |  Previously used fixed panel",
    fontsize=10.5,
    color="#56637a",
)
colors = {"L/F": "#136b8a", "R/P": "#c56c2e"}
for comp, label in [
    ("L/F", "L/F: same logical budget"),
    ("R/P", "R/P: same forward cap"),
]:
    values = [2**v for v in data["repeated"]["pooled"][comp]["window_macro_log2_cpu"]]
    pooled = data["repeated"]["pooled"][comp]["geometric_cpu_ratio"]
    ax.plot(
        range(3),
        values,
        color=colors[comp],
        marker="o",
        linewidth=1.8,
        markersize=6,
        label=label,
    )
    ax.axhline(pooled, color=colors[comp], linestyle=":", linewidth=1, alpha=0.7)
    ax.annotate(
        f"Pooled {pooled:.4f}",
        (2, values[-1]),
        xytext=(-2, 12 if comp == "R/P" else -19),
        textcoords="offset points",
        ha="right",
        color=colors[comp],
        fontsize=10,
    )
ax.axhline(1, color="#8390a1", linewidth=1)
ax.set_xticks([0, 1, 2], ["Original", "Repeat 1", "Reverse order"])
ax.set_xlim(-0.12, 2.12)
ax.set_ylim(0.945, 1.045)
ax.set_ylabel("Complete lifecycle CPU ratio")
ax.set_title("A  Equal weight for each game family", loc="left", fontsize=11, pad=12)
ax.grid(axis="y", alpha=0.18)
ax.legend(loc="lower left", frameon=False, fontsize=9)
names = {
    "chess": "Chess",
    "connect4": "Connect Four",
    "go": "Go",
    "gomoku": "Gomoku",
    "hex": "Hex",
    "tictactoe": "Tic-tac-toe",
}
offsets = {
    "chess": (9, 0),
    "connect4": (10, -1),
    "go": (10, -3),
    "gomoku": (-8, -18),
    "hex": (9, 0),
    "tictactoe": (8, -17),
}
palette = {
    "chess": "#6c5e92",
    "connect4": "#207b62",
    "go": "#51799a",
    "gomoku": "#ae633b",
    "hex": "#7d7d37",
    "tictactoe": "#9674a7",
}
for family in names:
    x = data["canonical"]["training"]["family_mean_test_loss_P_minus_R"][family]
    row = data["canonical"]["native_games"]["weight"]["families"][family]
    lo, hi = row["bounds"]
    y = (row["W"] - row["L"]) / row["N"]
    bx.errorbar(
        [x],
        [y],
        yerr=[[y - lo], [hi - y]],
        fmt="o",
        color=palette[family],
        capsize=4,
        linewidth=1.7,
        markersize=6,
        zorder=3,
    )
    dx, dy = offsets[family]
    bx.annotate(
        names[family],
        (x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        ha="right" if family == "gomoku" else "left",
        fontsize=9.5,
        color=palette[family],
    )
bx.axhline(0, color="#8390a1", linewidth=1)
bx.axvline(0, color="#b6bdc7", linewidth=1)
bx.set_xlim(-0.07, 0.49)
bx.set_ylim(-0.47, 0.85)
bx.set_title(
    "B  Better reference fit need not mean better play", loc="left", fontsize=11, pad=12
)
bx.set_xlabel("Reference test loss P − R\nPositive favors reinvestment-trained R")
bx.set_ylabel("Weight-game (wins − losses) / games")
bx.grid(axis="y", alpha=0.15)
fig.text(
    0.075,
    0.085,
    "Timing repeats reuse the same workloads. Vertical outcome ranges vary unscored games only;",
    fontsize=9.5,
    color="#56637a",
)
fig.text(
    0.075,
    0.045,
    "they are not confidence intervals. F/L have equal teachers; P/R isolate the declared physical-call-cap experiment.",
    fontsize=9.5,
    color="#56637a",
)
fig.savefig(D / "FIGURE153.png", dpi=190, facecolor="white")
fig.savefig(D / "FIGURE153.svg", facecolor="white", metadata={"Date": None})
svg = D / "FIGURE153.svg"
svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
plt.close(fig)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


(D / "FIGURE153.json").write_text(
    json.dumps(
        {
            "schema": "origin153_scientific_figure/v1",
            "matplotlib_version": matplotlib.__version__,
            "data_sha256": sha(source),
            "script_sha256": sha(Path(__file__)),
            "png_sha256": sha(D / "FIGURE153.png"),
            "svg_sha256": sha(D / "FIGURE153.svg"),
            "native_plan_sha256": data["canonical"]["plan_sha256"],
            "replication_plan_sha256": data["repeated"]["replication_plan_sha256"],
            "interpretation": "descriptive fixed-panel figure; outcome ranges are finite completion intervals, not confidence intervals",
        },
        indent=2,
    )
    + "\n"
)
print("FIGURE153", matplotlib.__version__, (D / "FIGURE153.png").stat().st_size)
