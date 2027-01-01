#!/usr/bin/env python3
"""Plot source-bound descriptive results without inferred uncertainty bars."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

directory = Path(__file__).resolve().parent
results = json.loads((directory / "FINAL_RESULTS_PROJECTION155.json").read_text())
details = json.loads((directory / "FINAL_DETAILS_PROJECTION155.json").read_text())
assert results["results_sha256"] == details["source_hashes"]["RESULTS155.json"]
assert results["windows"] == 2 and results["cost_cells"] == 3680
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
fig, axes = plt.subplots(
    3, 1, figsize=(9, 10.7), gridspec_kw={"height_ratios": [1, 1, 1.45]}
)
colors = ["#007f86", "#7057a3"]

labels = ["M/F", "G/F", "C/F", "Z/F"]
y = np.arange(len(labels))
for index, resource in enumerate(("fixed_logical", "cpu")):
    values = [
        results["cost"][resource][label]["macro_cpu_geomean_ratio"] for label in labels
    ]
    axes[0].scatter(
        values,
        y + (index - 0.5) * 0.22,
        color=colors[index],
        s=48,
        label=("Fixed logical work", "CPU threshold")[index],
        zorder=3,
    )
    for yy, value in zip(y + (index - 0.5) * 0.22, values):
        axes[0].annotate(
            f"{value:.5f}",
            (value, yy),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=colors[index],
        )
axes[0].set(
    yticks=y,
    yticklabels=labels,
    xlim=(0.963, 1.04),
    xlabel="Complete-cell CPU ratio: equal-family geometric mean (lower is better)",
    title="A. Cost: 3,680 cells across two repeated timing windows",
)
axes[0].invert_yaxis()
axes[0].axvline(1, color="#777777", lw=1, ls="--")
axes[0].legend(frameon=False, loc="lower left", fontsize=9)

labels = ["M/F", "G/F", "D/G", "P/G"]
values = [results["learning"][label]["base_CE_MSE_improvement"] for label in labels]
y = np.arange(len(labels))
axes[1].scatter(
    values, y, color=["#007f86" if v > 0 else "#aa4c37" for v in values], s=48, zorder=3
)
for yy, value in zip(y, values):
    axes[1].annotate(
        f"{value:+.5f}",
        (value, yy),
        xytext=(6, 0),
        textcoords="offset points",
        va="center",
        fontsize=9,
    )
axes[1].set(
    yticks=y,
    yticklabels=labels,
    xlim=(-0.018, 0.020),
    xlabel="Heldout common-reference CE + MSE improvement (positive is better)",
    title="B. Learning: 23 lanes x 2 seeds per arm; 48 updates per fit",
)
axes[1].invert_yaxis()
axes[1].axvline(0, color="#777777", lw=1, ls="--")
ratio = (
    details["training"]["training_cpu_ns_by_arm"]["P"]
    / details["training"]["training_cpu_ns_by_arm"]["G"]
)
axes[1].text(
    0.01,
    -0.31,
    f"P: 2,080 accepted / 128 rejected corrections; measured fit CPU P/G = {ratio:.3f}x",
    transform=axes[1].transAxes,
    fontsize=9,
    color="#444444",
)

rows = [
    (kind, label, value)
    for kind, comparisons in details["native_games"].items()
    for label, value in comparisons.items()
]
labels = [f"{kind} {label}" for kind, label, _ in rows]
for yy, (_, _, value) in enumerate(rows):
    lo, hi = value["macro_completion_interval"]
    color = "#007f86" if lo > 0 else "#aa4c37" if hi < 0 else "#555555"
    axes[2].plot([lo, hi], [yy, yy], color=color, lw=3, solid_capstyle="butt")
    axes[2].scatter([lo, hi], [yy, yy], marker="|", color=color, s=55)
    axes[2].annotate(
        f"[{lo:+.3f}, {hi:+.3f}]",
        (hi, yy),
        xytext=(7, 0),
        textcoords="offset points",
        va="center",
        fontsize=9,
    )
axes[2].set(
    yticks=np.arange(len(labels)),
    yticklabels=labels,
    xlim=(-0.44, 0.63),
    xlabel="Equal-family finite-panel completion bound (not a confidence interval)",
    title="C. Native games: 506 starts; 99 censored and 1 rule-void remain unknown",
)
axes[2].invert_yaxis()
axes[2].axvline(0, color="#777777", lw=1, ls="--")
for axis in axes:
    axis.grid(axis="x", color="#dddddd", lw=0.6)
    axis.set_axisbelow(True)
fig.suptitle(
    "Quartz Origin155: observed improvements and their limits", fontsize=15, y=0.995
)
fig.text(
    0.02,
    0.012,
    "Descriptive pilot; shared roots, baselines and timing windows are dependent. No population CI or Elo claim.\n"
    "Source: RESULTS155.json SHA256 " + results["results_sha256"],
    fontsize=7.5,
    color="#444444",
)
fig.tight_layout(rect=(0, 0.045, 1, 0.978), h_pad=2.7)
fig.savefig(directory / "PERFORMANCE155.png", dpi=125)
fig.savefig(directory / "PERFORMANCE155.svg")
svg = directory / "PERFORMANCE155.svg"
svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
print("PERFORMANCE155 written from exact projected result identities")
