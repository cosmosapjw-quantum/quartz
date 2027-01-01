"""Plots only saved Origin152 observations; no simulated performance data."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    data = json.loads(args.data.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
        }
    )
    families = ["tictactoe", "gomoku", "chess", "go", "connect4", "hex"]
    names = [
        "Tic-tac-toe",
        "Gomoku / variants",
        "Chess / Chess960",
        "Go / rule variants",
        "Connect Four",
        "Hex",
    ]
    fields = [
        ("wins", "Win", "#287b8e"),
        ("draws", "Native draw", "#a6cbd4"),
        ("losses", "Loss", "#d77b60"),
        ("unresolved", "Unresolved", "#c7c9ce"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), sharey=True)
    for ax, kind, title in zip(
        axes,
        ["weight", "search"],
        [
            "New M-trained vs B-trained weights",
            "Adaptive vs baseline, same frozen weights",
        ],
    ):
        values = data["family_outcomes"][kind]
        for j, fam in enumerate(families):
            row = values[fam]
            total = sum(row[k] for k, _, _ in fields)
            if not total:
                ax.text(
                    0.03,
                    j,
                    "No eligible contrast (model aliases)",
                    va="center",
                    color="#666666",
                    fontsize=8,
                )
                continue
            left = 0
            for key, label, color in fields:
                n = row[key]
                ax.barh(
                    j,
                    n / total,
                    left=left,
                    color=color,
                    height=0.65,
                    label=label if j == 0 else None,
                )
                if n:
                    ax.text(
                        left + n / total / 2,
                        j,
                        str(n),
                        ha="center",
                        va="center",
                        fontsize=9,
                    )
                left += n / total
            ax.text(1.02, j, f"n={total}", va="center", fontsize=9)
        ax.set_xlim(0, 1.18)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "25", "50", "75", "100"])
        ax.set_xlabel("Share of eligible saved games (%)")
        ax.set_title(title, fontsize=11)
        ax.grid(axis="x", alpha=0.12)
    axes[0].set_yticks(range(len(families)), names)
    axes[0].invert_yaxis()
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for _, _, color in fields]
    fig.legend(
        handles,
        [label for _, label, _ in fields],
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.075),
    )
    fig.suptitle(
        "Origin152: separate training and memory-search contrasts", fontsize=13
    )
    fig.text(
        0.5,
        0.025,
        "Counts are dependent pilot observations. Unresolved includes censored/void/error; aliases are excluded from weight-effect evidence.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=[0, 0.16, 1, 0.94])
    for suffix in ("png", "svg", "pdf"):
        fig.savefig(args.output / f"outcomes152.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(fig)

    contexts = ["repeat_root", "forward_descendant", "trained_epoch"]
    labels = ["Same\nroot", "Forward\ndescendant", "Changed\ntrained weights"]
    arms = [
        ("store_only", "Store only", "#8b919b"),
        ("stm", "STM", "#5078ac"),
        ("adaptive", "Adaptive STM + LTM", "#c06b4a"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, key, title in zip(
        axes,
        ["all_in_cpu_ratio", "physical_evaluator_ratio"],
        ["Acquisition + probe CPU", "Physical evaluator calls"],
    ):
        for i, (arm, label, color) in enumerate(arms):
            yy = [
                data["cost_summary"][context + ":" + arm][key] for context in contexts
            ]
            xx = np.arange(3) + (i - 1) * 0.2
            ax.scatter(xx, yy, color=color, s=45, label=label, zorder=3)
            for x, y in zip(xx, yy):
                ax.annotate(
                    f"{y:.3f}",
                    (x, y),
                    xytext=(0, 8 + 12 * i),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                    color=color,
                )
        ax.axhline(1, color="#444444", linewidth=1, linestyle="--", label="Baseline")
        ax.set_xticks(range(3), labels)
        ax.tick_params(axis="x", labelsize=9)
        ax.set_ylabel("Median paired ratio to baseline")
        ax.set_title(title, fontsize=11)
        ax.set_ylim(0.90, 1.38)
        ax.set_yticks([0.9, 1.0, 1.1, 1.2, 1.3])
        ax.grid(axis="y", alpha=0.18)
        ax.margins(x=0.2)
    axes[1].legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle("Origin152: cost at equal current-work-token caps", fontsize=13)
    fig.text(
        0.5,
        0.025,
        "828 cells; one calibration state per lane, three caps and contexts. Equal tokens do not imply equal accuracy or playing strength.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=[0, 0.08, 1, 0.94])
    for suffix in ("png", "svg", "pdf"):
        fig.savefig(args.output / f"costs152.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
