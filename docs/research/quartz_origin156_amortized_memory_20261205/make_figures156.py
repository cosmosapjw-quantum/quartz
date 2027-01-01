#!/usr/bin/env python3
"""Render the already reconciled pilot; no fitting, selection or new statistics."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FormatStrFormatter
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    payload = args.results.read_bytes()
    r = json.loads(payload)
    assert r["campaign_coverage_complete"] and r["windows"] == 2
    families = ["tictactoe", "chess", "go", "gomoku", "connect4", "hex"]
    names = ["Tic-tac-toe", "Chess", "Go", "Gomoku", "Connect Four", "Hex"]
    colors = ["#235789", "#C55A11", "#32856D"]
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.facecolor": "white",
            "font.family": "DejaVu Sans",
        }
    )
    fig, axes = plt.subplots(
        1, 3, figsize=(16, 8.3), gridspec_kw={"width_ratios": [1.05, 1, 1.35]}
    )
    ax = axes[0]
    definitions = [
        (
            r["binding_cost"]["fixed_logical"]["model_gate/legacy155"],
            "Bound / legacy static G",
        ),
        (r["cost"]["fixed_logical"]["G/M"], "G / forced memory M"),
        (r["cost"]["fixed_logical"]["T/G"], "Temporal T / static G"),
    ]
    offsets = [-0.19, 0, 0.19]
    for (summary, label), color, offset in zip(definitions, colors, offsets):
        values = [summary["family_cpu_geomean_ratio"][f] for f in families]
        ax.scatter(
            values, np.arange(6) + offset, color=color, s=35, label=label, zorder=3
        )
    ax.axvline(1, color="#555555", lw=1, ls="--")
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator([0.7, 0.8, 0.9, 1.0, 1.05]))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.set_yticks(range(6), names)
    ax.invert_yaxis()
    ax.set_xlabel(
        "Complete process + client CPU ratio\nLower is cheaper; fixed logical work"
    )
    ax.set_title("A  Measured complete cost", loc="left", fontweight="bold")
    ax.grid(axis="x", alpha=0.2)
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=8, frameon=False
    )
    ax = axes[1]
    for comparison, color, offset in [
        ("Q/P", colors[0], -0.11),
        ("T/G", colors[2], 0.11),
    ]:
        summary = r["training"]["comparisons"][comparison]["base_CE_MSE_improvement"]
        values = [summary["families"][f] for f in families]
        ax.scatter(
            values, np.arange(6) + offset, color=color, s=35, label=comparison, zorder=3
        )
    ax.axvline(0, color="#555555", lw=1, ls="--")
    ax.set_yticks(range(6), names)
    ax.invert_yaxis()
    ax.set_xlabel(
        "Baseline minus candidate test CE + MSE\nPositive means lower heldout loss"
    )
    ax.set_title("B  Actual small-network fits", loc="left", fontweight="bold")
    ax.ticklabel_format(axis="x", style="plain", useOffset=False)
    ax.grid(axis="x", alpha=0.2)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        fontsize=8,
        frameon=False,
        ncol=2,
    )
    ax = axes[2]
    groups = [("search", x) for x in ("M/F", "G/M", "T/G", "T/B")]
    groups += [("weight", x) for x in ("M/F", "P/G", "Q/P", "T/G")]
    labels = []
    bounds = []
    for y, (kind, comparison) in enumerate(groups):
        group = r["native_games"][kind][comparison]
        lo, hi = group["macro_completion_interval"]
        missing = group["missing_eligible_families"]
        color = "#777777" if missing else (colors[0] if kind == "search" else colors[2])
        ax.plot([lo, hi], [y, y], color=color, lw=2)
        ax.scatter([lo, hi], [y, y], color=color, marker="|", s=70, zorder=3)
        # A midpoint is intentionally not displayed as a point estimate.
        labels.append(
            f"{kind} {comparison}\n{group['eligible']['N']}/{group['all']['N']} eligible"
        )
        bounds.append(
            {
                "kind": kind,
                "comparison": comparison,
                "lower": lo,
                "upper": hi,
                "missing_eligible_families": missing,
            }
        )
    ax.axvline(0, color="#555555", lw=1, ls="--")
    ax.set_xlim(-1.06, 1.06)
    ax.set_yticks(range(len(groups)), labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel(
        "Equal-family outcome advantage\nPossible completions of unknown outcomes"
    )
    ax.set_title("C  Native game outcomes", loc="left", fontweight="bold")
    ax.grid(axis="x", alpha=0.2)
    fig.suptitle(
        "Quartz Origin156 — source-bound descriptive pilot",
        x=0.04,
        ha="left",
        fontsize=17,
        fontweight="bold",
    )
    fig.text(
        0.04,
        0.04,
        "23 rule lanes / 6 families; 2 repeated cost windows; 368 fits × 48 updates; 736 native starts.\n"
        "Panel C shows deterministic completion bounds, not confidence intervals. Model-byte aliases earn no strength credit.\n"
        f"Fixed-logical parity violations: {len(r['fixed_logical_parity_violations'])}. No Elo, universal speedup, or noninferiority claim.",
        fontsize=9,
        color="#444444",
        va="bottom",
    )
    fig.subplots_adjust(left=0.09, right=0.98, top=0.84, bottom=0.30, wspace=0.62)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for extension in ("png", "svg", "pdf"):
        p = args.output_dir / ("QUARTZ156_RESULTS." + extension)
        fig.savefig(p, dpi=190)
        if extension == "svg":
            p.write_text(
                "\n".join(line.rstrip() for line in p.read_text().splitlines()) + "\n"
            )
        outputs.append(
            {
                "name": p.name,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                "bytes": p.stat().st_size,
            }
        )
    plt.close(fig)
    receipt = {
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "results_sha256": hashlib.sha256(payload).hexdigest(),
        "outputs": outputs,
        "complete_results_sha256": r.get("field_selection", {}).get(
            "source_sha256", hashlib.sha256(payload).hexdigest()
        ),
        "intervals": bounds,
        "new_fits_or_games": 0,
        "scope": "Direct rendering of reconciled summaries; no confidence intervals or new estimation",
    }
    (args.output_dir / "FIGURES156.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
