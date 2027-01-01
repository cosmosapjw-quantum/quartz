#!/usr/bin/env python3
"""Render the five Origin163 publication figures from FIGDATA163.json on local workstation cosmosapjw."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

D = Path(__file__).resolve().parent
DATA = json.loads((D / "FIGDATA163.json").read_text())
OUT = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else (
        D.parents[3] / "quartz_origin163_fanout_gate_lazy_run_20261208" / "figures163"
    )
)
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
    }
)


def fig1_repair():
    rows = DATA["fig1_repair"]
    lanes = [r["lane"] for r in rows]
    x = np.arange(len(lanes))
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), constrained_layout=True)

    # Panel A: Fan-out before vs after
    ax = axes[0]
    w = 0.36
    ax.bar(
        x - w / 2,
        [r["frozen_fanout_N32"] for r in rows],
        w,
        label="Frozen (Origin159)",
        color="#c44e52",
        alpha=0.88,
    )
    ax.bar(
        x + w / 2,
        [r["repaired_fanout_N32"] for r in rows],
        w,
        label="Repaired (Origin163)",
        color="#2b8cbe",
        alpha=0.92,
    )
    ax.axhline(0.25, color="#333333", ls="--", lw=1.1, label="P1a limit (0.25)")
    ax.set_xticks(x, lanes, rotation=38, ha="right")
    ax.set_ylabel("One-visit fan-out share (N=32)")
    ax.set_ylim(0, 1.02)
    ax.set_title("A. Test Fan-Out Share (P1a Held: max 0.160)")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Frozen-ref delta vs segregated own-ref diagnostic
    ax = axes[1]
    fz_d = [r["frozen_ref_diff_N32"] for r in rows]
    ow_d = [r["own_ref_diag_diff_N32"] for r in rows]
    ax.bar(x - w / 2, fz_d, w, label="Frozen Origin159 ref (P1b)", color="#dd8452")
    ax.bar(x + w / 2, ow_d, w, label="Own-ref diag (n=64, seg.)", color="#4c72b0")
    ax.axhline(0.0, color="#333333", lw=0.9)
    ax.set_xticks(x, lanes, rotation=38, ha="right")
    ax.set_ylabel("V3h regret diff (repaired - frozen)")
    ax.set_title("B. Offline Reference Divergence (Negative = Better)")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Equal-CPU Low-Load Terminal Games (V4_rep vs V2_frozen vs V4_frozen vs V2_frozen)
    ax = axes[2]
    g_rep = [r["v4_rep_game_score"] for r in rows]
    g_fz = [
        r["v4_frozen_game_score"] if r["v4_frozen_game_score"] is not None else np.nan
        for r in rows
    ]
    ax.bar(x + w / 2, g_rep, w, label="V4_rep vs V2_frozen (0.733)", color="#55a868")
    valid_fz = [v if not np.isnan(v) else 0.0 for v in g_fz]
    bars_fz = ax.bar(
        x - w / 2,
        valid_fz,
        w,
        label="V4_frozen vs V2_frozen",
        color="#8c8c8c",
        alpha=0.8,
    )
    for idx, v in enumerate(g_fz):
        if np.isnan(v):
            ax.text(
                x[idx] - w / 2,
                0.03,
                "0 comp",
                rotation=90,
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#555555",
            )
    ax.axhline(0.50, color="#333333", ls="--", lw=1.0, label="Parity (0.50)")
    ax.set_xticks(x, lanes, rotation=38, ha="right")
    ax.set_ylabel("Completed-game score rate")
    ax.set_ylim(0, 1.18)
    ax.set_title("C. Low-Load Games Resolve Reference Bias (60/60 Go19)")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Origin163 Item 1: Side-Balanced GPU Repair Across REPAIR8 (251.34 GPU-s)",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(OUT / "fig163_1_repair.png", dpi=180)
    plt.close(fig)


def fig2_timing():
    t = DATA["fig2_timing"]
    rows = t["large12_N128"]
    lanes = [r["lane"] for r in rows]
    x = np.arange(len(lanes))
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(15.0, 5.0),
        gridspec_kw={"width_ratios": [1.55, 1.0]},
        constrained_layout=True,
    )

    # Panel A: LARGE12 N=128 per-lane progression
    ax = axes[0]
    w = 0.26
    ax.bar(
        x - w,
        [r["lazy162"] for r in rows],
        w,
        label="lazy162 (geomean 0.930)",
        color="#c44e52",
    )
    ax.bar(
        x,
        [r["lazypref"] for r in rows],
        w,
        label="lazypref (+prefetch, 0.999)",
        color="#dd8452",
    )
    ax.bar(
        x + w,
        [r["reuse"] for r in rows],
        w,
        label="reuse (+O(occ) pool, 1.089)",
        color="#2b8cbe",
    )
    ax.axhline(1.00, color="#222222", ls="--", lw=1.1, label="LARGE12 gate (1.00)")
    ax.axhline(0.95, color="#990000", ls=":", lw=1.0, label="Per-lane floor (0.95)")
    ax.set_xticks(x, lanes, rotation=35, ha="right")
    ax.set_ylabel("Complete-query CPU ratio (V2 / candidate, N=128)")
    ax.set_ylim(0.84, 1.19)
    ax.set_title("A. Large-Board (LARGE12) N=128 Recovery: Zero Lanes Below 1.00")
    ax.legend(frameon=False, ncol=2, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: 6-family macro speedups + G4 callout
    ax = axes[1]
    arms = [
        ("lazy162_process", "lazy162"),
        ("lazypref_process", "lazypref"),
        ("reuse_process", "reuse (D3)"),
        ("v4_process", "V4 vs b161"),
    ]
    xm = np.arange(len(arms))
    wm = 0.34
    r32 = [t["macro"][k]["N32"] for k, _ in arms]
    r128 = [t["macro"][k]["N128"] for k, _ in arms]
    e32 = [
        [r32[i] - t["macro"][k]["N32_ci"][0] for i, (k, _) in enumerate(arms)],
        [t["macro"][k]["N32_ci"][1] - r32[i] for i, (k, _) in enumerate(arms)],
    ]
    e128 = [
        [r128[i] - t["macro"][k]["N128_ci"][0] for i, (k, _) in enumerate(arms)],
        [t["macro"][k]["N128_ci"][1] - r128[i] for i, (k, _) in enumerate(arms)],
    ]
    ax.bar(
        xm - wm / 2, r32, wm, yerr=e32, capsize=3, label="Macro N=32", color="#4c72b0"
    )
    ax.bar(
        xm + wm / 2,
        r128,
        wm,
        yerr=e128,
        capsize=3,
        label="Macro N=128",
        color="#55a868",
    )
    ax.axhline(1.00, color="#222222", ls="--", lw=1.0)
    for i in range(len(arms)):
        ax.text(
            xm[i] - wm / 2,
            r32[i] + e32[1][i] + 0.06,
            f"{r32[i]:.2f}x",
            ha="center",
            va="bottom",
            fontsize=8,
        )
        ax.text(
            xm[i] + wm / 2,
            r128[i] + e128[1][i] + 0.06,
            f"{r128[i]:.2f}x",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_xticks(xm, [lbl for _, lbl in arms])
    ax.set_ylabel("Six-family macro CPU speedup")
    ax.set_ylim(0, 3.65)
    ax.set_title("B. Six-Family Macro Speedup & G4 Budget Contract")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    v2o, v4o = t["g4"]["V2"]["over_1_5"], t["g4"]["V4"]["over_1_5"]
    ax.text(
        0.98,
        0.97,
        f"G4 (>1.5x of 8,832):  V2 = {v2o}  |  V4 = {v4o}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.32", fc="#f4f7fb", ec="#b0c4de"),
    )

    fig.suptitle(
        "Origin163 Item 3: DWARF-Attributed Prefetch & Thread-Local O(occupied) Bucket Reuse",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(OUT / "fig163_2_timing.png", dpi=180)
    plt.close(fig)


def fig3_rules_selection():
    d = DATA["fig3_rules_selection"]
    fams = ["chess", "connect4", "go", "gomoku", "hex", "tictactoe"]
    x = np.arange(len(fams))
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), constrained_layout=True)

    # Panel A: Post-repair hybrid vs last by family
    ax = axes[0]
    w = 0.35
    ax.bar(
        x - w / 2,
        [d["hybrid_vs_last_N32_families"][f] for f in fams],
        w,
        label="N=32 (macro -0.0079)",
        color="#2b8cbe",
    )
    ax.bar(
        x + w / 2,
        [d["hybrid_vs_last_N128_families"][f] for f in fams],
        w,
        label="N=128 (macro -0.0016)",
        color="#7bccc4",
    )
    ax.axhline(0.0, color="#222222", lw=0.9)
    ax.axhline(0.002, color="#990000", ls=":", lw=1.0, label="G3 family limit (+0.002)")
    ax.set_xticks(x, fams, rotation=28, ha="right")
    ax.set_ylabel("Typed regret diff (hybrid - engine)")
    ax.set_ylim(-0.0152, 0.0028)
    ax.set_title("A. Post-Repair hybrid vs Engine Move (P4a Held)")
    ax.legend(frameon=False, loc="lower left")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Item 4 q - prior at n* <= 1 (conditional vs unconditional)
    ax = axes[1]
    cond_fams = ["chess", "go", "gomoku"]
    xc = np.arange(len(cond_fams))
    cond_v = [
        d["item4_by_family_N32"][f]["q_minus_prior_conditional_N32"] for f in cond_fams
    ]
    unc_v = [d["item4_uncond_N32"][f] for f in cond_fams]
    counts = [d["item4_by_family_N32"][f]["top1_roots_N32"] for f in cond_fams]
    ax.bar(
        xc - w / 2,
        cond_v,
        w,
        label="Conditional on n*<=1 (P4b ref.)",
        color=["#8c8c8c", "#55a868", "#c44e52"],
    )
    ax.bar(
        xc + w / 2,
        unc_v,
        w,
        label="Unconditional contribution",
        color="#4c72b0",
        alpha=0.85,
    )
    ax.axhline(0.0, color="#222222", lw=0.9)
    ax.set_xticks(xc, [f"{f}\n(n={c})" for f, c in zip(cond_fams, counts)])
    ax.set_ylabel("Typed regret diff (q - prior, N=32)")
    ax.set_title("B. Item 4: Opposite Conditional Signs (Go vs Gomoku)")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: B=20,000 vs B=2,000 32-seed stability
    ax = axes[2]
    s = d["selection_summary"]
    cats = ["last\nB=2k", "last\nB=20k", "hybrid\nB=2k", "hybrid\nB=20k"]
    flips = [
        s["last"]["2000"]["mean_width_flip_rate"] * 100,
        s["last"]["20000"]["mean_width_flip_rate"] * 100,
        s["hybrid"]["2000"]["mean_width_flip_rate"] * 100,
        s["hybrid"]["20000"]["mean_width_flip_rate"] * 100,
    ]
    exact = [
        s["last"]["2000"]["lanes_100pct_width_stable"],
        s["last"]["20000"]["lanes_100pct_width_stable"],
        s["hybrid"]["2000"]["lanes_100pct_width_stable"],
        s["hybrid"]["20000"]["lanes_100pct_width_stable"],
    ]
    xs = np.arange(4)
    bars = ax.bar(xs, flips, 0.52, color=["#dd8452", "#4c72b0", "#dd8452", "#55a868"])
    for i, (fl, ex) in enumerate(zip(flips, exact)):
        ax.text(
            xs[i],
            fl + 0.08,
            f"{fl:.2f}%\n({ex}/23 100%)",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_xticks(xs, cats)
    ax.set_ylabel("Mean 32-seed width flip rate (%)")
    ax.set_ylim(0, 3.15)
    ax.set_title("C. Item 5: B=20,000 Holm Stability (P5a/P5b Held)")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Origin163 Items 4 & 5: Post-Repair Decision Rules and 20,000-Replicate Selection Stability",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(OUT / "fig163_3_rules_selection.png", dpi=180)
    plt.close(fig)


def fig4_games_gate():
    d = DATA["fig4_games_gate"]
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(15.5, 5.6),
        gridspec_kw={"width_ratios": [1.0, 1.45]},
        constrained_layout=True,
    )

    # Panel A: Low-load panel macro scores
    ax = axes[0]
    pkeys = [
        ("V4_frozen_vs_V2_frozen32", "V4_frozen vs V2 (23)"),
        ("V2hybrid_vs_V2_frozen32", "V2hybrid vs V2 (23)"),
        ("V3_vs_V2_frozen32", "V3_frozen vs V2 (23)"),
        ("V2hybrid_rep_vs_V2_rep_23", "V2hyb_rep vs V2_rep (23)"),
        ("V4_rep_vs_V2_frozen32_23", "V4_rep vs V2_frozen (23)"),
        ("V2hybrid_rep_vs_V2_rep_repair8", "V2hyb_rep (REPAIR8)"),
        ("V4_rep_vs_V2_frozen32_repair8", "V4_rep (REPAIR8)"),
    ]
    y = np.arange(len(pkeys))
    scores = [d["panels"][k]["score"] for k, _ in pkeys]
    lo = [scores[i] - d["panels"][k]["ci95"][0] for i, (k, _) in enumerate(pkeys)]
    hi = [d["panels"][k]["ci95"][1] - scores[i] for i, (k, _) in enumerate(pkeys)]
    cols = ["#c44e52" if d["panels"][k]["failures"] else "#55a868" for k, _ in pkeys]
    ax.barh(y, scores, xerr=[lo, hi], capsize=3, color=cols, alpha=0.88)
    ax.axvline(0.50, color="#222222", ls="--", lw=1.0)
    ax.axvline(0.45, color="#990000", ls=":", lw=0.9)
    for i, (k, _) in enumerate(pkeys):
        nf = len(d["panels"][k]["failures"])
        tag = f"{scores[i]:.3f}" + (f" ({nf} fail)" if nf else " (0 fail)")
        ax.text(scores[i] + hi[i] + 0.01, y[i], tag, va="center", fontsize=8)
    ax.set_yticks(y, [lbl for _, lbl in pkeys])
    ax.set_xlim(0.38, 0.89)
    ax.set_xlabel("Six-family macro game score (max base entry = 0.335 < 0.50)")
    ax.set_title("A. Low-Load 5-Panel Games (8,160 Games)")
    ax.grid(axis="x", alpha=0.25)

    # Panel B: V4_rep_vs_V2_frozen32_23 per-lane scores (sorted)
    ax = axes[1]
    pl = sorted(d["v4_rep_23_per_lane"].items(), key=lambda kv: kv[1]["score"])
    lanes = [k for k, _ in pl]
    ys = np.arange(len(lanes))
    sc = [v["score"] for _, v in pl]
    c_l = [
        "#c44e52" if v["fail"] else ("#2b8cbe" if v["repaired"] else "#7f7f7f")
        for _, v in pl
    ]
    ax.barh(ys, sc, color=c_l, alpha=0.9)
    ax.axvline(0.50, color="#222222", ls="--", lw=1.0)
    ax.axvline(0.40, color="#990000", ls=":", lw=1.0, label="Per-lane floor (0.40)")
    for i, (l, v) in enumerate(pl):
        extra = " [G6 FAIL]" if v["fail"] else (" [REPAIR8]" if v["repaired"] else "")
        ax.text(
            min(sc[i] + 0.015, 1.02),
            ys[i],
            f"{sc[i]:.3f}{extra}",
            va="center",
            fontsize=7.6,
        )
    ax.set_yticks(ys, lanes)
    ax.set_xlim(0.0, 1.24)
    ax.set_xlabel("Completed-game score rate (V4_rep vs V2_frozen)")
    ax.set_title("B. Per-Lane G6 Catches Unrepaired gomoku15_omok (0.354)")
    ax.grid(axis="x", alpha=0.25)

    fig.suptitle(
        "Origin163 Item 2: Low-Load Equal-CPU Games & Revised Per-Lane G6 Gate (reuse = D3; V4_rep = D1)",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(OUT / "fig163_4_games_gate.png", dpi=180)
    plt.close(fig)


def fig5_judgments():
    d = DATA["fig5_judgments"]
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(15.0, 5.2),
        gridspec_kw={"width_ratios": [1.35, 1.0]},
        constrained_layout=True,
    )

    # Panel A: 20-stage judgment heatmap
    ax = axes[0]
    judgs = d["judgments"]
    stages = [j["stage"] for j in judgs]
    n_map = {"N0": 0, "N1": 1, "N2": 2, "N3": 3}
    s_map = {"S0": 0, "S1": 1, "S2": 2, "S3": 3}
    d_map = {"D0": 0, "D1": 1, "D2": 2, "D3": 3}
    c_map = {"exploring": 0, "narrowing": 1, "converging": 2, "converged": 3}
    mat = np.array(
        [
            [
                n_map[j["novelty"]],
                s_map[j["significance"]],
                d_map[j["deploy"]],
                c_map[j["convergence"]],
            ]
            for j in judgs
        ]
    ).T
    im = ax.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0, vmax=3)
    labels_grid = [
        [j["novelty"] for j in judgs],
        [j["significance"] for j in judgs],
        [j["deploy"] for j in judgs],
        [j["convergence"][:4] for j in judgs],
    ]
    for r in range(4):
        for c in range(len(stages)):
            txt = labels_grid[r][c]
            col = "white" if mat[r, c] >= 2 else "#111111"
            ax.text(
                c,
                r,
                txt,
                ha="center",
                va="center",
                fontsize=7.5,
                color=col,
                fontweight="bold",
            )
    ax.set_xticks(np.arange(len(stages)), stages, rotation=45, ha="right")
    ax.set_yticks(np.arange(4), ["Novelty", "Significance", "Deploy", "Convergence"])
    ax.set_title("A. Per-Stage Judgments (Metadata Only; Never in Scores)")

    # Panel B: 9-line R09 convergence Origin162 -> Origin163
    ax = axes[1]
    line_names = [
        "cost",
        "budget",
        "students",
        "entry",
        "selection",
        "flat_prior",
        "decision_rule",
        "deployment",
    ]
    y = np.arange(len(line_names))
    prev_v = [c_map[d["convergence_lines"][k]["previous"]] for k in line_names]
    curr_v = [c_map[d["convergence_lines"][k]["verdict"]] for k in line_names]
    ax.scatter(prev_v, y - 0.14, s=70, color="#8c8c8c", label="Origin162", zorder=3)
    ax.scatter(
        curr_v, y + 0.14, s=85, color="#2b8cbe", marker="D", label="Origin163", zorder=4
    )
    for i in range(len(line_names)):
        if curr_v[i] != prev_v[i]:
            ax.annotate(
                "",
                xy=(curr_v[i], y[i] + 0.12),
                xytext=(prev_v[i], y[i] - 0.12),
                arrowprops=dict(arrowstyle="->", color="#55a868", lw=1.6),
            )
    ax.set_yticks(y, line_names)
    ax.set_xticks([0, 1, 2, 3], ["exploring", "narrowing", "converging", "converged"])
    ax.set_xlim(-0.35, 3.35)
    ax.set_title(f"B. R09 Convergence (11/15 Held; P2 Outside & Unpromoted)")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="x", alpha=0.3)

    fig.suptitle(
        "Origin163 Governance: Stage Judgments, 15-Prediction Audit & Mechanical R09 Convergence",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(OUT / "fig163_5_judgments.png", dpi=180)
    plt.close(fig)


def main():
    fig1_repair()
    fig2_timing()
    fig3_rules_selection()
    fig4_games_gate()
    fig5_judgments()
    for p in sorted(OUT.glob("fig163_*.png")):
        print("FIGURE163", p.name, p.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
