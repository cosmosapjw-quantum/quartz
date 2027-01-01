#!/usr/bin/env python3
"""Render the five Origin164 publication figures from FIGDATA164.json on local workstation cosmosapjw."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

D = Path(__file__).resolve().parent
DATA = json.loads((D / "FIGDATA164.json").read_text())
OUT = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else (
        D.parents[3]
        / "quartz_origin164_symmetry_regating_hetero_run_20261208"
        / "figures164"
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
        "legend.fontsize": 8.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
    }
)


def fig1_repair():
    rows = DATA["fig1_repair"]
    lanes = [r["lane"] for r in rows]
    x = np.arange(len(lanes))
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.0), constrained_layout=True)
    w = 0.36

    # Panel A: Parity value saturation |E[v]| before vs after
    ax = axes[0]
    ax.bar(
        x - w / 2,
        [r["frozen_abs_v"] for r in rows],
        w,
        label="Frozen (Origin159)",
        color="#c44e52",
        alpha=0.88,
    )
    ax.bar(
        x + w / 2,
        [r["repaired_abs_v"] for r in rows],
        w,
        label="Repaired (Origin164)",
        color="#2b8cbe",
        alpha=0.92,
    )
    ax.axhline(0.20, color="#222222", ls="--", lw=1.1, label="P1b limit (0.20)")
    ax.set_xticks(x, lanes, rotation=38, ha="right")
    ax.set_ylabel("Max parity |E[v]| on test 0..255")
    ax.set_ylim(0, 1.15)
    ax.set_title("A. Parity Saturation Cure (P1b Held: max 0.060)")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: One-visit fan-out share before vs after
    ax = axes[1]
    ax.bar(
        x - w / 2,
        [r["frozen_fanout_N32"] for r in rows],
        w,
        label="Frozen (N=32)",
        color="#dd8452",
        alpha=0.9,
    )
    ax.bar(
        x + w / 2,
        [r["repaired_fanout_N32"] for r in rows],
        w,
        label="Repaired (N=32)",
        color="#4c72b0",
        alpha=0.92,
    )
    ax.axhline(0.25, color="#222222", ls="--", lw=1.1, label="P1a limit (0.25)")
    ax.set_xticks(x, lanes, rotation=38, ha="right")
    ax.set_ylabel("One-visit fan-out share (n* <= 1)")
    ax.set_ylim(0, 0.52)
    ax.set_title("B. Held-Out Fan-Out Drop (P1a Held: max 0.141)")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Low-load equal-CPU game scores (V4_rep16 vs V2_frozen)
    ax = axes[2]
    sc = [r["v4_rep16_game_score"] for r in rows]
    cols = ["#c44e52" if r["v4_rep16_g6_fail"] else "#55a868" for r in rows]
    ax.bar(x, sc, 0.56, color=cols, alpha=0.9)
    ax.axhline(0.50, color="#222222", ls="--", lw=1.0, label="Parity (0.50)")
    ax.axhline(0.40, color="#990000", ls=":", lw=1.0, label="G6 floor (0.40)")
    for i, r in enumerate(rows):
        tag = f"{r['v4_rep16_game_score']:.3f}" + (
            "\n(pass 2x)" if r["v4_rep16_g6_fail"] else ""
        )
        y_pos = (
            max(r["v4_rep16_game_score"] + 0.02, 0.415)
            if r["v4_rep16_g6_fail"]
            else r["v4_rep16_game_score"] + 0.02
        )
        ax.text(x[i], y_pos, tag, ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(x, lanes, rotation=38, ha="right")
    ax.set_ylabel("Completed-game score rate")
    ax.set_ylim(0, 1.10)
    ax.set_title("C. REPAIR8_164 Games (mean 0.609; go9_cn fail)")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Origin164 Repair: Symmetry-Masked GPU Repair Across REPAIR8_164 (158.16 GPU-s)",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(OUT / "fig164_1_repair.png", dpi=180)
    plt.close(fig)


def fig2_timing_g5d():
    d = DATA["fig2_timing_g5d"]
    traj = d["server_trajectory"]
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(15.5, 5.0),
        gridspec_kw={"width_ratios": [1.05, 1.25]},
        constrained_layout=True,
    )

    # Panel A: G5d 4,600-query multi-TypeId server lifecycle trajectory
    ax = axes[0]
    qs = [r["queries"] for r in traj]
    pool_m = [r["pool_live_mib"] for r in traj]
    rss_m = [r["vm_rss_mib"] for r in traj]
    ax.plot(
        qs, rss_m, "o-", color="#4c72b0", lw=1.8, ms=4.5, label="Process VmRSS (MiB)"
    )
    ax.plot(
        qs,
        pool_m,
        "s-",
        color="#2b8cbe",
        lw=1.8,
        ms=4.5,
        label="TtPool164 live bytes (MiB)",
    )
    ax.axhline(32.0, color="#c44e52", ls="--", lw=1.2, label="Pool cap (32.0 MiB)")
    ax.set_xlabel("Interleaved 23-lane (6-TypeId) queries")
    ax.set_ylabel("Memory (MiB)")
    ax.set_ylim(0, 82)
    ax.set_title("A. G5d 4,600-Query Multi-TypeId Server Audit (P3b Held)")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(alpha=0.25)
    ax.text(
        0.03,
        0.96,
        f"max_pool = {d['max_pool_mib']:.3f} MiB <= 32.0\n"
        f"RSS drift (r20->200) = +{d['rss_drift_mib']:.2f} MiB <= 16.0\n"
        f"QUARTZ163_TT_REUSE=0 pool = {d['rb0_pool_bytes']} B",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.35", fc="#f4f7fb", ec="#b0c4de"),
    )

    # Panel B: LARGE12 N=128 per-lane speedup ratios (reuse164 & V5)
    ax = axes[1]
    l12 = d["large12_N128"]
    lanes = [r["lane"] for r in l12]
    x = np.arange(len(lanes))
    w = 0.36
    ax.bar(
        x - w / 2,
        [r["reuse"] for r in l12],
        w,
        label="reuse164 (D3, geomean 1.110x)",
        color="#2b8cbe",
    )
    ax.bar(
        x + w / 2,
        [r["v5"] for r in l12],
        w,
        label="V5 vs b163_V2 (geomean 1.106x)",
        color="#55a868",
    )
    ax.axhline(1.00, color="#222222", ls="--", lw=1.1, label="LARGE12 gate (1.00)")
    ax.axhline(0.95, color="#990000", ls=":", lw=1.0, label="Per-lane floor (0.95)")
    ax.set_xticks(x, lanes, rotation=36, ha="right")
    ax.set_ylabel("Complete-query CPU speedup (N=128)")
    ax.set_ylim(0.90, 1.24)
    ax.set_title("B. LARGE12 N=128 Speedups (All 23 Lanes >= 1.022x; G4 0/8,832)")
    ax.legend(frameon=False, ncol=2, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Origin164 Entry Lifecycle: Bounded 32 MiB/Thread TtPool164 (G4/G5/G5d PASS, reuse164 = D3)",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(OUT / "fig164_2_timing_g5d.png", dpi=180)
    plt.close(fig)


def fig3_cls_impact():
    d = DATA["fig3_cls_impact"]
    lanes = list(d["per_lane"].keys())
    x = np.arange(len(lanes))
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.0), constrained_layout=True)
    w = 0.36

    # Panel A: Parity bias L1 (w8)
    ax = axes[0]
    ax.bar(
        x - w / 2,
        [d["per_lane"][l]["w8_bias_froz"] for l in lanes],
        w,
        label="frozen_teacher (w8)",
        color="#c44e52",
        alpha=0.88,
    )
    ax.bar(
        x + w / 2,
        [d["per_lane"][l]["w8_bias_evb"] for l in lanes],
        w,
        label="repaired_evb (w8)",
        color="#2b8cbe",
        alpha=0.92,
    )
    ax.set_xticks(x, lanes, rotation=38, ha="right")
    ax.set_ylabel("Held-out parity bias |v0| + |v1|")
    ax.set_ylim(0, 1.12)
    ax.set_title("A. Compact w8 Parity Bias (18.4x Cut)")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: N=32 search fan-out (w16)
    ax = axes[1]
    ax.bar(
        x - w / 2,
        [d["per_lane"][l]["w16_fo_froz"] for l in lanes],
        w,
        label="frozen_teacher (w16)",
        color="#dd8452",
        alpha=0.9,
    )
    ax.bar(
        x + w / 2,
        [d["per_lane"][l]["w16_fo_evb"] for l in lanes],
        w,
        label="repaired_evb (w16)",
        color="#4c72b0",
        alpha=0.92,
    )
    ax.set_xticks(x, lanes, rotation=38, ha="right")
    ax.set_ylabel("Held-out N=32 fan-out share (n* <= 1)")
    ax.set_ylim(0, 0.44)
    ax.set_title("B. Compact w16 Fan-Out (8.9x Cut)")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Equal-CPU terminal games (repaired_evb vs frozen_teacher)
    ax = axes[2]
    ax.bar(
        x - w / 2,
        [d["per_lane"][l]["w8_game"] for l in lanes],
        w,
        label=f"w8 (mean {d['w8_mean']:.3f})",
        color="#55a868",
    )
    ax.bar(
        x + w / 2,
        [d["per_lane"][l]["w16_game"] for l in lanes],
        w,
        label=f"w16 (mean {d['w16_mean']:.3f})",
        color="#4c72b0",
    )
    ax.axhline(0.55, color="#222222", ls="--", lw=1.0, label="P5a threshold (0.55)")
    ax.axhline(0.50, color="#777777", ls=":", lw=0.9)
    ax.set_xticks(x, lanes, rotation=38, ha="right")
    ax.set_ylabel("Score rate (repaired_evb vs frozen)")
    ax.set_ylim(0, 1.16)
    ax.set_title("C. Small-NN Terminal Games (P5a Held)")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Origin164 CLS Small-NN Training Impact (144 GPU Models, 404.54 GPU-s; P5a Held)",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(OUT / "fig164_3_cls_impact.png", dpi=180)
    plt.close(fig)


def fig4_games_hetero():
    d = DATA["fig4_games_hetero"]
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(16.0, 6.0),
        gridspec_kw={"width_ratios": [1.45, 1.0]},
        constrained_layout=True,
    )

    # Panel A: 23-lane V4_rep16 vs V2eb_rep16 per-lane scores (sorted by V4_rep16)
    ax = axes[0]
    items = sorted(d["per_lane"].items(), key=lambda kv: kv[1]["v4"])
    lanes = [k for k, _ in items]
    y = np.arange(len(lanes))
    h = 0.38
    v4s = [v["v4"] for _, v in items]
    ebs = [v["eb"] for _, v in items]
    c_v4 = ["#c44e52" if v["v4_fail"] else "#2b8cbe" for _, v in items]
    from matplotlib.patches import Patch

    ax.barh(y - h / 2, v4s, h, color=c_v4, alpha=0.92)
    ax.barh(y + h / 2, ebs, h, color="#55a868", alpha=0.85)
    ax.axvline(0.50, color="#222222", ls="--", lw=1.0)
    ax.axvline(0.40, color="#990000", ls=":", lw=1.0)
    for i, (l, v) in enumerate(items):
        if v["v4_fail"]:
            ax.text(
                max(v["v4"], v["eb"]) + 0.015,
                y[i] - h / 2,
                f"{v['v4']:.3f} [G6 FAIL]",
                va="center",
                fontsize=7.5,
                color="#990000",
                fontweight="bold",
            )
        elif v["v4"] >= 0.90:
            ax.text(
                v["v4"] + 0.012,
                y[i] - h / 2,
                f"{v['v4']:.3f}",
                va="center",
                fontsize=7.5,
                color="#1b4f72",
            )
    ax.set_yticks(y, lanes)
    ax.set_xlim(0.0, 1.15)
    ax.set_xlabel("Completed-game score rate (7,392 low-load equal-CPU games)")
    ax.set_title(
        "A. 23-Lane G6: V2eb_rep16 = D3 (0 Fails); V5_rep16 Fails Only go9_cn/go13_cn"
    )
    ax.legend(
        handles=[
            Patch(
                facecolor="#2b8cbe",
                alpha=0.92,
                label="V4/V5_rep16 vs V2_frozen (0.598; 21/23 pass)",
            ),
            Patch(
                facecolor="#c44e52",
                alpha=0.92,
                label="V4/V5_rep16 G6 fail (go9_cn, go13_cn)",
            ),
            Patch(
                facecolor="#55a868",
                alpha=0.85,
                label="V2eb_rep16 vs V2_rep16 (0.505; 0 fails, D3)",
            ),
        ],
        frameon=False,
        loc="lower right",
    )
    ax.grid(axis="x", alpha=0.25)

    # Panel B: Segregated 8-engine external matches (diagnostic_only=True)
    ax = axes[1]
    ext_items = list(d["external_matches"].values())
    lbls = [f"{r['engine']}\n({r['lane']})" for r in ext_items]
    xe = np.arange(len(lbls))
    we = 0.36
    v2e = [r["v2"] for r in ext_items]
    v4e = [r["v4"] for r in ext_items]
    ax.bar(
        xe - we / 2,
        v2e,
        we,
        label="V2_frozen (mean 0.231)",
        color="#8c8c8c",
        alpha=0.88,
    )
    ax.bar(
        xe + we / 2,
        v4e,
        we,
        label="V4_rep16 (mean 0.302, +0.071)",
        color="#2b8cbe",
        alpha=0.92,
    )
    for i, r in enumerate(ext_items):
        if abs(r["v4"] - r["v2"]) >= 0.05:
            ax.text(
                xe[i] + we / 2,
                r["v4"] + 0.02,
                f"{r['v4']:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
            )
    ax.axhline(0.50, color="#222222", ls="--", lw=1.0)
    ax.set_xticks(xe, lbls, rotation=32, ha="right")
    ax.set_ylabel("Match score vs external engine")
    ax.set_ylim(0, 1.05)
    ax.set_title("B. Segregated 8-Engine Matches (diagnostic_only; NN7 1-11 -> 7-5)")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Origin164 Equal-CPU Games & Segregated 8-Engine External Matches (reuse164 & V2eb_rep16 = D3)",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(OUT / "fig164_4_games_hetero.png", dpi=180)
    plt.close(fig)


def fig5_judgments():
    d = DATA["fig5_judgments"]
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(15.5, 5.2),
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
    ax.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0, vmax=3)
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

    # Panel B: 8-line R09 convergence Origin163 -> Origin164 (+ P2 outside)
    ax = axes[1]
    line_names = [
        "cost",
        "budget",
        "students",
        "entry",
        "selection",
        "decision_rule",
        "flat_prior",
        "deployment",
    ]
    y = np.arange(len(line_names))
    prev_v = [c_map[d["convergence_lines"][k]["previous"]] for k in line_names]
    curr_v = [c_map[d["convergence_lines"][k]["verdict"]] for k in line_names]
    ax.scatter(prev_v, y - 0.14, s=70, color="#8c8c8c", label="Origin163", zorder=3)
    ax.scatter(
        curr_v, y + 0.14, s=85, color="#2b8cbe", marker="D", label="Origin164", zorder=4
    )
    for i in range(len(line_names)):
        if curr_v[i] != prev_v[i]:
            ax.annotate(
                "",
                xy=(curr_v[i], y[i] + 0.12),
                xytext=(prev_v[i], y[i] - 0.12),
                arrowprops=dict(arrowstyle="->", color="#55a868", lw=1.7),
            )
    ax.set_yticks(y, line_names)
    ax.set_xticks([0, 1, 2, 3], ["exploring", "narrowing", "converging", "converged"])
    ax.set_xlim(-0.35, 3.35)
    ax.set_title("B. R09 Convergence (11/14 Held; Exploring 3 -> 2; P2 Outside)")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="x", alpha=0.3)

    fig.suptitle(
        "Origin164 Governance: Stage Judgments, 14-Prediction Audit & Mechanical R09 Convergence",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(OUT / "fig164_5_judgments.png", dpi=180)
    plt.close(fig)


def main():
    fig1_repair()
    fig2_timing_g5d()
    fig3_cls_impact()
    fig4_games_hetero()
    fig5_judgments()
    for p in sorted(OUT.glob("fig164_*.png")):
        print("FIGURE164", p.name, p.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
