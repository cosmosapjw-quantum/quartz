#!/usr/bin/env python3
"""Render the five Origin165 publication figures from FIGDATA165.json on local workstation cosmosapjw."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

D = Path(__file__).resolve().parent
DATA = json.loads((D / "FIGDATA165.json").read_text())
OUT = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else (
        D.parents[3] / "quartz_origin165_abinitio_komi_v5eb_run_20261208" / "figures165"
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
        "legend.fontsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
    }
)


def fig1_chinese_go():
    d = DATA["fig1_chinese_go"]
    lanes = ["go9_cn", "go13_cn"]
    x = np.arange(len(lanes))
    w = 0.25
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.9), constrained_layout=True)

    # Panel A: Held-out test midgame pass top-1 & GNU Go midgame pass
    ax = axes[0]
    ax.bar(
        x - w,
        [d[l]["frozen_midpass"] for l in lanes],
        w,
        label="Frozen (test midpass)",
        color="#c44e52",
        alpha=0.88,
    )
    ax.bar(
        x,
        [d[l]["rep164_midpass"] for l in lanes],
        w,
        label="Origin164 (test midpass)",
        color="#dd8452",
        alpha=0.90,
    )
    ax.bar(
        x + w,
        [d[l]["rep165_midpass"] for l in lanes],
        w,
        label="Origin165 D4+STN (test)",
        color="#2b8cbe",
        alpha=0.95,
    )
    ax.axhline(0.05, color="#222222", ls="--", lw=1.0, label="P3 limit (0.05)")
    for i, l in enumerate(lanes):
        ax.text(
            x[i] + w,
            d[l]["rep165_midpass"] + 0.008,
            f"{d[l]['rep165_midpass']:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
        )
    ax.set_xticks(x, lanes)
    ax.set_ylabel("Midgame top-1 pass rate (test 0..255)")
    ax.set_ylim(0, 0.26)
    ax.set_title("A. Midgame Pass Collapse Eliminated (P3 Held)")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Parity value equilibrium vs 512-visit regen
    ax = axes[1]
    labels = ["go9_cn B", "go9_cn W", "go13_cn B", "go13_cn W"]
    xb = np.arange(4)
    fz_v = [
        d["go9_cn"]["frozen_v"][0],
        d["go9_cn"]["frozen_v"][1],
        d["go13_cn"]["frozen_v"][0],
        d["go13_cn"]["frozen_v"][1],
    ]
    r165_v = [
        d["go9_cn"]["rep165_v"][0],
        d["go9_cn"]["rep165_v"][1],
        d["go13_cn"]["rep165_v"][0],
        d["go13_cn"]["rep165_v"][1],
    ]
    reg_v = [
        d["go9_cn"]["regen512_v"][0],
        d["go9_cn"]["regen512_v"][1],
        d["go13_cn"]["regen512_v"][0],
        d["go13_cn"]["regen512_v"][1],
    ]
    ax.bar(xb - w, fz_v, w, label="Frozen w32", color="#c44e52", alpha=0.85)
    ax.bar(xb, r165_v, w, label="Origin165 D4-komi", color="#2b8cbe", alpha=0.94)
    ax.bar(xb + w, reg_v, w, label="512-visit Regen Eq.", color="#55a868", alpha=0.88)
    ax.axhline(0.0, color="#333333", lw=0.9)
    ax.set_xticks(xb, labels)
    ax.set_ylabel("Mean raw value E[v] by side to move")
    ax.set_ylim(-0.95, 0.72)
    ax.set_title("B. Komi-Offset Parity Equilibrium (max err 0.049)")
    ax.legend(frameon=False, loc="lower left")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Equal-CPU game score & GNU Go midgame pass reduction
    ax = axes[2]
    w2 = 0.34
    ax.bar(
        x - w2 / 2,
        [d[l]["game_score_164"] for l in lanes],
        w2,
        label="Origin164 score (V5)",
        color="#dd8452",
        alpha=0.9,
    )
    ax.bar(
        x + w2 / 2,
        [d[l]["game_score_165"] for l in lanes],
        w2,
        label="Origin165 score (V5_eb)",
        color=["#55a868", "#c44e52"],
        alpha=0.92,
    )
    ax.axhline(0.50, color="#222222", ls="--", lw=1.0, label="Parity (0.50)")
    ax.axhline(0.40, color="#990000", ls=":", lw=1.0, label="G6 floor (0.40)")
    for i, l in enumerate(lanes):
        s164 = d[l]["game_score_164"]
        s165 = d[l]["game_score_165"]
        ax.text(
            x[i] - w2 / 2,
            s164 - 0.025,
            f"{s164:.3f}",
            ha="center",
            va="top",
            fontsize=8.4,
            color="white",
            fontweight="bold",
        )
        if s165 >= 0.50:
            ax.text(
                x[i] + w2 / 2,
                s165 + 0.02,
                f"{s165:.3f}\n(GG midp\n{d[l]['gnugo_midpass_164']:.3f}->{d[l]['gnugo_midpass_165']:.3f})",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
            )
        else:
            ax.text(
                x[i] + w2 / 2,
                s165 - 0.025,
                f"{s165:.3f}\n(GG midp\n{d[l]['gnugo_midpass_164']:.3f}->{d[l]['gnugo_midpass_165']:.3f})",
                ha="center",
                va="top",
                fontsize=7.6,
                color="white",
                fontweight="bold",
            )
    ax.set_xticks(x, lanes)
    ax.set_ylabel("Low-load equal-CPU score vs V2_frozen32")
    ax.set_ylim(0, 0.85)
    ax.set_title("C. go9_cn Cured (0.549); go13_cn Remaining Blocker")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Origin165 Chinese-Rules Go D4-Komi + STN Pass-Barrier Repair (P3 Held; go9_cn Cured +0.183)",
        fontsize=11.8,
        fontweight="bold",
    )
    fig.savefig(OUT / "fig165_1_chinese_go_d4_repair.png", dpi=180)
    plt.close(fig)


def fig2_abinitio_convergence():
    d = DATA["fig2_abinitio_convergence"]
    gens = [0, 1, 2, 3]
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9), constrained_layout=True)

    # Panel A: 6-family macro N=32 regret trajectory Gen 0 -> Gen 3
    ax = axes[0]
    w8_r = [d["trajectories"]["w8"][f"gen{g}"]["reg_N32"] for g in gens]
    w16_r = [d["trajectories"]["w16"][f"gen{g}"]["reg_N32"] for g in gens]
    fz_r = d["frozen_w32_macro"]["reg_N32"]
    ax.plot(
        gens,
        w8_r,
        "o-",
        color="#dd8452",
        lw=2.0,
        ms=6,
        label=f"AbInitio w8 (G3-G0={d['macro_diffs']['w8_N32_g3_minus_g0']['value']:+.4f})",
    )
    ax.plot(
        gens,
        w16_r,
        "s-",
        color="#2b8cbe",
        lw=2.2,
        ms=6,
        label=f"AbInitio w16 (G3-G0={d['macro_diffs']['w16_N32_g3_minus_g0']['value']:+.4f})",
    )
    ax.axhline(
        fz_r, color="#333333", ls="--", lw=1.2, label=f"Frozen w32 ref ({fz_r:.4f})"
    )
    ax.set_xticks(gens, [f"Gen {g}" for g in gens])
    ax.set_ylabel("6-family macro N=32 typed regret (test)")
    ax.set_ylim(0.078, 0.112)
    ax.set_title("A. Zero-Teacher Regret Drop (P7 Held; w16 91% to w32)")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(alpha=0.25)

    # Panel B: 6-family macro N=32 fan-out collapse Gen 0 -> Gen 3
    ax = axes[1]
    w8_f = [d["trajectories"]["w8"][f"gen{g}"]["fanout_N32"] for g in gens]
    w16_f = [d["trajectories"]["w16"][f"gen{g}"]["fanout_N32"] for g in gens]
    ax.plot(
        gens,
        w8_f,
        "o-",
        color="#dd8452",
        lw=2.0,
        ms=6,
        label=f"AbInitio w8 ({d['fanout_reduction']['w8']['reduction_factor']:.2f}x cut)",
    )
    ax.plot(
        gens,
        w16_f,
        "s-",
        color="#2b8cbe",
        lw=2.2,
        ms=6,
        label=f"AbInitio w16 ({d['fanout_reduction']['w16']['reduction_factor']:.2f}x cut)",
    )
    ax.set_xticks(gens, [f"Gen {g}" for g in gens])
    ax.set_ylabel("6-family macro N=32 fan-out share (n* <= 1)")
    ax.set_ylim(0.0, 0.36)
    ax.set_title("B. Root Fan-Out Collapse Without Any Teacher")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(alpha=0.25)

    # Panel C: Segregated external exact/strong oracle probe (diagnostic_only=True)
    ax = axes[2]
    o = d["external_oracles"]
    names = [
        "OpenSpiel\n(TTT exact)",
        "Pons\n(C4 exact)",
        "MoHex\n(Hex5)",
        "NN7_X1\n(Gomoku7)",
    ]
    v2_o = [
        o["tictactoe"]["V2_frozen"],
        o["connect4"]["V2_frozen"],
        o["hex5"]["V2_frozen"],
        o["gomoku7"]["V2_frozen"],
    ]
    ab8_o = [
        o["tictactoe"]["AbInitio_w8_G3"],
        o["connect4"]["AbInitio_w8_G3"],
        o["hex5"]["AbInitio_w8_G3"],
        o["gomoku7"]["AbInitio_w8_G3"],
    ]
    ab16_o = [
        o["tictactoe"]["AbInitio_w16_G3"],
        o["connect4"]["AbInitio_w16_G3"],
        o["hex5"]["AbInitio_w16_G3"],
        o["gomoku7"]["AbInitio_w16_G3"],
    ]
    xo = np.arange(len(names))
    bw = 0.25
    ax.bar(xo - bw, v2_o, bw, label="V2_frozen (w32)", color="#999999")
    ax.bar(xo, ab8_o, bw, label="AbInitio w8 G3 (I9=0)", color="#dd8452")
    ax.bar(xo + bw, ab16_o, bw, label="AbInitio w16 G3 (I9=0)", color="#2b8cbe")
    for i in range(len(names)):
        ax.text(
            xo[i] + bw,
            ab16_o[i] + 0.02,
            f"{ab16_o[i]:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.8,
        )
    ax.set_xticks(xo, names)
    ax.set_ylabel("External oracle agreement / policy mass")
    ax.set_ylim(0, 1.15)
    ax.set_title("C. Segregated External Oracles (diagnostic_only)")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Origin165 100% Teacher-Free (I9=0) Ab-Initio Small-NN Convergence (64 Checkpoints, 654.1 GPU-s)",
        fontsize=11.8,
        fontweight="bold",
    )
    fig.savefig(OUT / "fig165_2_abinitio_selfplay_convergence.png", dpi=180)
    plt.close(fig)


def fig3_v5eb_roofline():
    d = DATA["fig3_v5eb_roofline"]
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.9), constrained_layout=True)

    # Panel A: G5d 4,600-query multi-TypeId server lifecycle trajectory
    ax = axes[0]
    traj = d["server_trajectory"]
    qs = [r["queries"] for r in traj]
    ax.plot(
        qs,
        [r["vm_rss_mib"] for r in traj],
        "o-",
        color="#4c72b0",
        lw=1.8,
        ms=4,
        label="Process VmRSS (MiB)",
    )
    ax.plot(
        qs,
        [r["pool_live_mib"] for r in traj],
        "s-",
        color="#2b8cbe",
        lw=1.8,
        ms=4,
        label="TtPool164 live (MiB)",
    )
    ax.axhline(32.0, color="#c44e52", ls="--", lw=1.1, label="Cap (32.0 MiB)")
    ax.set_xlabel("Interleaved 23-lane queries (6 TypeIds)")
    ax.set_ylabel("Memory (MiB)")
    ax.set_ylim(0, 82)
    ax.set_title("A. G5d 4,600-Query V5_eb Server Audit (P5 Held)")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(alpha=0.25)
    ax.text(
        0.03,
        0.96,
        f"max_pool = {d['max_pool_mib']:.3f} MiB <= 32.0\n"
        f"RSS drift = +{d['rss_drift_mib']:.2f} MiB <= 16.0\n"
        f"rb0 pool = {d['rb0_pool_bytes']} B",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.3", fc="#f4f7fb", ec="#b0c4de"),
    )

    # Panel B: LARGE12 N=128 speedups
    ax = axes[1]
    l12 = d["large12_N128"]
    lanes = [r["lane"] for r in l12]
    x = np.arange(len(lanes))
    w = 0.36
    ax.bar(
        x - w / 2, [r["reuse"] for r in l12], w, label="reuse165 (D3)", color="#2b8cbe"
    )
    ax.bar(
        x + w / 2,
        [r["v5eb"] for r in l12],
        w,
        label="V5_eb vs b164_V2",
        color="#55a868",
    )
    ax.axhline(1.00, color="#222222", ls="--", lw=1.0, label="1.00x floor")
    ax.set_xticks(x, lanes, rotation=42, ha="right", fontsize=7.6)
    ax.set_ylabel("Complete-CPU speedup (N=128)")
    ax.set_ylim(0.92, 1.24)
    ax.set_title(f"B. LARGE12 N=128 (V5_eb {d['v5eb_N32']:.2f}x/{d['v5eb_N128']:.2f}x)")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: P8 Amdahl-Roofline equal-CPU width velocity
    ax = axes[2]
    sp = d["abinitio_speed"]
    ab_lanes = [
        "gomoku15_omok",
        "gomoku7",
        "tictactoe",
        "gravity_connect4",
        "chess",
        "go9_jp",
        "go9_cn",
        "hex5",
    ]
    xa = np.arange(len(ab_lanes))
    ax.bar(
        xa - w / 2,
        [sp[l]["iter_ratio_w8_vs_w32"] for l in ab_lanes],
        w,
        label=f"w8/w32 (macro {d['abinitio_speed_summary']['macro_w8']:.2f}x)",
        color="#dd8452",
    )
    ax.bar(
        xa + w / 2,
        [sp[l]["iter_ratio_w16_vs_w32"] for l in ab_lanes],
        w,
        label=f"w16/w32 (macro {d['abinitio_speed_summary']['macro_w16']:.2f}x)",
        color="#4c72b0",
    )
    ax.axhline(1.00, color="#222222", ls="--", lw=1.0)
    ax.set_xticks(xa, ab_lanes, rotation=38, ha="right", fontsize=7.8)
    ax.set_ylabel("Equal-CPU MCTS iteration ratio vs w32")
    ax.set_ylim(0.80, 2.20)
    ax.set_title("C. Amdahl-Roofline Width Velocity (P8 Held)")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Origin165 Runtime Efficiency: QUARTZ165_V5_EB (G4=0/8,832, G5/G5d PASS) & Compact Width Velocity",
        fontsize=11.8,
        fontweight="bold",
    )
    fig.savefig(OUT / "fig165_3_v5eb_speed_and_roofline.png", dpi=180)
    plt.close(fig)


def fig4_games23_abinitio():
    d = DATA["fig4_games23_abinitio"]
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(16.2, 5.4),
        gridspec_kw={"width_ratios": [1.45, 1.0]},
        constrained_layout=True,
    )

    # Panel A: All 23 lanes V5eb_rep16_165 vs V2_frozen32
    ax = axes[0]
    lanes = sorted(d["per_lane_23"].keys())
    x = np.arange(len(lanes))
    v5 = [d["per_lane_23"][l]["v5eb"] for l in lanes]
    cols = ["#c44e52" if d["per_lane_23"][l]["v5eb_fail"] else "#2b8cbe" for l in lanes]
    ax.bar(
        x,
        v5,
        0.65,
        color=cols,
        alpha=0.92,
        label=f"V5eb_rep16_165 vs V2_frozen32 (macro {d['macro_v5eb_23']:.3f})",
    )
    ax.plot(
        x,
        [d["per_lane_23"][l]["v2eb"] for l in lanes],
        "o--",
        color="#333333",
        ms=3.8,
        lw=1.1,
        label=f"V2eb_rep16_165 vs V2_rep16_165 (0/23 fails, macro {d['macro_v2eb_23']:.3f})",
    )
    ax.axhline(0.50, color="#222222", ls="--", lw=0.9)
    ax.axhline(0.40, color="#990000", ls=":", lw=0.9, label="G6 lane floor (0.40)")
    ax.set_xticks(x, lanes, rotation=52, ha="right", fontsize=7.6)
    ax.set_ylabel("Low-load equal-CPU score rate (max entry 0.442)")
    ax.set_ylim(0.0, 1.12)
    ax.set_title(
        "A. All 23 Lanes: 21/23 Pass (go9_cn 0.549 Cured; go13_cn/go13_jp Fail)"
    )
    ax.legend(frameon=False, loc="upper left", fontsize=8.0)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: 100% Teacher-Free Ab-Initio terminal games vs Gen 0 and vs width-32 frozen32
    ax = axes[1]
    ab_l = [
        "gomoku7",
        "gomoku15_omok",
        "gravity_connect4",
        "hex5",
        "tictactoe",
        "chess",
        "go9_jp",
        "go9_cn",
    ]
    xa = np.arange(len(ab_l))
    w = 0.25
    ax.bar(
        xa - w,
        [d["abinitio_matches"][l]["w8_vs_w32"] for l in ab_l],
        w,
        label=f"AbInitio w8 vs w32 ({d['abinitio_macros']['w8_w32']:.3f})",
        color="#dd8452",
    )
    ax.bar(
        xa,
        [d["abinitio_matches"][l]["w16_vs_w32"] for l in ab_l],
        w,
        label=f"AbInitio w16 vs w32 ({d['abinitio_macros']['w16_w32']:.3f})",
        color="#2b8cbe",
    )
    ax.bar(
        xa + w,
        [d["abinitio_matches"][l]["w16_vs_g0"] for l in ab_l],
        w,
        label=f"AbInitio w16 vs Gen0 ({d['abinitio_macros']['w16_g0']:.3f})",
        color="#55a868",
    )
    ax.axhline(0.50, color="#222222", ls="--", lw=1.0)
    ax.set_xticks(xa, ab_l, rotation=38, ha="right", fontsize=8.0)
    ax.set_ylabel("Low-load equal-CPU score rate (48 games/lane)")
    ax.set_ylim(0.0, 1.15)
    ax.set_title("B. Zero-Teacher Ab-Initio Beats w32 on 6/8 Lanes (P9 Held)")
    ax.legend(frameon=False, loc="upper right", fontsize=7.9)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Origin165 Low-Load Equal-CPU Games (6,048 Games, All 23 Lanes < 0.50 Entry Ratio)",
        fontsize=11.8,
        fontweight="bold",
    )
    fig.savefig(OUT / "fig165_4_games23_and_abinitio_matches.png", dpi=180)
    plt.close(fig)


def fig5_hetero8_convergence():
    d = DATA["fig5_hetero8_convergence"]
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(16.0, 5.2),
        gridspec_kw={"width_ratios": [1.25, 1.0]},
        constrained_layout=True,
    )

    # Panel A: Segregated 8-engine external matches (diagnostic_only=True)
    ax = axes[0]
    m = d["external_matches"]
    keys = [
        "mohex__hex5",
        "open_spiel__tictactoe",
        "nn7__gomoku7",
        "gnugo__go9_cn",
        "gnugo__go9_jp",
        "pons__gravity_connect4",
        "rapfi_search__gomoku15_omok",
        "stockfish__chess",
    ]
    labels = [f"{m[k]['engine']}\n({m[k]['lane']})" for k in keys]
    x = np.arange(len(keys))
    w = 0.26
    ax.bar(
        x - w,
        [m[k]["v2"] for k in keys],
        w,
        label=f"V2_frozen w32 (mean {d['external_agg']['mean_V2_frozen']:.3f})",
        color="#999999",
    )
    ax.bar(
        x,
        [m[k]["v5eb"] for k in keys],
        w,
        label=f"V5eb_rep165 w32 (mean {d['external_agg']['mean_V5eb_rep165']:.3f})",
        color="#55a868",
    )
    ax.bar(
        x + w,
        [m[k]["ab16"] or 0.0 for k in keys],
        w,
        label=f"AbInitio w16 G3 (mean {d['external_agg']['abinitio_w16_mean_score']:.3f})",
        color="#2b8cbe",
    )
    ax.set_xticks(x, labels, rotation=28, ha="right", fontsize=7.8)
    ax.set_ylabel("Matched-opening terminal score (diagnostic_only)")
    ax.set_ylim(0, 1.05)
    ax.set_title("A. Segregated 8-Engine Matches: Teacher-Free w16 Reaches 0.344")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: R09 Convergence & 15-Prediction Audit summary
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
        "abinitio_small_nn",
    ]
    lv_map = {"exploring": 1, "narrowing": 2, "converging": 3, "converged": 4}
    col_map = {
        "exploring": "#dd8452",
        "narrowing": "#4c72b0",
        "converging": "#2b8cbe",
        "converged": "#55a868",
    }
    y = np.arange(len(line_names))
    vals = [lv_map[d["convergence_lines"][k]["verdict"]] for k in line_names]
    cols = [col_map[d["convergence_lines"][k]["verdict"]] for k in line_names]
    ax.barh(y, vals, color=cols, alpha=0.92, height=0.62)
    for i, k in enumerate(line_names):
        ax.text(
            vals[i] + 0.08,
            y[i],
            d["convergence_lines"][k]["verdict"],
            va="center",
            ha="left",
            fontsize=8.4,
            fontweight="bold",
        )
    ax.set_yticks(y, line_names)
    ax.set_xticks([1, 2, 3, 4], ["exploring", "narrowing", "converging", "converged"])
    ax.set_xlim(0, 5.1)
    pc = d["predictions_counts"]
    ax.set_title(f"B. R09 Convergence (11/{pc['total']} Preds Held; 1,251 Contexts)")
    ax.grid(axis="x", alpha=0.25)

    fig.suptitle(
        "Origin165 Segregated External Validation, R09 Convergence, and MathHarness165 (P2 Separate)",
        fontsize=11.8,
        fontweight="bold",
    )
    fig.savefig(OUT / "fig165_5_hetero8_and_mathharness1251.png", dpi=180)
    plt.close(fig)


def main():
    fig1_chinese_go()
    fig2_abinitio_convergence()
    fig3_v5eb_roofline()
    fig4_games23_abinitio()
    fig5_hetero8_convergence()
    print(
        "FIGURES165_DONE", sorted(p.name for p in OUT.glob("fig165_*.png")), flush=True
    )


if __name__ == "__main__":
    main()
