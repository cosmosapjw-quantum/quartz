#!/usr/bin/env python3
"""Render 5 publication-grade PNG figures for Quartz Origin166 into $RUN/figures166/."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common166 as C

FIG_DIR = C.RUN / "figures166"
FIG_DIR.mkdir(parents=True, exist_ok=True)
FD = C.read(C.D / "FIGDATA166.json")

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 180,
    }
)


def fig1():
    d = FD["fig1_exp_a_b"]
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.8), constrained_layout=True)

    # Panel A: Exp A negative-G false-positive rate on active lanes
    lanes = ["chess", "othello6", "tictactoe", "gravity_connect4", "gomoku7", "hex5"]
    labels = ["Chess", "Othello6", "TTT", "Connect4", "Gomoku7", "Hex5"]
    neg_pct = [100.0 * d["exp_a_lanes"][l]["neg_fp"] for l in lanes]
    std_g = [d["exp_a_lanes"][l]["std_g"] for l in lanes]
    x = np.arange(len(lanes))
    bars = axs[0].bar(x, neg_pct, color="#c0392b", alpha=0.85, width=0.6)
    axs[0].axhline(5.0, color="#2c3e50", ls="--", lw=1.2, label="P3 threshold (5.0%)")
    axs[0].axhline(6.36, color="#e67e22", ls=":", lw=1.5, label="Pooled rate (6.36%)")
    for b, v, s in zip(bars, neg_pct, std_g):
        axs[0].text(
            b.get_x() + b.get_width() / 2,
            v + 0.7,
            f"{v:.1f}%\n(s={s:.2f})",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    axs[0].set_xticks(x)
    axs[0].set_xticklabels(labels, rotation=20, ha="right")
    axs[0].set_ylabel("P(G < 0 | Surrogate > 0.01) [%]")
    axs[0].set_ylim(0, 31)
    axs[0].set_title("Exp A: Surrogate-vs-Terminal Gap (P3 Held)")
    axs[0].legend(loc="upper right", frameon=False)

    # Panel B: Exp B CPU Observer Pinball & Latency (us/tick)
    obs = ["stat", "mlp", "lstm", "lstm_res", "ctm", "plastic_ctm", "cmm_koopman"]
    olabs = ["Stat", "MLP", "LSTM", "LSTM+Res", "CTM", "Plastic-CTM", "CMM-Koop"]
    pb = [d["exp_b_joint"][k]["pinball"] for k in obs]
    us = [d["exp_b_joint"][k]["us_per_tick"] for k in obs]
    y = np.arange(len(obs))
    colors = [
        "#7f8c8d",
        "#3498db",
        "#2980b9",
        "#1abc9c",
        "#9b59b6",
        "#27ae60",
        "#e67e22",
    ]
    b2 = axs[1].barh(y, pb, color=colors, alpha=0.88, height=0.62)
    for bar, p_v, u_v in zip(b2, pb, us):
        axs[1].text(
            p_v + 0.0004,
            bar.get_y() + bar.get_height() / 2,
            f"{p_v:.4f} ({u_v:.2f} us)",
            va="center",
            fontsize=8.3,
        )
    axs[1].set_yticks(y)
    axs[1].set_yticklabels(olabs)
    axs[1].invert_yaxis()
    axs[1].set_xlim(0.020, 0.0365)
    axs[1].set_xlabel("Held-Out 3-Quantile Pinball Loss (lower better)")
    axs[1].set_title("Exp B: Pinball Calibration & AVX2 Rust Latency")

    # Panel C: 7-Fold LOFGO Zero-Shot Composite Score & Plastic-CTM Partial Info
    lobs = ["stat", "cmm_koopman", "plastic_ctm", "lstm_res", "mlp"]
    llabs = [
        "Stat\n(analytic)",
        "CMM-\nKoopman",
        "Plastic-\nCTM*",
        "LSTM+\nRidge",
        "MLP",
    ]
    lcomp = [d["exp_b_lofgo"][k]["comp"] for k in lobs]
    lx = np.arange(len(lobs))
    lcols = ["#95a5a6", "#e67e22", "#27ae60", "#1abc9c", "#3498db"]
    b3 = axs[2].bar(lx, lcomp, color=lcols, alpha=0.88, width=0.58)
    axs[2].axhline(0.0, color="#2c3e50", lw=1.0)
    for bar, v in zip(b3, lcomp):
        va = "bottom" if v >= 0 else "top"
        off = 0.15 if v >= 0 else -0.15
        axs[2].text(
            bar.get_x() + bar.get_width() / 2,
            v + off,
            f"{v:+.2f}",
            ha="center",
            va=va,
            fontsize=8.5,
            fontweight="bold",
        )
    axs[2].set_xticks(lx)
    axs[2].set_xticklabels(llabs)
    axs[2].set_ylim(-2.6, 5.4)
    axs[2].set_ylabel("7-Fold LOFGO Composite Score (lower better)")
    axs[2].set_title("Exp B: 7-Family Zero-Shot LOFGO (P4 & P5 Held)")
    axs[2].text(
        0.32,
        0.95,
        "*Plastic-CTM partial beyond LSTM:\n diff = -0.00150, u95 = -8.6e-5 < 0\n Rust parity = 9.54e-7 (< 1e-5)",
        transform=axs[2].transAxes,
        va="top",
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", fc="#ecf9f1", ec="#27ae60"),
    )

    fig.suptitle(
        "Origin166 Exp A & B: Teacher-Free Counterfactual VOC Gap & Sub-2us CPU Search Observers",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(FIG_DIR / "fig166_1_counterfactual_and_observers.png", dpi=180)
    plt.close(fig)


def fig2():
    d = FD["fig2_exp_c"]
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.8), constrained_layout=True)

    # Panel A: Shared-7 Top-1 Acc vs Val MSE scatter / grouped bars
    variants = [
        "resnet_se",
        "token_transformer",
        "qcn_only",
        "qcn_rt_global",
        "qcn_rt_direct",
        "qcn_rt_direct_se_ch",
        "qcn_rt_direct_se_grp",
        "qcn_rt_direct_se_loc",
        "qcn_rt_adaptive_k",
    ]
    vlabs = [
        "ResNet-SE",
        "Token-Trans",
        "QCN-Only",
        "QCN-Global",
        "QCN-Direct",
        "SE-Channel",
        "SE-Group",
        "SE-LocalMod",
        "Adaptive-K",
    ]
    top1 = [100.0 * d["shared7"][v]["top1"] for v in variants]
    vmse = [d["shared7"][v]["val_mse"] for v in variants]
    y = np.arange(len(variants))
    cols = [
        "#34495e",
        "#7f8c8d",
        "#27ae60",
        "#95a5a6",
        "#3498db",
        "#e74c3c",
        "#c0392b",
        "#16a085",
        "#8e44ad",
    ]
    b1 = axs[0].barh(y, top1, color=cols, alpha=0.88, height=0.65)
    for bar, t, m in zip(b1, top1, vmse):
        axs[0].text(
            t + 0.8,
            bar.get_y() + bar.get_height() / 2,
            f"{t:.1f}% (MSE={m:.3f})",
            va="center",
            fontsize=8,
        )
    axs[0].set_yticks(y)
    axs[0].set_yticklabels(vlabs)
    axs[0].invert_yaxis()
    axs[0].set_xlim(0, 66)
    axs[0].set_xlabel("Shared-7 Held-Out Top-1 Accuracy [%]")
    axs[0].set_title("Exp C: 9-Variant Shared-7 Accuracy & Val MSE")

    # Panel B: Effective Rank & N=225 Latency (SE collapse vs local_mod rescue + dense stem roofline)
    sub_v = [
        "resnet_se",
        "token_transformer",
        "qcn_only",
        "qcn_rt_direct",
        "qcn_rt_direct_se_ch",
        "qcn_rt_direct_se_grp",
        "qcn_rt_direct_se_loc",
    ]
    sub_l = [
        "ResNet\nSE",
        "Token\nTrans",
        "QCN\nOnly",
        "QCN\nDirect",
        "SE\nChan",
        "SE\nGroup",
        "SE\nLocMod",
    ]
    ranks = [d["shared7"][v]["rank"] for v in sub_v]
    lats = [d["shared7"][v]["n225_ms"] for v in sub_v]
    x = np.arange(len(sub_v))
    b2 = axs[1].bar(
        x,
        ranks,
        color=[
            "#34495e",
            "#7f8c8d",
            "#27ae60",
            "#3498db",
            "#e74c3c",
            "#c0392b",
            "#16a085",
        ],
        width=0.58,
        alpha=0.88,
    )
    for bar, r, lt in zip(b2, ranks, lats):
        axs[1].text(
            bar.get_x() + bar.get_width() / 2,
            r + 0.25,
            f"{r:.2f}\n({lt:.2f}ms)",
            ha="center",
            va="bottom",
            fontsize=7.8,
        )
    axs[1].set_xticks(x)
    axs[1].set_xticklabels(sub_l, fontsize=8.3)
    axs[1].set_ylim(0, 12.2)
    axs[1].set_ylabel("Effective Capsule / Feature Rank")
    axs[1].set_title("Rank Collapse vs local_mod Rescue & N=225 ms")

    # Panel C: K in {4, 8, 16, 32} Forced-Move Error (Global vs Direct Readout)
    ks = [4, 8, 16, 32]
    g_fe = [100.0 * d["k_sweep"][f"K{k}"]["global_forced"] for k in ks]
    d_fe = [100.0 * d["k_sweep"][f"K{k}"]["direct_forced"] for k in ks]
    kx = np.arange(len(ks))
    w = 0.34
    axs[2].bar(kx - w / 2, g_fe, width=w, color="#95a5a6", label="QCN-RT Global Only")
    axs[2].bar(
        kx + w / 2, d_fe, width=w, color="#2980b9", label="QCN-RT Direct Readout"
    )
    for i, (gv, dv) in enumerate(zip(g_fe, d_fe)):
        axs[2].text(
            kx[i] - w / 2, gv + 0.8, f"{gv:.1f}%", ha="center", va="bottom", fontsize=8
        )
        axs[2].text(
            kx[i] + w / 2, dv + 0.8, f"{dv:.1f}%", ha="center", va="bottom", fontsize=8
        )
    axs[2].annotate(
        "-20.5% cut\nat K=4",
        xy=(0 + w / 2, d_fe[0]),
        xytext=(0.18, 40.5),
        arrowprops=dict(arrowstyle="->", color="#27ae60", lw=1.4),
        fontsize=8.3,
        fontweight="bold",
        color="#27ae60",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#27ae60", alpha=0.92),
    )
    axs[2].set_xticks(kx)
    axs[2].set_xticklabels([f"K={k}" for k in ks])
    axs[2].set_ylim(35, 78)
    axs[2].set_ylabel("Forced-Move Top-1 Error [%] (lower better)")
    axs[2].set_title("Capsule Rank Sweep (P6 Held; P7/P8 Refuted)")
    axs[2].legend(loc="upper center", ncol=2, frameon=False, fontsize=8.2)

    fig.suptitle(
        "Origin166 Exp C: GPU QCN-RT 9-Variant Suite (Exact Equivariance <= 7.45e-8, P7/P8 Diagnosis)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(FIG_DIR / "fig166_2_gpu_qcn_rt_suite.png", dpi=180)
    plt.close(fig)


def fig3():
    d = FD["fig3_exp_d_e"]
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.8), constrained_layout=True)

    # Panel A: Exp D Controller Matchups (7-family macro + min_fam)
    mkeys = [
        "event_driven_vs_nonmyopic",
        "transfer_vs_hard_reset",
        "nonmyopic_vs_fixed_v5eb",
        "nonmyopic_vs_uncertainty",
        "nonmyopic_vs_rel_gap",
        "nonmyopic_vs_myopic_voc",
    ]
    mlabs = [
        "EventDriven vs\nNonMyopic",
        "Root Transfer vs\nHard Reset",
        "NonMyopic vs\nFixed-V5eb",
        "NonMyopic vs\nUncertainty",
        "NonMyopic vs\nRelGap",
        "NonMyopic vs\nMyopic-VOC",
    ]
    vals = [d["exp_d"][k]["macro"] for k in mkeys]
    mins = [d["exp_d"][k]["min_fam"] for k in mkeys]
    y = np.arange(len(mkeys))
    cols = [
        "#27ae60" if v >= 0.54 else ("#3498db" if v >= 0.50 else "#c0392b")
        for v in vals
    ]
    b1 = axs[0].barh(y, vals, color=cols, alpha=0.88, height=0.62)
    axs[0].axvline(0.50, color="#2c3e50", ls="--", lw=1.1)
    for bar, v, mf in zip(b1, vals, mins):
        axs[0].text(
            v + 0.008,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.3f} (min={mf:.2f})",
            va="center",
            fontsize=8.2,
        )
    axs[0].set_yticks(y)
    axs[0].set_yticklabels(mlabs, fontsize=8.5)
    axs[0].invert_yaxis()
    axs[0].set_xlim(0.30, 0.80)
    axs[0].set_xlabel("7-Family Macro Match Score (A vs B)")
    axs[0].set_title("Exp D: Controllers (EventDriven 0.619!)")

    # Panel B: Exp E 2x2x2 Factorial Cells + LOFGO Plastic-CTM Online
    ckeys = [
        "000_base",
        "010_obs",
        "001_qcn",
        "011_obs_qcn",
        "111_full_coevol",
        "100_ctrl",
        "101_ctrl_qcn",
        "110_ctrl_obs",
    ]
    clabs = [
        "000 Base",
        "010 MLP",
        "001 QCN",
        "011 MLP+QCN",
        "111 Full(MLP)",
        "100 Ctrl",
        "101 Ctrl+QCN",
        "110 Ctrl+MLP",
        "LOFGO\nPlastic-CTM*",
    ]
    cvals = [d["exp_e_cells"][k]["macro"] for k in ckeys] + [
        d["exp_e_lofgo_online"]["macro"]
    ]
    ccols = ["#7f8c8d"] + ["#5dade2"] * 3 + ["#e67e22"] + ["#e74c3c"] * 3 + ["#27ae60"]
    y2 = np.arange(len(clabs))
    b2 = axs[1].barh(y2, cvals, color=ccols, alpha=0.88, height=0.64)
    axs[1].axvline(0.50, color="#2c3e50", ls="--", lw=1.1)
    axs[1].axvline(0.55, color="#27ae60", ls=":", lw=1.1, label="P10 bar (0.55)")
    for bar, v in zip(b2, cvals):
        axs[1].text(
            v + 0.007,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.3f}",
            va="center",
            fontsize=8.3,
        )
    axs[1].set_yticks(y2)
    axs[1].set_yticklabels(clabs, fontsize=8.3)
    axs[1].invert_yaxis()
    axs[1].set_xlim(0.28, 0.65)
    axs[1].set_xlabel("7-Family Macro Score vs 000_base")
    axs[1].set_title("Exp E: 2x2x2 Factorial & LOFGO Online")
    axs[1].legend(loc="upper right", frameon=False)

    # Panel C: Yates Main Effects & 3-Way Synergy
    eff = d["exp_e_effects"]
    ekeys = [
        "main_controller",
        "main_cpu_observer",
        "main_gpu_qcn_rt",
        "three_way_synergy_vs_additive",
    ]
    elabs = [
        "Main Ctrl\n(NonMyopic)",
        "Main Obs\n(MLP)",
        "Main GPU\n(QCN-RT)",
        "3-Way\nSynergy",
    ]
    evals = [100.0 * eff[k] for k in ekeys]
    ecols = ["#c0392b" if v < 0 else "#27ae60" for v in evals]
    ex = np.arange(len(ekeys))
    b3 = axs[2].bar(ex, evals, color=ecols, alpha=0.88, width=0.55)
    axs[2].axhline(0.0, color="#2c3e50", lw=1.0)
    for bar, v in zip(b3, evals):
        va = "bottom" if v >= 0 else "top"
        off = 0.35 if v >= 0 else -0.35
        axs[2].text(
            bar.get_x() + bar.get_width() / 2,
            v + off,
            f"{v:+.2f} pp",
            ha="center",
            va=va,
            fontsize=8.8,
            fontweight="bold",
        )
    axs[2].set_xticks(ex)
    axs[2].set_xticklabels(elabs, fontsize=8.5)
    axs[2].set_ylim(-10.5, 8.5)
    axs[2].set_ylabel("Factorial Effect [percentage points]")
    axs[2].set_title("Exp E: Yates Contrasts (Peak VRAM 585 MiB)")
    axs[2].text(
        0.04,
        0.94,
        "Obs overhead: 0.0076%\nGPU cache hit: 25.9%\nLOFGO Plastic-CTM:\n +7.44 pp over MLP!",
        transform=axs[2].transAxes,
        va="top",
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.35", fc="#ecf9f1", ec="#27ae60"),
    )

    fig.suptitle(
        "Origin166 Exp D & E: Equal-Wall-Clock Controller & 2x2x2 Co-Evolution Attribution (1,512 Games)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(FIG_DIR / "fig166_3_controllers_and_factorial.png", dpi=180)
    plt.close(fig)


def fig4():
    d = FD["fig4_exp_f"]
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.8), constrained_layout=True)

    # Panel A: Match scores across regimes (I9=0 zero teacher)
    mlabs = [
        "QCN Gen2\nvs Gen0",
        "QCN Eq-Pos\nCoEvol vs Base",
        "Combined Eq-Pos\n(P13)",
        "ResNet Eq-Pos\nCoEvol vs Base",
        "Eq-Wall QCN+Co\nvs ResNet (P14)",
    ]
    mvals = [
        d["gen2_vs_gen0"],
        d["eqpos_qcn"],
        d["eqpos_macro"],
        d["eqpos_res"],
        d["eqwall_macro"],
    ]
    mcols = ["#27ae60", "#16a085", "#e67e22", "#d35400", "#c0392b"]
    y = np.arange(len(mlabs))
    b1 = axs[0].barh(y, mvals, color=mcols, alpha=0.88, height=0.60)
    axs[0].axvline(0.50, color="#2c3e50", ls="--", lw=1.1)
    axs[0].axvline(0.53, color="#27ae60", ls=":", lw=1.1, label="P13/P14 bar (0.53)")
    for bar, v in zip(b1, mvals):
        axs[0].text(
            v + 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.4f}",
            va="center",
            fontsize=8.5,
            fontweight="bold",
        )
    axs[0].set_yticks(y)
    axs[0].set_yticklabels(mlabs, fontsize=8.5)
    axs[0].invert_yaxis()
    axs[0].set_xlim(0.0, 0.78)
    axs[0].set_xlabel("5-Family Macro Match Score (I9=0)")
    axs[0].set_title("Exp F: Equal-Pos & Equal-Wall Matches")
    axs[0].legend(loc="lower right", frameon=False)

    # Panel B: Exact-Oracle Simple Regret (Othello6 Alpha-Beta & Pons Connect4)
    arms = ["resnet_base", "resnet_coevol", "qcn_base", "qcn_coevol"]
    alabs = ["ResNet\nBase", "ResNet\nCoEvol", "QCN\nBase", "QCN\nCoEvol"]
    oth = [d["oth6_reg"][a] for a in arms]
    c4 = [d["c4_reg"][a] for a in arms]
    x = np.arange(len(arms))
    w = 0.35
    axs[1].bar(
        x - w / 2, oth, width=w, color="#2980b9", label="Othello6 Exact Alpha-Beta"
    )
    axs[1].bar(x + w / 2, c4, width=w, color="#e67e22", label="Pons Connect4 Exact WDL")
    for i, (ov, cv) in enumerate(zip(oth, c4)):
        axs[1].text(
            x[i] - w / 2, ov + 0.02, f"{ov:.3f}", ha="center", va="bottom", fontsize=8
        )
        axs[1].text(
            x[i] + w / 2, cv + 0.02, f"{cv:.3f}", ha="center", va="bottom", fontsize=8
        )
    axs[1].set_xticks(x)
    axs[1].set_xticklabels(alabs)
    axs[1].set_ylim(0, 1.02)
    axs[1].set_ylabel("Exact-Oracle Simple Regret (lower better)")
    axs[1].set_title("Exp F: Equal-Position Exact Oracle Regret")
    axs[1].legend(loc="upper left", frameon=False)

    # Panel C: Strictly Segregated External Diagnostics (Gen0 vs Gen2, diagnostic_only=True)
    ext = d["external"]
    elabs = ["Pons Connect4\nOptimal WDL Rate", "OpenSpiel Othello8\nvs Mobility Score"]
    g0 = [100.0 * ext["pons_opt_g0"], 100.0 * ext["oth8_g0"]]
    g2 = [100.0 * ext["pons_opt_g2"], 100.0 * ext["oth8_g2"]]
    ex = np.arange(len(elabs))
    axs[2].bar(ex - w / 2, g0, width=w, color="#95a5a6", label="Gen 0 (Random Init)")
    axs[2].bar(
        ex + w / 2, g2, width=w, color="#27ae60", label="Gen 2 (QCN CoEvol, I9=0)"
    )
    for i, (v0, v2) in enumerate(zip(g0, g2)):
        axs[2].text(
            ex[i] - w / 2,
            v0 + 1.5,
            f"{v0:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
        axs[2].text(
            ex[i] + w / 2,
            v2 + 1.5,
            f"{v2:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    axs[2].set_xticks(ex)
    axs[2].set_xticklabels(elabs)
    axs[2].set_ylim(0, 76)
    axs[2].set_ylabel("Score / Optimal Move Rate [%]")
    axs[2].set_title("Segregated External Diag (diagnostic_only)")
    axs[2].legend(loc="upper right", frameon=False)
    axs[2].text(
        0.55,
        0.72,
        "Zero MathHarness\nempirical credit;\nI9=0 zero teacher",
        transform=axs[2].transAxes,
        va="top",
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.35", fc="#fef9e7", ec="#f39c12"),
    )

    fig.suptitle(
        "Origin166 Exp F: 100% Teacher-Free (I9=0) 5-Family Self-Play Co-Evolution & External Diagnostics",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(FIG_DIR / "fig166_4_selfplay_learning_and_external.png", dpi=180)
    plt.close(fig)


def fig5():
    d = FD["fig5_summary"]
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.8), constrained_layout=True)

    # Panel A: 4 Strictly Separated Compute Buckets
    cb = d["compute_buckets"]
    blabs = [
        "Science\nCPU",
        "Engineering\nCPU",
        "Science\nGPU (3070)",
        "Backup &\nVerify CPU",
    ]
    bvals = [
        cb["science_cpu_seconds"],
        cb["engineering_cpu_seconds"],
        cb["science_gpu_seconds"],
        cb["backup_and_verification_cpu_seconds"],
    ]
    bcols = ["#2980b9", "#8e44ad", "#27ae60", "#7f8c8d"]
    x = np.arange(len(blabs))
    b1 = axs[0].bar(x, bvals, color=bcols, alpha=0.88, width=0.58)
    for bar, v in zip(b1, bvals):
        axs[0].text(
            bar.get_x() + bar.get_width() / 2,
            v + 120,
            f"{v:,.1f} s",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    axs[0].set_xticks(x)
    axs[0].set_xticklabels(blabs, fontsize=8.5)
    axs[0].set_ylim(0, 5800)
    axs[0].set_ylabel("Compute Time [seconds]")
    axs[0].set_title("4 Strictly Separated Compute Buckets")

    # Panel B: 15 Frozen R10 Predictions Verdict Grid
    pkeys = [
        "P1",
        "P2_sep",
        "P3",
        "P4",
        "P5",
        "P6",
        "P7",
        "P8",
        "P9",
        "P10",
        "P11",
        "P12",
        "P13",
        "P14",
        "P15",
    ]
    verdicts = [d["per_pred"][k] for k in pkeys]
    y = np.arange(len(pkeys))
    pcols = ["#27ae60" if v == "held" else "#c0392b" for v in verdicts]
    axs[1].barh(y, [1.0] * len(pkeys), color=pcols, alpha=0.88, height=0.72)
    for idx, (pk, vd) in enumerate(zip(pkeys, verdicts)):
        axs[1].text(
            0.5,
            idx,
            f"{pk}: {vd.upper()}",
            ha="center",
            va="center",
            color="white",
            fontsize=8.2,
            fontweight="bold",
        )
    axs[1].set_yticks([])
    axs[1].set_xticks([])
    axs[1].invert_yaxis()
    axs[1].set_xlim(0, 1)
    axs[1].set_title(
        f"15 Frozen Predictions: {d['predictions']['held']} Held / {d['predictions']['refuted']} Refuted"
    )

    # Panel C: MathHarness166 KL Drift per Context vs 0.025 Bound
    kls = sorted(d["kl_by_ctx"].items(), key=lambda kv: -kv[1])[:8]
    kl_names = [
        k.replace("exp_", "").replace("_equal_wall_clock_", ":")[:22] for k, _ in kls
    ]
    kl_vals = [v * 1e3 for _, v in kls]  # milli-nats
    yk = np.arange(len(kl_names))
    b3 = axs[2].barh(yk, kl_vals, color="#3498db", alpha=0.88, height=0.62)
    axs[2].axvline(
        25.0, color="#c0392b", ls="--", lw=1.3, label="KL bound (25.0 mnats)"
    )
    for bar, v in zip(b3, kl_vals):
        axs[2].text(
            v + 0.4,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.3f}",
            va="center",
            fontsize=8,
        )
    axs[2].set_yticks(yk)
    axs[2].set_yticklabels(kl_names, fontsize=8)
    axs[2].invert_yaxis()
    axs[2].set_xlim(0, 29.0)
    axs[2].set_xlabel("KL(q || prior) [milli-nats]")
    axs[2].set_title(
        f"MathHarness166 ({d['harness']['contexts']} Contexts, P2 Unpromoted)"
    )
    axs[2].legend(loc="lower right", frameon=False)

    fig.suptitle(
        "Origin166 Closeout: Compute Accounting, Prediction Scorecard & MathHarness166 KL Safety",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(FIG_DIR / "fig166_5_compute_predictions_harness.png", dpi=180)
    plt.close(fig)


def main():
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()
    files = sorted(p.name for p in FIG_DIR.glob("fig166_*.png"))
    print("FIGURES166_OK", len(files), files, flush=True)


if __name__ == "__main__":
    main()
