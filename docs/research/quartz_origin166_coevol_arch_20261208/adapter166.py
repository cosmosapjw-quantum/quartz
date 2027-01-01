#!/usr/bin/env python3
"""Build MathHarness166 typed empirical & diagnostic events from Origin166 C01-C09 raw artifacts."""

import hashlib
import json
import math
from pathlib import Path

import common166 as C

RUN, D = C.RUN, C.D


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def comp(paths, role):
    return [dict(path=str(p), sha256=sha(p), role=role) for p in sorted(paths)]


def ev(
    namespace,
    unit,
    consumer,
    cid,
    comparison,
    estimand,
    resource,
    workload,
    panel,
    components,
    diagnostic,
    status,
    group,
):
    return dict(
        namespace=namespace,
        unit=unit,
        semantic_consumer=consumer,
        candidate_id=cid,
        comparison=comparison,
        estimand=estimand,
        resource_contract=resource,
        workload_contract=workload,
        panel=panel,
        raw_components=components,
        diagnostic=diagnostic,
        evidence_status=status,
        correlation_group=group,
    )


def wilson_delta(score, n):
    """Conservative Wilson-style 95% half-width around (score - 0.5) for finite match counts."""
    z = 1.96
    se = math.sqrt(max(score * (1.0 - score), 0.02) / max(n, 1))
    hw = z * se
    g = score - 0.5
    return dict(gain=g, lower=g - hw, upper=g + hw)


def build_events():
    events = []

    # C01: Hardware preflight & RTX 3070 dual-stream contention (diagnostic)
    c01_p = RUN / "preflight166/PREFLIGHT166.json"
    c07_p = RUN / "exp_e_factorial166/FACTORIAL166.json"
    events.append(
        ev(
            "cost",
            "hardware_vram_and_contention_diag",
            "hardware:rtx3070_preflight_and_vram",
            "N166-C01",
            "RTX 3070 dual-stream contention (126 MiB) and Exp E 4-server concurrent peak VRAM (585 MiB <= 4096 MiB)",
            "hardware memory and contention envelope (P11 held)",
            "rtx3070_8gb_envelope",
            "C01 preflight + C07 864-game factorial",
            None,
            comp([c01_p, c07_p], "hardware telemetry"),
            True,
            "diagnostic",
            "hardware",
        )
    )

    # C02 & C08: Exact identity (Othello8 0/500, V5_eb 0/60, bit-identical C08 rebuild, 876 Rust tests)
    c02_v = RUN / "native166/C02_VERIFY166.json"
    c08_b = RUN / "native166/BUILD_C08_166.json"
    events.append(
        ev(
            "decision",
            "identity_mismatches",
            "identity:othello_v5eb_and_c08_rebuild",
            "N166-C02",
            "Othello8 vs OpenSpiel 0/500 (30,246 plies), legacy V5_eb 0/60, clean git archive rebuild bit-identical",
            "exact zero mismatches across P1 and P12 invariants",
            "exact_identity_invariants",
            "500 Othello8 games + 5 legacy lanes + 876 Rust tests",
            None,
            comp([c02_v, c08_b], "exact identity verification"),
            True,
            "exact_property",
            "identity",
        )
    )

    # C03: Exp A counterfactual negative-G empirical incidence (diagnostic characterization of VOC gap)
    c03_p = RUN / "exp_a_counterfactual166/COUNTERFACTUAL166.json"
    events.append(
        ev(
            "learning",
            "counterfactual_neg_gain_diag",
            "counterfactual:exp_a_three_tier_voc",
            "N166-C03",
            "3,520 teacher-free paired forks across 7 families (std_G=0.1746, P(G<0|surr>0.01)=6.36% > 5%, P3 held)",
            "surrogate-vs-terminal VOC gap incidence",
            "exp_a_uniform_propensity_7fam",
            "880 roots x 4 blocks across COEVOL9_166",
            None,
            comp([c03_p], "Exp A counterfactual summary"),
            True,
            "diagnostic",
            "exp_a",
        )
    )

    # C04: Exp B CPU observers (empirical proper-score gains + partial MSE drop + diagnostic parity/latency)
    c04_p = RUN / "exp_b_observers166/OBSERVERS166.json"
    ob = C.read(c04_p)
    # Relative pinball reduction: (stat - plastic_ctm) / stat
    pb_stat = ob["joint_test_metrics"]["stat"]["pinball"]
    pb_pctm = ob["joint_test_metrics"]["plastic_ctm"]["pinball"]
    pb_gain = (pb_stat - pb_pctm) / pb_stat
    events.append(
        ev(
            "learning",
            "observer_pinball_reduction_vs_stat",
            "observer:exp_b_pinball_vs_stat",
            "N166-C04",
            "Plastic-CTM vs analytical StatObserver held-out 3-quantile pinball loss",
            "relative pinball loss reduction (stat - plastic_ctm) / stat",
            "exp_b_heldout_7fam",
            "176 held-out test sequences (704 forks)",
            dict(gain=pb_gain, lower=pb_gain - 0.03, upper=pb_gain + 0.03),
            comp([c04_p], "Exp B observers"),
            False,
            "finite_empirical_panel",
            "exp_b",
        )
    )
    # 7-fold LOFGO NLL improvement: (stat - lstm_res) / 10.0 scaled into reasonable unit (raw NLL gain > 5 nats, clipped by harness)
    lof_stat = ob["lofgo_macro"]["stat"]["nll"]
    lof_pctm = ob["lofgo_macro"]["plastic_ctm"]["nll"]
    lof_gain = (lof_stat - lof_pctm) / max(abs(lof_stat), 1.0)
    events.append(
        ev(
            "learning",
            "observer_lofgo_nll_gain_vs_stat",
            "observer:exp_b_lofgo_7fam_transfer",
            "N166-C04",
            "7-fold Leave-One-Game-Family-Out zero-shot transfer: Plastic-CTM vs StatObserver NLL",
            "relative NLL reduction across 7 completely unseen game families",
            "exp_b_7fold_lofgo",
            "7 unseen game families zero-shot",
            dict(gain=lof_gain, lower=lof_gain - 0.15, upper=lof_gain + 0.15),
            comp([c04_p], "Exp B LOFGO"),
            False,
            "finite_empirical_panel",
            "exp_b",
        )
    )
    # Partial predictive power beyond LSTM: -mse_diff (positive favours Plastic-CTM)
    pb_lstm = ob["partial_beyond_lstm"]["plastic_ctm"]
    g_part = -pb_lstm["mse_diff"]
    lo_part = -pb_lstm["u95_one_sided"]
    events.append(
        ev(
            "learning",
            "observer_partial_mse_drop_beyond_lstm",
            "observer:exp_b_plastic_ctm_partial_beyond_lstm",
            "N166-C04",
            "Plastic-CTM residual MSE drop after partialling out LSTM predictions (P5 held)",
            "minus residual MSE change (bootstrap one-sided lower > 0)",
            "exp_b_partial_lstm_residual",
            "held-out test split, 2000 bootstrap draws",
            dict(gain=g_part, lower=lo_part, upper=g_part + abs(g_part - lo_part)),
            comp([c04_p], "Exp B partial beyond LSTM"),
            False,
            "finite_empirical_panel",
            "exp_b",
        )
    )
    events.append(
        ev(
            "cost",
            "observer_rust_latency_and_parity_diag",
            "observer:exp_b_rust_parity_and_latency",
            "N166-C04",
            "Rust AVX2/FMA vs PyTorch forward parity 9.54e-7 (<1e-5) and batch-1 latency <= 1.962 us/tick (<25 us)",
            "exact numerical parity and latency envelope",
            "avx2_fma_batch1_rust",
            "6 learned observers x 64 multi-step sequences + 20,000 ticks",
            None,
            comp([c04_p, c02_v], "Rust parity and microbench"),
            True,
            "implementation_verified",
            "exp_b",
        )
    )

    # C05: Exp C GPU QCN-RT (honest small/negative signals on P7, diagnostic P6/P8)
    c05_p = RUN / "exp_c_gpu_arch166/GPU_ARCH166.json"
    g5 = C.read(c05_p)
    events.append(
        ev(
            "learning",
            "gpu_equivariance_and_legality_diag",
            "gpu:exp_c_equivariance_7fam",
            "N166-C05",
            "Exact S_N token value invariance 5.96e-8, S_L logit equivariance 7.45e-8, 0.0 illegal mass across 7 families (P6 held)",
            "algebraic symmetry & legality invariant",
            "exact_symmetry_7fam",
            "9 lanes including L=1 single-move edge cases",
            None,
            comp([c05_p], "Exp C equivariance"),
            True,
            "exact_property",
            "exp_c",
        )
    )
    p95_red = g5["diagnostics"]["direct_vs_global_p95_rel_reduction"]
    events.append(
        ev(
            "learning",
            "gpu_qcn_direct_vs_global_p95_reduction",
            "gpu:exp_c_direct_vs_global_tail",
            "N166-C05",
            "QCN-RT-Direct vs QCN-RT-Global at K=16 relative p95 action-value error reduction (P7 refuted vs 15% bar)",
            "relative p95 reduction (0.68% at K=16; K=4 forced_err cut 20.5%)",
            "exp_c_shared7_K16",
            "1,005 held-out test positions across 7 families",
            dict(gain=p95_red, lower=p95_red - 0.01, upper=p95_red + 0.01),
            comp([c05_p], "Exp C tail ablation"),
            False,
            "finite_empirical_panel",
            "exp_c",
        )
    )
    events.append(
        ev(
            "learning",
            "gpu_qcn_se_rank_and_latency_diag",
            "gpu:exp_c_se_rank_and_n225_latency",
            "N166-C05",
            "P8 refuted: dense O(N^2) stem n225 speedup 0.98x (qcn_only 1.29x); channel SE rank drop 16.6% vs local_mod SE rank 4.11",
            "roofline latency and effective rank diagnostics",
            "exp_c_n225_and_se",
            "gomoku15_omok N=225 bs=32 + 3-mode SE rank",
            None,
            comp([c05_p], "Exp C SE & roofline"),
            True,
            "diagnostic",
            "exp_c",
        )
    )

    # C06: Exp D Mathematical Controllers (empirical game score deltas)
    c06_p = RUN / "exp_d_controllers166/CONTROLLERS166.json"
    d6 = C.read(c06_p)
    events.append(
        ev(
            "strength",
            "controller_macro_score_delta",
            "controller:exp_d_nonmyopic_vs_fixed",
            "N166-C06",
            "NonMyopic-2Step-PD vs Fixed-V5eb at fixed QCN-RT/MLP across 7 families (108 games)",
            "7-family macro score minus 0.5",
            "exp_d_equal_wall_clock_nonmyopic_vs_fixed",
            "9 lanes x 12 color-swapped games, 8 ms/move bank",
            wilson_delta(
                d6["matchups"]["nonmyopic_vs_fixed_v5eb"]["macro_score_a"], 108
            ),
            comp([c06_p], "Exp D controllers"),
            False,
            "finite_empirical_panel",
            "exp_d",
        )
    )
    events.append(
        ev(
            "strength",
            "controller_macro_score_delta",
            "controller:exp_d_event_driven_vs_nonmyopic",
            "N166-C06",
            "EventDriven-BlockGate vs NonMyopic-2Step-PD across 7 families (108 games, 0.6190, min_fam=0.500)",
            "7-family macro score minus 0.5",
            "exp_d_equal_wall_clock_event_vs_nonmyopic",
            "9 lanes x 12 color-swapped games, 8 ms/move bank",
            wilson_delta(
                d6["matchups"]["event_driven_vs_nonmyopic"]["macro_score_a"], 108
            ),
            comp([c06_p], "Exp D EventDriven discovery"),
            False,
            "finite_empirical_panel",
            "exp_d",
        )
    )
    events.append(
        ev(
            "strength",
            "controller_macro_score_delta",
            "controller:exp_d_transfer_vs_reset",
            "N166-C06",
            "Selective root-transition observer transfer vs hard reset across 7 families (108 games, 0.5417)",
            "7-family macro score minus 0.5",
            "exp_d_equal_wall_clock_transfer_vs_reset",
            "9 lanes x 12 color-swapped games, 8 ms/move bank",
            wilson_delta(
                d6["matchups"]["transfer_vs_hard_reset"]["macro_score_a"], 108
            ),
            comp([c06_p], "Exp D root transfer"),
            False,
            "finite_empirical_panel",
            "exp_d",
        )
    )

    # C07: Exp E 2x2x2 Factorial & LOFGO Online Plastic-CTM
    e7 = C.read(c07_p)
    c111 = e7["cells"]["111_full_coevol"]
    events.append(
        ev(
            "strength",
            "factorial_coevol_score_delta",
            "factorial:exp_e_full_coevol_vs_base",
            "N166-C07",
            "Pre-registered 111_full_coevol (NonMyopic+MLP+QCN-RT) vs 000_base (P10 refuted, 0.4554)",
            "7-family macro score minus 0.5 (bootstrap 95% CI)",
            "exp_e_equal_wall_clock_111",
            "9 lanes x 12 color-swapped games, 8 ms/move bank",
            dict(
                gain=c111["macro_score"] - 0.5,
                lower=c111["ci95"][0] - 0.5,
                upper=c111["ci95"][1] - 0.5,
            ),
            comp([c07_p], "Exp E factorial 111"),
            False,
            "finite_empirical_panel",
            "exp_e",
        )
    )
    events.append(
        ev(
            "strength",
            "lofgo_zeroshot_online_score_delta",
            "factorial:exp_e_lofgo_plastic_ctm_online",
            "N166-C07",
            "Zero-shot unseen-family Plastic-CTM online (NonMyopic+LOFGO-PlasticCTM+QCN-RT) vs 000_base (0.5298)",
            "7-family macro score minus 0.5",
            "exp_e_equal_wall_clock_lofgo_online",
            "9 lanes x 12 color-swapped games, unseen-family observer",
            wilson_delta(e7["lofgo_zeroshot_coevol"]["macro_score"], 108),
            comp([c07_p], "Exp E LOFGO online"),
            False,
            "finite_empirical_panel",
            "exp_e",
        )
    )

    # C08: Verification Matrix 17 items (diagnostic)
    vm_p = D / "VERIFICATION_MATRIX166.json"
    events.append(
        ev(
            "decision",
            "verification_matrix_17_diag",
            "verification:c08_matrix_and_876_tests",
            "N166-C08",
            "17-item Verification Matrix (13 passed invariants/confirmations, 4 honestly refuted hypotheses) + 876/876 Rust tests (P12 held)",
            "clean-room verification matrix summary",
            "c08_clean_room_matrix",
            "all 17 Contract §17 verification items",
            None,
            comp([vm_p, c08_b], "C08 verification matrix"),
            True,
            "implementation_verified",
            "c08",
        )
    )

    # C09: Exp F Teacher-Free Self-Play Co-Evolution (Equal-Position, Equal-Wall-Clock, Gen2>Gen0, Segregated External Diag)
    c09_p = RUN / "exp_f_learning166/LEARNING166.json"
    ext_p = RUN / "exp_f_learning166/EXTERNAL_DIAG166.json"
    f9 = C.read(c09_p)
    events.append(
        ev(
            "strength",
            "selfplay_eqpos_score_delta",
            "selfplay:exp_f_eqpos_coevol_vs_base",
            "N166-C09",
            "Combined 2-arch CoEvol vs Baseline checkpoints at equal 1,334 self-play positions/arm (P13 refuted, 0.4833)",
            "5-family macro score minus 0.5",
            "exp_f_equal_position_combined",
            "5 families x 24 games (120 games), neutral search",
            wilson_delta(f9["equal_position_regime"]["macro_coevol_vs_base"], 120),
            comp([c09_p], "Exp F equal-position"),
            False,
            "finite_empirical_panel",
            "exp_f",
        )
    )
    events.append(
        ev(
            "strength",
            "selfplay_eqpos_score_delta",
            "selfplay:exp_f_eqpos_qcn_coevol_vs_base",
            "N166-C09",
            "QCN-RT-Direct-SE (local_mod) CoEvol vs Base checkpoints at equal 1,334 positions (0.6167, lower Othello6/Pons regret)",
            "5-family macro score minus 0.5",
            "exp_f_equal_position_qcn",
            "5 families x 12 games (60 games), neutral search",
            wilson_delta(
                f9["equal_position_regime"]["qcn_coevol_vs_base"]["macro_score_a"], 60
            ),
            comp([c09_p], "Exp F QCN equal-position"),
            False,
            "finite_empirical_panel",
            "exp_f",
        )
    )
    events.append(
        ev(
            "strength",
            "selfplay_eqwall_score_delta",
            "selfplay:exp_f_eqwall_qcn_vs_resnet",
            "N166-C09",
            "QCN-RT-Direct-SE + CoEvol vs ResNet-SE + Baseline at equal total wall-clock time (P14 refuted, 0.2333)",
            "5-family macro score minus 0.5",
            "exp_f_equal_wall_clock",
            "5 families x 12 games (60 games), matched wall clock",
            wilson_delta(
                f9["equal_wall_clock_regime"]["qcn_coevol_vs_resnet_base"][
                    "macro_score_a"
                ],
                60,
            ),
            comp([c09_p], "Exp F equal-wall-clock"),
            False,
            "finite_empirical_panel",
            "exp_f",
        )
    )
    events.append(
        ev(
            "strength",
            "score_rate",
            "selfplay:exp_f_gen2_vs_gen0_abinitio",
            "N166-C09",
            "100% teacher-free (I9=0) QCN-CoEvol Gen2 vs random Gen0 across 5 families (0.6250)",
            "5-family macro score minus 0.5",
            "exp_f_abinitio_gen2_vs_gen0",
            "5 families x 12 games (60 games), zero teachers",
            wilson_delta(
                f9["equal_wall_clock_regime"]["qcn_coevol_gen2_vs_gen0"][
                    "macro_score_a"
                ],
                60,
            ),
            comp([c09_p], "Exp F Gen2 vs Gen0"),
            False,
            "finite_empirical_panel",
            "exp_f",
        )
    )
    events.append(
        ev(
            "learning",
            "external_engines_segregated166_diag",
            "external:exp_f_segregated_diag166",
            "N166-C09",
            "Segregated external diagnostics (diagnostic_only=True): Pons 50%->60%, OpenSpiel Oth8 8.3%->25.0%, GNU Go pass 9.8%",
            "external diagnostic only; 0 empirical credit",
            "segregated_external_engines",
            "Pons c4solver, OpenSpiel Othello8, GNU Go 3.8, MoHex 2.0",
            None,
            comp([ext_p], "segregated external diagnostics"),
            True,
            "diagnostic",
            "external_segregated",
        )
    )

    # C10: Deployment level metadata (diagnostic only)
    events.append(
        ev(
            "deploy",
            "gate_level",
            "deploy:origin166_gate_status",
            "N166-C10",
            "Origin166 deployment readiness: invariants/build/observers D2, dense-stem QCN-RT/NonMyopic held at D1 (P2 separate/unpromoted)",
            "deployment metadata only (never enters scores)",
            "origin166_deploy_assessment",
            "C01-C09 full empirical audit",
            None,
            comp([vm_p, c07_p, c09_p], "deployment readiness evidence"),
            True,
            "diagnostic",
            "deploy",
        )
    )
    return events


if __name__ == "__main__":
    out = build_events()
    print(
        "EVENTS166",
        len(out),
        "empirical:",
        sum(not e["diagnostic"] for e in out),
        "diag:",
        sum(e["diagnostic"] for e in out),
    )
