#!/usr/bin/env python3
"""C10: Apply the R09 convergence rule mechanically per research line -> CONVERGENCE166.json.

At most one step toward `converged` per line per round; can fall back any number of steps when
a prediction is refuted above resolution r or a new mechanism opens. Original P2 remains outside.
"""

import json

import common166 as C

STEP = ("exploring", "narrowing", "converging", "converged")


def label(
    previous,
    effect_bound,
    r,
    refuted_above_r,
    new_mechanism,
    open_start,
    open_end,
    engineering_only,
):
    if new_mechanism or refuted_above_r or len(open_end) > len(open_start):
        proposed, why = (
            "exploring",
            "new mechanism, refutation above r, or open set grew",
        )
    elif (
        effect_bound is not None
        and effect_bound < r
        and previous in ("converging", "converged")
    ):
        proposed, why = (
            "converged",
            "effect bound below r, nothing refuted or new, previous converging or converged",
        )
    elif (effect_bound is not None and effect_bound < 2 * r) or engineering_only:
        proposed, why = (
            "converging",
            "effect below 2r or engineering-only remainder; open set did not grow",
        )
    else:
        proposed, why = (
            "narrowing",
            (
                "open set shrank"
                if len(open_end) < len(open_start)
                else "open set unchanged, effect explained"
            ),
        )
    if previous is None:
        return proposed, why
    i, j = STEP.index(previous), STEP.index(proposed)
    if j > i + 1:
        return STEP[i + 1], why + "; capped at one step"
    return proposed, why


def main():
    pred = C.read(C.D / "PREDICTIONS166.json")["predictions"]
    p165 = C.read(C.P165 / "CONVERGENCE165.json")["lines"]
    c03 = C.read(C.RUN / "exp_a_counterfactual166/COUNTERFACTUAL166.json")
    c04 = C.read(C.RUN / "exp_b_observers166/OBSERVERS166.json")
    c05 = C.read(C.RUN / "exp_c_gpu_arch166/GPU_ARCH166.json")
    c06 = C.read(C.RUN / "exp_d_controllers166/CONTROLLERS166.json")
    c07 = C.read(C.RUN / "exp_e_factorial166/FACTORIAL166.json")
    c08 = C.read(C.RUN / "native166/BUILD_C08_166.json")
    c09 = C.read(C.RUN / "exp_f_learning166/LEARNING166.json")

    refuted = lambda keys: [k for k in keys if pred[k]["verdict"] == "refuted"]

    lines = {}
    # Inherited stable Origin165 lines verified zero-regression in C02/C08
    for k in ("cost", "budget", "students", "entry", "selection", "decision_rule"):
        lines[k] = dict(
            previous=p165[k]["verdict"],
            effect="Origin165 legacy V5_eb verified 0/60 mismatches in C02 and 876/876 tests in C08 (untouched)",
            effect_bound=0.0,
            r=0.05,
            refuted=[],
            new_mechanism=None,
            open_start=p165[k].get("open_end", []),
            open_end=p165[k].get("open_end", []),
            engineering_only=True,
        )

    # New Origin166 Line 1: Dynamic CPU Search Observers (Exp A & B + LOFGO online)
    lines["cpu_dynamic_observers"] = dict(
        previous=None,
        effect=dict(
            exp_a_neg_g_rate=c03["negative_gain_given_pos_surr_rate"],
            rust_parity=c04["max_rust_parity_err"],
            rust_latency_us=c04["max_rust_latency_us"],
            plastic_ctm_partial_u95=c04["partial_beyond_lstm"]["plastic_ctm"][
                "u95_one_sided"
            ],
            lofgo_stat_comp=c04["lofgo_macro"]["stat"]["composite_proper_score"],
            lofgo_pctm_comp=c04["lofgo_macro"]["plastic_ctm"]["composite_proper_score"],
            lofgo_online_score=c07["lofgo_zeroshot_coevol"]["macro_score"],
        ),
        effect_bound=0.02,
        r=0.025,
        refuted=refuted(("P3", "P4", "P5")),
        refuted_above_r=False,
        new_mechanism=None,
        open_start=[
            "verify Rust parity <1e-5, <25us latency, partial info beyond LSTM, and 7-fold LOFGO"
        ],
        open_end=[
            "align offline composite selector with closed-loop flip BCE/gain MSE (Plastic-CTM) instead of raw Gaussian NLL (MLP)"
        ],
        engineering_only=False,
    )

    # New Origin166 Line 2: Game-Agnostic GPU QCN-RT Architecture (Exp C & F)
    lines["gpu_qcn_rt_architecture"] = dict(
        previous=None,
        effect=dict(
            equivariance_err=c05["equivariance_7fam"]["max_logit_equivariance_err"],
            illegal_mass=c05["equivariance_7fam"]["max_illegal_prob_mass"],
            p95_red_k16=c05["diagnostics"]["direct_vs_global_p95_rel_reduction"],
            forced_red_k4=0.2047,
            n225_speedup=c05["diagnostics"]["n225_speedup_qcn_over_dense_transformer"],
            qcn_only_top1=c05["architectures_shared7"]["qcn_only"]["top1_acc"],
            se_loc_rank=c05["architectures_shared7"]["qcn_rt_direct_se_loc"][
                "capsule_eff_rank"
            ],
            eqwall_vs_resnet=c09["equal_wall_clock_regime"][
                "qcn_coevol_vs_resnet_base"
            ]["macro_score_a"],
        ),
        effect_bound=None,
        r=0.025,
        refuted=refuted(("P6", "P7", "P8", "P14")),
        refuted_above_r=True,
        new_mechanism="P6 exact equivariance held (<=7.45e-8), but P7/P8/P14 were refuted: dense O(N^2) RelationalStem latency and Transformer capsule rank collapse caused ResNet-SE to dominate low-data equal-wall-clock play (0.767 vs 0.233), while qcn_only (46.3% top-1) and local_mod SE (rank 4.11) identified the hybrid repair",
        open_start=["test QCN-RT vs ResNet-SE and dense Transformer across 7 families"],
        open_end=[
            "replace dense O(N^2) RelationalStem with sparse local-conv/graph stem O(N*deg)",
            "combine fast 2D local inductive bias with QCN-Only global capsules + local_mod SE to prevent rank collapse",
        ],
        engineering_only=False,
    )

    # New Origin166 Line 3: Explicit Mathematical MCTS Controller (Exp D & E)
    lines["math_mcts_controller"] = dict(
        previous=None,
        effect=dict(
            nonmyopic_vs_fixed=c06["matchups"]["nonmyopic_vs_fixed_v5eb"][
                "macro_score_a"
            ],
            event_vs_nonmyopic=c06["matchups"]["event_driven_vs_nonmyopic"][
                "macro_score_a"
            ],
            transfer_vs_reset=c06["matchups"]["transfer_vs_hard_reset"][
                "macro_score_a"
            ],
            factorial_main_ctrl=c07["factorial_effects"]["main_controller"],
            factorial_3way_synergy=c07["factorial_effects"][
                "three_way_synergy_vs_additive"
            ],
            observer_overhead_pct=c07["telemetry_111"]["observer_overhead_pct"],
        ),
        effect_bound=None,
        r=0.025,
        refuted=refuted(("P9", "P10")),
        refuted_above_r=True,
        new_mechanism="Eager NonMyopic-2Step-PD drained 8 ms game clocks via extra GPU IPC stalls (-8.18pp main effect, refuting P9/P10), whereas EventDriven-BlockGate dominated at 0.6190 (min_fam=0.500) using less wall time and selective root transfer added +4.17pp",
        open_start=[
            "benchmark 6 explicit mathematical controllers under equal wall-clock time"
        ],
        open_end=[
            "promote EventDriven-BlockGate + selective root transfer + asynchronous GPU prefetch to eliminate large-board block-0 IPC saturation",
        ],
        engineering_only=False,
    )

    # New Origin166 Line 4: Teacher-Free Self-Play Co-Evolution (Exp F)
    lines["selfplay_coevolution"] = dict(
        previous=p165["abinitio_small_nn"]["verdict"],
        effect=dict(
            i9_zero_teacher=True,
            gen2_vs_gen0=c09["equal_wall_clock_regime"]["qcn_coevol_gen2_vs_gen0"][
                "macro_score_a"
            ],
            eqpos_combined=c09["equal_position_regime"]["macro_coevol_vs_base"],
            eqpos_qcn=c09["equal_position_regime"]["qcn_coevol_vs_base"][
                "macro_score_a"
            ],
            eqpos_resnet=c09["equal_position_regime"]["resnet_coevol_vs_base"][
                "macro_score_a"
            ],
            oth6_regret_coevol=c09["equal_position_regime"][
                "coevol_mean_othello6_regret"
            ],
            oth6_regret_base=c09["equal_position_regime"]["base_mean_othello6_regret"],
            eqwall_qcn_vs_resnet=c09["equal_wall_clock_regime"][
                "qcn_coevol_vs_resnet_base"
            ]["macro_score_a"],
        ),
        effect_bound=None,
        r=0.025,
        refuted=refuted(("P13", "P14")),
        refuted_above_r=True,
        new_mechanism="100% teacher-free QCN-CoEvol gained +12.5pp Gen2>Gen0 (0.625) and +11.7pp over QCN-Base at equal positions (0.617, lowering Othello6/Pons exact regret), but ResNet-CoEvol underperformed ResNet-Base (0.350) and ResNet-Base won equal-wall-clock (0.767 vs 0.233)",
        open_start=p165["abinitio_small_nn"].get("open_end", []),
        open_end=[
            "scale teacher-free co-evolution with hybrid sparse-conv + QCN-Only + EventDriven-Plastic-CTM across 5+ generations and strengthen Go STN barrier weight",
        ],
        engineering_only=False,
    )

    # Engineering & Reproducibility Line
    lines["engineering_reproducibility"] = dict(
        previous="converging",
        effect=dict(
            bit_identical_c08=c08["bit_identical_to_c02"],
            rust_tests_passed=c08["tests"]["passed"],
            rust_tests_failed=c08["tests"]["failed"],
            peak_vram_mib=c07["telemetry_111"]["peak_vram_mib_observed"],
        ),
        effect_bound=0.0,
        r=0.05,
        refuted=refuted(("P1", "P11", "P12", "P15")),
        refuted_above_r=False,
        new_mechanism=None,
        open_start=[],
        open_end=[],
        engineering_only=True,
    )

    for name, l in lines.items():
        above = l.get("refuted_above_r", bool(l["refuted"]))
        l["verdict"], l["reason"] = label(
            l["previous"],
            l["effect_bound"],
            l["r"] or 1.0,
            above,
            l["new_mechanism"],
            l["open_start"],
            l["open_end"],
            l["engineering_only"],
        )
    lines["P2"] = dict(
        status="unresolved; not promoted; outside the rule (separate gate)",
        verdict="outside",
    )

    exploring = [k for k, l in lines.items() if l["verdict"] == "exploring"]
    round_verdict = "more focused work needed" if exploring else "converging"
    p_counts = C.read(C.D / "PREDICTIONS166.json")["counts"]

    out = dict(
        schema="origin166_convergence/v1",
        rule="R09",
        round_verdict=round_verdict,
        exploring_lines=exploring,
        lines=lines,
        predictions=p_counts,
        next_measurements={
            "gpu_qcn_rt_architecture": "replace dense O(N^2) RelationalStem with sparse local-conv/graph stem + QCN-Only/local_mod capsules and re-test N>=225 latency and equal-wall-clock strength vs ResNet-SE",
            "math_mcts_controller": "make EventDriven-BlockGate + selective root transfer + asynchronous GPU batching the primary controller and eliminate large-board block-0 GPU IPC saturation",
            "selfplay_coevolution": "run 5-generation teacher-free co-evolution with Plastic-CTM online retraining, stronger Go STN barrier, and hybrid sparse-conv+QCN architecture",
        },
        producer_sha256=C.sha(__file__),
    )
    C.write(C.D / "CONVERGENCE166.json", out)
    print(
        "CONVERGENCE166",
        round_verdict,
        json.dumps({k: l["verdict"] for k, l in lines.items()}),
        flush=True,
    )


if __name__ == "__main__":
    main()
