#!/usr/bin/env python3
"""Extract canonical structured figure datasets from Origin166 artifacts -> FIGDATA166.json."""

import json
from pathlib import Path

import common166 as C

RUN, D = C.RUN, C.D


def main():
    c02_v = C.read(RUN / "native166/C02_VERIFY166.json")
    c03 = C.read(RUN / "exp_a_counterfactual166/COUNTERFACTUAL166.json")
    c04 = C.read(RUN / "exp_b_observers166/OBSERVERS166.json")
    c05 = C.read(RUN / "exp_c_gpu_arch166/GPU_ARCH166.json")
    c06 = C.read(RUN / "exp_d_controllers166/CONTROLLERS166.json")
    c07 = C.read(RUN / "exp_e_factorial166/FACTORIAL166.json")
    c09 = C.read(RUN / "exp_f_learning166/LEARNING166.json")
    c09_ext = C.read(RUN / "exp_f_learning166/EXTERNAL_DIAG166.json")
    pred = C.read(D / "PREDICTIONS166.json")
    ev = C.read(D / "EVIDENCE166.json")
    mh = C.read(D / "HARNESS_SUMMARY166.json")
    wt = C.read(D / "WEIGHT_TRANSITIONS166.json")

    figdata = dict(
        schema="origin166_figdata/v1",
        fig1_exp_a_b=dict(
            exp_a_lanes={
                k: dict(
                    std_g=v["std_realized_gain"],
                    neg_fp=v["negative_gain_given_pos_surr_rate"],
                    flip=v["flip_rate"],
                )
                for k, v in c03["per_lane"].items()
            },
            exp_b_joint={
                k: dict(
                    pinball=v["pinball"],
                    nll=v["nll"],
                    bce=v["bce"],
                    gain_mse=v["gain_mse"],
                    us_per_tick=c02_v["observer_microbench"]["observers"][k][
                        "us_per_tick"
                    ],
                )
                for k, v in c04["joint_test_metrics"].items()
            },
            exp_b_lofgo={
                k: dict(
                    nll=v["nll"], pinball=v["pinball"], comp=v["composite_proper_score"]
                )
                for k, v in c04["lofgo_macro"].items()
            },
            partial_beyond_lstm=c04["partial_beyond_lstm"],
        ),
        fig2_exp_c=dict(
            shared7={
                k: dict(
                    val_mse=v["val_mse"],
                    pol_ce=v["pol_ce"],
                    top1=v["top1_acc"],
                    forced_err=v["forced_move_err"],
                    q_p95=v["q_abs_p95"],
                    rank=v["capsule_eff_rank"],
                    n225_ms=v["n225_bs32_latency_ms"],
                )
                for k, v in c05["architectures_shared7"].items()
            },
            k_sweep={
                k: dict(
                    global_forced=v["global_only"]["forced_move_err"],
                    direct_forced=v["direct_readout"]["forced_move_err"],
                    global_top1=v["global_only"]["top1_acc"],
                    direct_top1=v["direct_readout"]["top1_acc"],
                )
                for k, v in c05["capsule_k_sweep"].items()
            },
        ),
        fig3_exp_d_e=dict(
            exp_d={
                k: dict(macro=v["macro_score_a"], min_fam=min(v["by_family"].values()))
                for k, v in c06["matchups"].items()
            },
            exp_e_cells={
                k: dict(macro=v["macro_score"], ci95=v["ci95"], worst=v["worst_family"])
                for k, v in c07["cells"].items()
            },
            exp_e_lofgo_online=dict(
                macro=c07["lofgo_zeroshot_coevol"]["macro_score"],
                worst=min(c07["lofgo_zeroshot_coevol"]["by_family"].values()),
            ),
            exp_e_effects=c07["factorial_effects"],
        ),
        fig4_exp_f=dict(
            eqpos_qcn=c09["equal_position_regime"]["qcn_coevol_vs_base"][
                "macro_score_a"
            ],
            eqpos_res=c09["equal_position_regime"]["resnet_coevol_vs_base"][
                "macro_score_a"
            ],
            eqpos_macro=c09["equal_position_regime"]["macro_coevol_vs_base"],
            eqwall_macro=c09["equal_wall_clock_regime"]["qcn_coevol_vs_resnet_base"][
                "macro_score_a"
            ],
            gen2_vs_gen0=c09["equal_wall_clock_regime"]["qcn_coevol_gen2_vs_gen0"][
                "macro_score_a"
            ],
            oth6_reg=c09["equal_position_regime"]["exact_regret_othello6"],
            c4_reg={
                k: v["mean_exact_wdl_regret"]
                for k, v in c09["equal_position_regime"][
                    "exact_regret_pons_connect4"
                ].items()
            },
            external=dict(
                pons_opt_g0=c09_ext["pons_connect4_exact"]["gen0"]["optimal_wdl_rate"],
                pons_opt_g2=c09_ext["pons_connect4_exact"]["gen2_qcn_coevol"][
                    "optimal_wdl_rate"
                ],
                oth8_g0=c09_ext["openspiel_othello8_vs_mobility"]["gen0"]["score"],
                oth8_g2=c09_ext["openspiel_othello8_vs_mobility"]["gen2_qcn_coevol"][
                    "score"
                ],
            ),
        ),
        fig5_summary=dict(
            compute_buckets=ev["compute_buckets"],
            predictions=pred["counts"],
            per_pred={k: v["verdict"] for k, v in pred["predictions"].items()},
            harness=dict(
                contexts=mh["historical_contexts"]["retained166_contexts"],
                admitted=mh["admitted_events"],
                diagnostic=mh["diagnostic_events"],
                max_kl=mh["max_kl"],
                kl_bound=0.025,
            ),
            kl_by_ctx={
                k.split("/")[-1]: v["kl_current_to_prior"] for k, v in wt.items()
            },
        ),
        producer_sha256=C.sha(__file__),
    )
    C.write(D / "FIGDATA166.json", figdata)
    print("FIGDATA166_OK", flush=True)


if __name__ == "__main__":
    main()
