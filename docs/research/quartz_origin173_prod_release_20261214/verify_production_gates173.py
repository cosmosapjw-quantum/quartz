"""C08: Automated 8-gate production verifier checking EVERY clause in frozen
docs/production/PRODUCTION_GATES_SPEC.json (zero post-hoc threshold loosening)."""

import json
import re
import subprocess
from pathlib import Path

from common173 import BIN, D, PROD_SPEC, ROOT, RUN, digest


def check_clause(observed, op: str, expected):
    if op == "==":
        return observed == expected
    if op == "<=":
        return observed is not None and float(observed) <= float(expected)
    if op == ">=":
        return observed is not None and float(observed) >= float(expected)
    if op == "<":
        return observed is not None and float(observed) < float(expected)
    if op == ">":
        return observed is not None and float(observed) > float(expected)
    raise ValueError(f"Unknown op {op}")


def main():
    spec = json.loads(PROD_SPEC.read_text())
    g01_02 = json.loads((D / "g_prod_01_02.json").read_text())
    g03_04 = json.loads((D / "g_prod_03_04.json").read_text())
    g05_07 = json.loads((D / "g_prod_05_07.json").read_text())
    mg = json.loads((D / "multigen_training173.json").read_text())
    ar = json.loads((D / "arena_summary.json").read_text())
    reg = json.loads((D / "c08_regression.json").read_text())

    g6a = ar["g_prod_06a_metrics"]
    observed_map = {
        "G_PROD_01": {
            "rust_release_unit_tests_fail": g01_02["G_PROD_01"][
                "rust_release_unit_tests_fail"
            ],
            "joseph_rls_psd_cholesky_err_max": g01_02["G_PROD_01"][
                "joseph_rls_psd_cholesky_err_max"
            ],
            "plastic_ctm_frobenius_clamp_max": g01_02["G_PROD_01"][
                "plastic_ctm_frobenius_clamp_max"
            ],
            "observer_cross_root_isolation_pass": g01_02["G_PROD_01"][
                "observer_cross_root_isolation_pass"
            ],
            "gpu_cache_invalidation_on_weights_digest_pass": g01_02["G_PROD_01"][
                "gpu_cache_invalidation_on_weights_digest_pass"
            ],
        },
        "G_PROD_02": {
            "plastic_ctm_us_per_tick_max": g01_02["G_PROD_02"][
                "plastic_ctm_us_per_tick_max"
            ],
            "observer_pytorch_vs_rust_max_abs_err": g01_02["G_PROD_02"][
                "observer_pytorch_vs_rust_max_abs_err"
            ],
            "exact_regret_tictactoe_quartz_prod_le_fixed": g01_02["G_PROD_02"][
                "exact_regret_tictactoe_quartz_prod_le_fixed"
            ],
            "exact_regret_othello6_quartz_prod_le_fixed": g01_02["G_PROD_02"][
                "exact_regret_othello6_quartz_prod_le_fixed"
            ],
            "observer_does_not_override_controller_action": g01_02["G_PROD_02"][
                "observer_does_not_override_controller_action"
            ],
        },
        "G_PROD_03": {
            "git_archive_clean_rebuild_exit_code": g03_04["G_PROD_03"][
                "git_archive_clean_rebuild_exit_code"
            ],
            "bit_identical_sha256_match": g03_04["G_PROD_03"][
                "bit_identical_sha256_match"
            ],
            "portable_avx2_fma_dispatch_no_native_flag": g03_04["G_PROD_03"][
                "portable_avx2_fma_dispatch_no_native_flag"
            ],
            "no_target_cpu_native_in_build_flags": g03_04["G_PROD_03"][
                "no_target_cpu_native_in_build_flags"
            ],
        },
        "G_PROD_04": {
            "chess_codec_500_games_mismatches": g03_04["G_PROD_04"][
                "chess_codec_500_games_mismatches"
            ],
            "all_9_lanes_perspective_and_odd_ply_mismatches": g03_04["G_PROD_04"][
                "all_9_lanes_perspective_and_odd_ply_mismatches"
            ],
            "key169_six_component_perturbation_false_hits": g03_04["G_PROD_04"][
                "key169_six_component_perturbation_false_hits"
            ],
            "tier_1_12_48_cuda_graph_max_abs_err": g03_04["G_PROD_04"][
                "tier_1_12_48_cuda_graph_max_abs_err"
            ],
            "hard_budget_8ms_all_9_lanes_p95_us_max": g03_04["G_PROD_04"][
                "hard_budget_8ms_all_9_lanes_p95_us_max"
            ],
            "hard_budget_8ms_queries_gt_12ms_count": g03_04["G_PROD_04"][
                "hard_budget_8ms_queries_gt_12ms_count"
            ],
            "hard_budget_8ms_block0_overruns": g03_04["G_PROD_04"][
                "hard_budget_8ms_block0_overruns"
            ],
            "gpu_peak_vram_mib_max": g03_04["G_PROD_04"]["gpu_peak_vram_mib_max"],
        },
        "G_PROD_05": {
            "server_1200_query_tt_pool_peak_mib_max": g05_07["G_PROD_05"][
                "server_1200_query_tt_pool_peak_mib_max"
            ],
            "server_steady_state_rss_drift_mib_max": g05_07["G_PROD_05"][
                "server_steady_state_rss_drift_mib_max"
            ],
            "rollback_tt_reuse_0_peak_bytes": g05_07["G_PROD_05"][
                "rollback_tt_reuse_0_peak_bytes"
            ],
            "legacy_v5_eb_5lane_60rec_mismatches": g05_07["G_PROD_05"][
                "legacy_v5_eb_5lane_60rec_mismatches"
            ],
            "server_quartz_prod_and_baseline_modes_ok": g05_07["G_PROD_05"][
                "server_quartz_prod_and_baseline_modes_ok"
            ],
            "server_malformed_and_renju_fair_rejection_panics": g05_07["G_PROD_05"][
                "server_malformed_and_renju_fair_rejection_panics"
            ],
        },
        "G_PROD_06": {
            "same_evaluator_verified_100pct": g6a["same_evaluator_verified_100pct"],
            "primary_gpu_suites_macro_score_min": g6a[
                "primary_gpu_suites_macro_score_min"
            ],
            "primary_gpu_suites_lower95_min": g6a["primary_gpu_suites_lower95_min"],
            "primary_gpu_suites_per_lane_failures": g6a[
                "primary_gpu_suites_per_lane_failures"
            ],
            "bt_mle_quartz_prod_vs_fixed_elo_min": g6a[
                "bt_mle_quartz_prod_vs_fixed_elo"
            ],
            "bt_mle_quartz_prod_vs_fixed_elo_ci95_lo_min": g6a[
                "bt_mle_quartz_prod_vs_fixed_elo_ci95_lo"
            ],
            "rapfi_freestyle_and_fair_score_min": g6a[
                "rapfi_freestyle_and_fair_score_min"
            ],
            "multigen_all7_teacher_free_I9": mg["multigen_all7_teacher_free_I9"],
            "multigen_gen2_all7_non_degradation_vs_gen0": mg[
                "multigen_gen2_all7_non_degradation_vs_gen0"
            ],
            "multigen_causal_interventions_verified": mg[
                "multigen_causal_interventions_verified"
            ],
        },
        "G_PROD_07": {
            "openspiel_othello6_500_games_mismatches": g05_07["G_PROD_07"][
                "openspiel_othello6_500_games_mismatches"
            ],
            "openspiel_othello8_500_games_mismatches": g05_07["G_PROD_07"][
                "openspiel_othello8_500_games_mismatches"
            ],
            "external_8_engines_illegal_moves": g05_07["G_PROD_07"][
                "external_8_engines_illegal_moves"
            ],
            "external_8_engines_available_count": g05_07["G_PROD_07"][
                "external_8_engines_available_count"
            ],
            "rapfi_renju_305_boards_mismatches": g05_07["G_PROD_07"][
                "rapfi_renju_305_boards_mismatches"
            ],
            "adversarial_audit_pytest_passed": g05_07["G_PROD_07"][
                "adversarial_audit_pytest_passed"
            ],
            "adversarial_audit_pytest_skipped": g05_07["G_PROD_07"][
                "adversarial_audit_pytest_skipped"
            ],
        },
        "G_PROD_08": {
            "cargo_test_release_failures": reg["cargo_test_release_failures"],
            "cargo_test_release_passed_min": reg["cargo_test_release_passed"],
            "cargo_test_idea_foundry_failures": reg["cargo_test_idea_foundry_failures"],
            "pytest_full_suite_failures": reg["pytest_full_suite_failures"],
            "historical_replay_220_inputs_pass": reg[
                "historical_replay_220_inputs_pass"
            ],
            "provenance_skeleton_files_untouched": reg[
                "provenance_skeleton_files_untouched"
            ],
        },
    }

    results = {}
    failed_clauses = []
    for gid, gspec in spec["gates"].items():
        clauses_out = {}
        gate_ok = True
        for cname, cspec in gspec["clauses"].items():
            obs = observed_map[gid][cname]
            ok = check_clause(obs, cspec["op"], cspec["value"])
            clauses_out[cname] = {
                "observed": obs,
                "op": cspec["op"],
                "threshold": cspec["value"],
                "passed": ok,
            }
            if not ok:
                gate_ok = False
                failed_clauses.append(
                    f"{gid}.{cname}: observed={obs} not {cspec['op']} {cspec['value']}"
                )
        results[gid] = {
            "title": gspec["title"],
            "passed": gate_ok,
            "verdict": "PASS" if gate_ok else "FAIL",
            "clauses": clauses_out,
        }

    all_pass = all(v["passed"] for v in results.values())
    report = {
        "schema": "origin173_gate_report_c08/v1",
        "spec_path": str(PROD_SPEC.relative_to(ROOT)),
        "spec_sha256": digest(PROD_SPEC),
        "binary_sha256": digest(BIN),
        "all_8_gates_pass": all_pass,
        "gates_passed_count": sum(1 for v in results.values() if v["passed"]),
        "gates_total_count": len(results),
        "failed_clauses": failed_clauses,
        "gates": results,
    }
    (D / "gate_report173.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    for gid, v in results.items():
        print(f"  [{v['verdict']:4s}] {gid}: {v['title']}")
    if failed_clauses:
        print("FAILED CLAUSES:")
        for fc in failed_clauses:
            print("  -", fc)
    print(
        f"GATE VERIFIER SUMMARY: {report['gates_passed_count']}/{report['gates_total_count']} PASS (all_8_gates_pass={all_pass})"
    )


if __name__ == "__main__":
    main()
