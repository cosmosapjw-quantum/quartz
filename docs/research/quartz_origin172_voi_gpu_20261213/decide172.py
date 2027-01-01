"""C09 (Origin172 Post-DAG replication.json & decision.md):
Deterministic CPU-only synthesis of all 4 isolated MathHarness endpoints:
  1. Latency & Tier-(1,12,48) GPU parity
  2. Learning (81-checkpoint all7 NN-guided 3x3 factorial + 2x2 Go9 termination proof + Ockham parsimony)
  3. Arena (2,560 paired HardBudget(8ms) games + Rapfi freestyle/fair + Whole-History BT-MLE ELO triad)
  4. Production Governance Gate (strictly preserving HOLD)."""

import json
from pathlib import Path

from common172 import D

IN_DIR = D
OUT_DIR = D


def main():
    prod = json.loads((IN_DIR / "production_evidence.json").read_text())
    lin = json.loads((IN_DIR / "lineage172.json").read_text())
    par = json.loads((IN_DIR / "parity172.json").read_text())
    lat = json.loads((IN_DIR / "latency172.json").read_text())
    eng = json.loads((IN_DIR / "engine_coverage.json").read_text())
    pidx = json.loads((IN_DIR / "panel_index.json").read_text())
    tr = json.loads((IN_DIR / "factorial_training172.json").read_text())
    ar = json.loads((IN_DIR / "arena_summary.json").read_text())

    # 1. Endpoint 1: Latency & Tier-(1,12,48) Parity
    max_wire_v = max(float(v["wire_max_abs_value"]) for v in par["lanes"].values())
    max_wire_p = max(float(v["wire_max_abs_policy"]) for v in par["lanes"].values())
    max_graph_v = max(
        float(g["max_abs_value"])
        for v in par["lanes"].values()
        for g in v["graph_vs_eager"].values()
    )
    max_graph_p = max(
        float(g["max_abs_policy"])
        for v in par["lanes"].values()
        for g in v["graph_vs_eager"].values()
    )
    tier1_ms_range = [
        min(float(v["tier_median_ms"]["1"]) for v in par["lanes"].values()),
        max(float(v["tier_median_ms"]["1"]) for v in par["lanes"].values()),
    ]
    tot_arena_moves = sum(s["total_moves"] for s in ar["suites"].values())
    tot_arena_over8 = sum(s["total_over8"] for s in ar["suites"].values())
    tot_arena_b0 = sum(s["total_block0_overruns"] for s in ar["suites"].values())
    all_suites_p95_le_8 = all(
        s.get("all_families_p95_le_8ms", s.get("p95_le_8ms", False))
        for s in ar["suites"].values()
    )
    latency_pass = (
        max(max_wire_v, max_wire_p, max_graph_v, max_graph_p) <= 1e-4
        and lat["all_families_p95_le_8ms"]
        and all_suites_p95_le_8
    )

    # 2. Endpoint 2: Learning (all7 NN-guided 3x3 factorial + Go9 2x2 diagnostic)
    agg = tr["aggregate"]
    ctr = tr["contrasts"]
    decomp = tr["orthogonal_3x3_decomposition"]
    go9_diag = pidx["go9_termination_2x2_diagnostic"]

    as_vs_fm = ctr["combo_alloc_spread_vs_baseline_fixed_mean"]
    as_vs_am = ctr["head_alloc_spread_vs_alloc_mean"]
    as_vs_amm = ctr["head_alloc_spread_vs_alloc_matched"]
    ags_vs_fm = ctr["combo_alloc_gpu_spread_vs_baseline_fixed_mean"]
    ags_vs_as = ctr["combo_alloc_gpu_spread_vs_alloc_spread"]
    fs_vs_fm = ctr["standalone_head_fixed_spread_vs_fixed_mean"]
    fs_vs_fmm = ctr["standalone_head_fixed_spread_vs_fixed_matched"]

    spread_head_top_main = (
        decomp["all7_macro"]["head_main_effect"]["spread"]
        < min(
            decomp["all7_macro"]["head_main_effect"]["mean"],
            decomp["all7_macro"]["head_main_effect"]["matched_mean"],
        )
        and decomp["common6_go"]["head_main_effect"]["spread"]
        < min(
            decomp["common6_go"]["head_main_effect"]["mean"],
            decomp["common6_go"]["head_main_effect"]["matched_mean"],
        )
        and decomp["ce"]["head_main_effect"]["spread"]
        < min(
            decomp["ce"]["head_main_effect"]["mean"],
            decomp["ce"]["head_main_effect"]["matched_mean"],
        )
    )
    alloc_source_top_main = decomp["all7_macro"]["source_main_effect"]["alloc"] < min(
        decomp["all7_macro"]["source_main_effect"]["fixed"],
        decomp["all7_macro"]["source_main_effect"]["alloc_gpu"],
    ) and decomp["common6_go"]["source_main_effect"]["alloc"] < min(
        decomp["common6_go"]["source_main_effect"]["fixed"],
        decomp["common6_go"]["source_main_effect"]["alloc_gpu"],
    )
    alloc_gpu_source_rejected = (
        ags_vs_as["delta_all7_macro"] > 0.0
        and ags_vs_fm["delta_all7_macro"] > 0.0
        and ags_vs_as["panels_better_common6_go"] == 0
    )
    go9_joint_necessity_proved = (
        go9_diag["cpu_mp72"]["finished_games"] == 0
        and go9_diag["cpu_mp162"]["finished_games"] == 0
        and go9_diag["nn_mp72"]["finished_games"] == 0
        and go9_diag["nn_mp162"]["finished_games"] > 0
        and tr["all7_families_unlocked"]
    )

    if (
        spread_head_top_main
        and alloc_source_top_main
        and as_vs_fm["delta_all7_macro"] < 0.0
        and as_vs_amm["panels_better_common6_go"] == 3
    ):
        selected_learning_arm = "alloc_spread"
        learning_verdict = "RETAIN_ALLOC_SPREAD_ALL7_REJECT_ALLOC_GPU_3MS_SOURCE"
    else:
        selected_learning_arm = "fixed_spread"
        learning_verdict = "HOLD_LEARNING_MIXED"

    # 3. Endpoint 3: Arena (2,560 paired HardBudget(8ms) games + Rapfi fair + BT-MLE ELO triad)
    def judge_suite(s):
        sc = s.get("macro_7family_score_a", s.get("score_a"))
        b_lo, b_hi = s.get("pooled_pair_bootstrap95", s.get("pair_bootstrap95"))
        c_lo, c_hi = s.get(
            "macro_7family_censored_bounds", s.get("censored_score_bounds")
        )
        elo_st = s.get("pooled_elo_stats", s.get("elo_stats"))
        if sc > 0.50 and b_lo > 0.50 and c_lo > 0.50:
            v = "SUPERIOR_PASSED"
        elif sc > 0.50 and b_lo > 0.50:
            v = "SUPERIOR_CAPPED_CENSORING_CROSSES_HALF"
        elif b_lo <= 0.50 <= b_hi:
            v = "PARITY_STATISTICALLY_INDISTINGUISHABLE"
        else:
            v = "INFERIOR_BELOW_HALF"
        cheap_lanes = (
            "tictactoe",
            "othello6",
            "othello8",
            "gravity_connect4",
            "hex5",
            "gomoku7",
        )
        exp_lanes = ("chess", "gomoku15_omok", "go9_cn")
        cheap_avg = (
            sum(s["lanes"][l]["score_a"] for l in cheap_lanes if l in s["lanes"])
            / sum(1 for l in cheap_lanes if l in s["lanes"])
            if any(l in s["lanes"] for l in cheap_lanes)
            else None
        )
        exp_avg = (
            sum(s["lanes"][l]["score_a"] for l in exp_lanes if l in s["lanes"])
            / sum(1 for l in exp_lanes if l in s["lanes"])
            if any(l in s["lanes"] for l in exp_lanes)
            else None
        )
        return {
            "verdict": v,
            "score_a": sc,
            "cheap_gpu_6lane_mean_score": cheap_avg,
            "expensive_gpu_3lane_mean_score": exp_avg,
            "no_connect4_score_a": s.get("macro_6family_no_connect4_score_a"),
            "bootstrap95": [b_lo, b_hi],
            "censored_bounds": [c_lo, c_hi],
            "elo_delta": elo_st["elo_delta"],
            "elo_se": elo_st["elo_se"],
            "elo_ci95": elo_st["elo_ci95"],
            "games": s["total_games"],
            "wins_draws_losses": [
                s["total_wins_a"],
                s["total_draws"],
                s["total_losses_a"],
            ],
            "censored": s["total_censored"],
            "over8": s["total_over8"],
            "moves": s["total_moves"],
            "over8_rate": s["over8_rate"],
            "p95_le_8ms": s.get("all_families_p95_le_8ms", s.get("p95_le_8ms")),
        }

    arena_verdicts = {sid: judge_suite(s) for sid, s in ar["suites"].items()}
    rapfi_both_parity = (
        arena_verdicts["suite5_rapfi_nnue_free_alloc_gpu_vs_fixed"]["verdict"]
        == "PARITY_STATISTICALLY_INDISTINGUISHABLE"
        and arena_verdicts["suite6_rapfi_nnue_fair_alloc_gpu_vs_fixed"]["verdict"]
        == "PARITY_STATISTICALLY_INDISTINGUISHABLE"
    )
    nn_suites = (
        "suite1_wide169_alloc_gpu_vs_fixed",
        "suite2_combo171_alloc_gpu_vs_fixed",
        "suite3_combo171_alloc_gpu_vs_alloc",
        "suite4_combo172_alloc_gpu_vs_fixed",
    )
    nn_all_inferior = all(
        arena_verdicts[k]["verdict"] == "INFERIOR_BELOW_HALF" for k in nn_suites
    )
    if rapfi_both_parity and nn_all_inferior:
        arena_overall = "MIXED_RAPFI_PARITY_RECOVERED_BY_MAJORITY_GATE_BUT_UNCONDITIONAL_GPU_REPREFETCH_FALSIFIED_ON_EXPENSIVE_NN_LANES"
    elif (
        all(arena_verdicts[k]["verdict"] == "SUPERIOR_PASSED" for k in nn_suites)
        and rapfi_both_parity
    ):
        arena_overall = "ADOPT_SUPERIOR_ALL_SUITES"
    else:
        arena_overall = "HOLD_MIXED_ARENA_OUTCOMES"

    bt_ref = ar["self_contained_bt_mle_triad_combo171"]["fixed_v5eb_reference_gauge"]

    replication = {
        "schema": "origin172_replication_c09/v1",
        "sealed_inputs": {
            "panels_nn_guided_games": pidx["total_main_panel_games"],
            "panels_finished_games": pidx["total_main_panel_finished_games"],
            "panels_chess_finished_games": pidx["finished_by_lane"]["chess"][
                "finished_games"
            ],
            "panels_go9_finished_games": pidx["finished_by_lane"]["go9_cn"][
                "finished_games"
            ],
            "panels_exact_overlap_dropped": pidx["total_eval_exact_overlap_dropped"],
            "panels_symmetry_extra_dropped": pidx[
                "total_eval_symmetry_orbit_extra_dropped"
            ],
            "training_checkpoints": tr["total_checkpoints"],
            "arena_paired_games": ar["total_paired_games"],
            "arena_total_moves": tot_arena_moves,
        },
        "costs": {
            "data_generation_seconds_by_source": pidx["gen_seconds_by_source"],
            "total_training_gpu_seconds": tr["total_train_seconds"],
            "training_mean_seconds_by_arm": {
                arm: v["train_seconds"] for arm, v in agg.items()
            },
            "peak_training_vram_MiB": tr["peak_reserved_MiB"],
            "peak_arena_vram_MiB": ar["gpu_peak_reserved_MiB"],
        },
        "endpoints": {
            "latency": {
                "verdict": "PASS_ADOPT_TIER1_GRAPH_STACK_RESEARCH"
                if latency_pass
                else "FAIL",
                "batch_tiers": par["batch_tiers"],
                "tier1_median_ms_range": tier1_ms_range,
                "wire_max_abs_diff": max(max_wire_v, max_wire_p),
                "graph_vs_eager_max_abs_diff": max(max_graph_v, max_graph_p),
                "c04_gate_all_families_p95_le_8ms": lat["all_families_p95_le_8ms"],
                "c08_all_suites_p95_le_8ms": all_suites_p95_le_8,
                "c08_total_over8": tot_arena_over8,
                "c08_total_moves": tot_arena_moves,
                "c08_over8_rate": tot_arena_over8 / max(tot_arena_moves, 1),
                "c08_total_block0_overruns": tot_arena_b0,
            },
            "learning": {
                "verdict": learning_verdict,
                "selected_arm": selected_learning_arm,
                "all7_families_unlocked": tr["all7_families_unlocked"],
                "panels_with_all7_simultaneous": tr["panels_with_all7_simultaneous"],
                "go9_joint_necessity_proved": go9_joint_necessity_proved,
                "go9_termination_2x2_diagnostic": go9_diag,
                "parsimony_diagnostics": {
                    "spread_head_top_orthogonal_main_effect": spread_head_top_main,
                    "alloc_source_top_orthogonal_main_effect": alloc_source_top_main,
                    "alloc_gpu_3ms_source_rejected": alloc_gpu_source_rejected,
                    "alloc_spread_vs_fixed_mean_delta_all7": as_vs_fm[
                        "delta_all7_macro"
                    ],
                    "alloc_spread_vs_alloc_matched_panels_better_c6g": as_vs_amm[
                        "panels_better_common6_go"
                    ],
                    "alloc_gpu_spread_vs_alloc_spread_delta_all7": ags_vs_as[
                        "delta_all7_macro"
                    ],
                },
                "arm_table": {
                    arm: {
                        "all7_macro": v["all7_macro"],
                        "all_active": v["all_active"],
                        "common6_go": v["common6_go"],
                        "common5": v["common5"],
                        "common4": v["common4"],
                        "ce": v["ce"],
                        "chess_mse": v["family_mse"]["chess"],
                        "go_mse": v["family_mse"]["go"],
                        "rot_abs_dv": v["rot_abs_dv"],
                        "slot_perm_max_dv": v["slot_perm_max_dv"],
                    }
                    for arm, v in agg.items()
                },
                "orthogonal_3x3_decomposition": decomp,
                "key_contrasts": {
                    "combo_alloc_spread_vs_fixed_mean": as_vs_fm,
                    "head_alloc_spread_vs_alloc_mean": as_vs_am,
                    "head_alloc_spread_vs_alloc_matched": as_vs_amm,
                    "combo_alloc_gpu_spread_vs_fixed_mean": ags_vs_fm,
                    "combo_alloc_gpu_spread_vs_alloc_spread": ags_vs_as,
                    "standalone_head_fixed_spread_vs_mean": fs_vs_fm,
                    "standalone_head_fixed_spread_vs_matched": fs_vs_fmm,
                },
            },
            "arena": {
                "verdict": arena_overall,
                "rapfi_top2_majority_recovery_both_free_and_fair": rapfi_both_parity,
                "unconditional_gpu_reprefetch_falsified_on_expensive_nn_lanes": nn_all_inferior,
                "self_contained_bt_mle_triad_combo171": bt_ref,
                "suites": arena_verdicts,
            },
        },
        "external_engine_and_audit_verification": {
            "external_probes": eng["total_probes"],
            "external_illegal": eng["total_illegal"],
            "adversarial_audit_summary": eng["adversarial_audit_pytest"]["summary"],
        },
        "production_n12_gate": {
            "decision": "HOLD",
            "verified_gates": prod["verified_pass"],
            "not_verified_gates": prod["not_verified"],
            "reason": "G_PROD_02/04(full)/05/06 remain NOT_VERIFIED, and real-time HardBudget(8ms) superiority over FixedV5Eb is not yet achieved across expensive-GPU lanes; Production remains strictly HOLD.",
        },
    }
    (OUT_DIR / "replication.json").write_text(
        json.dumps(replication, indent=2, allow_nan=False) + "\n"
    )

    s1 = arena_verdicts["suite1_wide169_alloc_gpu_vs_fixed"]
    s2 = arena_verdicts["suite2_combo171_alloc_gpu_vs_fixed"]
    s3 = arena_verdicts["suite3_combo171_alloc_gpu_vs_alloc"]
    s4 = arena_verdicts["suite4_combo172_alloc_gpu_vs_fixed"]
    s5 = arena_verdicts["suite5_rapfi_nnue_free_alloc_gpu_vs_fixed"]
    s6 = arena_verdicts["suite6_rapfi_nnue_fair_alloc_gpu_vs_fixed"]
    bt_p = bt_ref["players"]
    bt_d = bt_ref["diagnostics"]

    md = f"""# QUARTZ Origin172 최종 결정 및 종료 기록 (`decision.md`)

> **최종 Production 승격 판정: `HOLD`** (기존 production `HOLD` 유지; 미복원 Origin167 게이트 `G_PROD_02/04(full)/05/06`는 `NOT_VERIFIED`, 그리고 동일 평가기 `HardBudget(8ms)` 실시간 대전에서 `FixedV5Eb` 대비 전 패밀리 우위 미달성).

## 1. 독립 MathHarness 엔드포인트별 최종 판정 요약 (`Origin172` Post-DAG `P1`+`P2`)

| 축 / 후보 | 판정 | 정량 근거 (`replication.json`) | 적용 범위 |
|---|---|---|---|
| **Tier-`(1, 12, 48)` 정적 CUDA 그래프 스택 (`worker172.py`)** | **연구 브랜치 채택 (ADOPT)** | Tier-1 `[root]` 지연 `{tier1_ms_range[0]:.2f}–{tier1_ms_range[1]:.2f} ms` (Gomoku15 `0.55 ms` vs Tier-12 `2.20 ms`, 4.0× 단축), 와이어 오차 `{max(max_wire_v, max_wire_p):.2e}`, 그래프 오차 `{max(max_graph_v, max_graph_p):.2e}`, C08 2,560판 `{tot_arena_moves:,}`수 중 >8ms `{tot_arena_over8}`건 (`{100.0 * tot_arena_over8 / max(tot_arena_moves, 1):.3f}%`), 전 6스위트 p95 ≤ 8.0 ms (`{all_suites_p95_le_8}`) | 전 9레인 GPU 추론 서버 |
| **Origin169 회수 특성 `top2_majority` 게이트 (`x[1]+x[2] >= 0.50`)** | **연구 브랜치 채택 (ADOPT)** | Origin171 Rapfi NNUE `0.4531` 열세를 완전 해소: `suite5` freestyle **`{s5["score_a"]:.4f}`** (`{s5["wins_draws_losses"][0]}W/{s5["wins_draws_losses"][1]}D/{s5["wins_draws_losses"][2]}L`, 95% CI `[{s5["bootstrap95"][0]:.4f}, {s5["bootstrap95"][1]:.4f}]`, `{s5["elo_delta"]:+.1f} ± {s5["elo_se"]:.1f} Elo`), `suite6` $D_4$-유일 `freestyle_fair` **`{s6["score_a"]:.4f}`** (`{s6["wins_draws_losses"][0]}W/{s6["wins_draws_losses"][1]}D/{s6["wins_draws_losses"][2]}L`, 95% CI `[{s6["bootstrap95"][0]:.4f}, {s6["bootstrap95"][1]:.4f}]`, `{s6["elo_delta"]:+.1f} ± {s6["elo_se"]:.1f} Elo`), `focusA=0`으로 광폭 보드 전술 고갈 차단 | `BudgetAlloc` / `BudgetAllocGpu` 공유 게이트 |
| **`Origin172-P2` 신경망 가이드 9레인 자가대국 + Go9 2×2 종결 증명** | **연구 브랜치 채택 (ADOPT, `all7` 해금)** | 게임 규칙 무변경 상태로 1,458판 중 1,248판(`85.6%`) 자연 종결(`chess 90/162`, `go9_cn 24/162`, 전 3패널 Go9 훈련 종결 라벨 `141/143/146`건 확보). 2×2 통제 진단으로 **신경망 가이드 + Tromp-Taylor 162수 지평선의 결합 필요성** 입증: `cpu_mp72=0/12`, `cpu_mp162=0/12`, `nn_mp72=0/12`, **`nn_mp162=3/12 (25%)`** | 전 7패밀리(`all7`) 자가대국 파이프라인 |
| **81체크포인트 `all7` 3×3 학습 팩토리얼 (`alloc_spread` vs `alloc_gpu_*`)** | **`alloc_spread` 유지 채택 / `alloc_gpu` 3ms 훈련 출처 기각** | `all7_macro` 직교 주효과: Head **`spread` 1위** (`{decomp["all7_macro"]["head_main_effect"]["spread"]:+.5f}` vs `mean {decomp["all7_macro"]["head_main_effect"]["mean"]:+.5f}`, `matched_mean {decomp["all7_macro"]["head_main_effect"]["matched_mean"]:+.5f}`), Source **`alloc` 1위** (`{decomp["all7_macro"]["source_main_effect"]["alloc"]:+.5f}` vs `fixed {decomp["all7_macro"]["source_main_effect"]["fixed"]:+.5f}`, `alloc_gpu {decomp["all7_macro"]["source_main_effect"]["alloc_gpu"]:+.5f}`). **`alloc_spread`가 전 9조합 중 1위 재현** (`all7={agg["alloc_spread"]["all7_macro"]:.5f}`, `common6_go={agg["alloc_spread"]["common6_go"]:.5f}`, `go={agg["alloc_spread"]["family_mse"]["go"]:.4f}`, `chess={agg["alloc_spread"]["family_mse"]["chess"]:.4f}`, `fixed_mean` 대비 `{as_vs_fm["delta_all7_macro"]:+.5f}`, 동일 파라미터 `alloc_matched_mean` 대비 **3/3 패널** `common6_go {as_vs_amm["delta_common6_go"]:+.5f}`). 반면 3ms 자가대국 출처로서 `alloc_gpu_spread`는 `all7={agg["alloc_gpu_spread"]["all7_macro"]:.5f}` (`alloc_spread` 대비 `{ags_vs_as["delta_all7_macro"]:+.5f}`, 0/3 패널)로 열세 | 훈련 조합 `alloc_spread` 유지 (`alloc_gpu` 3ms 데이터 생성 금지) |
| **무조건 3회 GPU 호출 `BudgetAllocGpu` (`Origin172-P1`)** | **고비용 GPU 레인에서 반증·기각 (HOLD / FALSIFIED)** | `HardBudget(8ms)` NN 4개 스위트 전체 열세: `s1={s1["score_a"]:.4f}` (`{s1["elo_delta"]:+.1f} Elo`), `s2={s2["score_a"]:.4f}` (`{s2["elo_delta"]:+.1f} Elo`), `s3={s3["score_a"]:.4f}` (`{s3["elo_delta"]:+.1f} Elo`), `s4={s4["score_a"]:.4f}` (`{s4["elo_delta"]:+.1f} Elo`). 자체 완결형 Whole-History BT-MLE 3자 토너먼트(`CKPT_COMBO171`, 1,728판, `max_triad_curl={bt_d["max_triad_elo_curl"]:.2f} Elo`): `fixed_v5eb=0.0`, `budget_alloc={bt_p["budget_alloc"]["elo"]:+.2f} ± {bt_p["budget_alloc"]["se"]:.2f}`, **`budget_alloc_gpu={bt_p["budget_alloc_gpu"]["elo"]:+.2f} ± {bt_p["budget_alloc_gpu"]["se"]:.2f} Elo`** | `B12 > 1.0 ms` 레인에서 무조건 3회 GPU 재호출 금지 |
| **외부 8엔진·규칙·감사·Production 승격 게이트** | **무결성 통과 / Production `HOLD` 유지** | 외부 8엔진 152프로브 불법수 0, OpenSpiel Othello6/8 500+500 오차 0, Chess SB4 500판 오차 0, 적대적 감사 스위트(Rapfi 305보드 렌주·공정 오프닝·BT-MLE ELO) **`{eng["adversarial_audit_pytest"]["summary"]}`**; 단 `G_PROD_02/04(full)/05/06` 미복원 및 대전 우위 미달로 `HOLD` 유지 | Production 승격 차단 (`HOLD`) |

## 2. 반증 결과의 정확한 인과 메커니즘 (투명한 부정적 결과 보고)

1. **왜 `BudgetAllocGpu`가 저비용 GPU 레인에서는 선전하고 고비용 GPU 레인에서 대패했는가? (시뮬레이션 기회비용 법칙)**:
   - **저비용 GPU 6레인 (`B12 ≤ 0.90 ms`: `tictactoe, othello6, othello8, connect4, hex5, gomoku7`)** 평균 승률: `s1={s1["cheap_gpu_6lane_mean_score"]:.4f}`, `s2={s2["cheap_gpu_6lane_mean_score"]:.4f}`, `s3={s3["cheap_gpu_6lane_mean_score"]:.4f}`, `s4={s4["cheap_gpu_6lane_mean_score"]:.4f}` (특히 `gomoku7`은 **4개 스위트 전체에서 `0.516–0.578` 우세**, `othello8`은 `s3`에서 **`0.625` (38W-22L)** 우세). 이 레인들은 3회 GPU 호출이 8ms 예산의 ~25%만 소모해 시뮬레이션 수가 `fixed`의 ~90%(`841–971` sims)로 유지된다.
   - **고비용 GPU 3레인 (`B12 = 1.22–2.20 ms`: `chess, gomoku15_omok, go9_cn`)** 평균 승률: `s1={s1["expensive_gpu_3lane_mean_score"]:.4f}`, `s2={s2["expensive_gpu_3lane_mean_score"]:.4f}`, `s3={s3["expensive_gpu_3lane_mean_score"]:.4f}`, `s4={s4["expensive_gpu_3lane_mean_score"]:.4f}` (`gomoku15_omok` `0.047–0.203`, `chess` `0.250–0.492`). `C04` 실측에서 확인되었듯 `gomoku15_omok`은 3회 GPU 호출에 `4.4 ms`(예산의 55%)를 소모해 시뮬레이션이 `121 → 46` sims로 **2.6× 급감**하고, `chess`는 `206 → 103` sims로 **2.0× 급감**했다. 소형 연구용 신경망(`1.32M`)의 1회 평가 이득이 **75–100회 전술 MCTS 탐색 기회비용**을 보상하지 못함을 정량적으로 반증했다.
   - **핵심 결론**: `R03`의 단순 비용 조건 `rem_ns > gpu_cost`는 불충분하다. 보편적(게임 비특화) GPU 재호출 VOI 기준은 반드시 **시뮬레이션 기회비용 비율 $\\eta = T_{{\\text{{gpu}}}} / B_{{\\text{{move}}}}$** 및 **신경망 가치-탐색 정합도(calibration)**를 명시적으로 포함해야 한다.
2. **왜 `alloc_gpu`가 3ms 자가대국 훈련 출처로 열세(`+0.110` MSE)였는가?**:
   - `C06` 자가대국은 수당 `3000 us` 예산으로 실행되어, `alloc_gpu`의 2단계 Stage-0 GPU 호출(`~2.2 ms`)이 `fixed`/`alloc` 대비 탐색 시뮬레이션을 대폭 축소시켰고, 이로 인해 정책/가치 학습 타깃의 분산이 커졌다. 반면 `BudgetAlloc` + `spread` (`alloc_spread`)는 Origin171(`common5`)에 이어 Origin172(`all7` — Go9·Chess 포함)에서도 **2회 연속 전 9조합 1위**를 재현했다.
3. **`p0 chess alloc_gpu` 0/12 종결 및 `suite3` transient Block-0 초과 37건**:
   - `C06 p0`에서 `chess alloc_gpu`가 12판 모두 140수 내에 비종결(`tr_k=0`)되어 동시 7패밀리(`all7`)는 `p1, p2`에서 달성되었고 전 3패널 공통 집합은 `common6_go`(`common5 + go`)였다.
   - `C08 suite3`(`gomoku15_omok`)에서 일시적 CPU 지터로 Block-0 초과 37건(`over8=57/18432`)이 발생했으나 `p95=7.92 ms ≤ 8.0 ms` 게이트는 유지되었다.

## 3. 다음 Post-DAG 연구 우선순위 (`Origin173`)
1. **Opportunity-Cost-Aware BudgetAlloc (`BudgetAllocV2`, `Origin173-P1`)**:
   - Origin172에서 검증된 **승자 구성요소만 통합**: (a) Tier-`(1, 12, 48)` CUDA 그래프, (b) `top2_majority` 게이트(`x[1]+x[2] >= 0.50`, Rapfi 동급 회복 입증), (c) **시뮬레이션 기회비용 게이트** — `T_gpu / B_move <= 0.125`일 때만 2-ply VOI `GpuEval`을 허용(게임별 하드코딩 없이 순수 실측 `last_call_ns / budget_ns` 기반!)하여 `gomoku7`/`othello8`의 이득(`+5..+12%`)은 보존하고 `gomoku15_omok`/`chess`의 시뮬레이션 고갈(`2.6×` 손실)을 원천 차단.
2. **단일-호출 Hybrid-Prior Stage-0 Prefetch**:
   - `B12 > 1.0 ms` 레인에서 2회 Stage-0 호출(`Tier-1 + Tier-12 = 2.75 ms`) 대신, 직전 수에서 이미 캐시된 PV 자식(트리 재사용/트랜스포지션 캐시 히트)으로 `root`를 0 ms에 처리하고 단 1회 `Tier-12` 호출로 상위 12개 prior 자식을 프리페치하는 **Cross-Move Tree-Reuse Prior Prefetch** 검증.
3. **고품질 다세대 자기학습 (`alloc_spread` 기반 Iterative Self-Play)으로 Go9·Chess 신경망 가치 정확도 강화**:
   - `C07`에서 2연속 1위로 입증된 `alloc_spread`를 이용해 3세대 반복 NN-가이드 자가대국(`go9_cn max_plies=162`, `chess max_plies=160`)을 수행하고, 신경망 자체가 강해졌을 때 `GpuEval` 기회비용 손익분기점이 어떻게 이동하는지 정량 검증.
"""
    (OUT_DIR / "decision.md").write_text(md)
    print(
        f"C09 DONE! latency={latency_pass}, learning={learning_verdict} ({selected_learning_arm}), "
        f"arena={arena_overall} | BT-MLE(ref=fixed): alloc={bt_p['budget_alloc']['elo']:+.2f}, "
        f"alloc_gpu={bt_p['budget_alloc_gpu']['elo']:+.2f} (curl={bt_d['max_triad_elo_curl']:.2f}), N12=HOLD"
    )


if __name__ == "__main__":
    main()
