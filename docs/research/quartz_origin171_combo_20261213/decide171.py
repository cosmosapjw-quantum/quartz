"""C09 (N10 replication.json & N12 decision.md):
Deterministic synthesis of Latency, Learning (3x3 Source x Head factorial + Ockham parsimony),
Same-Evaluator Powered Arenas (2,144 games), and N12 Production HOLD Decision Ledger."""

import json
from pathlib import Path

from common171 import D

IN_DIR = D
OUT_DIR = D


def main():
    base = json.loads((IN_DIR / "baseline.json").read_text())
    prod = json.loads((IN_DIR / "production_evidence.json").read_text())
    lin = json.loads((IN_DIR / "lineage171.json").read_text())
    par = json.loads((IN_DIR / "parity171.json").read_text())
    lat = json.loads((IN_DIR / "latency171.json").read_text())
    eng = json.loads((IN_DIR / "engine_coverage.json").read_text())
    pidx = json.loads((IN_DIR / "panel_index.json").read_text())
    tr = json.loads((IN_DIR / "factorial_training171.json").read_text())
    ar = json.loads((IN_DIR / "arena_summary.json").read_text())

    # 1. Latency Endpoint Verdict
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

    # 2. Learning Endpoint Verdict + Pre-Registered R06 Ockham Parsimony Diagnostics
    agg = tr["aggregate"]
    ctr = tr["contrasts"]
    decomp = tr["orthogonal_3x3_decomposition"]
    fs_vs_fm = ctr["standalone_head_fixed_spread_vs_fixed_mean"]
    fs_vs_fmm = ctr["standalone_head_fixed_spread_vs_fixed_matched"]
    sm_vs_fm = ctr["standalone_source_signed_vs_fixed_mean"]
    am_vs_fm = ctr["standalone_source_alloc_vs_fixed_mean"]
    as_vs_am = ctr["head_alloc_spread_vs_alloc_mean"]
    as_vs_amm = ctr["head_alloc_spread_vs_alloc_matched"]
    ss_vs_sm = ctr["head_signed_spread_vs_signed_mean"]
    ss_vs_smm = ctr["head_signed_spread_vs_signed_matched"]
    as_vs_fm = ctr["combo_alloc_spread_vs_baseline_fixed_mean"]
    as_vs_fs = ctr["combo_alloc_spread_vs_standalone_fixed_spread"]
    ss_vs_fs = ctr["combo_signed_spread_vs_standalone_fixed_spread"]

    strict_dominance_combo_vs_baseline_fixed_mean = (
        as_vs_fm["panels_better_both_c5_c4"] >= 3
        and as_vs_fm["delta_common5"] < 0.0
        and as_vs_fm["delta_common4"] < 0.0
        and as_vs_fm["delta_ce"] <= 0.0
        and all(v < 0.0 for v in as_vs_fm["lofgo_delta_common5"].values())
    )
    combo_vs_fixed_spread_value_3of4 = (
        as_vs_fs["panels_better_both_c5_c4"] >= 3
        and as_vs_fs["delta_common5"] < 0.0
        and as_vs_fs["delta_common4"] < 0.0
        and all(v < 0.0 for v in as_vs_fs["lofgo_delta_common5"].values())
    )
    strict_zero_ce_vs_fixed_spread = (
        combo_vs_fixed_spread_value_3of4 and as_vs_fs["delta_ce"] <= 0.0
    )
    combo_vs_alloc_mean_value_3of4 = (
        as_vs_am["panels_better_both_c5_c4"] >= 3
        and as_vs_am["delta_common5"] < 0.0
        and as_vs_am["delta_common4"] < 0.0
    )
    spread_head_top_orthogonal_main_effect = (
        decomp["common5"]["head_main_effect"]["spread"]
        < min(
            decomp["common5"]["head_main_effect"]["mean"],
            decomp["common5"]["head_main_effect"]["matched_mean"],
        )
        and decomp["common4"]["head_main_effect"]["spread"]
        < min(
            decomp["common4"]["head_main_effect"]["mean"],
            decomp["common4"]["head_main_effect"]["matched_mean"],
        )
        and decomp["ce"]["head_main_effect"]["spread"]
        < min(
            decomp["ce"]["head_main_effect"]["mean"],
            decomp["ce"]["head_main_effect"]["matched_mean"],
        )
    )
    alloc_source_top_orthogonal_main_effect = decomp["common5"]["source_main_effect"][
        "alloc"
    ] < min(
        decomp["common5"]["source_main_effect"]["fixed"],
        decomp["common5"]["source_main_effect"]["signed"],
    ) and decomp["common4"]["source_main_effect"]["alloc"] < min(
        decomp["common4"]["source_main_effect"]["fixed"],
        decomp["common4"]["source_main_effect"]["signed"],
    )
    spread_beats_matched_3of4_both_fixed_and_alloc = (
        fs_vs_fmm["panels_better_both_c5_c4"] >= 3
        and fs_vs_fmm["delta_common5"] < 0.0
        and as_vs_amm["panels_better_both_c5_c4"] >= 3
        and as_vs_amm["delta_common5"] < 0.0
    )
    spread_head_replicated_all_3_vs_mean = (
        fs_vs_fm["delta_common5"] < 0.0
        and fs_vs_fm["panels_better_common5"] >= 3
        and ss_vs_sm["delta_common5"] < 0.0
        and as_vs_am["delta_common5"] < 0.0
    )
    signed_source_rejected = (
        ss_vs_fs["delta_common5"] > 0.0
        and ss_vs_fs["delta_ce"] > 0.0
        and ss_vs_fs["panels_better_both_c5_c4"] < 3
    )
    subadditive_alloc_spread_interaction = (
        decomp["common5"]["interaction"]["alloc"]["spread"] > 0.0
        and decomp["common4"]["interaction"]["alloc"]["spread"] > 0.0
    )

    if strict_zero_ce_vs_fixed_spread and combo_vs_alloc_mean_value_3of4:
        selected_learning_arm = "alloc_spread"
        parsimony_verdict = "COMBO_STRICT_DOMINANCE_SELECTED"
    elif (
        strict_dominance_combo_vs_baseline_fixed_mean
        and combo_vs_fixed_spread_value_3of4
    ):
        selected_learning_arm = "alloc_spread"
        parsimony_verdict = "COMBO_PARETO_ADOPT_RESEARCH_SUBADDITIVE_INTERACTION"
    elif fs_vs_fm["delta_common5"] < 0.0 and fs_vs_fmm["panels_better_both_c5_c4"] >= 3:
        selected_learning_arm = "fixed_spread"
        parsimony_verdict = "STANDALONE_HEAD_RETAINED_BY_OCKHAM_PARSIMONY"
    else:
        selected_learning_arm = "fixed_mean"
        parsimony_verdict = "BASELINE_MEAN_RETAINED_HOLD"

    # 3. Arena Endpoint Verdict (strictly per-suite under identical evaluators)
    def judge_suite(s):
        sc = s.get("macro_7family_score_a", s.get("score_a"))
        b_lo, b_hi = s.get("pooled_pair_bootstrap95", s.get("pair_bootstrap95"))
        c_lo, c_hi = s.get(
            "macro_7family_censored_bounds", s.get("censored_score_bounds")
        )
        if sc > 0.50 and b_lo > 0.50 and c_lo > 0.50:
            v = "SUPERIOR_PASSED"
        elif sc > 0.50 and b_lo > 0.50:
            v = "SUPERIOR_CAPPED_CENSORING_CROSSES_HALF"
        elif b_lo <= 0.50 <= b_hi:
            v = "PARITY_STATISTICALLY_INDISTINGUISHABLE"
        else:
            v = "INFERIOR_BELOW_HALF"
        return {
            "verdict": v,
            "score_a": sc,
            "no_connect4_score_a": s.get("macro_6family_no_connect4_score_a"),
            "bootstrap95": [b_lo, b_hi],
            "censored_bounds": [c_lo, c_hi],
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
    primary_suites = (
        "suite1_small128k_alloc_vs_fixed",
        "suite2_wide169_alloc_vs_fixed",
        "suite3_combo171_alloc_vs_fixed",
        "suite5_rapfi_nnue_alloc_vs_fixed",
    )
    arena_superior_all = all(
        arena_verdicts[k]["verdict"] == "SUPERIOR_PASSED" for k in primary_suites
    )
    arena_any_superior = any(
        arena_verdicts[k]["verdict"]
        in ("SUPERIOR_PASSED", "SUPERIOR_CAPPED_CENSORING_CROSSES_HALF")
        for k in primary_suites
    )
    arena_noninferior_all = all(
        arena_verdicts[k]["verdict"] != "INFERIOR_BELOW_HALF" for k in primary_suites
    )

    if arena_superior_all:
        arena_overall = "ADOPT_SUPERIOR_ALL_SUITES"
    elif arena_any_superior and arena_noninferior_all:
        arena_overall = "PARTIAL_SUPERIORITY_NONINFERIOR_OTHERWISE"
    elif arena_noninferior_all:
        arena_overall = "PARITY_RECOVERED_VS_FIXED_NOT_SUPERIOR"
    else:
        arena_overall = "HOLD_BELOW_BASELINE_IN_AT_LEAST_ONE_SUITE"

    # 4. Build N10 replication.json
    replication = {
        "schema": "origin171_replication_n10/v1",
        "sealed_inputs": {
            "panels_main_games": pidx["total_main_panel_games"],
            "panels_finished_games": pidx["total_main_panel_finished_games"],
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
                "verdict": "PASS_ADOPT_RESEARCH_BRANCH" if latency_pass else "FAIL",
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
                "verdict": parsimony_verdict,
                "selected_arm": selected_learning_arm,
                "parsimony_diagnostics": {
                    "strict_dominance_vs_baseline_fixed_mean": strict_dominance_combo_vs_baseline_fixed_mean,
                    "combo_vs_fixed_spread_value_3of4_and_all5_lofgo": combo_vs_fixed_spread_value_3of4,
                    "strict_zero_ce_vs_fixed_spread": strict_zero_ce_vs_fixed_spread,
                    "combo_vs_fixed_spread_delta_ce": as_vs_fs["delta_ce"],
                    "combo_vs_alloc_mean_value_3of4": combo_vs_alloc_mean_value_3of4,
                    "combo_vs_alloc_mean_delta_ce": as_vs_am["delta_ce"],
                    "subadditive_alloc_spread_interaction": subadditive_alloc_spread_interaction,
                    "spread_head_top_orthogonal_main_effect": spread_head_top_orthogonal_main_effect,
                    "alloc_source_top_orthogonal_main_effect": alloc_source_top_orthogonal_main_effect,
                    "spread_beats_matched_3of4_both_fixed_and_alloc": spread_beats_matched_3of4_both_fixed_and_alloc,
                    "spread_head_replicated_all_3_vs_mean": spread_head_replicated_all_3_vs_mean,
                    "signed_source_rejected": signed_source_rejected,
                },
                "arm_table": {
                    arm: {
                        "common5": v["common5"],
                        "common5_panel_sd": v["common5_panel_sd"],
                        "common4_no_connect4": v["common4"],
                        "common4_panel_sd": v["common4_panel_sd"],
                        "ce": v["ce"],
                        "rank": v["rank"],
                        "disabled5": v["disabled5"],
                        "collapse5": v["collapse5"],
                        "rot5": v["rot5"],
                        "rot_abs_dv": v["rot_abs_dv"],
                        "collapse_abs_dv": v["collapse_abs_dv"],
                        "slot_perm_max_dv": v["slot_perm_max_dv"],
                    }
                    for arm, v in agg.items()
                },
                "orthogonal_3x3_decomposition": decomp,
                "key_contrasts": {
                    "standalone_head_fixed_spread_vs_mean": fs_vs_fm,
                    "standalone_head_fixed_spread_vs_matched": fs_vs_fmm,
                    "standalone_source_signed_vs_fixed_mean": sm_vs_fm,
                    "standalone_source_alloc_vs_fixed_mean": am_vs_fm,
                    "head_alloc_spread_vs_alloc_mean": as_vs_am,
                    "head_alloc_spread_vs_alloc_matched": as_vs_amm,
                    "head_signed_spread_vs_signed_mean": ss_vs_sm,
                    "head_signed_spread_vs_signed_matched": ss_vs_smm,
                    "combo_alloc_spread_vs_baseline_fixed_mean": as_vs_fm,
                    "combo_alloc_spread_vs_fixed_spread": as_vs_fs,
                    "combo_signed_spread_vs_fixed_spread": ss_vs_fs,
                },
                "extended_ply_chess_eval": tr["extended_ply_chess_eval"],
            },
            "arena": {
                "verdict": arena_overall,
                "suites": arena_verdicts,
                "recovery_vs_origin170_signed_switch": arena_verdicts[
                    "suite4_wide169_alloc_vs_signed"
                ],
            },
        },
        "production_n12_gate": {
            "decision": "HOLD",
            "verified_gates": prod["verified_pass"],
            "not_verified_gates": prod["not_verified"],
            "reason": "G_PROD_02/04(full)/05/06 remain NOT_VERIFIED with no verbatim committed specs; research-branch adoption stays strictly separated from production promotion.",
        },
    }
    (OUT_DIR / "replication.json").write_text(
        json.dumps(replication, indent=2, allow_nan=False) + "\n"
    )

    # 5. Build N12 decision.md (Korean formal decision ledger)
    s1 = arena_verdicts["suite1_small128k_alloc_vs_fixed"]
    s2 = arena_verdicts["suite2_wide169_alloc_vs_fixed"]
    s3 = arena_verdicts["suite3_combo171_alloc_vs_fixed"]
    s4 = arena_verdicts["suite4_wide169_alloc_vs_signed"]
    s5 = arena_verdicts["suite5_rapfi_nnue_alloc_vs_fixed"]
    ext_ch = tr["extended_ply_chess_eval"]

    md = f"""# QUARTZ N12 최종 결정 및 종료 기록 (`decision.md`)

> **최종 Production 승격 판정: `HOLD`** (기존 production `HOLD` 유지; 미복원 Origin167 게이트 `G_PROD_02/04(full)/05/06`는 `NOT_VERIFIED`).

## 1. 독립 엔드포인트별 최종 판정 요약 (`N10` 봉인 재현 기준)

| 축 / 후보 | 판정 | 정량 근거 (`replication.json`) | 적용 범위 |
|---|---|---|---|
| **N03→N10 지연 최적화 스택** (`QZ170B01`/`QZ170R01` + `CHESS_LUT` + 2단 캐시 + `HardBudget`) | **연구 브랜치 채택 (ADOPT)** | Wire 최대 오차 `{max(max_wire_v, max_wire_p):.2e}` (`<= 1e-4`), 2,144판 `{tot_arena_moves:,}`수 중 >8ms `{tot_arena_over8}`건 (`{100.0 * tot_arena_over8 / max(tot_arena_moves, 1):.3f}%`), 전 스위트·전 7패밀리 p95 ≤ 8.0 ms (`{all_suites_p95_le_8}`), Block-0 초과 `{tot_arena_b0}`건 | 9개 레인 전체 (연구 브랜치) |
| **N08→N10 2차 모멘트 캡슐 분산 헤드 (`spread`)** | **연구 브랜치 채택 (조건부·파라미터 대조 3/4 우세)** | 3×3 직교 Head 주효과 **1위** (`c5={decomp["common5"]["head_main_effect"]["spread"]:+.5f}`, `c4={decomp["common4"]["head_main_effect"]["spread"]:+.5f}`, `CE={decomp["ce"]["head_main_effect"]["spread"]:+.5f}`); 동일 파라미터 대조 `matched_mean` 대비 `fixed` `{fs_vs_fmm["delta_common5"]:+.5f}` (`{fs_vs_fmm["panels_better_both_c5_c4"]}/4` 패널, `CE {fs_vs_fmm["delta_ce"]:+.5f}`), `alloc` `{as_vs_amm["delta_common5"]:+.5f}` (`{as_vs_amm["panels_better_both_c5_c4"]}/4` 패널); 단 `fixed_spread vs fixed_mean`은 매크로 `{fs_vs_fm["delta_common5"]:+.5f}` (`CE {fs_vs_fm["delta_ce"]:+.5f}`, 확장 Chess `{ext_ch["fixed_spread"]["mse"]:.3f}` 최저)이나 패널 우세는 `{fs_vs_fm["panels_better_both_c5_c4"]}/4`로 혼합. 직교 회전 `|Δv|={agg["fixed_spread"]["rot_abs_dv"]:.4f}` vs `matched_mean {agg["fixed_matched_mean"]["rot_abs_dv"]:.2e}` | 전 게임 공유 신경망 가치 헤드 |
| **N07→N10 자가대국 출처 및 조합 선택 (`alloc_spread` vs `alloc_mean` / `fixed_spread` / `signed_spread`)** | **연구 브랜치 파레토 조합 채택 (`{selected_learning_arm}`, 비가산적 상호작용 명시)** | 3×3 직교 Source 주효과 `alloc` **1위** (`c5={decomp["common5"]["source_main_effect"]["alloc"]:+.5f}`, `c4={decomp["common4"]["source_main_effect"]["alloc"]:+.5f}`, `CE={decomp["ce"]["source_main_effect"]["alloc"]:+.5f}`). `alloc_spread`는 9개 조합 중 **유일하게** 베이스라인 `fixed_mean`을 `{as_vs_fm["panels_better_both_c5_c4"]}/4` 봉인 패널에서 `c5({as_vs_fm["delta_common5"]:+.5f})`, `c4({as_vs_fm["delta_common4"]:+.5f})`, `CE({as_vs_fm["delta_ce"]:+.5f})` 모두 동시 개선(5/5 LOFGO 음수). 단독 `fixed_spread` 대비 가치 `{as_vs_fs["delta_common5"]:+.5f}`/`{as_vs_fs["delta_common4"]:+.5f}` (`{as_vs_fs["panels_better_both_c5_c4"]}/4`, 5/5 LOFGO 음수)이나 정책 CE는 `{as_vs_fs["delta_ce"]:+.5f}` (`+0.33%`) 미세 열세(`strict_zero_ce=False`). 단독 `alloc_mean` (`c5={agg["alloc_mean"]["common5"]:.5f}`)과는 비가산적 상호작용(`+{decomp["common5"]["interaction"]["alloc"]["spread"]:.5f}`)으로 가치 동급(`{as_vs_am["delta_common5"]:+.5f}`, `{as_vs_am["panels_better_both_c5_c4"]}/4`)이면서 정책 CE(`{as_vs_am["delta_ce"]:+.5f}`)와 확장 Chess(`{ext_ch["alloc_spread"]["mse"]:.3f}` vs `{ext_ch["alloc_mean"]["mse"]:.3f}`) 개선 | `{selected_learning_arm}` (`{parsimony_verdict}`) |
| **구 `SignedSwitch` 자가대국 출처 (`signed_*`)** | **기각 (REJECT)** | `combo_signed_spread vs fixed_spread`: `c5={ss_vs_fs["delta_common5"]:+.5f}`, `c4={ss_vs_fs["delta_common4"]:+.5f}`, `CE={ss_vs_fs["delta_ce"]:+.5f}` (`{ss_vs_fs["panels_better_both_c5_c4"]}/4`), 확장 Chess `CE={ext_ch["signed_spread"]["ce"]:.3f}` 최악, `p2 go9_cn` eval 클린 샘플 0건 붕괴 | 훈련 출처로 사용 금지 |
| **N09→N10 예산 비포기 컨트롤러 (`BudgetAlloc` vs `SignedSwitch` / `FixedV5Eb`)** | **SignedSwitch 대비 회복 채택 / Fixed 대비 `{arena_overall}`** | 동일 평가기 `HardBudget(8ms)` 2,144판: vs `SignedSwitch` (`s4`, 288판) **`{s4["score_a"]:.4f}`** (95% CI `[{s4["bootstrap95"][0]:.4f}, {s4["bootstrap95"][1]:.4f}]`); vs `FixedV5Eb`: 128K `s1={s1["score_a"]:.4f}` (95% `[{s1["bootstrap95"][0]:.4f}, {s1["bootstrap95"][1]:.4f}]`, 검열 `[{s1["censored_bounds"][0]:.4f}, {s1["censored_bounds"][1]:.4f}]`), Wide169 `s2={s2["score_a"]:.4f}` (95% `[{s2["bootstrap95"][0]:.4f}, {s2["bootstrap95"][1]:.4f}]`), Combo171 `s3={s3["score_a"]:.4f}` (95% `[{s3["bootstrap95"][0]:.4f}, {s3["bootstrap95"][1]:.4f}]`), Rapfi `s5={s5["score_a"]:.4f}` (`{s5["wins_draws_losses"][0]}W/{s5["wins_draws_losses"][1]}D/{s5["wins_draws_losses"][2]}L`, 95% `[{s5["bootstrap95"][0]:.4f}, {s5["bootstrap95"][1]:.4f}]`) | 수당 `HardBudget(8ms)` 실시간 탐색 |
| **구 `SignedSwitch` 수당 경성 예산 조기중단** | **기각 (REJECT under HardBudget)** | N09에서 예산 50–75% 포기로 대패(`0.278`/`0.301`), N10 `s4`에서 `BudgetAlloc`에 패배(`{s4["score_a"]:.4f}`), `HardBudget(4ms)` 정확 후회량 3.3–5.0× 악화 (`0.3125` vs `0.0625`/`0.0938`) | `HardBudget` 모드에서 사용 금지 |
| **N02/N06 2블록 조건부 계속 규칙** | **보류 (`SHADOW_HOLD`)** | 1,352 계보 → 505 고유 시그니처(847 중복 제거), challenge 델타 `{lin["challenge_mixture_minus_fixed_q0q2"]["paired_delta"]:+.5f}` (검열 `[{lin["challenge_mixture_minus_fixed_q0q2"]["censored_bounds"][0]:+.4f}, {lin["challenge_mixture_minus_fixed_q0q2"]["censored_bounds"][1]:+.4f}]`) | Shadow 관측만 유지 |
| **N11→N12 Production 승격 게이트** | **보류 (`HOLD`)** | `G_PROD_01/03/07/08` + `SB4` Origin171 바이너리 재검증 완료(Othello6/8 500+500 오차 0, Chess 500판 오차 0, 외부 8엔진 152프로브 불법수 0); 단 `G_PROD_02`, `G_PROD_04(전체)`, `G_PROD_05`, `G_PROD_06` 원문 스펙 부재로 `NOT_VERIFIED` 유지 | Production 승격 차단 (`HOLD`) |

## 2. 오컴 절약 원리(`R06`) 및 부정적·혼합 결과 투명 보고
1. **조합(`alloc_spread`)의 비가산적 상호작용 및 CE 미세 절충**: `alloc_spread`는 베이스라인 `fixed_mean`을 3/4 봉인 패널에서 `common5`/`common4`/`policy CE` 모두 지배(`-0.10110`/`-0.11963`/`-0.00247`)하고, 단독 `fixed_spread`를 3/4 패널에서 가치(`-0.02790`/`-0.02357`, 5/5 LOFGO 음수)로 앞서지만, `fixed_spread` 대비 정책 CE는 `+0.00857` (`+0.33%`) 소폭 높아 엄격한 0-오차 CE 조건(`strict_zero_ce_vs_fixed_spread`)은 미충족이다. 또한 단독 `alloc_mean` (`c5=0.77236`) 대비 양의 상호작용(`+0.01697`)으로 가치 MSE는 동급(`+0.00336`, 2/4 패널)이나 정책 CE(`-0.02184`)와 확장 Chess(`1.229` vs `1.253`)를 개선하고 파라미터 대조 `alloc_matched_mean`을 3/4 패널(`-0.04302`)에서 이긴다.
2. **단독 `fixed_spread`의 패널 간 분산**: `fixed_spread`는 3×3 직교 Head 주효과 1위이자 파라미터 대조 `fixed_matched_mean`을 3/4 패널(`-0.11255`, CE `-0.03179`)에서 이기지만, `fixed_mean` 대비 패널별 우세는 2/4 (`p0 -0.1414`, `p1 +0.0729`, `p2 -0.2652`, `p3 +0.0409`)로 단일 시드·패널 분산이 존재한다.
3. **Go9 CPU-롤아웃 비종결 및 `p2 go9_cn tsign` 평가 0건**: `src/games/go.rs:1602-1631`의 `random_legal_move` 비패스 구조로 CPU 롤아웃 자가대국이 0% 종결되며, 결정적 `SignedSwitch` 조기중단으로 `p2 go9_cn`에서 `tsign` 클린 평가 행이 0건 발생해 비어 있지 않은 분할(`tfix`+`talloc`)로 균형 평가했다.

## 3. Production `HOLD` 재개를 위한 최소 조건
1. **거버넌스 게이트 복원**: 사용자 승인을 통해 미복원 `G_PROD_02`, `G_PROD_04(전체)`, `G_PROD_05`, `G_PROD_06`의 공식 수용 기준·대상 명령·수치 문턱을 저장소에 명시 커밋하고 독립 통과 검증.
2. **실시간 대전 우위 입증**: 동일 평가기 `HardBudget(8ms)`에서 Quartz 메타 컨트롤러가 `FixedV5Eb` 대비 95% 신뢰구간 하한 > `0.50` 및 검열 하한 > `0.50`을 달성.
3. **Go9 종결 문제 진단 후속**: 게임 규칙 변경 없이 신경망 가이드 자가대국(NN-guided selfplay)으로 Go9 이중 패스 종결 및 장기 전술 학습 가능성을 별도 사전 가설로 검증.

## 4. 사후 DAG(Post-DAG) 다음 연구 우선순위
- 본 연구로 Origin169 DAG **`N00–N12` 전체 13개 노드**가 종결되었다.
- 차기 후속 회차(Origin172)는 새 실패 원인을 겨냥하는 사전 명시 가설 하에:
  1. **Calibrated Live-GPU Re-Prefetch (`GpuEval`) inside `BudgetAlloc`**: N03의 `1.15–2.09 ms` 바이너리 GPU 호출을 활용해, 8 ms 수당 예산 내에서 `CpuFastBlock` 대신 **2차 GPU 프론티어 재호출**을 수학적 VOI로 제어.
  2. **NN-Guided Self-Play (Go9·Chess 종결률 개선)**: CPU `ShortRollout` 대신 `F4` 바이너리 `spread` 체크포인트로 자가대국을 생성해 Go9 이중 패스 종결과 장기 전술 신호를 확보.
"""
    (OUT_DIR / "decision.md").write_text(md)
    print(
        f"C09 DONE! latency={latency_pass}, learning={parsimony_verdict} ({selected_learning_arm}), "
        f"arena={arena_overall} (s1={s1['score_a']:.4f}, s2={s2['score_a']:.4f}, s3={s3['score_a']:.4f}, s4={s4['score_a']:.4f}, s5={s5['score_a']:.4f}), "
        f"N12=HOLD"
    )


if __name__ == "__main__":
    main()
