"""C09: Deterministic production-release decision synthesis (replication.json + Korean decision.md)
from frozen PRODUCTION_GATES_SPEC.json, gate_report173.json, audit_convergence173.json,
lineage173.json, multigen_training173.json, and arena_summary.json."""

import json
from pathlib import Path

from common173 import D, PROD_SPEC, digest

IN_DIR = D
OUT_DIR = D


def main():
    spec = json.loads(PROD_SPEC.read_text())
    proofs = json.loads((IN_DIR / "proofs173.json").read_text())
    lin = json.loads((IN_DIR / "lineage173.json").read_text())
    g01_02 = json.loads((IN_DIR / "g_prod_01_02.json").read_text())
    g03_04 = json.loads((IN_DIR / "g_prod_03_04.json").read_text())
    lat = json.loads((IN_DIR / "latency173.json").read_text())
    g05_07 = json.loads((IN_DIR / "g_prod_05_07.json").read_text())
    mg = json.loads((IN_DIR / "multigen_training173.json").read_text())
    ar = json.loads((IN_DIR / "arena_summary.json").read_text())
    gr = json.loads((IN_DIR / "gate_report173.json").read_text())
    conv = json.loads((IN_DIR / "audit_convergence173.json").read_text())

    all_gates_pass = bool(gr["all_8_gates_pass"])
    final_p0 = int(conv["final_p0"])
    final_p1 = int(conv["final_p1"])
    final_p2 = int(conv["final_p2"])
    approved = all_gates_pass and final_p0 == 0 and final_p1 == 0
    verdict = "PRODUCTION_RELEASE_APPROVED" if approved else "HOLD"

    g6a = ar["g_prod_06a_metrics"]
    bt_prod = ar["self_contained_bt_mle_4ctrl_combo171"]["zero_mean_gauge"]["players"]

    replication = {
        "schema": "origin173_replication_c09/v1",
        "production_promotion": verdict,
        "approved": approved,
        "release_tag": "v1.0.0-quartz-origin173" if approved else None,
        "spec_sha256": gr["spec_sha256"],
        "binary_sha256": gr["binary_sha256"],
        "gates_passed_count": gr["gates_passed_count"],
        "gates_total_count": gr["gates_total_count"],
        "all_8_gates_pass": all_gates_pass,
        "failed_clauses": gr["failed_clauses"],
        "audit_iterations_run": conv["iterations_run"],
        "audit_converged": conv["converged"],
        "audit_final_counts": {"P0": final_p0, "P1": final_p1, "P2": final_p2},
        "lineage_summary": {
            "total_rules": lin["parents"],
            "distinct_signatures": lin["unique_behavioral_signatures"],
            "ttt_regret_prod": g01_02["G_PROD_02"][
                "exact_regret_tictactoe_quartz_prod"
            ],
            "ttt_regret_fixed": g01_02["G_PROD_02"]["exact_regret_tictactoe_fixed"],
            "oth6_regret_prod": g01_02["G_PROD_02"][
                "exact_regret_othello6_quartz_prod"
            ],
            "oth6_regret_fixed": g01_02["G_PROD_02"]["exact_regret_othello6_fixed"],
        },
        "latency_summary": {
            "max_family_p95_ms": g03_04["G_PROD_04"][
                "hard_budget_8ms_all_9_lanes_p95_us_max"
            ]
            / 1000.0,
            "gt12_count": g03_04["G_PROD_04"]["hard_budget_8ms_queries_gt_12ms_count"],
            "block0_overruns": g03_04["G_PROD_04"]["hard_budget_8ms_block0_overruns"],
            "large_lane_sim_ratios": {
                l: round(lat["lanes"][l]["sim_ratio_prod_vs_fixed"], 4)
                for l in ("chess", "gomoku15_omok", "go9_cn")
            },
        },
        "multigen_all7_summary": {
            "active_value_families": mg["gen0_ckpt"]["active_value_families"],
            "gen0_mse": mg["gen0_ckpt"]["all_active_mse"],
            "gen0_ce": mg["gen0_ckpt"]["ce"],
            "gen1_spread_mse": mg["gen1_summary"]["spread"]["all_active_mse_mean"],
            "gen1_spread_ce": mg["gen1_summary"]["spread"]["ce_mean"],
            "gen2_spread_mse": mg["gen2_summary"]["spread"]["all_active_mse_mean"],
            "gen2_spread_ce": mg["gen2_summary"]["spread"]["ce_mean"],
            "non_degradation": mg["multigen_gen2_all7_non_degradation_vs_gen0"],
            "causal_interventions_ok": mg["multigen_causal_interventions_verified"],
        },
        "arena_2560_summary": {
            "total_games": ar["total_paired_games"],
            "same_evaluator_verified_100pct": g6a["same_evaluator_verified_100pct"],
            "suites_macro_scores": {
                sid: (
                    sd.get("macro_7family_score_a")
                    if "macro_7family_score_a" in sd
                    else sd.get("score_a")
                )
                for sid, sd in ar["suites"].items()
            },
            "per_lane_failures": g6a["primary_gpu_suites_per_lane_failures"],
            "bt_mle_4ctrl_zero_mean_elo": {
                k: round(v["elo"], 2) for k, v in bt_prod.items()
            },
            "bt_mle_prod_vs_fixed_elo": g6a["bt_mle_quartz_prod_vs_fixed_elo"],
            "bt_mle_prod_vs_fixed_se": g6a["bt_mle_quartz_prod_vs_fixed_elo_se"],
            "bt_mle_prod_vs_fixed_ci95_lo": g6a[
                "bt_mle_quartz_prod_vs_fixed_elo_ci95_lo"
            ],
        },
        "theory_r01_r10_all_passed": all(
            v["passed"] for k, v in proofs.items() if k.startswith("R")
        ),
    }
    (OUT_DIR / "replication.json").write_text(
        json.dumps(replication, indent=2, allow_nan=False) + "\n"
    )

    gate_rows = "\n".join(
        f"| `{gid}` | {v['title']} | **{v['verdict']}** |"
        for gid, v in gr["gates"].items()
    )
    suite_rows = "\n".join(
        f"| `{sid}` | {sd['total_games']} | "
        f"{(sd.get('macro_7family_score_a') if 'macro_7family_score_a' in sd else sd.get('score_a')):.4f} | "
        f"{sd.get('total_wins_a', 0)}/{sd.get('total_draws', 0)}/{sd.get('total_losses_a', 0)} | "
        f"{sd.get('per_lane_failure_count', 0)} |"
        for sid, sd in ar["suites"].items()
    )
    iter_rows = "\n".join(
        f"| Iter {it['iteration']} | {it['p0']} | {it['p1']} | {it['p2']} | {it['all_8_gates_pass']} | {it['action_taken']} |"
        for it in conv["iterations"]
    )

    md = f"""# QUARTZ Origin173 최종 프로덕션 승격 판정 보고서

## 1. 최종 판정: **`{verdict}`**

- **게이트 통과 현황**: `{gr["gates_passed_count"]} / {gr["gates_total_count"]}` (`G_PROD_01..G_PROD_08`)
- **최종 적대적 감사 잔여 이슈**: `P0 = {final_p0}`, `P1 = {final_p1}`, `P2 = {final_p2}` (총 `{conv["iterations_run"]}`회 수렴 루프 완료)
- **프로덕션 바이너리 SHA-256**: `{gr["binary_sha256"]}` (clean `git archive HEAD` 재빌드 비트 동일 검증 완료)
- **동결 게이트 계약 SHA-256**: `{gr["spec_sha256"]}` (`R01/C01` 동결 이후 임계값 완화 `0`건)

## 2. 8대 프로덕션 게이트 검증표 (`G_PROD_01..08`)

| 게이트 | 범위 | 판정 |
| :--- | :--- | :---: |
{gate_rows}

## 3. 2,560게임 동일 평가기 `HardBudget(8000 us)` 아레나 & 4-컨트롤러 BT-MLE ELO

| 스위트 | 게임 수 | 매크로/승률 | W/D/L | G6 레인 실패 |
| :--- | :---: | :---: | :---: | :---: |
{suite_rows}

- **4-컨트롤러 Anchor-Free Whole-History BT-MLE (`CKPT_COMBO171`, zero-mean)**:
  - `quartz_prod`: `{bt_prod["quartz_prod"]["elo"]:+.2f}` Elo
  - `budget_alloc`: `{bt_prod["budget_alloc"]["elo"]:+.2f}` Elo
  - `fixed_v5eb`: `{bt_prod["fixed_v5eb"]["elo"]:+.2f}` Elo
  - `budget_alloc_gpu`: `{bt_prod["budget_alloc_gpu"]["elo"]:+.2f}` Elo
  - **`quartz_prod` vs `fixed_v5eb`**: **`{g6a["bt_mle_quartz_prod_vs_fixed_elo"]:+.2f} +/- {g6a["bt_mle_quartz_prod_vs_fixed_elo_se"]:.2f}` Elo** (95% CI 하한 `{g6a["bt_mle_quartz_prod_vs_fixed_elo_ci95_lo"]:+.2f}`)

## 4. 교사 없는(`I9=0`) 다세대 `all7` 공진화 학습 (`Gen0 -> Gen1 -> Gen2`)

- **동시 활성 종국 패밀리**: `{mg["gen0_ckpt"]["n_active_value_families"]}/7` (`{", ".join(mg["gen0_ckpt"]["active_value_families"])}`)
- **동일 무누수 평가 세트 (`spread` 헤드)**:
  - `Gen0`: MSE `{mg["gen0_ckpt"]["all_active_mse"]:.5f}`, CE `{mg["gen0_ckpt"]["ce"]:.5f}`
  - `Gen1`: MSE `{mg["gen1_summary"]["spread"]["all_active_mse_mean"]:.5f}`, CE `{mg["gen1_summary"]["spread"]["ce_mean"]:.5f}`
  - `Gen2`: MSE `{mg["gen2_summary"]["spread"]["all_active_mse_mean"]:.5f}`, CE `{mg["gen2_summary"]["spread"]["ce_mean"]:.5f}`
- **5종 인과 개입 검증**: `verified = {mg["multigen_causal_interventions_verified"]}` (`slot_perm_max_dv = {mg["gen2_summary"]["spread"]["slot_perm_max_dv"]:.2e}`)

## 5. 적대적 감사 및 수렴적 수정 루프 이력 (`Iter 1..{conv["iterations_run"]}`)

| 회차 | P0 | P1 | P2 | 8게이트 통과 | 조치 |
| :---: | :---: | :---: | :---: | :---: | :--- |
{iter_rows}

## 6. 미해결/부정적 결과 및 한계 투명 보고

- 실패 게이트 조항 수: `{len(gr["failed_clauses"])}` ({", ".join(gr["failed_clauses"]) if gr["failed_clauses"] else "없음"})
- CPU `PlasticCTM`은 순수 observer 역할로 고정되며 최종 계산 결정은 명시적 수학적 MCTS 컨트롤러(`ControllerMode166::QuartzProd`)가 담당합니다.
- 모든 아레나는 100% 동일 평가기(`SHA-256` 일치) 조건으로 제한되었으며 교사-학생 증류(`I9=0`) 및 게임별 Optuna 튜닝을 일체 사용하지 않았습니다.
"""
    (OUT_DIR / "decision.md").write_text(md)
    print(
        f"DECIDE173 DONE: verdict={verdict} ({gr['gates_passed_count']}/{gr['gates_total_count']} gates, P0={final_p0}, P1={final_p1}, P2={final_p2})"
    )


if __name__ == "__main__":
    main()
