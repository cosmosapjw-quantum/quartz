#!/usr/bin/env python3
"""Build docs/research/quartz_p2_native_20261201/MATHHARNESS_P2.json from run summaries.

Component-level operator ledger for computation actions that the engine
actually consumes.  Credits are differences between ablation arms played on
the same openings (no pooled scalar): each operator keeps a Pareto vector
(score change, NN-evaluation ratio change, CPU change) per evidence stratum
(dev / confirm / transfer), with its independent-unit count.  Behaviourally
identical arms are canonicalised so one observation is never credited twice.

Usage: build_ledger.py OUT.json dev1_dir dev2_dir confirm_dir transfer_dir [m1_dir ext_dir heldout_dir]
(the optional m1 / ext directories hold the mutation-M1 and comparator-arm runs;
heldout_dir the pre-registered held-out test with the EXIT1 evaluator)
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2analyze import load, summarize  # noqa: E402


def summ(path):
    p = Path(path)
    if not p.exists():
        return None
    r = summarize(load([str(p)]))
    return {
        "games": r["games"],
        "openings": r["openings"],
        "models": r["models"],
        "score": round(r["score_x"], 4),
        "score_ci95": [round(v, 4) for v in r["score_x_ci95"]],
        "score_lb95": round(r["score_x_lb95_one_sided"], 4),
        "ec_x": round(r["X_ec_per_move"], 3),
        "ec_y": round(r["Y_ec_per_move"], 3),
        "ratio_ec": round(r["ratio_ec"], 4),
        "ratio_ec_ci95": [round(v, 4) for v in r["ratio_ec_ci95"]],
        "ratio_ec_ub95": round(r["ratio_ec_ub95_one_sided"], 4),
        "srv_cpu_ms_x": round(r["X_srv_cpu_ms_per_move"], 2),
        "srv_cpu_ms_y": round(r["Y_srv_cpu_ms_per_move"], 2),
        "file": str(p),
    }


def diff(a, b):
    """Credit of the operators present in a but not in b (both vs the same Y)."""
    if not a or not b:
        return None
    return {
        "d_score": round(a["score"] - b["score"], 4),
        "d_ratio_ec": round(a["ratio_ec"] - b["ratio_ec"], 4),
        "d_srv_cpu_ms": round(a["srv_cpu_ms_x"] - b["srv_cpu_ms_x"], 2),
    }


def main():
    out, d1, d2, cf, tr = sys.argv[1:6]
    m1 = sys.argv[6] if len(sys.argv) > 6 else "results_p2/m1"
    ext = sys.argv[7] if len(sys.argv) > 7 else "results_p2/ext"
    ho = sys.argv[8] if len(sys.argv) > 8 else "results_p2/heldout"
    S = {}
    for stratum, root, names in (
        (
            "dev",
            d1,
            [
                "SH_64__vs__A1_64",
                "C_64__vs__A1_64",
                "C3_64__vs__A1_64",
                "L_64__vs__A1_64",
                "CL_64__vs__A1_64",
                "C3L_64__vs__A1_64",
                "A1_32__vs__A1_64",
                "PUCT_64__vs__A1_64",
            ],
        ),
        (
            "dev2",
            d2,
            [
                "C3L_32__vs__A1_64",
                "C3L_16__vs__A1_64",
                "C3_1__vs__A1_64",
                "C3L_32__vs__C3L_64",
                "A1_16__vs__A1_64",
            ],
        ),
        (
            "confirm",
            cf,
            [
                "C3L_64__vs__A1_64",
                "SH_64__vs__A1_64",
                "A1_32__vs__A1_64",
                "C3L_32__vs__A1_64",
            ],
        ),
        (
            "transfer",
            tr,
            [
                "SH_64__vs__A1_64",
                "C3L_64__vs__A1_64",
                "L_64__vs__A1_64",
                "A1_32__vs__A1_64",
                "C3L_32__vs__A1_64",
                "C3_1__vs__A1_64",
                "C3L_16__vs__A1_64",
                "C3LI_64__vs__A1_64",
            ],
        ),
        (
            "m1",
            m1,
            [
                "A1_64__vs__A1_64",
                "I_64__vs__A1_64",
                "C3LI_64__vs__A1_64",
                "C3LI_64__vs__C3L_64",
                "C3LI_32__vs__A1_64",
            ],
        ),
        (
            "ext",
            ext,
            [
                "FIX_64__vs__A1_64",
                "KLS_64__vs__A1_64",
                "KGS_64__vs__A1_64",
                "A3_64__vs__A1_64",
                "A4_64__vs__A1_64",
            ],
        ),
        (
            "heldout",
            ho,
            [
                "C3LI_64__vs__A1_64",
                "C3L_64__vs__A1_64",
                "A1_32__vs__A1_64",
                "A1_64__vs__A1_64",
                "I_64__vs__A1_64",
            ],
        ),
    ):
        for n in names:
            S[f"{stratum}:{n}"] = summ(Path(root) / f"{n}.jsonl")

    def side_json(path):
        q = Path(path)
        return json.loads(q.read_text()) if q.exists() else None

    side_evidence = {
        "exact_serial_repeat": side_json("results_p2/exact/compare_run1_run2.json"),
        "exact_serial_lock_vs_a1": side_json("results_p2/exact/compare_run1_lock.json"),
        "same_position_counterfactual_dev": side_json(
            "results_p2/counterfactual_sh_dev.json"
        ),
        "same_position_counterfactual_confirm": side_json(
            "results_p2/counterfactual_sh_confirm.json"
        ),
        "same_position_counterfactual_transfer": side_json(
            "results_p2/counterfactual_sh_transfer.json"
        ),
        "heldout_preregistered_verdict": side_json(f"{ho}/VERDICT.json"),
        "foundry960_reanalysis": side_json("results_p2/foundry960_reanalysis.json"),
    }
    null = {"d_score": 0.0, "d_ratio_ec": 0.0, "d_srv_cpu_ms": 0.0}
    a1 = {
        "score": 0.5,
        "ratio_ec": 1.0,
        "srv_cpu_ms_x": (S.get("dev:SH_64__vs__A1_64") or {}).get("srv_cpu_ms_y", 0.0),
    }
    ops = [
        {
            "id": "CERT2",
            "type": "computation_action.exact_certificate",
            "consumed_by": "src/mcts_server.rs handle_search_nn (gomoku7) -> src/mcts/policy/tactical.rs::tactical_certificate",
            "semantics": "Win / unique non-losing move (Block) / Lost from 2-ply terminal semantics; zero NN evaluations",
            "assumptions": [
                "opponent plays immediate wins (root_forced_win=true for every arm)"
            ],
            "math_status": "Derived (THEORY.md Prop. 3)",
            "impl_status": "Implementation-verified (meta::tests, tactical tests)",
            "credit": {"dev_vs_A1": diff(S.get("dev:C_64__vs__A1_64"), a1)},
        },
        {
            "id": "WIN3",
            "type": "computation_action.exact_certificate",
            "consumed_by": "same path, meta_cert bit 2",
            "semantics": "3-ply forced win (safe move after which every reply leaves an immediate win)",
            "assumptions": ["as CERT2"],
            "math_status": "Derived",
            "impl_status": "Implementation-verified",
            "credit": {
                "dev_C3_minus_C": diff(
                    S.get("dev:C3_64__vs__A1_64"), S.get("dev:C_64__vs__A1_64")
                )
            },
            "note": "tactical-knowledge component; ablated separately per task 6.2",
        },
        {
            "id": "LOCK",
            "type": "computation_action.stop",
            "consumed_by": "src/mcts/mod.rs run / run_quartz / run_par_quartz via MctsEngine::meta_lock_halt",
            "semantics": "stop when n1 > n2 + R (R = remaining committed root visits bound per loop)",
            "assumptions": [
                "visit-argmax decision rule",
                "per-loop remaining-visit bound",
            ],
            "math_status": "Derived (THEORY.md Prop. 2)",
            "impl_status": "Implementation-verified (serial: 120 deterministic positions; runtime: results_p2/exact)",
            "credit": {
                "dev_vs_A1": diff(S.get("dev:L_64__vs__A1_64"), a1),
                "dev_CL_minus_C": diff(
                    S.get("dev:CL_64__vs__A1_64"), S.get("dev:C_64__vs__A1_64")
                ),
                "transfer_vs_A1": diff(S.get("transfer:L_64__vs__A1_64"), a1),
            },
        },
        {
            "id": "INTERNAL",
            "type": "computation_action.exact_value",
            "consumed_by": "src/mcts/expand.rs prepare_edge_slots -> src/mcts/meta.rs::decided_value (meta_cert bit 16)",
            "semantics": "decided leaves (mover wins at once: +1; every move concedes an immediate win: -1) become terminal nodes; no NN request",
            "assumptions": ["none beyond terminal semantics (game-theoretic values)"],
            "math_status": "Derived (THEORY.md Prop. 4)",
            "impl_status": "Implementation-verified (decided_value_cases, internal_certificates_make_search_block)",
            "credit": {
                "dev_I_vs_A1": diff(S.get("m1:I_64__vs__A1_64"), a1),
                "dev_C3LI_minus_C3L": diff(
                    S.get("m1:C3LI_64__vs__A1_64"), S.get("dev:C3L_64__vs__A1_64")
                ),
                "dev_C3LI_vs_C3L_head_to_head": S.get("m1:C3LI_64__vs__C3L_64"),
                "transfer_C3LI_minus_C3L": diff(
                    S.get("transfer:C3LI_64__vs__A1_64"),
                    S.get("transfer:C3L_64__vs__A1_64"),
                ),
                "heldout_I_vs_A1": diff(S.get("heldout:I_64__vs__A1_64"), a1),
                "heldout_C3LI_minus_C3L": diff(
                    S.get("heldout:C3LI_64__vs__A1_64"),
                    S.get("heldout:C3L_64__vs__A1_64"),
                ),
            },
        },
        {
            "id": "HALT_KLLUCB",
            "type": "computation_action.stop (pre-existing engine policy)",
            "consumed_by": "QUARTZ_SEARCH_POLICY=kl_lucb_stop (apply_search_profile), via scripts/p2/bin wrapper",
            "math_status": "Literature-supported (KL-LUCB best-arm identification)",
            "impl_status": "pre-existing",
            "credit": {
                "dev_vs_A1": diff(S.get("ext:KLS_64__vs__A1_64"), a1),
                "dev_minus_FIX": diff(
                    S.get("ext:KLS_64__vs__A1_64"), S.get("ext:FIX_64__vs__A1_64")
                ),
            },
        },
        {
            "id": "HALT_KG",
            "type": "computation_action.stop (pre-existing engine policy)",
            "consumed_by": "QUARTZ_SEARCH_POLICY=kg_stop (apply_search_profile), via scripts/p2/bin wrapper",
            "math_status": "Literature-supported (knowledge-gradient stopping)",
            "impl_status": "pre-existing",
            "credit": {
                "dev_vs_A1": diff(S.get("ext:KGS_64__vs__A1_64"), a1),
                "dev_minus_FIX": diff(
                    S.get("ext:KGS_64__vs__A1_64"), S.get("ext:FIX_64__vs__A1_64")
                ),
            },
        },
        {
            "id": "KLOCK",
            "type": "computation_action.stop",
            "consumed_by": "meta_kappa > 1 (wired, not evaluated)",
            "math_status": "Conjectural (model assumption on future PUCT allocation)",
            "impl_status": "Implemented, untested",
            "credit": None,
        },
        {
            "id": "BUDGET_HALF",
            "type": "fixed_policy.budget",
            "consumed_by": "iters",
            "semantics": "fixed cap reduction (comparator for hypothesis J, not a metacontroller)",
            "credit": {
                "dev_A1_32_vs_A1_64": diff(S.get("dev:A1_32__vs__A1_64"), a1),
                "confirm_A1_32_vs_A1_64": diff(S.get("confirm:A1_32__vs__A1_64"), a1),
                "transfer_A1_32_vs_A1_64": diff(S.get("transfer:A1_32__vs__A1_64"), a1),
                "heldout_A1_32_vs_A1_64": diff(S.get("heldout:A1_32__vs__A1_64"), a1),
            },
        },
    ]
    compositions = [
        {
            "id": "C3L",
            "ops": ["CERT2", "WIN3", "LOCK"],
            "order": "pre-search certificate gate -> search loop with lock -> argmax readout",
            "dev": S.get("dev:C3L_64__vs__A1_64"),
            "confirm": S.get("confirm:C3L_64__vs__A1_64"),
            "transfer": S.get("transfer:C3L_64__vs__A1_64"),
        },
        {
            "id": "C3LI",
            "ops": ["CERT2", "WIN3", "LOCK", "INTERNAL"],
            "order": "pre-search certificate gate -> search loop with lock, decided leaves as terminal nodes -> argmax readout",
            "dev": S.get("m1:C3LI_64__vs__A1_64"),
            "transfer": S.get("transfer:C3LI_64__vs__A1_64"),
            "heldout_preregistered": S.get("heldout:C3LI_64__vs__A1_64"),
        },
        {
            "id": "C3L_half_cap",
            "ops": ["CERT2", "WIN3", "LOCK", "BUDGET_HALF"],
            "dev": S.get("dev2:C3L_32__vs__A1_64"),
            "confirm": S.get("confirm:C3L_32__vs__A1_64"),
            "transfer": S.get("transfer:C3L_32__vs__A1_64"),
        },
    ]
    canonical_aliases = {
        "SH@64": "A1@64 (shadow telemetry only; behaviour identical by construction)",
        "L@64 in NN7 regime": "near-alias of A1@64 (lock saves <1% with near-uniform priors); credited once",
    }
    ledger = {
        "schema": "quartz.mathharness.p2.v1",
        "date": "2026-12-01",
        "relation_to_global_bank": (
            "The Origin global bank (MATHHARNESS110.json: 15 BUY/SKIP signal labels, "
            "total mass 16384) is not consumed by any runtime path and is left unchanged; "
            "no mass is transferred. This ledger tracks computation actions that the "
            "engine consumes, with component-level credit from same-opening ablations."
        ),
        "credit_rule": (
            "credit(op) = arm_with_op minus arm_without_op on the same openings, per stratum; "
            "Pareto vector, never collapsed to one score; strata are not pooled"
        ),
        "operators": ops,
        "compositions": compositions,
        "canonical_aliases": canonical_aliases,
        "runs": S,
        "side_evidence": side_evidence,
        "null_reference": null,
        "executed_mutations": [
            {
                "id": "M1_internal_certificates",
                "status": "executed in this cycle (build 6d79ea3d, results_p2/m1)",
                "credit": "operators[INTERNAL]",
            },
        ],
        "next_mutation_proposals": [
            {
                "id": "N1_competent_evaluator",
                "mass": 0.35,
                "what": "several independently trained competent evaluators (further EXIT rounds, other seeds, one trained on A1's own search targets, GPU when available), each with its own pre-registered held-out P2 test and frontier",
                "why": "on NN7 search adds almost nothing, so NN allocation cannot be tested there; with one EXIT round (win top-1 0.845, block top-1 0.67) the pre-registered held-out test confirmed C3LI@64 against A1 (0.484 of A1's NN evaluations, score 0.553, while A1@32 loses); generality across evaluators is the open question",
            },
            {
                "id": "N2_deeper_exact_actions",
                "mass": 0.20,
                "what": "extend the certificate family (threat-space / VCF-style forcing sequences, proof-number search with a probe budget) as further computation actions",
                "why": "Win3 added about +200 Elo over the 2-ply certificate at lower NN cost; the probe suite costs a few percent of one NN evaluation",
            },
            {
                "id": "N3_stratified_p2_protocol",
                "mass": 0.15,
                "what": "pre-register P2 per evaluator (or with an evaluator random effect) instead of pooling a fixed bank",
                "why": "A1@16 passes the pooled literal criterion only because checkpoint 41 gains and 101 loses from less search",
            },
            {
                "id": "N4_robust_lock_under_vl",
                "mass": 0.10,
                "what": "deliberative lock: stop when the decision is invariant under the VL-aware allocation model with Q in a confidence set",
                "why": "exact lock saves 22% serial but about 1% with virtual loss; leader share f near 1/2 under VL",
            },
            {
                "id": "N5_history_requests",
                "mass": 0.10,
                "what": "send move history with search_nn so inference encoding matches training",
                "why": "train/inference encoding mismatch (AUDIT.md item 8); EXIT1 trained on the engine root encoding sidesteps it only at the root",
            },
            {
                "id": "N6_game_level_reallocation",
                "mass": 0.10,
                "what": "reinvest certificate savings in uncertain positions at equal total cost",
                "why": "turns savings into strength once search has value (needs N1)",
            },
        ],
        "mass_rule": (
            "proposal masses for the next cycle only; set from the measured headroom in this cycle "
            "(certificate headroom large and measured, evaluator competence the binding constraint); "
            "updated only with new evidence"
        ),
    }
    Path(out).write_text(json.dumps(ledger, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
