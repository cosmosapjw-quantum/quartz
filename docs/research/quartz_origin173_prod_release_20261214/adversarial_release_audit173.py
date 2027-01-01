"""C09: Deterministic 12-vector independent adversarial release audit for QUARTZ Origin173."""

import argparse
import json
import math
import subprocess
from collections import defaultdict
from pathlib import Path

from common173 import BIN, D, DOC171, DOC172, PROD_SPEC, ROOT, RUN, digest
from quartz.elo import fit_bradley_terry_elo


def scan_finite(obj, path=""):
    bad = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append(f"{path}={obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(scan_finite(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(scan_finite(v, f"{path}[{i}]"))
    return bad


def run_12_vectors():
    findings = []

    def add_finding(vec, sev, msg, detail=None):
        findings.append(
            {"vector": vec, "severity": sev, "message": msg, "detail": detail}
        )

    base = json.loads((D / "baseline.json").read_text())
    g01_02 = json.loads((D / "g_prod_01_02.json").read_text())
    g03_04 = json.loads((D / "g_prod_03_04.json").read_text())
    lat = json.loads((D / "latency173.json").read_text())
    g05_07 = json.loads((D / "g_prod_05_07.json").read_text())
    mg = json.loads((D / "multigen_training173.json").read_text())
    ar = json.loads((D / "arena_summary.json").read_text())
    gr = json.loads((D / "gate_report173.json").read_text())

    # V01: Same-evaluator verification on 100% of arena games
    gpu_raw = json.loads((RUN / "arena173_gpu_raw.json").read_text())
    rapfi_raw = json.loads((RUN / "arena173_rapfi_raw.json").read_text())
    mism_eval = 0
    for sid, sd in gpu_raw["suites"].items():
        for lane, rec in sd["lanes"].items():
            if rec.get("arm_a_eval_sha256") != rec.get("arm_b_eval_sha256"):
                mism_eval += 1
    for sid, sd in rapfi_raw["suites"].items():
        rec = sd["record"]
        if rec.get("arm_a_eval_sha256") != rec.get("arm_b_eval_sha256"):
            mism_eval += 1
    if mism_eval > 0:
        add_finding(
            "V01_same_evaluator",
            "P0",
            f"Found {mism_eval} mismatched-evaluator arena cells",
        )

    # V02: Zero train-test leakage across union(Gen1, Gen2)
    leak_lanes = [
        l
        for l, v in mg["union_dedup_ledger"].items()
        if v.get("exact_overlap", 1) != 0 or v.get("symmetry_overlap", 1) != 0
    ]
    if leak_lanes:
        add_finding(
            "V02_zero_leakage",
            "P0",
            f"Train/test overlap detected on lanes: {leak_lanes}",
        )

    # V03: HardBudget(8ms) compliance across latency gate AND all 2,560 arena games
    if (
        not lat.get("all_families_p95_le_8ms")
        or lat.get("hard_budget_8ms_block0_overruns", 1) != 0
        or lat.get("hard_budget_8ms_queries_gt_12ms_count", 1) != 0
    ):
        add_finding(
            "V03_hard_budget_8ms",
            "P0",
            "Latency gate HardBudget(8ms) violated",
            lat.get("family_max_p95_ms_hard_budget"),
        )
    for sid, sd in ar["suites"].items():
        if sd.get("total_block0_overruns", 0) > 0:
            add_finding(
                "V03_hard_budget_8ms",
                "P1",
                f"Arena suite {sid} had {sd['total_block0_overruns']} block0 overruns",
            )
        p95_ok = sd.get("all_families_p95_le_8ms", sd.get("p95_le_8ms", False))
        if not p95_ok:
            add_finding(
                "V03_hard_budget_8ms", "P0", f"Arena suite {sid} violated p95 <= 8.0 ms"
            )

    # V04: src/games/ untouched since audited commit aa2e1332
    diff_games = subprocess.check_output(
        [
            "git",
            "diff",
            "aa2e1332ad672907ab765244f3516be2a561b5a1..HEAD",
            "--",
            "src/games/",
        ],
        cwd=ROOT,
        text=True,
    ).strip()
    if diff_games:
        add_finding(
            "V04_src_games_frozen",
            "P0",
            "src/games/ was modified after audited commit aa2e1332",
        )

    # V05: Teacher-free I9=0 invariant
    if mg.get("teacher_distillation_I9") != 0 or not mg.get(
        "multigen_all7_teacher_free_I9"
    ):
        add_finding("V05_teacher_free_I9", "P0", "Teacher-free I9=0 invariant violated")

    # V06: CPU PlasticCTM observer-only invariant
    obs_src = (ROOT / "src/mcts/observer166.rs").read_text().split("#[cfg(test)]")[0]
    if "GameState" in obs_src or "ComputeAction166" in obs_src:
        add_finding(
            "V06_observer_only",
            "P0",
            "observer166.rs references GameState or ComputeAction166 outside tests",
        )

    # V07: Exact binary SHA-256 uniformity across live BIN and ALL gate evidence files
    live_sha = digest(BIN)
    sha_checks = {
        "g_prod_01_02": g01_02.get("binary_sha256"),
        "g_prod_03_04": g03_04.get("binary_sha256"),
        "g_prod_03_clean": g03_04["G_PROD_03"].get("clean_archive_binary_sha256"),
        "latency173": lat.get("binary_sha256"),
        "g_prod_05_07": g05_07.get("binary_sha256"),
        "multigen_training173": mg.get("binary_sha256"),
        "arena_summary": ar.get("binary_sha256"),
        "gate_report173": gr.get("binary_sha256"),
    }
    sha_mism = {k: v for k, v in sha_checks.items() if v != live_sha}
    if sha_mism:
        add_finding(
            "V07_uniform_binary_sha256",
            "P0",
            f"Binary SHA-256 mismatch vs live BIN ({live_sha[:12]})",
            sha_mism,
        )

    # V08: Non-vacuous G_PROD_05 TT cap & rollback proof
    g05 = g05_07["G_PROD_05"]
    live_tt = g05.get("server_tt_stats_live_prod", {})
    if int(live_tt.get("peak_bytes", 0)) <= 0 or int(live_tt.get("hits", 0)) <= 0:
        add_finding(
            "V08_nonvacuous_tt_pool",
            "P0",
            "G_PROD_05 TT pool stress was vacuous (peak_bytes or hits <= 0)",
            live_tt,
        )
    if int(g05.get("rollback_tt_reuse_0_peak_bytes", 1)) != 0:
        add_finding(
            "V08_nonvacuous_tt_pool", "P0", "G_PROD_05 rollback peak_bytes != 0"
        )

    # V09: Independent recomputation of arena_pairs.jsonl counts & G6 lane integrity
    pairs = [
        json.loads(l)
        for l in (D / "arena_pairs.jsonl").read_text().splitlines()
        if l.strip()
    ]
    if len(pairs) != ar.get("total_paired_games") or len(pairs) != 2560:
        add_finding(
            "V09_arena_pairs_integrity",
            "P0",
            f"Expected 2560 paired games, found {len(pairs)} (summary={ar.get('total_paired_games')})",
        )
    if digest(D / "arena_pairs.jsonl") != ar.get("arena_pairs_sha256"):
        add_finding(
            "V09_arena_pairs_integrity",
            "P0",
            "arena_pairs.jsonl SHA-256 mismatch vs arena_summary.json",
        )

    # V10: Independent BT-MLE order-invariance and zero-mean check on the 4-controller CKPT_COMBO171 league
    ar171 = json.loads((DOC171 / "arena_summary.json").read_text())
    ar172 = json.loads((DOC172 / "arena_summary.json").read_text())
    s2 = ar["suites"]["suite2_combo171_prod_vs_fixed"]
    s3 = ar["suites"]["suite3_combo171_prod_vs_alloc"]
    s171_c3 = ar171["suites"]["suite3_combo171_alloc_vs_fixed"]
    s172_c2 = ar172["suites"]["suite2_combo171_alloc_gpu_vs_fixed"]
    s172_c3 = ar172["suites"]["suite3_combo171_alloc_gpu_vs_alloc"]
    players = ["quartz_prod", "budget_alloc", "budget_alloc_gpu", "fixed_v5eb"]
    edges = [
        (
            "quartz_prod",
            "fixed_v5eb",
            s2["total_wins_a"] + 0.5 * s2["total_draws"],
            s2["total_games"],
        ),
        (
            "quartz_prod",
            "budget_alloc",
            s3["total_wins_a"] + 0.5 * s3["total_draws"],
            s3["total_games"],
        ),
        (
            "budget_alloc",
            "fixed_v5eb",
            s171_c3["total_wins_a"] + 0.5 * s171_c3["total_draws"],
            s171_c3["total_games"],
        ),
        (
            "budget_alloc_gpu",
            "fixed_v5eb",
            s172_c2["total_wins_a"] + 0.5 * s172_c2["total_draws"],
            s172_c2["total_games"],
        ),
        (
            "budget_alloc_gpu",
            "budget_alloc",
            s172_c3["total_wins_a"] + 0.5 * s172_c3["total_draws"],
            s172_c3["total_games"],
        ),
    ]
    f_fwd = fit_bradley_terry_elo(players, edges, reference_id=None)
    f_rev = fit_bradley_terry_elo(
        list(reversed(players)), list(reversed(edges)), reference_id=None
    )
    delta_fwd = (
        f_fwd["players"]["quartz_prod"]["elo"] - f_fwd["players"]["fixed_v5eb"]["elo"]
    )
    delta_rev = (
        f_rev["players"]["quartz_prod"]["elo"] - f_rev["players"]["fixed_v5eb"]["elo"]
    )
    delta_rep = ar["g_prod_06a_metrics"]["bt_mle_quartz_prod_vs_fixed_elo"]
    zero_sum = abs(sum(f_fwd["players"][p]["elo"] for p in players))
    if (
        abs(delta_fwd - delta_rev) > 1e-8
        or abs(delta_fwd - delta_rep) > 1e-6
        or zero_sum > 1e-8
    ):
        add_finding(
            "V10_bt_mle_invariance",
            "P0",
            "BT-MLE invariance or summary mismatch",
            {
                "fwd": delta_fwd,
                "rev": delta_rev,
                "rep": delta_rep,
                "zero_sum": zero_sum,
            },
        )

    # V11: Strict finite JSON scan across all Origin173 artifacts
    for jp in sorted(D.glob("*.json")):
        bads = scan_finite(json.loads(jp.read_text()), jp.name)
        if bads:
            add_finding(
                "V11_json_finite_audit",
                "P0",
                f"Non-finite values in {jp.name}",
                bads[:10],
            )

    # V12: Provenance files & frozen PRODUCTION_GATES_SPEC.json immutability (zero post-hoc threshold loosening!)
    if digest(PROD_SPEC) != base["production_gates_spec_sha256"]:
        add_finding(
            "V12_spec_and_provenance",
            "P0",
            "PRODUCTION_GATES_SPEC.json was mutated after C01 registration!",
        )
    diff_prov = subprocess.check_output(
        [
            "git",
            "diff",
            "db9489446a1c32cfa7453cb148183d522ffba5d8..HEAD",
            "--",
            "quartz_idea_foundry_skeleton.zip",
            "quartz_idea_foundry_skeleton.patch",
        ],
        cwd=ROOT,
        text=True,
    ).strip()
    if diff_prov:
        add_finding(
            "V12_spec_and_provenance", "P0", "Provenance skeleton files were modified!"
        )

    # Gate report check
    if not gr.get("all_8_gates_pass"):
        for fc in gr.get("failed_clauses", []):
            add_finding("GATE_FAILURE", "P0", f"Production gate failed: {fc}")

    p0 = sum(1 for f in findings if f["severity"] == "P0")
    p1 = sum(1 for f in findings if f["severity"] == "P1")
    p2 = sum(1 for f in findings if f["severity"] == "P2")
    return {
        "schema": "origin173_adversarial_audit_12vec/v1",
        "binary_sha256": live_sha,
        "vectors_checked": 12,
        "p0_count": p0,
        "p1_count": p1,
        "p2_count": p2,
        "all_8_gates_pass": bool(gr.get("all_8_gates_pass")),
        "deterministic_audit_pass": (
            p0 == 0 and p1 == 0 and p2 == 0 and bool(gr.get("all_8_gates_pass"))
        ),
        "findings": findings,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(D / "audit_iter_1_det.json"))
    args = ap.parse_args()
    res = run_12_vectors()
    Path(args.out).write_text(json.dumps(res, indent=2, allow_nan=False) + "\n")
    print(
        f"ADVERSARIAL AUDIT (12 vectors): P0={res['p0_count']} P1={res['p1_count']} P2={res['p2_count']} "
        f"all_8_gates={res['all_8_gates_pass']} -> pass={res['deterministic_audit_pass']}"
    )
    for f in res["findings"]:
        print(f"  [{f['severity']}] {f['vector']}: {f['message']}")


if __name__ == "__main__":
    main()
