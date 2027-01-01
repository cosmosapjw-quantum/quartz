#!/usr/bin/env python3
"""C01: baseline identities and the machine-checked Origin159 execution contract.

Writes CONTRACT159.json (research directory) and C01_CHECK.json (stage drafts).
Constants are read from the producer sources with `ast`, so the check does not run them.
"""

import ast
import json
from pathlib import Path

import common159 as C

D, RUN = C.D, C.RUN
ENGINE_PLAN_SHA = "aaaa7b600a8955b067f789b2ee8fbe4223490425f077770c189a7764b1fa26b1"
BINARIES = {
    "mcts_demo159": (
        RUN / "native159/mcts_demo159",
        "75fb7d76dfc1455a4e0a7558b38dcfc3fa9480985a7830db246f7967242d0e73",
    ),
    "head159": (
        RUN / "native159/head159",
        "1f47d523a16359c10c6668087a1836a6b686bfb79bc8d1d03e7909f3cdb30672",
    ),
    "mcts_demo157_reference": (
        RUN.parent
        / "quartz_origin157_teacher_cache_run_20261206/integration157/1796498687534812664/mcts_demo157",
        "9847d014a312a264a34ffe0aa5b070a48ed1cca755bfa12415f762a32e543066",
    ),
}
PRODUCERS = (
    "engine159.py",
    "research159.py",
    "train159.py",
    "evaluate159.py",
    "analysis159.py",
    "games159.py",
    "head159.py",
    "cost_probe159.py",
    "cost_summary159.py",
    "kernel_check159.py",
    "common159.py",
    "stage159.py",
    "native_head159/src/main.rs",
    "native_head159/Cargo.toml",
)


def constants(path):
    out = {}
    for node in ast.parse(Path(path).read_text()).body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            try:
                value = ast.literal_eval(node.value)
            except ValueError:
                continue
            if isinstance(target, ast.Name):
                out[target.id] = value
            elif isinstance(target, ast.Tuple) and isinstance(value, tuple):
                out.update(
                    {
                        t.id: v
                        for t, v in zip(target.elts, value)
                        if isinstance(t, ast.Name)
                    }
                )
    return out


STAGES = {
    "C01": dict(
        work="baseline identities, execution contract, active-writer-safe raw snapshots",
        gate="all identity checks true; contract constants equal the R10 frozen table",
    ),
    "C02": dict(
        work="native width family (header check h in {2,4,8,16,32}) and transposed kernel; native tests; value identity; single-run cost probes",
        gate="native unit tests pass; 1,104/1,104 kernel queries value-identical",
    ),
    "C03": dict(
        work="data generation, named 2048-iteration references, pair teachers; R04 count correction; pilot FD agreement gate",
        gate="23 lanes x {test,calibration,train} receipts; reference rows aligned; pilot |JVP-FD| relative error <= 1e-2 or recorded",
    ),
    "C04": dict(
        work="native_head159: union compaction and credit-gated refresh; dense/union bit identity; Origin158 regression; credit invariants",
        gate="345/345 dense=union weight bytes; 276/276 Origin158 shared-arm weight bytes; 138/138 credit traces S>=-(n-b), S(T)>0",
    ),
    "C05": dict(
        work="head timing panels (fixed 96 updates; CPU threshold) for uniform1, uniform4, cv_adaptive1, cv_damped1, cv_credit1, dense and union",
        gate="direction A/B effect sizes typed by CPU and test CE; run on a quiet machine; no P2 claim",
    ),
    "C06": dict(
        work="GPU student training for 23 lanes (widths 2-32, targets F, Fmix, K-grid, Kpilot, PF, PM, PJpilot, PJig), paid pilots",
        gate="63 models per lane with byte SHA receipts; GPU cost typed separately",
    ),
    "C07": dict(
        work="root-decision evaluation, width cost probes, M1/M2, exchange rates, R04/R07 discriminators, R08 certificate audit",
        gate="M1: upper 95% bound of macro typed-regret difference <= 0.010 at N=32 and N=128; M2 at equal measured CPU",
    ),
    "C08": dict(
        work="interleaved paired kernel timing; regime-typed CPU panel",
        gate="paired CPU ratio with interval; >=95% of CPU-panel queries reach >= N_k/2 iterations, none init-only",
    ),
    "C09": dict(
        work="terminal games (M3) and independent review",
        gate="lower 95% bound of the macro score rate >= 0.45; censoring reported",
    ),
    "C10": dict(
        work="MathHarness159, report, figures, evidence JSON, NEXT160, portable ZIP, backup coverage and deduplication",
        gate="no deferred raw files at the final manifest; restore from the final bundle and stores verified",
    ),
}


def main():
    checks = {}
    checks["branch"] = C.git("branch", "--show-current") == C.BRANCH
    checks["parent_is_ancestor"] = C.git("merge-base", C.PARENT, "HEAD") == C.PARENT
    checks["parent_tree"] = C.git("rev-parse", C.PARENT + "^{tree}") == C.PARENT_TREE
    checks["base_receipt_equals_parent_record"] = C.read(
        C.BACKUP / "BASE159.json"
    ) == C.read(D / "PARENT159.json")
    checks["mathharness158_sha"] = (
        C.sha(C.P158 / "MATHHARNESS158.json") == C.PARENT_HARNESS_SHA
    )
    checks["engine_plan_sha"] = C.sha(D / "ENGINE_PLAN159.json") == ENGINE_PLAN_SHA
    checks["binaries"] = {k: C.sha(p) == digest for k, (p, digest) in BINARIES.items()}
    checks["anchors"] = len(C.anchor_check())
    kernel = C.read(RUN / "kernel_check159/KERNEL_IDENTITY159.json")
    checks["kernel_identity"] = dict(
        queries=kernel["total_queries"],
        all_equal=kernel["all_reference_equal"] and kernel["all_transposed_equal"],
    )
    ev, an, tr = (
        constants(D / "evaluate159.py"),
        constants(D / "analysis159.py"),
        constants(D / "train159.py"),
    )
    ga, hd, en = (
        constants(D / "games159.py"),
        constants(D / "head159.py"),
        constants(D / "engine159.py"),
    )
    frozen = dict(
        budgets=[8, 22, 32, 90, 128, 358, 512],
        secondary=[32, 128],
        widths=[2, 4, 8, 16, 32],
        seeds=[1595101, 1595103, 1595107],
        delta=0.010,
        bootstrap=2000,
        strength_margin=0.45,
        games_iterations=32,
        games_openings=16,
        head_updates=96,
        head_cap=4096,
        head_windows=3,
    )
    found = dict(
        budgets=list(ev["BUDGETS"]),
        secondary=list(ev["SECONDARY"]),
        widths=list(tr["WIDTHS"]),
        seeds=list(tr["SEEDS"]),
        delta=an["DELTA"],
        bootstrap=an["B"],
        strength_margin=0.45,
        games_iterations=ga["N_MOVE"],
        games_openings=ga["OPENINGS"],
        head_updates=hd["UPDATES"],
        head_cap=hd["CAP"],
        head_windows=hd["WINDOWS"],
    )
    checks["frozen_constants_equal"] = frozen == found
    checks["engine_widths_equal"] = list(en["WIDTHS"]) == frozen["widths"]
    checks["game_seeds_equal"] = list(ga["SEEDS"]) == frozen["seeds"]
    checks["credit_arm_declared"] = "cv_credit1" in hd["ARMS"]
    flat = [v for v in checks.values() if isinstance(v, bool)] + list(
        checks["binaries"].values()
    )
    passed = (
        all(flat)
        and checks["kernel_identity"]["all_equal"] is True
        and checks["anchors"] > 0
    )
    contract = dict(
        schema="origin159_execution_contract/v1",
        stages=STAGES,
        frozen=frozen,
        producers={p: C.sha(D / p) for p in PRODUCERS},
        binaries={
            k: dict(path=str(p), sha256=digest) for k, (p, digest) in BINARIES.items()
        },
        engine_plan=dict(path="ENGINE_PLAN159.json", sha256=ENGINE_PLAN_SHA),
        change_rule=(
            "a producer changed after C01 is recorded in the stage that runs it with old and new "
            "SHA and the reason; outputs of different producer SHAs are never pooled"
        ),
        separation=(
            "oracle, unmatched-compute and external-evaluator results stay diagnostics; backup and "
            "verification cost is typed apart from scientific compute; P2 is not claimed"
        ),
        raw_snapshot_rule="files changing while hashed or copied are deferred, listed, and captured later",
    )
    C.write(D / "CONTRACT159.json", contract)
    value = dict(
        stage="C01",
        pass_=passed,
        checks=checks,
        contract_sha256=C.sha(D / "CONTRACT159.json"),
        frozen_found=found,
    )
    value["pass"] = value.pop("pass_")
    C.write(RUN / "pending_stage_drafts/C01_CHECK.json", value)
    print("C01_CHECK", json.dumps(dict(pass_=passed, checks=checks)), flush=True)


if __name__ == "__main__":
    main()
