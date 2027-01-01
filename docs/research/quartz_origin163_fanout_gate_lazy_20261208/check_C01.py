#!/usr/bin/env python3
"""Origin163 C01: baseline identity checks and machine-checked execution contract (CONTRACT163.json).

Writes D/CONTRACT163.json and RUN/pending_stage_drafts/C01_CHECK.json.
"""

import json
import subprocess
from pathlib import Path

import common163 as C
import engine163 as E

CPU_VENV = "/home/cosmosapjw/quantum/research/quartz_origin159_compact_search_20261207/venv/bin/python"
GPU_VENV = (
    "/home/cosmosapjw/quantum/research/quartz_origin159_gpu_env_20261207/bin/python"
)


def main():
    checks, problems = {}, []
    checks["branch"] = C.git("branch", "--show-current")
    checks["parent_is_ancestor"] = (
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", C.PARENT, "HEAD"], cwd=C.ROOT
        ).returncode
        == 0
    )
    checks["parent_tree"] = C.git("rev-parse", C.PARENT + "^{tree}")
    checks["origin162_dir_unchanged"] = (
        C.git(
            "diff",
            "--name-only",
            C.PARENT,
            "HEAD",
            "--",
            str(C.P162.relative_to(C.ROOT)),
        )
        == ""
    )
    checks["src_unchanged_so_far"] = (
        C.git("diff", "--name-only", C.PARENT, "HEAD", "--", "src") == ""
    )
    checks["harness162_sha"] = C.sha(C.P162 / "MATHHARNESS162.json")
    checks["binary161_sha"] = E.sha(E.BINARY161)
    checks["binary162_sha"] = E.sha(E.BINARY162)
    checks["base_receipt_equal"] = C.read(C.BACKUP / "BASE163.json") == C.read(
        C.D / "PARENT163.json"
    )
    checks["anchors"] = len(C.anchor_check())
    checks["cpu_venv_exists"] = Path(CPU_VENV).is_file()
    checks["gpu_venv_exists"] = Path(GPU_VENV).is_file()
    frozen = C.read(C.D / "PREDICTIONS163_FROZEN.json")
    r10 = C.git(
        "log",
        "--format=%H",
        "-1",
        "--",
        str((C.D / "PREDICTIONS163_FROZEN.json").relative_to(C.ROOT)),
    )
    checks["predictions_commit"] = r10
    checks["predictions_frozen_in_R10_commit"] = C.git(
        "log", "-1", "--format=%s", r10
    ).startswith("research(origin163 R10)")
    checks["predictions"] = [p["id"] for p in frozen["predictions"]]
    for key, want in (
        ("branch", C.BRANCH),
        ("parent_tree", C.PARENT_TREE),
        ("harness162_sha", C.PARENT_HARNESS_SHA),
        ("binary161_sha", E.BINARY161_SHA),
        ("binary162_sha", E.BINARY162_SHA),
    ):
        if checks[key] != want:
            problems.append(key)
    for key in (
        "parent_is_ancestor",
        "origin162_dir_unchanged",
        "src_unchanged_so_far",
        "base_receipt_equal",
        "predictions_frozen_in_R10_commit",
        "cpu_venv_exists",
        "gpu_venv_exists",
    ):
        if not checks[key]:
            problems.append(key)
    if len(checks["predictions"]) != 15:
        problems.append("prediction_count")
    frozen_model_shas = {lane: E.sha(E.frozen_model(lane)) for lane in E.lanes()}
    contract = {
        "schema": "origin163_contract/v1",
        "parent": {
            "head": C.PARENT,
            "tree": C.PARENT_TREE,
            "harness162_sha256": C.PARENT_HARNESS_SHA,
        },
        "binaries": {
            "mcts_demo161": {"path": str(E.BINARY161), "sha256": E.BINARY161_SHA},
            "mcts_demo162": {"path": str(E.BINARY162), "sha256": E.BINARY162_SHA},
        },
        "environments": {
            "cpu_python": CPU_VENV,
            "gpu_python": GPU_VENV,
            "gpu_device": "NVIDIA GeForce RTX 3070 (8 GB VRAM, torch 2.11.0+cu128, TF32 disabled)",
        },
        "predictions_sha256": C.sha(C.D / "PREDICTIONS163_FROZEN.json"),
        "predictions_commit": r10,
        "frozen_model_sha256": frozen_model_shas,
        "frozen": {
            "source_paths": list(C.SOURCE_PATHS),
            "repair8": list(E.REPAIR8),
            "large12": list(E.LARGE12),
            "switches": {
                "QUARTZ163_LAZY_PREFETCH": "1 = keep lock-free slot_ptrs prefetch in lazy mode (R03)",
                "QUARTZ163_TT_REUSE": "1 = lazy + lock-free prefetch + thread-local bucket pool with O(occupied) reset and O(256) size (R03)",
                "QUARTZ163_V4": "1 = QUARTZ161_V2 + QUARTZ163_TT_REUSE + QUARTZ162_TIE=hybrid unless QUARTZ162_TIE is set",
            },
            "identity": {
                "criteria": "R04 I1-I7",
                "panel": {
                    "lanes": 23,
                    "roots": 32,
                    "budgets": [32, 128],
                    "replay_cpu_queries": 368,
                },
            },
            "network_repair": {
                "lanes": list(E.REPAIR8),
                "width": 32,
                "seeds": [1595101, 1595103, 1595107],
                "stage1": "colour-flip 8192 rows, concentration weights, Go early-pass suppression, lambda_side=2.0, regen 512 visits",
                "stage2": "colour-flip 8192 regenerated rows, lambda_side=2.0, cal 0-127 selection only (zero test access)",
                "gpu_cap_s": 600.0,
            },
            "timing": {
                "protocol": "23 lanes x 64 test roots x {32,128} x 3 repeats; arms b161_V2, b163_V2, b163_lazy162, b163_lazypref, b163_reuse, b163_V4",
                "g5_per_lane_min": 0.95,
                "g5_large12_n128_min": 1.00,
            },
            "evaluation": {
                "panel": "23 lanes x (cal 0-127, test 0-255) x {32,128}; override-corrected Frontier baseline; post-repair q vs prior at n* <= 1 by family (no lane-specific rule)",
            },
            "selection": {
                "B": 20000,
                "compare_B": 2000,
                "replicate_seeds": 32,
                "delta": 0.010,
                "alpha": 0.05,
                "e4_decisions": 1165824,
            },
            "games": {
                "protocol": "R07 low-load (1 worker on 8 short-budget lanes, 2 workers on 15 lanes, nothing else running; baseline median entry < 0.50 * budget)",
                "matchups": [
                    "M1: V3 vs V2 (frozen)",
                    "M2: V2hybrid vs V2 (frozen)",
                    "M3: V4_frozen vs V2 (frozen)",
                    "M4: V4_rep vs V2_frozen (repaired23)",
                    "M5: V2hybrid_rep vs V2_rep (REPAIR8)",
                ],
                "g6_per_lane_bound": "no lane < 0.40 with max(boot_ci95_upper, wilson_95_upper) < 0.50",
            },
            "gate": "R08 G1-G7 (C08 before C09; C09 can only lower a level, never raise it)",
            "bootstrap": {
                "macro": "six families",
                "replicates": 2000,
                "selection_replicates": 20000,
                "namespace": "origin163:",
                "unit": "game cluster within lane",
            },
            "P2": "Gomoku7 >=30% NN-evaluation reduction plus original preregistered noninferiority stays separate and unpromoted",
        },
    }
    C.write(C.D / "CONTRACT163.json", contract)
    checks["contract_sha256"] = C.sha(C.D / "CONTRACT163.json")
    value = dict(
        stage="C01", checks=checks, problems=problems, **{"pass": not problems}
    )
    C.write(C.RUN / "pending_stage_drafts" / "C01_CHECK.json", value)
    print(
        "C01_CHECK",
        json.dumps(
            dict(
                passed=value["pass"],
                problems=problems,
                r10=r10[:12],
                contract_sha=checks["contract_sha256"][:12],
            )
        ),
    )


if __name__ == "__main__":
    main()
