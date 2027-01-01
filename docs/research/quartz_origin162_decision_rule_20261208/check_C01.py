#!/usr/bin/env python3
"""Origin162 C01: baseline identity checks and the machine-checked execution contract (CONTRACT162.json).
Writes D/CONTRACT162.json and RUN/pending_stage_drafts/C01_CHECK.json."""

import json
import subprocess

import common162 as C
import engine162 as E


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
    checks["origin161_dir_unchanged"] = (
        C.git(
            "diff",
            "--name-only",
            C.PARENT,
            "HEAD",
            "--",
            str(C.P161.relative_to(C.ROOT)),
        )
        == ""
    )
    checks["src_unchanged_so_far"] = (
        C.git("diff", "--name-only", C.PARENT, "HEAD", "--", "src") == ""
    )
    checks["harness161_sha"] = C.sha(C.P161 / "MATHHARNESS161.json")
    checks["binary161_sha"] = E.sha(E.BINARY161)
    checks["base_receipt_equal"] = C.read(C.BACKUP / "BASE162.json") == C.read(
        C.D / "PARENT162.json"
    )
    checks["anchors"] = len(C.anchor_check())
    frozen = C.read(C.D / "PREDICTIONS162_FROZEN.json")
    r10 = C.git(
        "log",
        "--format=%H",
        "-1",
        "--",
        str((C.D / "PREDICTIONS162_FROZEN.json").relative_to(C.ROOT)),
    )
    checks["predictions_commit"] = r10
    checks["predictions_frozen_in_R10_commit"] = C.git(
        "log", "-1", "--format=%s", r10
    ).startswith("research(origin162 R10)")
    checks["predictions"] = sorted(frozen["predictions"])
    for key, want in (
        ("branch", C.BRANCH),
        ("parent_tree", C.PARENT_TREE),
        ("harness161_sha", C.PARENT_HARNESS_SHA),
        ("binary161_sha", E.BINARY161_SHA),
    ):
        if checks[key] != want:
            problems.append(key)
    for key in (
        "parent_is_ancestor",
        "origin161_dir_unchanged",
        "src_unchanged_so_far",
        "base_receipt_equal",
        "predictions_frozen_in_R10_commit",
    ):
        if not checks[key]:
            problems.append(key)
    contract = {
        "schema": "origin162_contract/v1",
        "parent": {
            "head": C.PARENT,
            "tree": C.PARENT_TREE,
            "harness161_sha256": C.PARENT_HARNESS_SHA,
        },
        "binary161": {"path": str(E.BINARY161), "sha256": E.BINARY161_SHA},
        "predictions_sha256": C.sha(C.D / "PREDICTIONS162_FROZEN.json"),
        "predictions_commit": r10,
        "frozen": {
            "switches": {
                "QUARTZ162_LAZY_TT": "1 = lazy transposition-table buckets (R03)",
                "QUARTZ162_TIE": "unset = engine rule, no report; last = engine rule + report; prior | q | hybrid (R02)",
                "QUARTZ162_V3": "1 = QUARTZ161_V2 + QUARTZ162_LAZY_TT + QUARTZ162_TIE=hybrid unless QUARTZ162_TIE is set",
            },
            "rules": {
                "last": "max visits, ties to the last edge in descending-prior order",
                "prior": "max visits, ties to max prior then min move id; zero visits -> prior argmax",
                "q": "max visits, ties to max Q then max prior then min move id",
                "hybrid": "q when n* >= 2, prior when n* <= 1",
                "override": "every rule keeps the engine answer where it differs from the last rule",
            },
            "identity": {
                "criteria": "R04 I1-I6",
                "panel": {
                    "lanes": 23,
                    "test_roots": 32,
                    "budgets": [32, 128],
                    "models": ["frozen32"],
                    "replay_cpu_queries": "16 roots per lane",
                },
            },
            "timing": {
                "protocol": "Origin161 C05 (64 test roots, N in {32,128}, 3 repeats, rotated arms, min over repeats, game-cluster bootstrap)",
                "arms": ["V2", "V2+lazy"],
                "concurrency_probe": {
                    "lane": "go5_cn",
                    "budget_ns": 1,
                    "copies": [1, 8, 16],
                    "queries": 2000,
                },
            },
            "remeasurement": {
                "panel": "Origin161 C07 + frozen network (67 models)",
                "budgets": [32, 128],
                "calibration": "roots 0-127, seeds frontier161-cal (origin161 namespace), Origin160 references",
                "test": "256 roots, Origin159 eval seeds and references",
                "env": "QUARTZ161_V2=1 QUARTZ162_LAZY_TT=1 QUARTZ162_TIE=last",
                "certification": "Holm step-down over {16,8,4,2}, alpha 0.05, delta 0.010, intersection over budgets, test validation",
            },
            "flat_prior": {
                "lanes": [
                    "go13_cn",
                    "go13_kr",
                    "go19_cn",
                    "go19_jp",
                    "go19_kr",
                    "gomoku15_caro",
                    "rapfi15",
                ],
                "tests": "R06 T1-T4",
                "retraining_rule": "ridge top-1 headroom >= 0.05 on concentrated-side calibration rows in >= 4 of 7 lanes",
                "arms": {
                    "L": "all labelled rows",
                    "LC": "rows with max target share >= 8/legal",
                },
                "widths": [32, 64, 128],
                "seeds": 3,
                "trainer": "Origin161 train161.py hyperparameters",
                "gpu_cap_s": 2000.0,
            },
            "games": {
                "protocol": "Origin161 C09 (C(32) per move, 16 openings, 2 colours, seeds 1595101/1595103/1595107)",
                "matchups": [
                    "V3 vs V2 (frozen32)",
                    "certified students under V3 vs L-w32 under V3",
                ],
                "margin": 0.45,
            },
            "gate": "R08 G1-G7, levels D0-D3",
            "bootstrap": {
                "macro": "six families",
                "replicates": 2000,
                "unit": "game cluster within lane",
            },
            "cpu_cap_s": 40000.0,
            "P2": "unchanged, separate, unpromoted",
        },
    }
    C.write(C.D / "CONTRACT162.json", contract)
    checks["contract_sha256"] = C.sha(C.D / "CONTRACT162.json")
    value = dict(
        stage="C01", checks=checks, problems=problems, **{"pass": not problems}
    )
    C.write(C.RUN / "pending_stage_drafts" / "C01_CHECK.json", value)
    print("C01_CHECK", json.dumps(value)[:1500])


if __name__ == "__main__":
    main()
