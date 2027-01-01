#!/usr/bin/env python3
"""C01: baseline identities and the machine-checked Origin161 execution contract.

Writes CONTRACT161.json (research directory) and C01_CHECK.json (stage drafts). The contract holds the
R10 frozen design as data; later stage checks compare their producers' constants with it.
"""

import json
import subprocess

import common161 as C

D, RUN = C.D, C.RUN
BINARY160 = (
    C.ROOT.parent
    / "quartz_origin160_complete_cost_run_20261207"
    / "native160"
    / "mcts_demo160",
    "fc33e4a10cd052a27d3e091310e0fa082a122a708bee72b7a462b0b677c6e1b7",
)

STAGES = {
    "C01": dict(
        work="baseline identities and execution contract",
        gate="all identity checks true; contract equals the R10 frozen table",
    ),
    "C02": dict(
        work="native switches QUARTZ161_{DEADLINE=robust,RESIDENT,V2}; widths 64/128; release build; native tests; identity panel",
        gate="native tests pass; fixed-N decisions, root visits, root Q, iterations and evaluator calls equal to b160_V for every 161 arm; width-64/128 priors equal the torch forward",
    ),
    "C03": dict(
        work="unlabelled set U for 23 lanes (R06 producer, cap 32,768)",
        gate="23 receipts; no labelled or held-out feature or history in U; no duplicate feature",
    ),
    "C04": dict(
        work="GPU students: L widths 2-128, LW/KS/KSW widths 2-32, three seeds, stopping on calibration rows 128-255",
        gate="66 x 23 model receipts with SHA; frozen-forward identity per lane; GPU cost typed separately",
    ),
    "C05": dict(
        work="paired timing V vs V2 and control; entry segment and faults; kappa of widths 64/128",
        gate="ratio with interval; prediction P3",
    ),
    "C06": dict(
        work="regime panel under V2 (C08 protocol)",
        gate="prediction P2 (R02/R08 budget criterion)",
    ),
    "C07": dict(
        work="frontier v2: all C04 students at N in {32,128} on calibration and test roots; Holm step-down; arm contrasts",
        gate="predictions P4-P7; per-lane certified widths with test validation",
    ),
    "C08": dict(
        work="production gate on the V2 bundle and the certified students",
        gate="DEPLOY161.json; prediction P9",
    ),
    "C09": dict(
        work="equal-CPU games: V2 vs V; best certified student arm vs L-w32",
        gate="prediction P8; recomputation equal",
    ),
    "C10": dict(
        work="MathHarness161, convergence verdict, report, figures, evidence JSON, NEXT162, portable ZIP, backup coverage and deduplication",
        gate="restore from the final bundle verified; no deferred raw files at the final manifest",
    ),
}
FROZEN = dict(
    switches=dict(
        robust="QUARTZ161_DEADLINE=robust",
        resident="QUARTZ161_RESIDENT=1",
        bundle="QUARTZ161_V2=1",
        reference="QUARTZ160_V=1",
        root_minimum="QUARTZ160_ROOT_MINIMUM=1",
    ),
    robust_rule=dict(s_min=2, rho=2, theta=0.5, first_interval=1),
    residency=dict(
        mmap_threshold=33554432, trim_threshold=1073741824, top_pad=67108864
    ),
    widths=[2, 4, 8, 16, 32, 64, 128],
    kernel="QUARTZ159_EVAL=transposed",
    identity_panel=dict(
        lanes=23,
        roots=16,
        budgets=[32, 128],
        models=["frozen32", "w8_F_s1595101"],
        arms=[
            "b160_default",
            "b160_V",
            "b161_default",
            "b161_V",
            "b161_robust",
            "b161_resident",
            "b161_V2",
        ],
    ),
    unlabelled=dict(
        cap=32768,
        rule="prefixes of labelled histories minus labelled/held-out histories and x256 aliases",
    ),
    students=dict(
        rows=4096,
        seeds=[1595101, 1595103, 1595107],
        stopping="calibration rows 128-255 every 10 epochs",
        arms=dict(
            L=[2, 4, 8, 16, 32, 64, 128],
            LW=[2, 4, 8, 16, 32],
            KS=[2, 4, 8, 16, 32],
            KSW=[2, 4, 8, 16, 32],
        ),
        teacher="mean of the three early-stopped L-w32 students",
        lam=0.5,
        T=1.0,
        stake_eps=0.01,
        q_visits=4,
    ),
    frontier=dict(
        budgets=[32, 128],
        calibration_roots=[0, 128],
        test_roots=256,
        procedure="Holm step-down over {16,8,4,2}",
        alpha=0.05,
        delta=0.010,
        switches="QUARTZ161_V2=1",
    ),
    regime=dict(
        protocol="Origin160 C08",
        targets=[8, 32, 128],
        acceptance=dict(init_only=0, reach=0.95, over_1_5=0.001, over_3=0.0),
    ),
    games=dict(
        openings=16,
        colours=2,
        seeds=[1595101, 1595103, 1595107],
        cpu_budget="C(32) per move",
        matchups=["V2_vs_V_frozen32", "best_certified_student_vs_L_w32"],
        strength_margin=0.45,
    ),
    gate=dict(thresholds="gate161.THRESHOLDS", levels=["D0", "D1", "D2", "D3"]),
    bootstrap=dict(
        replicates=2000,
        unit="game cluster within lane",
        seed="sha256",
        macro="six families",
    ),
    predictions=[
        "P1 identity",
        "P2 budget",
        "P3 timing",
        "P4 LW",
        "P5 KS",
        "P6 KSW > LW",
        "P7 widths 64/128",
        "P8 games",
        "P9 gate level",
    ],
    cpu_cap_s=40000.0,
    P2="unchanged, separate, unpromoted",
)


def main():
    checks = {}
    checks["branch"] = C.git("branch", "--show-current") == C.BRANCH
    checks["parent_is_ancestor"] = C.git("merge-base", C.PARENT, "HEAD") == C.PARENT
    checks["parent_tree"] = C.git("rev-parse", C.PARENT + "^{tree}") == C.PARENT_TREE
    checks["base_receipt_equals_parent_record"] = C.read(
        C.BACKUP / "BASE161.json"
    ) == C.read(D / "PARENT161.json")
    checks["mathharness160_sha"] = (
        C.sha(C.P160 / "MATHHARNESS160.json") == C.PARENT_HARNESS_SHA
    )
    checks["binary160"] = C.sha(BINARY160[0]) == BINARY160[1]
    checks["anchors"] = len(C.anchor_check())
    checks["origin160_docs_untouched"] = (
        subprocess.run(
            [
                "git",
                "status",
                "--porcelain",
                "--",
                "docs/research/quartz_origin160_complete_cost_20261207",
            ],
            cwd=C.ROOT,
            capture_output=True,
            text=True,
        ).stdout.strip()
        == ""
    )
    r10 = C.read(D / "R10_CHECK.json")
    checks["forecast_under_cap"] = r10["total"] <= FROZEN["cpu_cap_s"] and r10["pass"]
    checks["predictions_match_r10"] = len(r10["predictions"]) == len(
        FROZEN["predictions"]
    )
    contract = dict(
        schema="origin161_execution_contract/v1",
        stages=STAGES,
        frozen=FROZEN,
        r10_check_sha256=C.sha(D / "R10_CHECK.json"),
        r10_sha256=C.sha(D / "R10.md"),
        parent=dict(head=C.PARENT, tree=C.PARENT_TREE),
        binary160=dict(path=str(BINARY160[0]), sha256=BINARY160[1]),
    )
    C.write(D / "CONTRACT161.json", contract)
    ok = all(v is True or (k == "anchors" and v >= 3) for k, v in checks.items())
    value = dict(
        stage="C01", checks=checks, contract_sha256=C.sha(D / "CONTRACT161.json")
    )
    value["pass"] = bool(ok)
    C.write(RUN / "pending_stage_drafts/C01_CHECK.json", value)
    print("C01_CHECK", json.dumps(value), flush=True)


if __name__ == "__main__":
    main()
