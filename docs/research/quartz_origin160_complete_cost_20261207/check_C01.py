#!/usr/bin/env python3
"""C01: baseline identities and the machine-checked Origin160 execution contract.

Writes CONTRACT160.json (research directory) and C01_CHECK.json (stage drafts). The
contract holds the R10 frozen design as data; later stage checks compare their producers'
constants with it (read with `ast`, without running the producers).
"""

import json
import subprocess

import common160 as C

D, RUN = C.D, C.RUN
RUN159 = C.ROOT.parent / "quartz_origin159_compact_search_run_20261207"
BINARY159 = (
    RUN159 / "native159/mcts_demo159",
    "75fb7d76dfc1455a4e0a7558b38dcfc3fa9480985a7830db246f7967242d0e73",
)
ENGINE_PLAN159_SHA = "aaaa7b600a8955b067f789b2ee8fbe4223490425f077770c189a7764b1fa26b1"
ATTESTATION159_SHA_PREFIX = None  # checked through common160.parent_ids at init

STAGES = {
    "C01": dict(
        work="baseline identities and execution contract",
        gate="all identity checks true; contract equals the R10 frozen table",
    ),
    "C02": dict(
        work="native switches QUARTZ160_{POLL,FAST,HASH,FEATURES,V,PRIOR_TEMPERATURE,ROOT_MINIMUM}; build; native tests; identity panel",
        gate="native tests pass; chosen move, root visits, root Q, iterations and evaluator calls equal on 23 lanes x 16 roots x N {32,128} x 2 models for default, each V switch and package V",
    ),
    "C03": dict(
        work="gen2: 2,048 extra trajectory rows per lane; refcal: references for calibration roots 0-127",
        gate="23 lanes; no feature alias with any Origin159 row; teacher identity receipts",
    ),
    "C04": dict(
        work="GPU students: 5 widths x 4 row sizes x {fixed, early stop} x 3 seeds; truncated selector",
        gate="2,760 model receipts with SHA; 1,380 selector receipts; GPU cost typed separately",
    ),
    "C05": dict(
        work="paired interleaved timing binary159 vs binary160 V off vs V on; equal-CPU regret panel",
        gate="kappa_hat with interval; prediction (i) [1.10, 1.35]; regret difference typed at equal CPU",
    ),
    "C06": dict(
        work="prior temperature calibration at N=8 and test at N in {8,32,128}",
        gate="tau_hat per width; predictions (v)",
    ),
    "C07": dict(
        work="frontier evaluation of early-stopped students; fixed-sequence selection; held-out validation",
        gate="per-lane and per-family frontier with validation pass share; predictions (iii), (iv)",
    ),
    "C08": dict(
        work="regime panel under the root-minimum contract and deadline polling",
        gate="reach share >= 0.95 for every N_k; zero initialization-only queries; overshoot distribution reported",
    ),
    "C09": dict(
        work="equal-CPU games (V on vs off; frontier width vs width 32) and independent recomputation",
        gate="score rates with intervals; recomputation equal",
    ),
    "C10": dict(
        work="MathHarness160, report, figures, evidence JSON, NEXT161, portable ZIP, backup coverage and deduplication",
        gate="restore from the final bundle verified; no deferred raw files at the final manifest",
    ),
}
FROZEN = dict(
    package_v_switches=[
        "QUARTZ160_POLL=deadline",
        "QUARTZ160_FAST=1",
        "QUARTZ160_HASH=fx",
        "QUARTZ160_FEATURES=table",
    ],
    theta=0.5,
    kernel="QUARTZ159_EVAL=transposed",
    identity_panel=dict(
        lanes=23, roots=16, budgets=[32, 128], models=["frozen32", "w8_F_s1595101"]
    ),
    timing=dict(
        roots=64,
        widths=[2, 32],
        budget=128,
        repeats=3,
        arms=["binary159", "v_off", "v_on"],
    ),
    equal_cpu=dict(roots=128, widths=[2, 32], nominal=[32, 128], seed=1595101),
    rows=[512, 1024, 2048, 4096],
    widths=[2, 4, 8, 16, 32],
    seeds=[1595101, 1595103, 1595107],
    stopping=["fixed200", "calibration_early_stop_every10"],
    selector=dict(
        widths=[8, 32], alphas=[0.0, 0.25, 0.5, 0.75, 1.0], truncation=[0.10, 0.25]
    ),
    temperature=dict(
        taus=[0.8, 1.0, 1.25, 1.6, 2.0],
        widths=[2, 8, 32],
        select_budget=8,
        test_budgets=[8, 32, 128],
        calibration_roots=[0, 128],
    ),
    frontier=dict(
        rows=[2048, 4096],
        budgets=[32, 128],
        order=[16, 8, 4, 2],
        alpha=0.05,
        delta=0.010,
        calibration_roots=[0, 128],
        test_roots=256,
    ),
    regime=dict(
        calibration_roots=[64, 128],
        quantile=99,
        jitter_quantile=90,
        test_roots=64,
        targets=[8, 32, 128],
        models=["frozen32", "w8_F_s1595101"],
        pass_reach=0.95,
    ),
    games=dict(
        openings=16,
        colours=2,
        seeds=[1595101, 1595103, 1595107],
        cpu_budget="C(32) per move",
        matchups=["V_on_vs_V_off_frozen32", "frontier_width_vs_w32_rows4096_es"],
        strength_margin=0.45,
    ),
    bootstrap=dict(
        replicates=2000,
        unit="game cluster within lane",
        seed="sha256",
        macro="six families",
    ),
    predictions=[
        "kappa macro in [1.10, 1.35]",
        "package V decisions identical on the C02 panel",
        "early stopping helps width 32 more than width 2",
        "w32 - w2 held-out loss falls from 2048 to 4096 rows",
        "tau_hat increases with width; width-2 N=8 deficit not removed",
        "zero init-only; reach >= 0.95",
        "truncated selection agrees with full-grid argmin in >= 60% of cases at T_s = 25%",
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
        C.BACKUP / "BASE160.json"
    ) == C.read(D / "PARENT160.json")
    checks["mathharness159_sha"] = (
        C.sha(C.P159 / "MATHHARNESS159.json") == C.PARENT_HARNESS_SHA
    )
    checks["engine_plan159_sha"] = (
        C.sha(C.P159 / "ENGINE_PLAN159.json") == ENGINE_PLAN159_SHA
    )
    checks["binary159"] = C.sha(BINARY159[0]) == BINARY159[1]
    checks["anchors"] = len(C.anchor_check())
    checks["origin159_run_untouched"] = (
        subprocess.run(
            [
                "git",
                "status",
                "--porcelain",
                "--",
                "docs/research/quartz_origin159_compact_search_20261207",
            ],
            cwd=C.ROOT,
            capture_output=True,
            text=True,
        ).stdout.strip()
        == ""
    )
    r10 = C.read(D / "R10_CHECK.json")
    checks["forecast_under_cap"] = r10["cpu_total_high_s"] <= FROZEN["cpu_cap_s"]
    contract = dict(
        schema="origin160_execution_contract/v1",
        stages=STAGES,
        frozen=FROZEN,
        r10_check_sha256=C.sha(D / "R10_CHECK.json"),
        r10_sha256=C.sha(D / "R10.md"),
        parent=dict(head=C.PARENT, tree=C.PARENT_TREE),
        binary159=dict(path=str(BINARY159[0]), sha256=BINARY159[1]),
    )
    C.write(D / "CONTRACT160.json", contract)
    ok = all(v is True or (k == "anchors" and v >= 3) for k, v in checks.items())
    value = dict(
        stage="C01", checks=checks, contract_sha256=C.sha(D / "CONTRACT160.json")
    )
    value["pass"] = bool(ok)
    C.write(RUN / "pending_stage_drafts/C01_CHECK.json", value)
    print("C01_CHECK", json.dumps(value), flush=True)


if __name__ == "__main__":
    main()
