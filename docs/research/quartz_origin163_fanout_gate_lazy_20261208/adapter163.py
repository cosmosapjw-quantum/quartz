#!/usr/bin/env python3
"""Build MathHarness163 events from Origin163 raw analysis and verification files (C10).

Panels are signed so positive gain favours the candidate:
  - minus a typed-regret difference (repaired - frozen; hybrid - last; q - prior at n* <= 1)
  - complete-CPU saving 1 - 1/ratio (reuse vs V2 at N=32, N=128)
  - paired reduction in budgeted queries > 1.5x (V2 minus V4)
  - game score rate minus 0.5 (low-load equal-CPU panels)
Diagnostic counts, gate levels, fan-out shares, stability flip rates, and R01 prior diagnosis
are marked diagnostic=True (zero performance credit). Raw components carry SHA-256 digests.
"""

import glob
import hashlib
import json
from pathlib import Path

import numpy as np

import common163 as C
import engine163 as E

RUN = C.RUN
B = 2000


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def comp(paths, role):
    return [dict(path=str(p), sha256=sha(p), role=role) for p in sorted(paths)]


def ev(
    namespace,
    unit,
    consumer,
    cid,
    comparison,
    estimand,
    resource,
    workload,
    panel,
    components,
    diagnostic,
    status,
    group,
):
    return dict(
        namespace=namespace,
        unit=unit,
        semantic_consumer=consumer,
        candidate_id=cid,
        comparison=comparison,
        estimand=estimand,
        resource_contract=resource,
        workload_contract=workload,
        panel=panel,
        raw_components=components,
        diagnostic=diagnostic,
        evidence_status=status,
        correlation_group=group,
    )


def neg(m):
    return dict(gain=-m["value"], lower=-m["ci95"][1], upper=-m["ci95"][0])


def tail_panel():
    """Paired share of budgeted queries > 1.5x, V2 minus V4; bootstrap over (lane, root) clusters."""
    diffs, clusters = [], []
    for f in sorted(glob.glob(str(RUN / "regime163" / "*.json"))):
        if f.endswith("REGIME163.json"):
            continue
        d = C.read(f)
        for _, m in sorted(d["models"].items()):
            for a, b in zip(m["records"]["V2"], m["records"]["V4"]):
                diffs.append(
                    float(a["cpu_ns"] > 1.5 * a["budget_ns"])
                    - float(b["cpu_ns"] > 1.5 * b["budget_ns"])
                )
                clusters.append(f"{d['lane']}:{a['root']}")
    diffs = np.asarray(diffs)
    ids, inv = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inv, weights=diffs, minlength=len(ids))
    counts = np.bincount(inv, minlength=len(ids)).astype(float)
    rng = np.random.default_rng(
        int.from_bytes(hashlib.sha256(b"origin163:adapter:tail").digest()[:8], "little")
    )
    draws = rng.integers(0, len(ids), size=(B, len(ids)))
    boot = sums[draws].sum(1) / counts[draws].sum(1)
    return dict(
        gain=float(diffs.mean()),
        lower=float(np.percentile(boot, 2.5)),
        upper=float(np.percentile(boot, 97.5)),
    )


def build_events():
    events = []

    # R01: prior position-dependence & encoder-vs-training diagnosis (diagnostic)
    events.append(
        ev(
            "learning",
            "prior_position_dependence_diag",
            "diag:prior_position_dependence",
            "N163-R01",
            "13-lane prior feature-collision, matrix-rank and static-logit diagnosis",
            "0 x_collisions, full rank 255-256, static logit variance share 0.879-0.974",
            "calibration_rows",
            "13 lanes x 256 roots",
            None,
            comp(
                [
                    RUN / "probe163/PRIOR_DIAG163.json",
                    RUN / "probe163/FLIP_CHECK163.json",
                ],
                "R01/R02 diagnostic probes",
            ),
            True,
            "diagnostic",
            "prior_diag",
        )
    )

    # R02 / C06: GPU side-balanced repair regret vs frozen on Origin159 frozen references + fan-out diagnostic
    ev_sum = C.read(RUN / "learning163/EVAL163_SUMMARY.json")
    ecomp = comp(
        glob.glob(str(RUN / "learning163/eval163/*.npz")),
        "post-repair 23-lane evaluation arrays",
    )
    for n in (32, 128):
        events.append(
            ev(
                "decision",
                "typed_regret_difference_repaired_vs_frozen",
                "repair:regret_vs_frozen",
                "N163-R02",
                f"repaired23 V3h minus frozen V3h on Origin159 frozen references (N={n})",
                "minus typed regret difference (six-family macro, test roots)",
                f"equal_logical_iterations_N{n}",
                "23 lanes x 256 test roots, hidden-32",
                neg(ev_sum["repair_macro"][f"N{n}"]),
                ecomp,
                False,
                "finite_empirical_panel",
                "repair_eval",
            )
        )
    events.append(
        ev(
            "learning",
            "fanout_share_repaired_N32",
            "repair:fanout_N32",
            "N163-R02",
            "held-out test fan-out share on REPAIR8 after GPU repair",
            "max_lane fan-out share at N=32 (0.1602 < 0.25 across REPAIR8)",
            "equal_logical_iterations_N32",
            "8 repaired lanes x 256 test roots",
            None,
            comp(
                [RUN / "learning163/EVAL163_SUMMARY.json", C.D / "C04_CHECK.json"],
                "repair fan-out summary",
            ),
            True,
            "diagnostic",
            "repair_eval",
        )
    )

    # R03 / C05: O(occupied) bucket reuse complete CPU, lazypref diagnostic, entry diagnostic, G4 budget tail
    tm = C.read(RUN / "timing163/TIMING163.json")["ratios"]
    tcomp = comp(glob.glob(str(RUN / "timing163/*.npz")), "paired 6-arm timing arrays")
    for n in (32, 128):
        r = tm[f"reuse_process_N{n}"]
        events.append(
            ev(
                "cost",
                "complete_cpu_saving_reuse_vs_V2",
                "reuse:complete_cost",
                "N163-R03",
                f"mcts_demo163 V2 vs V2 + O(occupied) TT bucket reuse (N={n})",
                f"1 - 1/ratio at N = {n} (six-family macro)",
                f"same_decisions_fixed_N{n}",
                "23 lanes x 64 test roots x 3 repeats, frozen hidden-32",
                dict(
                    gain=1.0 - 1.0 / r["ratio"],
                    lower=1.0 - 1.0 / r["ci95"][0],
                    upper=1.0 - 1.0 / r["ci95"][1],
                ),
                tcomp,
                False,
                "finite_empirical_panel",
                "timing_panel",
            )
        )
        lp = tm[f"lazypref_process_N{n}"]
        events.append(
            ev(
                "cost",
                "complete_cpu_saving_lazypref_vs_V2",
                "lazypref:complete_cost",
                "N163-R03",
                f"mcts_demo163 V2 vs V2 + prefetch-kept lazy TT (N={n}, diagnostic ablation)",
                f"1 - 1/ratio at N = {n} (ablation inside timing panel)",
                f"same_decisions_fixed_N{n}",
                "23 lanes x 64 test roots x 3 repeats, frozen hidden-32",
                dict(
                    gain=1.0 - 1.0 / lp["ratio"],
                    lower=1.0 - 1.0 / lp["ci95"][0],
                    upper=1.0 - 1.0 / lp["ci95"][1],
                ),
                tcomp,
                True,
                "diagnostic",
                "timing_panel",
            )
        )
        events.append(
            ev(
                "cost",
                "entry_cpu_ratio_reuse_vs_V2",
                "reuse:entry_segment",
                "N163-R03",
                f"entry CPU V2 / V2 + reuse (N={n}, part of complete CPU)",
                f"entry ratio at N = {n} (diagnostic)",
                f"same_decisions_fixed_N{n}",
                "timing panel",
                None,
                tcomp,
                True,
                "diagnostic",
                "timing_panel",
            )
        )
    rcomp = comp(
        [
            f
            for f in glob.glob(str(RUN / "regime163/*.json"))
            if not f.endswith("REGIME163.json")
        ],
        "G4 regime records",
    )
    events.append(
        ev(
            "regime",
            "overshoot_share_reduction_over_1_5",
            "reuse:budget_tail",
            "N163-R03",
            "V2 (mcts_demo161) minus V4 (mcts_demo163) budgeted queries > 1.5x",
            "paired share above 1.5x budget, V2 minus V4 (pooled over 8,832 queries)",
            "origin160_C08_budgets",
            "23 lanes x 2 models x 64 test roots x 3 targets",
            tail_panel(),
            rcomp,
            False,
            "finite_empirical_panel",
            "regime_panel",
        )
    )

    # R04 / C02, C05, C06, C07, C08: exact identity checks (diagnostic)
    events.append(
        ev(
            "decision",
            "identity_mismatches",
            "identity:panels_and_E4",
            "N163-R04",
            "C02 I1-I7, C05 timing (35,328), C06 frozen (17,664), C07 E4 (1,165,824), C08 clean build",
            "exact zero mismatches and bit-identical rebuild",
            "fixed_logical_diagnostic",
            "all 23 lanes",
            None,
            comp(
                [
                    C.D / "C02_CHECK.json",
                    C.D / "C05_CHECK.json",
                    C.D / "C06_CHECK.json",
                    C.D / "C07_CHECK.json",
                    C.D / "C08_CHECK.json",
                ],
                "identity and clean-build checks",
            ),
            True,
            "exact_property",
            "identity",
        )
    )

    # R05 / C06: post-repair hybrid rule and Item 4 q vs prior at n* <= 1
    for n in (32, 128):
        events.append(
            ev(
                "decision",
                "typed_regret_difference_rule_minus_last",
                "rule:hybrid_repaired",
                "N163-R05",
                f"repaired23 hybrid minus override-corrected engine move (N={n})",
                "minus typed regret difference (six-family macro, test roots)",
                f"equal_logical_iterations_N{n}",
                "23 lanes x 256 test roots, repaired23",
                neg(ev_sum["rules_repaired23"][f"hybrid_vs_last_N{n}"]),
                ecomp,
                False,
                "finite_empirical_panel",
                "repair_eval",
            )
        )
    events.append(
        ev(
            "decision",
            "q_minus_prior_at_top1_repaired",
            "rule:q_vs_prior_top1_repaired",
            "N163-R05",
            "repaired23 unconditional macro contribution of (q - prior) restricted to n* <= 1 roots (N=32)",
            "minus unconditional (q - prior) contribution at n* <= 1 (six-family macro)",
            "equal_logical_iterations_N32",
            "23 lanes x 256 test roots, repaired23",
            neg(
                ev_sum["item4_q_vs_prior_repaired23"][
                    "unconditional_top1_contribution_N32"
                ]
            ),
            ecomp,
            False,
            "finite_empirical_panel",
            "repair_eval",
        )
    )

    # R06 / C07: 20,000-replicate Holm stability (diagnostic)
    events.append(
        ev(
            "selection",
            "bootstrap_seed_width_flip_rate",
            "selection:holm_20k_stability",
            "N163-R06",
            "32-seed Holm step-down stability at B=20,000 vs B=2,000 (delta=0.010)",
            "hybrid flip rate 0.00272 -> 0.00000 (23/23 exact); last 0.02446 -> 0.00272",
            "holm_calibration_to_test_20k",
            "23 lanes x 32 replicate seeds",
            None,
            comp(
                [RUN / "learning163/SELECTION163.json", C.D / "C07_CHECK.json"],
                "selection stability",
            ),
            True,
            "diagnostic",
            "selection",
        )
    )

    # R07 / R08 / C09: low-load equal-CPU games and revised gate level
    deploy = RUN / "deploy163/DEPLOY163.json"
    events.append(
        ev(
            "deploy",
            "gate_level",
            "gate:deploy_level",
            "N163-R08",
            "revised R08 gate (G1-G7 with per-lane G5 and low-load per-lane G6)",
            "deploy levels D0-D3 (reuse=D3; V4_repaired/V4_frozen/V2hybrid_*/V3_frozen/lazy162/lazypref=D1)",
            "gate163_thresholds",
            "C02-C09 evidence",
            None,
            comp(
                [deploy, C.D / "C08_CHECK.json", C.D / "C09_CHECK.json"],
                "revised gate verdicts",
            ),
            True,
            "diagnostic",
            "gate",
        )
    )
    games = C.read(RUN / "games163/GAMES163.json")["panels"]
    gcomp = comp(
        [RUN / "games163" / f"{l}.json.gz" for l in E.lanes()], "low-load game records"
    )
    for pkey, consumer, cid, resource in (
        (
            "V3_vs_V2_frozen32",
            "games:V3_vs_V2_frozen32",
            "N163-R07",
            "low_load_equal_cpu_games_23",
        ),
        (
            "V2hybrid_vs_V2_frozen32",
            "games:V2hybrid_vs_V2_frozen32",
            "N163-R07",
            "low_load_equal_cpu_games_23",
        ),
        (
            "V4_frozen_vs_V2_frozen32",
            "games:V4_frozen_vs_V2_frozen32",
            "N163-R07",
            "low_load_equal_cpu_games_23",
        ),
        (
            "V4_rep_vs_V2_frozen32_23",
            "games:V4_rep_vs_V2_frozen32_23",
            "N163-R08",
            "low_load_equal_cpu_games_23",
        ),
        (
            "V4_rep_vs_V2_frozen32_repair8",
            "games:V4_rep_vs_V2_frozen32_repair8",
            "N163-R02",
            "low_load_equal_cpu_games_repair8",
        ),
        (
            "V2hybrid_rep_vs_V2_rep_23",
            "games:V2hybrid_rep_vs_V2_rep_23",
            "N163-R05",
            "low_load_equal_cpu_games_23",
        ),
    ):
        g = games[pkey]
        events.append(
            ev(
                "strength",
                "score_rate",
                consumer,
                cid,
                pkey,
                "score rate minus 0.5 (six-family macro, low-load equal-CPU games)",
                resource,
                "lanes x 16 openings x 2 colours x 3 seeds",
                dict(
                    gain=g["score"] - 0.5,
                    lower=g["ci95"][0] - 0.5,
                    upper=g["ci95"][1] - 0.5,
                ),
                gcomp,
                False,
                "finite_empirical_panel",
                "games",
            )
        )
    return events


if __name__ == "__main__":
    out = build_events()
    print(
        "EVENTS163",
        len(out),
        json.dumps(
            [
                dict(u=e["unit"], c=e["candidate_id"], d=e["diagnostic"], p=e["panel"])
                for e in out
            ]
        )[:2500],
    )
