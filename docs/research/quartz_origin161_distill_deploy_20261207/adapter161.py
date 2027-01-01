#!/usr/bin/env python3
"""Build the MathHarness161 events from the Origin161 analysis files (C10).

Panels are signed so that a positive gain favours the candidate: the reduction of the share of budgeted queries
above 1.5x (V_rm minus V2), the complete-CPU saving 1 - 1/ratio of the bundle, minus a typed regret difference,
score minus one half. Exact counts, gate levels and GPU seconds are diagnostic (no credit). Raw components are
the files the numbers were computed from, with their SHA-256.

Attribution (a scheduling convention, stated once): LW -> N161-R05 (stake weighting); KS and KSW -> N161-R06
(distillation on the held-out-disjoint set U with the ensemble teacher); widths 64/128 -> N161-R07; the budget
tail and clock reads -> N161-R02; bundle CPU -> N161-R03 (residency is the only part of V2 that changes fixed-N
CPU beyond V); V2-vs-V games and the gate level -> N161-R08 (the gate's subject); certification counts and the
student games -> N161-R04; the C09 diagnosis of the temperature-0 tie rule -> N161-C09 (diagnostic only).
"""

import glob
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

import common161 as C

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


def tail_panel():
    """Paired share of queries above 1.5x budget, V_rm minus V2; bootstrap over (lane, root) clusters."""
    diffs, clusters = [], []
    for f in sorted(glob.glob(str(RUN / "regime161" / "*.json"))):
        if f.endswith("REGIME161.json"):
            continue
        d = C.read(f)
        for name, m in sorted(d["models"].items()):
            for a, b in zip(m["records"]["V_rm"], m["records"]["V2"]):
                diffs.append(
                    float(a["cpu_ns"] > 1.5 * a["budget_ns"])
                    - float(b["cpu_ns"] > 1.5 * b["budget_ns"])
                )
                clusters.append(f"{d['lane']}:{a['root']}")
    diffs = np.asarray(diffs)
    ids, inverse = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inverse, weights=diffs, minlength=len(ids))
    counts = np.bincount(inverse, minlength=len(ids)).astype(float)
    rng = np.random.default_rng(
        int.from_bytes(hashlib.sha256(b"origin161:adapter:tail").digest()[:8], "little")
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
    # C06: budget tail of the robust deadline (paired, same session)
    rcomp = comp(
        [
            f
            for f in glob.glob(str(RUN / "regime161" / "*.json"))
            if not f.endswith("REGIME161.json")
        ],
        "regime records",
    )
    events.append(
        ev(
            "regime",
            "overshoot_share_reduction_over_1_5",
            "deadline:robust_budget_tail",
            "N161-R02",
            "V_rm minus V2 on mcts_demo161, same session",
            "share above 1.5x budget, V_rm minus V2 (pooled)",
            "origin160_C08_budgets",
            "23 lanes x 2 models x 64 test roots x 3 targets",
            tail_panel(),
            rcomp,
            False,
            "finite_empirical_panel",
            "bundle_V2",
        )
    )
    for unit in ("reach_half_share", "overshoot_ratio_q99"):
        events.append(
            ev(
                "regime",
                unit,
                "deadline:robust_budget_tail",
                "N161-R02",
                "V2 regime panel",
                unit.replace("_", " "),
                "origin160_C08_budgets",
                "23 lanes x 2 models x 64 test roots x 3 targets",
                None,
                rcomp,
                True,
                "diagnostic",
                "bundle_V2",
            )
        )
    # C02: clock reads of the robust rule at fixed N (exact)
    events.append(
        ev(
            "cost",
            "clock_reads_per_search",
            "deadline:clock_reads",
            "N161-R02",
            "robust vs deadline polling",
            "clock reads per fixed-N search (ceil(log2 N) + 2 vs 2)",
            "fixed_logical_diagnostic",
            "identity panel",
            None,
            comp([C.D / "C02_CHECK.json"], "identity check"),
            True,
            "exact_property",
            "bundle_V2",
        )
    )
    # C05: complete CPU of the bundle against package V (fixed N, identical decisions)
    timing = C.read(RUN / "timing161" / "TIMING161.json")
    tcomp = comp(glob.glob(str(RUN / "timing161" / "*.npz")), "paired timing arrays")
    for n in ("32", "128"):
        r = timing["bundle_ratio_V_over_V2"][n]
        events.append(
            ev(
                "cost",
                "complete_cpu_saving_V2_vs_V",
                "residency:complete_cost",
                "N161-R03",
                "mcts_demo160 V vs mcts_demo161 V2",
                f"1 - 1/ratio at N = {n} (six-family macro)",
                f"same_decisions_fixed_N{n}",
                "23 lanes x 64 test roots x 3 repeats, frozen hidden 32",
                dict(
                    gain=1 - 1 / r["ratio"],
                    lower=1 - 1 / r["ci95"][0],
                    upper=1 - 1 / r["ci95"][1],
                ),
                tcomp,
                False,
                "finite_empirical_panel",
                "bundle_V2",
            )
        )
    # C07: student arms and upward widths (typed regret on test roots)
    fr = C.read(RUN / "learning161" / "frontier161" / "FRONTIER161.json")
    fcomp = comp(
        glob.glob(str(RUN / "learning161" / "frontier161" / "*.npz")),
        "frontier regret arrays",
    )
    for arm, consumer, cid in (
        ("LW", "learning:stake_weight", "N161-R05"),
        ("KS", "learning:ensemble_unlabelled", "N161-R06"),
        ("KSW", "learning:ensemble_unlabelled", "N161-R06"),
    ):
        for n in (32, 128):
            m = fr["pooled"][f"{arm}_2-8_N{n}"]
            events.append(
                ev(
                    "decision",
                    "typed_regret_difference_vs_L_same_width",
                    consumer,
                    cid,
                    f"{arm} minus L, widths 2-8 pooled",
                    "minus typed regret difference (test roots, six-family macro)",
                    f"equal_logical_iterations_N{n}",
                    "23 lanes x 256 test roots x 3 seeds",
                    dict(gain=-m["value"], lower=-m["ci95"][1], upper=-m["ci95"][0]),
                    fcomp,
                    False,
                    "finite_empirical_panel",
                    "students",
                )
            )
    for h in (64, 128):
        for n in (32, 128):
            m = fr["upward_vs_L32"][f"w{h}_N{n}"]
            events.append(
                ev(
                    "decision",
                    "typed_regret_difference_upward_vs_w32",
                    "width:upward",
                    "N161-R07",
                    f"L width {h} minus L width 32",
                    "minus typed regret difference (test roots, six-family macro)",
                    f"equal_logical_iterations_N{n}",
                    "23 lanes x 256 test roots x 3 seeds",
                    dict(gain=-m["value"], lower=-m["ci95"][1], upper=-m["ci95"][0]),
                    fcomp,
                    False,
                    "finite_empirical_panel",
                    "students",
                )
            )
    events.append(
        ev(
            "selection",
            "certified_lanes_below_32",
            "frontier:holm_certification",
            "N161-R04",
            "Holm step-down on calibration roots, validated on test roots",
            "lanes certified and validated below 32 per arm",
            "holm_calibration_to_test",
            "23 lanes",
            None,
            fcomp,
            True,
            "diagnostic",
            "students",
        )
    )
    # C04: GPU seconds per student (exact receipts)
    events.append(
        ev(
            "cost",
            "gpu_seconds_per_student",
            "training:padded_gpu",
            "N161-R06",
            "padded multi-width GPU training",
            "GPU wall seconds per trained student",
            "rtx3070_one_device",
            "23 lanes x 66 students",
            None,
            comp(
                glob.glob(str(RUN / "learning161" / "c04" / "*" / "TRAIN161.json")),
                "training receipts",
            ),
            True,
            "diagnostic",
            "students",
        )
    )
    # C08: deploy levels (metadata)
    events.append(
        ev(
            "deploy",
            "gate_level",
            "gate:deploy_level",
            "N161-R08",
            "R08 gate on the V2 bundle and students",
            "deploy level D0-D3",
            "gate161_thresholds",
            "C02-C09 evidence",
            None,
            comp([RUN / "deploy161" / "DEPLOY161.json"], "gate result"),
            True,
            "diagnostic",
            "bundle_V2",
        )
    )
    # C09: equal-CPU games
    games = C.read(RUN / "games161" / "GAMES161.json")
    gcomp = comp(glob.glob(str(RUN / "games161" / "*.json.gz")), "game records")
    for key, consumer, cid in (
        ("V2_vs_V_frozen32", "games:V2_vs_V_frozen32", "N161-R08"),
        (
            "best_certified_student_vs_L_w32",
            "games:best_certified_student_vs_L_w32",
            "N161-R04",
        ),
    ):
        if key not in games:
            continue
        g = games[key]
        events.append(
            ev(
                "strength",
                "score_rate",
                consumer,
                cid,
                key,
                "score rate minus one half (six-family macro)",
                "equal_search_cpu_games",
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
    # C09 diagnosis: the temperature-0 tie rule (exact counts on fixed positions; diagnostic, no credit)
    events.append(
        ev(
            "decision",
            "tied_decision_lowest_prior_share",
            "decision:temperature0_tie_rule",
            "N161-C09",
            "V2 engine at fixed N, frozen L-w32 networks",
            "share of positions with a tied top visit count, and of those decided to the lowest-prior edge",
            "fixed_logical_diagnostic",
            "23 lanes x 32 opening positions, N = 32 and 128",
            None,
            comp(
                [
                    RUN / "games161" / "DIAG161_C09.json",
                    RUN / "games161" / "diag_ties.json",
                ],
                "decision-rule diagnosis",
            ),
            True,
            "diagnostic",
            "decision_rule",
        )
    )
    return events


if __name__ == "__main__":
    out = build_events()
    print(
        "EVENTS161",
        len(out),
        json.dumps([dict(u=e["unit"], c=e["candidate_id"], p=e["panel"]) for e in out])[
            :3000
        ],
    )
