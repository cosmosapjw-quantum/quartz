#!/usr/bin/env python3
"""Build the MathHarness162 events from the Origin162 analysis files (C10). Derived from adapter161.py.

Panels are signed so that a positive gain favours the candidate: minus a typed-regret difference (rule minus the
engine's move, C07-corrected baseline), the complete-CPU saving 1 - 1/ratio, the reduction of the share of budgeted
queries above 1.5x (V2 minus V3, paired), score minus one half, minus the change of the narrow-student gap.
Exact counts, gate levels, probe medians and diagnosis statistics are diagnostic (no credit). Raw components are the
files the numbers were computed from, with their SHA-256.

Attribution (a scheduling convention, stated once): the hybrid rule's test-root effect and the V2hybrid-vs-V2 games
-> N162-R02 (the rule it names); the prior rule's effect is diagnostic (NEXT162's rule, not R02's candidate); lazy
buckets' CPU, entry, budget tail and contention probe -> N162-R03; identity counts -> N162-R04; the student gap,
certification and student games under V3 -> N162-R05; the flat-prior diagnosis -> N162-R06; V3-vs-V2 games and the
gate level -> N162-R08 (the gate's subject).
"""

import glob
import hashlib
import json
from pathlib import Path

import numpy as np

import analysis162 as A
import common162 as C
import engine162 as E

RUN = C.RUN
B = 2000
SEEDS = (1595101, 1595103, 1595107)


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
    """Panel for minus a difference with a 95% interval."""
    return dict(gain=-m["value"], lower=-m["ci95"][1], upper=-m["ci95"][0])


def tail_panel():
    """Paired share of budgeted queries above 1.5x, V2 minus V3; bootstrap over (lane, root) clusters."""
    diffs, clusters = [], []
    for f in sorted(glob.glob(str(RUN / "regime162" / "*.json"))):
        if f.endswith("REGIME162.json"):
            continue
        d = C.read(f)
        for name, m in sorted(d["models"].items()):
            for a, b in zip(m["records"]["V2"], m["records"]["V3"]):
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
        int.from_bytes(hashlib.sha256(b"origin162:adapter:tail").digest()[:8], "little")
    )
    draws = rng.integers(0, len(ids), size=(B, len(ids)))
    boot = sums[draws].sum(1) / counts[draws].sum(1)
    return dict(
        gain=float(diffs.mean()),
        lower=float(np.percentile(boot, 2.5)),
        upper=float(np.percentile(boot, 97.5)),
    )


def gap_change_panel(n_index):
    """Paired change of the narrow-student gap (L widths 2-8 minus L-w32), hybrid minus the engine rule; the bootstrap
    weights are those of analysis162 (same tag), so the difference is paired within lane."""
    items = {}
    for lane in E.lanes():
        meta, a = A.load_frontier(lane)
        names = meta["models"]

        def per_root(rule, h):
            idx = [names.index(f"L_w{h}_s{s}") for s in SEEDS]
            return a[f"test__regret_{rule}"][idx, n_index, :].mean(0)

        gap = {
            r: np.mean([per_root(r, h) - per_root(r, 32) for h in (2, 4, 8)], axis=0)
            for r in ("last", "hybrid")
        }
        items[lane] = A.Boot(meta["test_games"], "students:test:" + lane)(
            gap["hybrid"] - gap["last"]
        )
    m = A.macro(items)
    return neg(m), m


def build_events():
    events = []
    fz = C.read(RUN / "learning162" / "FROZEN162.json")
    fcomp = comp(
        glob.glob(str(RUN / "learning162" / "frontier162" / "*.npz")),
        "one-pass frontier arrays",
    )
    for rule, cid, diagnostic in (
        ("hybrid", "N162-R02", False),
        ("prior", "N162-R02", True),
    ):
        for n in (32, 128):
            events.append(
                ev(
                    "decision",
                    "typed_regret_difference_rule_minus_last",
                    f"rule:{rule}_frozen",
                    cid,
                    f"{rule} rule minus the engine's move",
                    "minus typed regret difference (test roots, six-family macro)",
                    f"equal_logical_iterations_N{n}",
                    "23 lanes x 256 test roots, frozen hidden-32",
                    neg(fz["effects"][f"{rule}_N{n}"]),
                    fcomp,
                    diagnostic,
                    "diagnostic" if diagnostic else "finite_empirical_panel",
                    "rules_one_search",
                )
            )
    events.append(
        ev(
            "decision",
            "tied_decision_lowest_prior_share",
            "decision:temperature0_tie_rule",
            "N162-R02",
            "engine rule on frozen networks",
            "shares of test roots with a tied top count and with one-visit fan-outs",
            "fixed_logical_diagnostic",
            "23 lanes x 256 test roots, N = 32 and 128",
            None,
            comp([RUN / "learning162" / "FROZEN162.json"], "tie shares"),
            True,
            "diagnostic",
            "rules_one_search",
        )
    )
    timing = C.read(RUN / "timing162" / "TIMING162.json")["ratios"]
    tcomp = comp(glob.glob(str(RUN / "timing162" / "*.npz")), "paired timing arrays")
    for n in (32, 128):
        r = timing[f"lazy_process_N{n}"]
        events.append(
            ev(
                "cost",
                "complete_cpu_saving_lazy_vs_V2",
                "lazy:complete_cost",
                "N162-R03",
                "C02 executable V2 vs V2 + lazy buckets",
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
                "timing_panel",
            )
        )
        events.append(
            ev(
                "cost",
                "entry_cpu_ratio_lazy_vs_V2",
                "lazy:entry_segment",
                "N162-R03",
                "entry CPU V2 / V2 + lazy",
                f"entry ratio at N = {n} (part of the complete CPU)",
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
            for f in glob.glob(str(RUN / "regime162" / "*.json"))
            if not f.endswith("REGIME162.json")
        ],
        "regime records",
    )
    events.append(
        ev(
            "regime",
            "overshoot_share_reduction_over_1_5",
            "lazy:budget_tail",
            "N162-R03",
            "V2 (Origin161 executable) minus V3, same session",
            "share above 1.5x budget, V2 minus V3 (pooled)",
            "origin160_C08_budgets",
            "23 lanes x 2 models x 64 test roots x 3 targets",
            tail_panel(),
            rcomp,
            False,
            "finite_empirical_panel",
            "regime_panel",
        )
    )
    events.append(
        ev(
            "cost",
            "entry_median_ratio_under_copies",
            "lazy:entry_under_copies",
            "N162-R03",
            "go5_cn 1 ns probe, V2 vs lazy, 1/8/16 copies",
            "entry median ratio lazy / V2",
            "contention_probe",
            "2,000 queries per copy",
            None,
            comp(
                glob.glob(str(RUN / "probe162" / "entryperf" / "c*_c05.json")),
                "probe medians",
            ),
            True,
            "diagnostic",
            "probe",
        )
    )
    events.append(
        ev(
            "decision",
            "identity_mismatches",
            "identity:panels_and_E4",
            "N162-R04",
            "C02 panels I1-I6 and the E4 check",
            "mismatches (0 of 1,472 per panel; 0 of 1,165,824 in E4)",
            "fixed_logical_diagnostic",
            "C02 panels and the one-pass frontier",
            None,
            comp([C.D / "C02_CHECK.json", C.D / "C07_CHECK.json"], "identity checks"),
            True,
            "exact_property",
            "identity",
        )
    )
    st = C.read(RUN / "learning162" / "STUDENTS162.json")
    scomp = fcomp
    for j, n in enumerate((32, 128)):
        panel, _ = gap_change_panel(j)
        events.append(
            ev(
                "decision",
                "student_gap_change_rule_minus_last",
                "students:gap_under_rule",
                "N162-R05",
                "narrow-student gap under the hybrid rule minus under the engine rule",
                "minus change of (L widths 2-8 minus L-w32) typed regret (test roots, six-family macro)",
                f"equal_logical_iterations_N{n}",
                "23 lanes x 256 test roots x 3 seeds",
                panel,
                scomp,
                False,
                "finite_empirical_panel",
                "students",
            )
        )
    events.append(
        ev(
            "selection",
            "certified_lanes_below_32",
            "students:certification_under_rule",
            "N162-R05",
            "Holm step-down under each rule",
            "lanes certified and validated below 32 per arm and rule",
            "holm_calibration_to_test",
            "23 lanes",
            None,
            comp([RUN / "learning162" / "STUDENTS162.json"], "certification"),
            True,
            "diagnostic",
            "students",
        )
    )
    events.append(
        ev(
            "learning",
            "ridge_headroom_concentrated_side",
            "flatprior:value_side",
            "N162-R06",
            "ridge and MLP probes against the best network on concentrated-side rows",
            "headroom per lane (seven flat lanes)",
            "calibration_rows",
            "7 lanes",
            None,
            comp(
                [C.D / "C03_CHECK.json", RUN / "diag162" / "DIAG162_C03.json"],
                "flat-prior diagnosis",
            ),
            True,
            "diagnostic",
            "flat_prior",
        )
    )
    deploy = RUN / "deploy162" / "DEPLOY162.json"
    if deploy.exists():
        events.append(
            ev(
                "deploy",
                "gate_level",
                "gate:deploy_level",
                "N162-R08",
                "R08 gate on lazy, the rules, V3 and students",
                "deploy level D0-D3",
                "gate162_thresholds",
                "C02-C09 evidence",
                None,
                comp([deploy], "gate result"),
                True,
                "diagnostic",
                "gate",
            )
        )
    games_path = RUN / "games162" / "GAMES162.json"
    if games_path.exists():
        games = C.read(games_path)
        gcomp = comp(glob.glob(str(RUN / "games162" / "*.json.gz")), "game records")
        for key, consumer, cid in (
            ("V3_vs_V2_frozen32", "games:V3_vs_V2_frozen32", "N162-R08"),
            ("V2hybrid_vs_V2_frozen32", "games:V2hybrid_vs_V2_frozen32", "N162-R02"),
            ("student_V3_vs_L_w32_V3", "games:student_V3_vs_L_w32_V3", "N162-R05"),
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
    return events


if __name__ == "__main__":
    out = build_events()
    print(
        "EVENTS162",
        len(out),
        json.dumps([dict(u=e["unit"], c=e["candidate_id"], p=e["panel"]) for e in out])[
            :3000
        ],
    )
