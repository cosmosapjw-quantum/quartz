"""Apply the frozen evidence scores exactly once, retaining raw identities."""

import hashlib
import json
import math
from pathlib import Path

from common155 import D, RUN, read, write, sha
import harness155 as H
import analyze155 as A


def same_number(actual, expected):
    assert math.isfinite(actual) and math.isfinite(expected)
    assert math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-14), (
        actual,
        expected,
    )


def same_macro(actual, expected):
    for key in ("lanes", "families"):
        assert set(actual[key]) == set(expected[key])
        for identity, value in expected[key].items():
            same_number(actual[key][identity], value)
    same_number(actual["macro"], expected["macro"])


def context(plan, kind, resource, comparison):
    return {
        key: plan[key]
        for key in ("plan_sha256", "binary_sha256", "panel_sha256", "scoring_sha256")
    } | {"kind": kind, "resource_estimand": resource, "comparison": comparison}


def build_credits():
    results = read(D / "RESULTS155.json")
    plan = read(D / "PLAN155.json")
    assert results["windows"] == 2 and results["cost_cells"] == 3680
    assert results["training"]["fits"] == 230 and results["native_game_total"] == 506
    assert results["analyzer_sha256"] == sha(A.__file__)
    assert results["reconciler_sha256"] == sha(D / "reconcile_fit155.py")
    score_source = {
        "results_sha256": sha(D / "RESULTS155.json"),
        "analyzer_sha256": sha(A.__file__),
        "reconciler_sha256": sha(D / "reconcile_fit155.py"),
        "scope": "Scores recomputed from exact raw receipts; semantic credit context remains unchanged",
    }
    plan["plan_sha256"] = sha(D / "PLAN155.json")
    assert plan["scoring_sha256"] == sha(D / "NUMERICS155.md")
    for key in ("plan_sha256", "binary_sha256", "panel_sha256"):
        assert results[key] == plan[key]
    cost_pairs = read(D / "COST_PAIRS155_ALL.json")
    learning_pairs = read(D / "LEARNING_PAIRS155_ALL.json")
    expected_cost_keys = {
        (window, lane, context_name, cap, resource_name)
        for window in (0, 1)
        for lane in plan["lanes"]
        for context_name in plan["cost"]["contexts"]
        for cap in plan["cost"]["caps"]
        for resource_name in plan["cost"]["resource_modes"]
    }
    expected_learning_keys = {
        (lane, seed) for lane in plan["lanes"] for seed in plan["seeds"]
    }
    proposals = []
    # These IDs designate implemented composite routes. They do not identify
    # the isolated causal contribution of every component within those routes.
    route = {
        "M/F": "N155-C01",
        "G/F": "N155-C02",
        "C/F": "N155-C03",
        "D/G": "N155-C07",
        "P/G": "N155-R07",
        "P/D": "N155-R07",
    }
    for resource in ("fixed_logical", "cpu"):
        for comparison in ("M/F", "G/F", "C/F"):
            rows = [
                p
                for p in cost_pairs
                if p["resource"] == resource and p["comparison"] == comparison
            ]
            assert len(rows) == 368
            assert {
                (
                    row["window"],
                    row["lane"],
                    row["context"],
                    row["cap"],
                    row["resource"],
                )
                for row in rows
            } == {key for key in expected_cost_keys if key[-1] == resource}
            raw = {}
            for row in rows:
                cells = {}
                for role, key in (("base", "base_id"), ("candidate", "candidate_id")):
                    identity = row[key]
                    digest = row["raw_sha256"][role]
                    assert sha(RUN / "cost155" / (identity + ".json")) == digest
                    assert results["raw_cost_sha256"][identity] == digest
                    assert identity not in raw or raw[identity] == digest
                    raw[identity] = digest
                    cells[role] = read(RUN / "cost155" / (identity + ".json"))
                candidate, baseline = comparison.split("/")
                for role, arm in (("candidate", candidate), ("base", baseline)):
                    cell = cells[role]
                    assert (
                        cell["status"] == "completed"
                        and cell["native_process"]["exit_code"] == 0
                    )
                    assert (
                        cell["cell"]["arm"] == arm
                        and cell["cell"]["resource"] == resource
                    )
                    assert all(
                        cell["cell"][key] == row[key]
                        for key in ("window", "lane", "context", "cap")
                    )
                    assert cell["plan_sha256"] == plan["plan_sha256"]
                    assert (
                        cell["allin_cpu_ns"]
                        == cell["native_process"]["cpu_ns"] + cell["client_cpu_ns"]
                        > 0
                    )
                ratio = (
                    cells["candidate"]["allin_cpu_ns"] / cells["base"]["allin_cpu_ns"]
                )
                same_number(row["cpu_ratio"], ratio)
                same_number(row["log2_cpu_ratio"], math.log2(ratio))
                expected_pair_sha = hashlib.sha256(
                    json.dumps(row["raw_sha256"], sort_keys=True).encode()
                ).hexdigest()
                assert row["pair_sha256"] == expected_pair_sha
            assert len(raw) == 736
            aggregate = results["cost"][resource][comparison]
            recomputed = A.macro(rows, "log2_cpu_ratio")
            same_macro(aggregate, recomputed)
            same_number(aggregate["macro_cpu_geomean_ratio"], 2 ** recomputed["macro"])
            for window in (0, 1):
                actual = (
                    2
                    ** A.macro(
                        [row for row in rows if row["window"] == window],
                        "log2_cpu_ratio",
                    )["macro"]
                )
                same_number(aggregate["windows"][str(window)], actual)
            proposals.append(
                dict(
                    candidate=route[comparison],
                    context=context(
                        plan,
                        "cost",
                        resource + ":full_native_wait4_plus_client_cpu",
                        comparison,
                    ),
                    raw_id_map=raw,
                    artifact=str(D / "COST_PAIRS155_ALL.json"),
                    score=-aggregate["macro"],
                    metrics={
                        "score_source": score_source,
                        "macro_log2_cpu_ratio": aggregate["macro"],
                        "macro_cpu_geomean_ratio": aggregate["macro_cpu_geomean_ratio"],
                        "windows": aggregate["windows"],
                        "pair_count": len(rows),
                        "pair_id_sha256": {r["id"]: r["pair_sha256"] for r in rows},
                    },
                )
            )
    for comparison in ("M/F", "G/F", "D/G", "P/G"):
        rows = [p for p in learning_pairs if p["comparison"] == comparison]
        assert len(rows) == 46
        assert {(row["lane"], row["seed"]) for row in rows} == expected_learning_keys
        raw = {}
        candidate, baseline = comparison.split("/")
        for row in rows:
            fit_pair = {}
            for role, label in (("candidate", candidate), ("baseline", baseline)):
                identity = f"fit:{row['lane']}:{row['seed']}:{label}"
                path = (
                    RUN
                    / "learning155/models"
                    / row["lane"]
                    / str(row["seed"])
                    / (label + ".fit.json")
                )
                assert sha(path) == row["raw_sha256"][role]
                raw[identity] = sha(path)
                fit_pair[role] = read(path)
                fit = fit_pair[role]
                assert (
                    fit["status"] == "completed"
                    and fit["plan_sha256"] == plan["plan_sha256"]
                )
                assert (fit["lane"], fit["seed"], fit["arm"]) == (
                    row["lane"],
                    row["seed"],
                    label,
                )
            aa, bb = fit_pair["candidate"], fit_pair["baseline"]
            assert row["alias"] == (aa["final_sha256"] == bb["final_sha256"])
            for metric, raw_metric in (
                ("base_CE_MSE_improvement", "loss"),
                ("hinge_improvement", "hinge_excess"),
                ("proxy_regret_improvement", "raw_class_worst_member_proxy_regret"),
            ):
                same_number(
                    row[metric],
                    bb["heldout_reference"]["test"][raw_metric]
                    - aa["heldout_reference"]["test"][raw_metric],
                )
        aggregate = results["training"]["comparisons"][comparison]
        assert len(raw) == 92
        for metric in (
            "base_CE_MSE_improvement",
            "hinge_improvement",
            "proxy_regret_improvement",
        ):
            same_macro(aggregate[metric], A.macro(rows, metric))
        assert aggregate["aliases"] == sum(row["alias"] for row in rows)
        proposals.append(
            dict(
                candidate=route[comparison],
                context=context(
                    plan, "learning", "heldout_common_reference_CE_plus_MSE", comparison
                ),
                raw_id_map=raw,
                artifact=str(D / "LEARNING_PAIRS155_ALL.json"),
                score=aggregate["base_CE_MSE_improvement"]["macro"],
                metrics={
                    "score_source": score_source,
                    "pair_count": len(rows),
                    "aliases": aggregate["aliases"],
                    "base_CE_MSE_improvement": aggregate["base_CE_MSE_improvement"],
                    "hinge_improvement_not_extra_credit": aggregate[
                        "hinge_improvement"
                    ],
                    "proxy_regret_improvement_not_extra_credit": aggregate[
                        "proxy_regret_improvement"
                    ],
                },
            )
        )
    games = [read(path) for path in sorted((RUN / "learning155/games").glob("*.json"))]
    assert len(games) == 506
    expected_games = {spec["id"]: spec for spec in A.R.game_specs()}
    assert {row["spec"]["id"] for row in games} == set(expected_games)
    assert all(row["spec"] == expected_games[row["spec"]["id"]] for row in games)
    for kind, comparisons in (
        ("search", ("M/F", "G/F", "C/F")),
        ("weight", ("M/F", "G/F", "D/G", "P/D")),
    ):
        for comparison in comparisons:
            rows = [
                g
                for g in games
                if g["spec"]["kind"] == kind and g["spec"]["comparison"] == comparison
            ]
            raw = {}
            for row in rows:
                path = RUN / "learning155/games" / (row["spec"]["id"] + ".json")
                digest = sha(path)
                assert results["raw_game_sha256"][row["spec"]["id"]] == digest
                raw[row["spec"]["id"]] = digest
            aggregate = results["native_games"][kind][comparison]
            assert aggregate == A.game_summary(rows), (
                "game aggregate mismatch",
                kind,
                comparison,
            )
            lo, hi = aggregate["macro_completion_interval"]
            score = lo if lo > 0 else hi if hi < 0 else 0.0
            proposals.append(
                dict(
                    candidate=route[comparison],
                    context=context(
                        plan,
                        "strength",
                        "native_" + kind + ":nominal16_completion_interval",
                        comparison,
                    ),
                    raw_id_map=raw,
                    artifact=str(D / "RESULTS155.json"),
                    score=score,
                    metrics={
                        "score_source": score_source,
                        "macro_completion_interval": [lo, hi],
                        "eligible": aggregate["eligible"],
                        "planned": aggregate["all"],
                        "alias_null_controls": aggregate["alias_null_controls"],
                        "status": "descriptive identification interval, not a confidence interval",
                    },
                )
            )
    assert len(proposals) == 17
    assert sum(len(proposal["raw_id_map"]) for proposal in proposals) == 5290
    return proposals


def apply():
    proposals = build_credits()
    mapping_note = {
        "schema": "origin155_explicit_allocation_mapping/v1",
        "score_rules_frozen_before_science": True,
        "mapping_status": "Mapping frozen in NUMERICS155 at C03 before scientific outcomes; composite allocation routes, not isolated component causal effects.",
        "route_mapping": {
            "M/F": "N155-C01",
            "G/F": "N155-C02",
            "C/F": "N155-C03",
            "D/G": "N155-C07",
            "P/G": "N155-R07",
            "P/D": "N155-R07",
        },
        "excluded_from_increment_but_preserved": [
            "Z/F paid null control",
            "G/M and G/C overlapping cost contrasts",
            "P/D overlapping learning contrast",
            "external absolute opponent outcomes",
            "hinge/proxy as extra learning credit",
        ],
        "dependence": "Shared F/G baselines, repeated windows, openings, reference models and source roots induce dependence. Component count is not independent sample size. Empirical increments are exploratory allocation weights, not probabilities or evidence of significance.",
        "credits": proposals,
    }
    proposal_path = D / "CREDIT_PLAN155.json"
    if proposal_path.exists():
        assert read(proposal_path) == mapping_note, "existing credit plan differs"
    else:
        write(proposal_path, mapping_note)
    initial_path = D / "harness_snapshots/C08_before_empirical.json"
    if not initial_path.exists():
        write(initial_path, read(H.PATH))
    events = []
    for proposal in proposals:
        h = read(H.PATH)
        matches = [
            (eid, e)
            for eid, e in h["evidence"].items()
            if e["kind"] == "empirical" and e["context"] == proposal["context"]
        ]
        if matches:
            assert len(matches) == 1
            eid, e = matches[0]
            assert (
                e["candidate"] == proposal["candidate"]
                and e["raw_id_sha_map"] == proposal["raw_id_map"]
            )
            assert e["score"] == max(-1.0, min(1.0, proposal["score"]))
            assert e["artifact_sha256"] == sha(proposal["artifact"])
            assert e["metrics"] == proposal["metrics"]
            events.append(
                {
                    "evidence": eid,
                    "candidate": e["candidate"],
                    "score": e["score"],
                    "reused_exact_credit": True,
                }
            )
            continue
        eid = H.credit(**proposal)
        events.append(
            {
                "evidence": eid,
                "candidate": proposal["candidate"],
                "score": proposal["score"],
                "reused_exact_credit": False,
            }
        )
    final = read(H.PATH)
    empirical = [e for e in final["evidence"].values() if e["kind"] == "empirical"]
    assert len(empirical) == len(proposals)
    write(D / "harness_snapshots/C08_after_empirical.json", final)
    receipt = {
        "schema": "origin155_credit_receipt/v1",
        "status": "implementation_verified",
        "script_sha256": sha(__file__),
        "credit_plan_sha256": sha(proposal_path),
        "before_sha256": sha(initial_path),
        "after_sha256": sha(H.PATH),
        "empirical_events": len(empirical),
        "context_locked_components": len(final["components"]),
        "events": events,
        "weights": {
            k: {
                "log_priority": v["log_priority"],
                "proposal_weight": v["proposal_weight"],
            }
            for k, v in final["candidates"].items()
        },
    }
    write(D / "CREDIT_RECEIPT155.json", receipt)
    print(
        json.dumps(
            {k: v for k, v in receipt.items() if k != "weights"}, sort_keys=True
        ),
        flush=True,
    )
    return receipt


if __name__ == "__main__":
    apply()
