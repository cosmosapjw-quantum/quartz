"""Apply the frozen evidence scores exactly once, retaining raw identities."""

import hashlib
import json
import math
from pathlib import Path

from common154 import D, RUN, read, write, sha
import harness154 as H


def context(plan, kind, resource, comparison):
    return {
        key: plan[key]
        for key in ("plan_sha256", "binary_sha256", "panel_sha256", "scoring_sha256")
    } | {"kind": kind, "resource_estimand": resource, "comparison": comparison}


def build_credits():
    results = read(D / "RESULTS154.json")
    plan = read(D / "PLAN154.json")
    assert results["windows"] == 2 and results["cost_cells"] == 2944
    assert results["training"]["fits"] == 184 and results["native_game_total"] == 368
    plan["plan_sha256"] = sha(D / "PLAN154.json")
    assert plan["scoring_sha256"] == sha(D / "NUMERICS154.md")
    for key in ("plan_sha256", "binary_sha256", "panel_sha256"):
        assert results[key] == plan[key]
    cost_pairs = read(D / "COST_PAIRS154_ALL.json")
    learning_pairs = read(D / "LEARNING_PAIRS154_ALL.json")
    proposals = []
    # These IDs designate implemented composite routes. They do not identify
    # the isolated causal contribution of every component within those routes.
    route = {"M/F": "N154-R03", "G/F": "N154-R05", "D/G": "N154-R04"}
    for resource in ("fixed_logical", "cpu"):
        for comparison in ("M/F", "G/F"):
            rows = [
                p
                for p in cost_pairs
                if p["resource"] == resource and p["comparison"] == comparison
            ]
            assert len(rows) == 368
            raw = {}
            for row in rows:
                for role, key in (("base", "base_id"), ("candidate", "candidate_id")):
                    identity = row[key]
                    digest = row["raw_sha256"][role]
                    assert sha(RUN / "cost154" / (identity + ".json")) == digest
                    assert results["raw_cost_sha256"][identity] == digest
                    assert identity not in raw or raw[identity] == digest
                    raw[identity] = digest
            assert len(raw) == 736
            aggregate = results["cost"][resource][comparison]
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
                    artifact=str(D / "COST_PAIRS154_ALL.json"),
                    score=-aggregate["macro"],
                    metrics={
                        "macro_log2_cpu_ratio": aggregate["macro"],
                        "macro_cpu_geomean_ratio": aggregate["macro_cpu_geomean_ratio"],
                        "windows": aggregate["windows"],
                        "pair_count": len(rows),
                        "pair_id_sha256": {r["id"]: r["pair_sha256"] for r in rows},
                    },
                )
            )
    for comparison in ("M/F", "G/F", "D/G"):
        rows = [p for p in learning_pairs if p["comparison"] == comparison]
        assert len(rows) == 46
        raw = {}
        candidate, baseline = comparison.split("/")
        for row in rows:
            for role, label in (("candidate", candidate), ("baseline", baseline)):
                identity = f"fit:{row['lane']}:{row['seed']}:{label}"
                path = (
                    RUN
                    / "learning154/models"
                    / row["lane"]
                    / str(row["seed"])
                    / (label + ".fit.json")
                )
                assert sha(path) == row["raw_sha256"][role]
                raw[identity] = sha(path)
        aggregate = results["training"]["comparisons"][comparison]
        proposals.append(
            dict(
                candidate=route[comparison],
                context=context(
                    plan, "learning", "heldout_common_reference_CE_plus_MSE", comparison
                ),
                raw_id_map=raw,
                artifact=str(D / "LEARNING_PAIRS154_ALL.json"),
                score=aggregate["base_CE_MSE_improvement"]["macro"],
                metrics={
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
    games = [read(path) for path in sorted((RUN / "learning154/games").glob("*.json"))]
    assert len(games) == 368
    for kind, comparisons in (
        ("search", ("M/F", "G/F")),
        ("weight", ("M/F", "G/F", "D/G")),
    ):
        for comparison in comparisons:
            rows = [
                g
                for g in games
                if g["spec"]["kind"] == kind and g["spec"]["comparison"] == comparison
            ]
            raw = {}
            for row in rows:
                path = RUN / "learning154/games" / (row["spec"]["id"] + ".json")
                digest = sha(path)
                assert results["raw_game_sha256"][row["spec"]["id"]] == digest
                raw[row["spec"]["id"]] = digest
            aggregate = results["native_games"][kind][comparison]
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
                    artifact=str(D / "RESULTS154.json"),
                    score=score,
                    metrics={
                        "macro_completion_interval": [lo, hi],
                        "eligible": aggregate["eligible"],
                        "planned": aggregate["all"],
                        "alias_null_controls": aggregate["alias_null_controls"],
                        "status": "descriptive identification interval, not a confidence interval",
                    },
                )
            )
    assert len(proposals) == 12
    return proposals


def apply():
    proposals = build_credits()
    mapping_note = {
        "schema": "origin154_explicit_allocation_mapping/v1",
        "score_rules_frozen_before_science": True,
        "mapping_status": "Explicit bookkeeping mapping of already selected implemented composite routes; not a new preregistration or isolated component causal effect.",
        "route_mapping": {"M/F": "N154-R03", "G/F": "N154-R05", "D/G": "N154-R04"},
        "excluded_from_increment_but_preserved": [
            "Z/F cost shadow control",
            "G/M cost overlapping contrast",
            "external absolute opponent outcomes",
            "hinge/proxy metrics as extra learning credit",
        ],
        "dependence": "Shared F/G baselines, repeated windows, openings, reference models and source roots induce dependence. Component count is not independent sample size. Empirical increments are exploratory allocation weights, not probabilities or evidence of significance.",
        "credits": proposals,
    }
    proposal_path = D / "CREDIT_PLAN154.json"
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
        "schema": "origin154_credit_receipt/v1",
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
    write(D / "CREDIT_RECEIPT154.json", receipt)
    print(
        json.dumps(
            {k: v for k, v in receipt.items() if k != "weights"}, sort_keys=True
        ),
        flush=True,
    )
    return receipt


if __name__ == "__main__":
    apply()
