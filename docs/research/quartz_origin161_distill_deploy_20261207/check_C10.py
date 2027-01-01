#!/usr/bin/env python3
"""C10 check (derived from check_C10.py of Origin160): harness unit tests, dry materialization with the C10 draft in
memory, typed score table, KL drift, context accounting, judgments carried as metadata only, deploy and diagnostic
events without credit, original P2 not promoted.

Writes RUN/pending_stage_drafts/C10_CHECK.json. The real materialization (harness_run161.py real) runs after the C10
admission and asserts that its summary equals HARNESS_DRY161.json.
"""

import copy
import json
import unittest

import adapter161 as A
import common161 as C
import harness161 as H
import test_harness161


def main():
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_harness161)
    result = unittest.TextTestRunner(verbosity=0).run(suite)
    events = A.build_events()
    parent = H.read(C.P160 / "MATHHARNESS160.json")
    mutations = H.read(C.P160 / "MUTATIONS160.json")
    registry = copy.deepcopy(H.read(C.D / "MATHHARNESS161.json"))
    draft = json.loads((C.RUN / "pending_stage_drafts/cand_C10.json").read_text())
    values = [
        parent["candidates"][k]["log_priority"]
        for k in draft.get("lineage", [])
        if k in parent["candidates"]
    ]
    prior = 0.25 * sum(values) / len(values) if values else 0.0
    registry["candidates"]["N161-C10"] = {
        "stage": "C10",
        "id": "N161-C10",
        **draft,
        "initial_log_priority": prior,
        "log_priority": prior,
        "empirical_events": [],
    }
    harness, mutation, summary = H.materialize(
        registry, parent, mutations, events, "C10"
    )
    dry = json.loads((C.RUN / "pending_stage_drafts/HARNESS_DRY161.json").read_text())
    rows = []
    for namespace, units in sorted(harness["namespace_weights161"].items()):
        for unit, block in sorted(units.items()):
            for context, entry in sorted(block["contexts"].items()):
                for cid, r in sorted(entry["candidates"].items()):
                    if r.get("event_ids"):
                        rows.append(
                            dict(
                                namespace=namespace,
                                unit=unit,
                                contract=context,
                                candidate=cid,
                                events=len(r["event_ids"]),
                                score=r["empirical_score"],
                                prior=r["initial_log_priority"],
                                log_priority=r["log_priority"],
                                weight=r["proposal_weight"],
                            )
                        )
    evidence = harness["evidence161"].values()
    diagnostics = sorted(
        {e["comparison"] for e in evidence if e["active_state"] == "diagnostic"}
    )
    deploy_scored = [r for r in rows if r["namespace"] == "deploy"]
    tie_events = [e for e in events if e["unit"] == "tied_decision_lowest_prior_share"]
    counts = summary["judgment_counts"]
    value = dict(
        stage="C10",
        unit_tests=dict(
            run=result.testsRun,
            failures=len(result.failures),
            errors=len(result.errors),
        ),
        dry_summary=summary,
        dry_summary_matches_file=(summary == dry),
        typed_scores=rows,
        diagnostic_comparisons=diagnostics,
        deploy_rows_with_scores=len(deploy_scored),
        decision_rule_events=[
            dict(diagnostic=e["diagnostic"], candidate=e["candidate_id"])
            for e in tie_events
        ],
        judgment_totals={k: sum(v.values()) for k, v in counts.items()},
        kl={
            k: dict(kl=d["kl_current_to_prior"], bound=d["derived_bound_nats"])
            for k, d in harness["scheduling_drift161"].items()
        },
        context_accounting=mutation["context_accounting"],
    )
    value["pass"] = bool(
        result.wasSuccessful()
        and summary == dry
        and summary["max_kl"] <= 0.025
        and mutation["context_accounting"]["retained161_contexts"] == 1171
        and not summary["original_P2_promoted"]
        and summary["judgments_enter_scores"] is False
        and all(t == 20 for t in value["judgment_totals"].values())
        and not deploy_scored
        and tie_events
        and all(e["diagnostic"] for e in tie_events)
    )
    C.write(C.RUN / "pending_stage_drafts/C10_CHECK.json", value)
    print(
        "C10_CHECK",
        json.dumps(
            dict(
                passed=value["pass"],
                tests=value["unit_tests"],
                rows=len(rows),
                diagnostics=len(diagnostics),
                judgment_totals=value["judgment_totals"],
                summary={
                    k: summary[k]
                    for k in ("admitted_events", "diagnostic_events", "max_kl")
                },
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
