#!/usr/bin/env python3
"""C10 check: harness unit tests, dry materialization (C10 drafted in memory), typed score table, KL drift.

Writes RUN/pending_stage_drafts/C10_CHECK.json. The real materialization (harness_run160.py real) runs
after the C10 admission and asserts that its summary equals HARNESS_DRY160.json.
"""

import copy
import json
import unittest

import adapter160 as A
import common160 as C
import harness160 as H
import test_harness160


def main():
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_harness160)
    result = unittest.TextTestRunner(verbosity=0).run(suite)
    events = A.build_events()
    parent = H.read(C.P159 / "MATHHARNESS159.json")
    mutations = H.read(C.P159 / "MUTATIONS159.json")
    registry = copy.deepcopy(H.read(C.D / "MATHHARNESS160.json"))
    draft = json.loads((C.RUN / "pending_stage_drafts/candidates_C.json").read_text())[
        "C10"
    ]
    values = [parent["candidates"][k]["log_priority"] for k in draft.get("lineage", [])]
    prior = 0.25 * sum(values) / len(values) if values else 0.0
    registry["candidates"]["N160-C10"] = {
        "stage": "C10",
        **draft,
        "initial_log_priority": prior,
        "log_priority": prior,
        "empirical_events": [],
    }
    harness, mutation, summary = H.materialize(
        registry, parent, mutations, events, "C10"
    )
    dry = json.loads((C.RUN / "pending_stage_drafts/HARNESS_DRY160.json").read_text())
    rows = []
    for namespace, units in sorted(harness["namespace_weights160"].items()):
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
    diagnostics = sorted(
        {
            e["comparison"]
            for e in harness["evidence160"].values()
            if e["active_state"] == "diagnostic"
        }
    )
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
        kl={
            k: dict(kl=d["kl_current_to_prior"], bound=d["derived_bound_nats"])
            for k, d in harness["scheduling_drift160"].items()
        },
        context_accounting=mutation["context_accounting"],
    )
    value["pass"] = bool(
        result.wasSuccessful()
        and summary == dry
        and summary["max_kl"] <= 0.025
        and mutation["context_accounting"]["retained160_contexts"] == 1151
        and not summary["original_P2_promoted"]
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
                summary=summary,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
