#!/usr/bin/env python3
"""Print the admitted MathHarness162 contexts of the dry C10 materialization (candidate, events, score, proposal
weight) for C10.md; reads the same inputs as harness_run162.py dry and writes nothing."""

import copy
import json

import adapter162 as A
import common162 as C
import harness162 as H


def main():
    events = A.build_events()
    parent = H.read(C.P161 / "MATHHARNESS161.json")
    mutations = H.read(C.P161 / "MUTATIONS161.json")
    registry = copy.deepcopy(H.read(C.D / "MATHHARNESS162.json"))
    draft = json.loads((C.RUN / "pending_stage_drafts/cand_C10.json").read_text())
    values = [
        parent["candidates"][k]["log_priority"]
        for k in draft.get("lineage", [])
        if k in parent["candidates"]
    ]
    prior = 0.25 * sum(values) / len(values) if values else 0.0
    registry["candidates"]["N162-C10"] = {
        "stage": "C10",
        "id": "N162-C10",
        **draft,
        "initial_log_priority": prior,
        "log_priority": prior,
        "empirical_events": [],
    }
    result, _, summary = H.materialize(registry, parent, mutations, events, "C10")
    rows = []
    for namespace, units in result["namespace_weights162"].items():
        for unit, block in units.items():
            for context, ctx in block["contexts"].items():
                for cid, rec in ctx["candidates"].items():
                    if rec["event_ids"]:
                        rows.append(
                            (
                                namespace,
                                unit,
                                context,
                                cid,
                                len(rec["event_ids"]),
                                rec["empirical_score"],
                                rec["proposal_weight"],
                            )
                        )
    for r in sorted(rows, key=lambda r: -r[5]):
        print(
            f"| {r[0]} / {r[1]} / {r[2]} | {r[3]} | {r[4]} | {r[5]:+.4f} | {r[6]:.4f} |"
        )
    print(json.dumps(summary["judgment_counts"]), summary["max_kl"])


if __name__ == "__main__":
    main()
