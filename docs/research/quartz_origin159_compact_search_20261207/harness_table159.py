#!/usr/bin/env python3
"""Read-only table of the MathHarness159 materialization (dry: C10 drafted in memory; real: from files).

usage: harness_table159.py dry|real
Prints, per (namespace, unit, resource contract), every candidate that holds admitted evidence:
empirical score (mean of clipped event scores in that contract), log priority and proposal weight.
"""

import copy
import json
import sys

import adapter159 as A
import common159 as C
import harness159 as H


def main(mode):
    if mode == "dry":
        events = A.build_events()
        parent = H.read(C.P158 / "MATHHARNESS158.json")
        mutations = H.read(C.P158 / "MUTATIONS158.json")
        registry = copy.deepcopy(H.read(C.D / "MATHHARNESS159.json"))
        draft = json.loads(
            (C.RUN / "pending_stage_drafts/candidates_C.json").read_text()
        )["C10"]
        values = [
            parent["candidates"][k]["log_priority"] for k in draft.get("lineage", [])
        ]
        prior = 0.25 * sum(values) / len(values) if values else 0.0
        registry["candidates"]["N159-C10"] = {
            "stage": "C10",
            **draft,
            "initial_log_priority": prior,
            "log_priority": prior,
            "empirical_events": [],
        }
        harness, _, _ = H.materialize(registry, parent, mutations, events, "C10")
    else:
        harness = H.read(C.D / "MATHHARNESS159.json")
    rows = []
    for namespace, units in sorted(harness["namespace_weights159"].items()):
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
                                weight=r.get("proposal_weight"),
                            )
                        )
    for r in rows:
        print("ROW", json.dumps(r, sort_keys=True))
    for key, d in sorted(harness["scheduling_drift159"].items()):
        print(
            "KL",
            key,
            json.dumps(
                dict(
                    kl=d["kl_current_to_prior"],
                    bound=d["derived_bound_nats"],
                    candidates=d["candidate_count"],
                )
            ),
        )
    print("ROWS", len(rows))


if __name__ == "__main__":
    main(sys.argv[1])
