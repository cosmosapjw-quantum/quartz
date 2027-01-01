#!/usr/bin/env python3
"""Materialize MathHarness162 at C10 (derived from harness_run161.py).

usage: harness_run162.py dry|real
dry  : before the C10 admission; adds the drafted C10 candidate (pending_stage_drafts/cand_C10.json) in memory
       only and writes the summary that C10.md reports to pending_stage_drafts/HARNESS_DRY162.json.
real : after the C10 admission; writes MATHHARNESS162.json and companions and asserts that the summary equals
       the dry run's.
"""

import copy
import json
import sys

import adapter162 as A
import common162 as C
import harness162 as H


def main(mode):
    events = A.build_events()
    parent = H.read(C.P161 / "MATHHARNESS161.json")
    mutations = H.read(C.P161 / "MUTATIONS161.json")
    if mode == "dry":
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
        _, mutation, summary = H.materialize(registry, parent, mutations, events, "C10")
        (C.RUN / "pending_stage_drafts/HARNESS_DRY162.json").write_text(
            json.dumps(summary, indent=1, sort_keys=True) + "\n"
        )
        print("HARNESS_DRY162", json.dumps(summary, sort_keys=True))
    else:
        result = H.run(C.D, C.RUN, C.P161, events, "C10")
        dry = json.loads(
            (C.RUN / "pending_stage_drafts/HARNESS_DRY162.json").read_text()
        )
        same = {
            k: v for k, v in result.items() if k not in ("signature", "cost")
        } == dry
        print(
            "HARNESS162", json.dumps(dict(result, equals_dry_run=same), sort_keys=True)
        )
        assert same, "materialized summary differs from the dry run reported in C10.md"


if __name__ == "__main__":
    main(sys.argv[1])
