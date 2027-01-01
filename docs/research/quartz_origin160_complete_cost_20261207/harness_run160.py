#!/usr/bin/env python3
"""Materialize MathHarness160 at C10.

usage: harness_run160.py dry|real
dry  : before the C10 admission; adds the drafted C10 candidate in memory only and prints the
       summary that C10.md reports (nothing is written to the research directory).
real : after the C10 admission (common160.admit); writes MATHHARNESS160.json and companions and
       asserts that the summary equals the dry run's.
"""

import copy
import json
import sys

import adapter160 as A
import common160 as C
import harness160 as H


def main(mode):
    events = A.build_events()
    parent = H.read(C.P159 / "MATHHARNESS159.json")
    mutations = H.read(C.P159 / "MUTATIONS159.json")
    if mode == "dry":
        registry = copy.deepcopy(H.read(C.D / "MATHHARNESS160.json"))
        draft = json.loads(
            (C.RUN / "pending_stage_drafts/candidates_C.json").read_text()
        )["C10"]
        values = [
            parent["candidates"][k]["log_priority"] for k in draft.get("lineage", [])
        ]
        prior = 0.25 * sum(values) / len(values) if values else 0.0
        registry["candidates"]["N160-C10"] = {
            "stage": "C10",
            **draft,
            "initial_log_priority": prior,
            "log_priority": prior,
            "empirical_events": [],
        }
        _, mutation, summary = H.materialize(registry, parent, mutations, events, "C10")
        (C.RUN / "pending_stage_drafts/HARNESS_DRY160.json").write_text(
            json.dumps(summary, indent=1, sort_keys=True) + "\n"
        )
        print("HARNESS_DRY160", json.dumps(summary, sort_keys=True))
    else:
        result = H.run(C.D, C.RUN, C.P159, events, "C10")
        dry = json.loads(
            (C.RUN / "pending_stage_drafts/HARNESS_DRY160.json").read_text()
        )
        same = {
            k: v for k, v in result.items() if k not in ("signature", "cost")
        } == dry
        print(
            "HARNESS160", json.dumps(dict(result, equals_dry_run=same), sort_keys=True)
        )
        assert same, "materialized summary differs from the dry run reported in C10.md"


if __name__ == "__main__":
    main(sys.argv[1])
