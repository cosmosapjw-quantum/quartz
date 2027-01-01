#!/usr/bin/env python3
"""Materialize MathHarness166 at C10 (dry before C10 admission, real after C10 admission; assert dry == real)."""

import copy
import json
import sys

import adapter166 as A
import common166 as C
import harness166 as H


def main(mode):
    events = A.build_events()
    parent = H.read(C.P165 / "MATHHARNESS165.json")
    mutations = H.read(C.P165 / "MUTATIONS165.json")
    if mode == "dry":
        registry = copy.deepcopy(H.read(C.D / "MATHHARNESS166.json"))
        draft = json.loads((C.RUN / "pending_stage_drafts/cand_C10.json").read_text())
        values = [
            parent["candidates"][k]["log_priority"]
            for k in draft.get("lineage", [])
            if k in parent["candidates"]
        ]
        prior = 0.25 * sum(values) / len(values) if values else 0.0
        registry["candidates"]["N166-C10"] = {
            **draft,
            "stage": "C10",
            "initial_log_priority": prior,
            "log_priority": prior,
            "global_prior_scope": "lineage only; namespace-specific empirical priors are separate",
            "empirical_events": [],
        }
        _, mutation, summary = H.materialize(registry, parent, mutations, events, "C10")
        (C.RUN / "pending_stage_drafts/HARNESS_DRY166.json").write_text(
            json.dumps(summary, indent=1, sort_keys=True) + "\n"
        )
        print("HARNESS_DRY166", json.dumps(summary, sort_keys=True), flush=True)
    else:
        result = H.run(C.D, C.RUN, C.P165, events, "C10")
        dry = json.loads(
            (C.RUN / "pending_stage_drafts/HARNESS_DRY166.json").read_text()
        )
        same = {
            k: v for k, v in result.items() if k not in ("signature", "cost")
        } == dry
        print(
            "HARNESS166",
            json.dumps(dict(result, equals_dry_run=same), sort_keys=True),
            flush=True,
        )
        assert same, "materialized summary differs from the dry run reported in C10.md"


if __name__ == "__main__":
    main(sys.argv[1])
