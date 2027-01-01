#!/usr/bin/env python3
"""Project the final current harness into a source-bound, reviewable JSON.

This performs no empirical update, native call, fit, or selection. The source
materialization receipt remains authoritative for the measured work and costs.
"""

from pathlib import Path
import json
import math

import research157 as api
from harness157 import sha, read, immutable


def main():
    stage = "C10"
    receipt_path = api.D / "HARNESS_UPDATE157_C10.json"
    receipt = read(receipt_path)
    harness_path = api.D / "MATHHARNESS157.json"
    harness = read(harness_path)
    robust_path = api.RUN / "harness157/ROBUST157.json"
    robust = read(robust_path)
    diagnostics_path = (
        api.RUN / "allocation_diagnostics157/ALLOCATION_DIAGNOSTICS157.json"
    )
    diagnostics = read(diagnostics_path)
    assert receipt["stage"] == stage and receipt["status"] == "completed"
    assert (
        len(harness["candidates"]) == 20 and harness["materialization_stage"] == stage
    )
    for name, current in [
        ("MATHHARNESS157.json", harness_path),
        ("MUTATIONS157.json", api.D / "MUTATIONS157.json"),
        ("ROBUST157.json", robust_path),
    ]:
        item = receipt["artifacts"][name]
        assert sha(current) == item["sha256"] == sha(Path(item["path"]))
    for units in harness["namespace_weights157"].values():
        for group in units.values():
            candidates = group["candidates"]
            assert set(candidates) == set(harness["candidates"])
            assert (
                abs(math.fsum(x["proposal_weight"] for x in candidates.values()) - 1.0)
                < 1e-12
            )

    keys = (
        "stage",
        "status",
        "current_candidates",
        "unique_events",
        "unique_semantic_component_atoms",
        "raw_unique_component_files",
        "namespace_event_counts",
        "nonzero_priority_events",
        "pending_deferred_event_ids",
        "historical_payloads",
        "historical_contexts",
        "historical_individual_mutations_executed",
        "robust_groups",
        "leave_one_family_out_solves",
        "allocation_diagnostic_inputs",
        "first_materialization_cost",
    )
    summary = {key: receipt[key] for key in keys}
    summary.update(
        {
            "schema": "origin157_harness_summary/v2",
            "summary_producer_sha256": sha(__file__),
            "receipt_sha256": sha(receipt_path),
            "harness_source_sha256": sha(api.D / "harness157.py"),
            "actual_harness": {
                "path": str(harness_path),
                "sha256": sha(harness_path),
                "bytes": harness_path.stat().st_size,
            },
            "artifact_source_sha256": {
                name: item["sha256"] for name, item in receipt["artifacts"].items()
            },
            "verified_analysis": receipt["source"]["verified_analysis"],
            "repaired_prior_count": len(receipt["prior_repairs"]),
            "prior_repairs": receipt["prior_repairs"],
            # Preserve every actual candidate score and weight in every unit. These
            # are scheduling distributions, not independent-evidence posteriors.
            "namespace_weights157": harness["namespace_weights157"],
            "proposal_semantics157": harness["proposal_semantics157"],
            "events": [
                {
                    "event_id": event_id,
                    "key": entry["key"],
                    "candidate": entry["candidate"],
                    "namespace": entry["context"]["namespace"],
                    "unit": entry["context"]["unit"],
                    "score": entry["priority_update"]["score"],
                    "reason": entry["priority_update"]["reason"],
                    "panel": entry["priority_update"]["panel"],
                    "stage_admitted": entry["stage_admitted"],
                    "previously_deferred": entry["previously_deferred"],
                }
                for event_id, entry in sorted(harness["evidence157"].items())
            ],
            "allocation_grid": {
                key: diagnostics[key]
                for key in (
                    "actual_current_gradient_inputs",
                    "native_grid_calls",
                    "selected_epsilon_counts",
                    "pareto_width_counts",
                    "max_selected_to_primary_j_ratio",
                    "materialized_lane_cpu_ns",
                    "summary_creation_invocation_cost",
                    "primary_experiment_altered",
                    "new_head_fits",
                    "performance_credit",
                )
            },
            "allocation_grid_sha256": sha(diagnostics_path),
            "robust_group_details": [
                {
                    "identity": group["identity"],
                    "columns": group["full"]["columns"],
                    "weights": group["full"]["weights"],
                    "worst_family_gain": group["full"]["worst_family_gain"],
                    "exploratory_worst_family_gain": group["full"][
                        "exploratory_worst_family_gain"
                    ],
                    "solver": group["full"]["solver"],
                    "max_lofo_weight_l1": max(
                        x["weight_l1_from_full"]
                        for x in group["leave_one_family_out"].values()
                    ),
                    "min_lofo_omitted_gain": min(
                        x["omitted_family_gain"]
                        for x in group["leave_one_family_out"].values()
                    ),
                    "utility_interpretation": group["utility_interpretation"],
                    "optimizer_uniqueness_proved": group["optimizer_uniqueness_proved"],
                }
                for group in robust["groups"].values()
            ],
            "stage_materializations": {},
            "summary_is_new_empirical_evidence": False,
            "summary_additional_native_calls_or_head_fits": 0,
        }
    )
    for previous_stage in ("C08", "C09", "C10"):
        path = api.D / ("HARNESS_UPDATE157_" + previous_stage + ".json")
        row = read(path)
        summary["stage_materializations"][previous_stage] = {
            "receipt_sha256": sha(path),
            "current_candidates": row["current_candidates"],
            "unique_events": row["unique_events"],
            "unique_semantic_component_atoms": row["unique_semantic_component_atoms"],
            "new_event_ids": row["new_event_ids"],
            "duplicate_event_count_at_creation": len(
                row["duplicate_event_ids_at_creation"]
            ),
            "deferred_events_admitted_this_stage": row[
                "deferred_events_admitted_this_stage"
            ],
            "first_materialization_cost": row["first_materialization_cost"],
            "separate_registration_stages_are_not_independent_evidence": True,
        }
    replay_path = api.RUN / "orchestration157/C08_REPLAY_ACCEPTANCE157.json"
    replay = read(replay_path)
    assert replay["status"] == "passed" and replay["new_empirical_credit"] == 0
    summary["C08_replay_acceptance"] = {
        "path": str(replay_path),
        "sha256": sha(replay_path),
        "status": replay["status"],
        "unchanged_artifacts": len(replay["before"]["sha256"]),
        "new_empirical_credit": replay["new_empirical_credit"],
        "new_event_count": replay["new_event_count"],
        "atoms_before": replay["semantic_atom_count_before"],
        "atoms_after": replay["semantic_atom_count_after"],
        "first_materialization_cost_preserved": replay[
            "first_materialization_cost_preserved"
        ],
    }
    control_path = api.RUN / "orchestration157/AUTO_C08_CONTROL_MANIFEST157.json"
    summary["control_preservation_manifest_sha256"] = sha(control_path)
    path = api.RUN / "harness157/C10/HARNESS_SUMMARY157.json"
    immutable(path, summary)
    print(
        json.dumps(
            {
                "status": "completed",
                "path": str(path),
                "sha256": sha(path),
                "harness_sha256": summary["actual_harness"]["sha256"],
                "candidates": 20,
                "unique_events": summary["unique_events"],
                "semantic_atoms": summary["unique_semantic_component_atoms"],
                "pending_deferred_event_ids": summary["pending_deferred_event_ids"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
