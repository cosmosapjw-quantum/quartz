#!/usr/bin/env python3
"""Close the actually admitted twenty-candidate catalogue before C10 publication.

This consumes completed experiments; it does not run new fits/games or credit.
The subsequent checkpoint, external restore and cleanup have separate receipts.
"""

from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def close():
    from common156 import D, ROOT, RUN, PD, read, write

    expected = [f"N156-{p}{n:02}" for p in ("R", "C") for n in range(1, 11)]
    harness_path = D / "MATHHARNESS156.json"
    harness = read(harness_path)
    assert set(harness["candidates"]) == set(expected)
    assert [x["candidate"] for x in harness["stage_history"]] == expected
    assert (
        abs(sum(x["proposal_weight"] for x in harness["candidates"].values()) - 1)
        < 1e-12
    )
    update = read(D / "HARNESS_UPDATE156.json")
    assert len(update["events"]) == 9 and update["blocked_events"] == []
    assert len({x["event_id"] for x in update["events"]}) == 9
    actual_events = [
        (candidate, event)
        for candidate, value in harness["candidates"].items()
        for event in value["empirical_events"]
    ]
    assert len(actual_events) == 9
    assert set(actual_events) == {
        (x["candidate"], x["event_id"]) for x in update["events"]
    }
    published_stages = [
        json.loads(x)["stage"] for x in (D / "STAGES156.jsonl").read_text().splitlines()
    ]
    assert published_stages == [x.removeprefix("N156-") for x in expected[:-1]], (
        "C10 callback precedes its checkpoint"
    )
    results_path = D / "RESULTS156.json"
    assert (
        sha(results_path)
        == update["results_sha256"]
        == "e3dddb971e1b8453d10481d0a0e8e46a5b41965e7bbbdc79ea82b7f825b04e86"
    )
    results = read(results_path)
    assert results["campaign_coverage_complete"] and results["windows"] == 2
    assert results["training"]["fits"] == 368 and results["native_game_total"] == 736
    assert {
        k: results["external"]["all"][k] for k in ("W", "D", "L", "unknown", "N")
    } == {"W": 0, "D": 0, "L": 76, "unknown": 0, "N": 76}
    assert results["fixed_logical_parity_violations"] == []
    probe = read(D / "DEPLOYMENT_ACTUAL156.json")
    assert (
        probe["status"] == "implementation_verified" and probe["completed_probes"] == 46
    )
    assert probe["new_scientific_fits"] == probe["new_scientific_games"] == 0
    assert sha(D / "deployment156/MANIFEST156.json") == probe["manifest_sha256"]

    destination = RUN / "verification156/mutation/MATHHARNESS_FINAL_INPUT156.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = harness_path.read_bytes()
    if destination.exists():
        assert destination.read_bytes() == payload, (
            "preserve an earlier final input; do not overwrite it"
        )
    else:
        with destination.open("xb") as stream:
            stream.write(payload)
    mutation_source = D / "mutation156.py"
    assert (
        sha(mutation_source)
        == "e5724b0c8cba02204b215029e015807a4cff3aa3e70723929a476144b3c858e1"
    )
    command = [
        sys.executable,
        "-B",
        "-u",
        str(mutation_source),
        "analyze",
        "--recovery",
        str(D / "RESURRECTION156.json"),
        "--parent-mutation",
        str(PD / "MUTATION_CLOSE155.json"),
        "--harness",
        str(destination),
        "--results",
        str(results_path),
        "--output-dir",
        str(D),
        "--require-current-complete",
    ]
    log = RUN / "verification156/mutation/C10_FINAL_MUTATION.log"
    assert not log.exists(), "preserve any prior attempt before explicit retry"
    started = time.perf_counter_ns()
    with log.open("x") as stream:
        result = subprocess.run(
            command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT
        )
    dispatch = dict(
        schema="origin156_final_mutation_dispatch/v1",
        command=command,
        returncode=result.returncode,
        elapsed_wall_ns=time.perf_counter_ns() - started,
        source_sha256=sha(mutation_source),
        harness_input_sha256=sha(destination),
        log_sha256=sha(log),
        new_scientific_trials=0,
    )
    write(D / "FINAL_MUTATION_DISPATCH156.json", dispatch)
    assert result.returncode == 0, (
        "actual final mutation failed; admission and failure evidence are preserved"
    )
    mutation = read(D / "MUTATION_CLOSE156.json")
    assert mutation["coverage_context"]["final_current_catalog_complete"]
    assert mutation["catalog"]["final_context_coverage_complete"]
    assert sha(harness_path) == sha(destination), "mutation must not modify allocation"
    summary = dict(
        schema="origin156_final_scientific_closure/v1",
        status="science_reconciled_twenty_candidates_admitted_before_C10_checkpoint",
        publication_and_restore_authority="Subsequent external FINAL_CLOSURE156.json; not asserted here",
        parent_commit="33dab1ff1a06b162fdb64c5401159fb22ff58026",
        results_sha256=sha(results_path),
        mathharness_sha256=sha(harness_path),
        mutation_sha256=sha(D / "MUTATION_CLOSE156.json"),
        actual_candidates=len(expected),
        actual_empirical_events=9,
        inherited_candidates_are_independent_trials=False,
        all_historical_algorithms_rerun=False,
        final_weights={
            k: harness["candidates"][k]["proposal_weight"] for k in expected
        },
        candidate_states={
            k: {a: harness["candidates"][k][a] for a in ("name", "status", "lineage")}
            for k in expected
        },
        declaration=dict(
            native_rule_lanes=23,
            native_families=6,
            external_routes=8,
            external_lane_route_combinations=19,
            external_unique_lanes=18,
            fresh_roots=598,
            gate_pairs=1840,
            gate_fits=3,
            gate_updates=1536,
            student_fits=368,
            primary_student_updates=17664,
            complete_cost_cells=4232,
            paired_cost_contrasts=5152,
            fixed_logical_parity_contrasts=2576,
            parity_violations=0,
            native_game_starts=736,
            external_game_starts=76,
        ),
        deployment=probe,
        claims=dict(
            default_promotion=False,
            general_strength_improvement=False,
            original_thirty_percent_and_noninferiority_target_established=False,
            whole_CTM_CMM_plastic_CTM_or_SNN_implemented=False,
        ),
        later_closure_required=[
            "C10 commit/push and external mirror",
            "full external historical CAS and current code/data restore with actual runtime probes",
            "exact-final-HEAD CI observation",
            "verified duplicate backup cleanup",
        ],
    )
    write(D / "FINAL_RESEARCH156.json", summary)
    return summary


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("validation requires assertions enabled")
    value = close()
    print(
        json.dumps(
            {
                k: value[k]
                for k in (
                    "status",
                    "actual_candidates",
                    "actual_empirical_events",
                    "mathharness_sha256",
                )
            }
        ),
        flush=True,
    )
