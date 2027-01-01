"""Add the final mathematical candidate without reapplying empirical evidence."""

import hashlib
import json

import harness155 as H


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def main():
    before = H.read(H.PATH)
    assert (
        H.sha(H.PATH)
        == "cad55cdf7026d13af0c5bf66305fde9be4f25968996bead08f06ffc2b8eccbc0"
    )
    assert (
        len(before["stage_history"]) == 19
        and before["stage_history"][-1]["stage"] == "C09"
    )
    assert H.read(H.D / "READBACK-C09.json")["status"] == "implementation_verified"
    empirical = {
        k: v for k, v in before["evidence"].items() if v["kind"] == "empirical"
    }
    assert len(empirical) == 17 and len(before["components"]) == 5290
    H.update(
        "C10",
        dict(
            id="N155-C10",
            name="partial-setup additive payback bound for declared replay mixtures",
            lineage=["N154-C04", "N154-C08"],
            status="derived_and_actual_diagnostic_verified",
            novelty_scope="bounded historical corpus; inherited startup and mixture-hull components retained",
            performance_credit=False,
            actual_scope="observed disjoint setup intervals and additive complete-cell savings; no new timings",
            failure_boundary="a positive upper benefit bound is not a guarantee of payback or future workload performance",
        ),
        "derived",
        H.D / "C10.md",
    )
    after = H.read(H.PATH)
    assert {
        k: v for k, v in after["evidence"].items() if v["kind"] == "empirical"
    } == empirical
    assert after["components"] == before["components"]
    assert all(
        after["candidates"][k]["log_priority"] == v["log_priority"]
        for k, v in before["candidates"].items()
    )
    assert len(after["candidates"]) == len(after["stage_history"]) == 20
    assert (
        abs(sum(x["proposal_weight"] for x in after["candidates"].values()) - 1) < 1e-12
    )
    status = H.read(H.D / "IMPLEMENTATION_STATUS155.json")["candidates"]
    order = ["N155-" + c + f"{n:02d}" for c in ("R", "C") for n in range(1, 11)]
    rows = []
    for name in order:
        candidate = after["candidates"][name]
        rows.append(
            dict(
                id=name,
                name=candidate["name"],
                lineage=candidate["lineage"],
                initial_log_priority=candidate["initial_log_priority"],
                log_priority=candidate["log_priority"],
                proposal_weight=candidate["proposal_weight"],
                new_empirical_events=sum(
                    e["candidate"] == name for e in empirical.values()
                ),
                latest_implementation_status=status[name],
            )
        )
    projection = dict(
        schema="origin155_final_harness_projection/v1",
        previous_C09_sha256="cad55cdf7026d13af0c5bf66305fde9be4f25968996bead08f06ffc2b8eccbc0",
        mathharness_sha256=H.sha(H.PATH),
        candidate_count=20,
        empirical_event_count=17,
        context_qualified_component_count=5290,
        empirical_records_sha256=digest(empirical),
        components_sha256=digest(after["components"]),
        prior_empirical_records_components_and_q_unchanged=True,
        new_empirical_credit_applied=False,
        proposal_weights_sum=sum(x["proposal_weight"] for x in rows),
        allocation_rule="0.2/N + 0.8 softmax(log_priority); exploratory allocation, not probability of truth",
        rows=rows,
    )
    H.write(H.D / "FINAL_HARNESS_PROJECTION155.json", projection)
    H.write(
        H.D / "CANDIDATES155_CODE.json",
        dict(
            schema="origin155_final_coding_candidate_catalog/v1",
            source_mathharness_sha256=H.sha(H.PATH),
            creation_time_status_preserved=True,
            latest_status_source="IMPLEMENTATION_STATUS155.json",
            performance_credit_from_catalog=False,
            candidates=[
                after["candidates"]["N155-C" + f"{i:02d}"] for i in range(1, 11)
            ],
        ),
    )
    H.write(
        H.D / "C10_REGISTRATION155.json",
        {k: v for k, v in projection.items() if k != "rows"},
    )
    print("FINAL_HARNESS155 " + json.dumps(projection), flush=True)


if __name__ == "__main__":
    main()
