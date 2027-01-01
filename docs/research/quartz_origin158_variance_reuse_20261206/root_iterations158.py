#!/usr/bin/env python3
"""Post-run, source-bound iteration/stop accounting; launches no engine queries."""

import argparse
import collections
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics
import time

SEARCH_METRICS = (
    "cpu_budget_ns",
    "cpu_used_at_stop_ns",
    "initialization_cpu_ns",
    "post_stop_cpu_ns",
    "cpu_threshold_overrun_ns",
    "final_completed_quantum_cpu_ns",
    "max_completed_quantum_cpu_ns",
    "root_evaluator_calls",
    "iteration_evaluator_calls",
    "logical_limit",
    "physical_cap",
)
SEEDS = (1585101, 1585103, 1585107)
FULL_CONSUMERS = ("F_model/fresh", "F_model/memory", "J_model/fresh")
HEAD_CONSUMERS = (
    "head/fixed/uniform4",
    "head/fixed/cv_adaptive1",
    "head/cpu/uniform4",
    "head/cpu/cv_adaptive1",
)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def identity(path):
    path = Path(path)
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path))


def read(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def verify(record, expected=None):
    actual = identity(record["path"])
    if any(actual[key] != record[key] for key in ("sha256", "bytes")):
        raise ValueError("changed artifact: " + record["path"])
    if expected is not None and actual != expected:
        raise ValueError("shared reference identity differs")
    return actual


def query_row(scope, lane, family, consumer, horizon, seed, root_id, search):
    value = search.get("iterations")
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("missing or invalid native iterations")
    reason = search.get("stop_reason")
    if not isinstance(reason, str) or not reason:
        raise ValueError("missing native stop_reason")
    return dict(
        scope=scope,
        lane=lane,
        family=family,
        consumer=consumer,
        horizon=horizon,
        seed=seed,
        root_id=root_id,
        iterations=value,
        stop_reason=reason,
        evaluator_calls=search.get("evaluator_calls"),
        operation_process_cpu_ns=search.get("operation_process_cpu_ns"),
        search_scalar_fields={
            k: v
            for k, v in search.items()
            if isinstance(v, (int, float, str, bool)) or v is None
        },
    )


def numeric(values):
    values = [x for x in values if x is not None]
    if not values:
        return dict(observed=0, total=None, min=None, median=None, max=None, mean=None)
    if any(
        isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x)
        for x in values
    ):
        raise ValueError("non-numeric diagnostic field")
    return dict(
        observed=len(values),
        total=sum(values),
        min=min(values),
        median=statistics.median(values),
        max=max(values),
        mean=statistics.mean(values),
    )


def aggregate(rows):
    n = len(rows)
    if not n:
        raise ValueError("empty diagnostic group")
    zeros = sum(x["iterations"] == 0 for x in rows)
    minimum = sum(x["stop_reason"] == "cpu_budget_root_minimum" for x in rows)
    both = sum(
        x["iterations"] == 0 and x["stop_reason"] == "cpu_budget_root_minimum"
        for x in rows
    )
    return dict(
        queries=n,
        zero_iteration_queries=zeros,
        positive_iteration_queries=n - zeros,
        zero_iteration_fraction=zeros / n,
        cpu_budget_root_minimum_queries=minimum,
        cpu_budget_root_minimum_fraction=minimum / n,
        zero_iteration_and_cpu_root_minimum_queries=both,
        stop_reasons=dict(
            sorted(collections.Counter(x["stop_reason"] for x in rows).items())
        ),
        iterations=numeric([x["iterations"] for x in rows]),
        evaluator_calls=numeric([x["evaluator_calls"] for x in rows]),
        operation_process_cpu_ns=numeric([x["operation_process_cpu_ns"] for x in rows]),
        native_search_metrics={
            key: numeric([x["search_scalar_fields"].get(key) for x in rows])
            for key in SEARCH_METRICS
        },
    )


def grouped(rows, fields):
    groups = collections.defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in fields)].append(row)
    return [
        dict(zip(fields, key), **aggregate(group))
        for key, group in sorted(groups.items(), key=lambda item: repr(item[0]))
    ]


def check_coverage(seen, roots, consumers):
    expected = {
        (seed, consumer, root_id, horizon)
        for seed in SEEDS
        for consumer in consumers
        for root_id in roots
        for horizon in (1, 2, 3)
    }
    if seen != expected:
        raise ValueError("native query seed/consumer/root/horizon coverage differs")


def collect(run, documents):
    engine_plan = identity(documents / "ENGINE_PLAN158.json")
    engine_inputs = identity(run / "learning158/INPUTS158.json")
    head_plan = identity(documents / "HEAD_DEPLOY_PLAN158.json")
    head_inputs = identity(run / "head_deploy158/INPUTS158.json")
    panel = identity(run / "learning158/PANEL158.json")
    panel_value = read(panel["path"])
    inputs_value = read(engine_inputs["path"])
    if (
        inputs_value["panel_sha256"] != panel["sha256"]
        or inputs_value["plan_sha256"] != engine_plan["sha256"]
        or read(head_inputs["path"])["plan_sha256"] != head_plan["sha256"]
    ):
        raise ValueError("source-bound generated input or panel identity differs")
    lane_names = sorted(panel_value["lanes"])
    if len(lane_names) != 23:
        raise ValueError("expected all 23 prospective lanes")
    rows, artifacts = [], []
    for lane in lane_names:
        source = identity(run / "learning158/root_diagnostics" / (lane + ".json.gz"))
        value = read(source["path"])
        if (
            value["schema"] != "origin158_root_diagnostic/v1"
            or value["lane"] != lane
            or value["plan_sha256"] != engine_plan["sha256"]
            or value["inputs_sha256"] != engine_inputs["sha256"]
            or value["reference_queries"] != 8
            or value["consumer_queries"] != 216
            or len(value["references"]) != 8
            or len(value["records"]) != 72
        ):
            raise ValueError("full-network root provenance or coverage differs")
        family = value["family"]
        roots = {x["id"] for x in panel_value["lanes"][lane]["splits"]["test"]}
        if len(roots) != 8 or {x["root_id"] for x in value["references"]} != roots:
            raise ValueError("reference root panel differs")
        artifacts.append(dict(kind="full_network_and_shared_reference", **source))
        for item in value["references"]:
            rows.append(
                query_row(
                    "shared_reference",
                    lane,
                    family,
                    "frozen_teacher/fresh512",
                    None,
                    None,
                    item["root_id"],
                    item["search"],
                )
            )
        seen = set()
        for item in value["records"]:
            if (
                item["family"] != family
                or item["lane"] != lane
                or item["root_id"] not in roots
            ):
                raise ValueError("full-network root record identity differs")
            for answer in item["answers"]:
                key = (
                    item["seed"],
                    item["consumer"],
                    item["root_id"],
                    answer["horizon"],
                )
                if key in seen or answer["horizon"] not in (1, 2, 3):
                    raise ValueError("duplicate or invalid full-network query")
                seen.add(key)
                rows.append(
                    query_row(
                        "full_network_consumer",
                        lane,
                        family,
                        item["consumer"],
                        answer["horizon"],
                        item["seed"],
                        item["root_id"],
                        answer["search"],
                    )
                )
        check_coverage(seen, roots, FULL_CONSUMERS)
        head_source = identity(run / "head_deploy158/roots" / (lane + ".json.gz"))
        head = read(head_source["path"])
        if (
            head["schema"] != "origin158_head_deployed_root_lane/v1"
            or head["lane"] != lane
            or head["family"] != family
            or head["plan_sha256"] != head_plan["sha256"]
            or head["inputs_sha256"] != head_inputs["sha256"]
            or head["reference_roots"] != 8
            or head["new_reference_queries"] != 0
            or head["consumer_queries"] != 288
            or len(head["records"]) != 96
        ):
            raise ValueError("head-deployment root provenance or coverage differs")
        verify(head["reference_artifact"], source)
        artifacts.append(dict(kind="head_deployment_consumer", **head_source))
        seen = set()
        for item in head["records"]:
            if (
                item["family"] != family
                or item["lane"] != lane
                or item["root_id"] not in roots
            ):
                raise ValueError("head root record identity differs")
            consumer = "head/" + item["mode"] + "/" + item["arm"]
            for answer in item["answers"]:
                key = (item["seed"], consumer, item["root_id"], answer["horizon"])
                if key in seen or answer["horizon"] not in (1, 2, 3):
                    raise ValueError("duplicate or invalid head query")
                seen.add(key)
                rows.append(
                    query_row(
                        "head_deployment_consumer",
                        lane,
                        family,
                        consumer,
                        answer["horizon"],
                        item["seed"],
                        item["root_id"],
                        answer["search"],
                    )
                )
        check_coverage(seen, roots, HEAD_CONSUMERS)
    counts = dict(collections.Counter(x["scope"] for x in rows))
    if counts != dict(
        shared_reference=184, full_network_consumer=4968, head_deployment_consumer=6624
    ):
        raise ValueError("all-root query counts differ")
    return rows, dict(
        engine_plan=engine_plan,
        engine_inputs=engine_inputs,
        head_deployment_plan=head_plan,
        head_deployment_inputs=head_inputs,
        panel=panel,
        raw_artifacts=artifacts,
    )


def result(rows, sources):
    fields = sorted({key for row in rows for key in row["search_scalar_fields"]})
    scalar_inventory = {}
    for key in fields:
        present = [
            row["search_scalar_fields"][key]
            for row in rows
            if key in row["search_scalar_fields"]
        ]
        scalar_inventory[key] = dict(
            present=len(present),
            types=dict(collections.Counter(type(x).__name__ for x in present)),
        )
    return dict(
        schema="origin158_closed_root_iteration_diagnostic/v1",
        classification="post-run descriptive accounting; no queries, no budget changes, no new scientific credit",
        sources=sources,
        new_engine_queries=0,
        metric_contract="iterations is the recorded native tree-iteration count; cpu_budget_root_minimum is the exact native stop string; zero iterations does not imply zero evaluation/setup cost",
        cost_contract="operation_process_cpu_ns is nested query CPU, not added to the complete command CPU receipts",
        consumer_contract="All full-network and head-deployment root consumers use nominal16 CPU search; head/fixed and head/cpu label the optimizer training resource mode, not the root-search resource mode. Shared reference uses fixed512 logical iterations.",
        claim_limit="These counts characterize the realized nominal16 CPU regime. A query with zero tree iterations is an initialization/root decision, not evidence for multi-step planning.",
        shared_reference_counting="The same184 fresh512 references are counted once, not again for head deployment.",
        grouping="Raw query counts and fractions; descriptive groups are not new equal-family performance estimates.",
        query_scalar_field_inventory=scalar_inventory,
        by_scope=grouped(rows, ("scope",)),
        by_family=grouped(rows, ("scope", "family")),
        by_consumer=grouped(rows, ("scope", "consumer")),
        by_consumer_horizon=grouped(rows, ("scope", "consumer", "horizon")),
        by_family_consumer_horizon=grouped(
            rows, ("scope", "family", "consumer", "horizon")
        ),
        by_lane_consumer_horizon=grouped(
            rows, ("scope", "lane", "family", "consumer", "horizon")
        ),
    )


def selftest():
    one = query_row(
        "x",
        "lane",
        "family",
        "consumer",
        1,
        1,
        "r1",
        dict(
            iterations=0,
            stop_reason="cpu_budget_root_minimum",
            evaluator_calls=1,
            operation_process_cpu_ns=13,
        ),
    )
    two = query_row(
        "x",
        "lane",
        "family",
        "consumer",
        2,
        1,
        "r2",
        dict(
            iterations=4,
            stop_reason="cpu_budget",
            evaluator_calls=5,
            operation_process_cpu_ns=23,
        ),
    )
    got = aggregate([one, two])
    assert got["queries"] == 2 and got["zero_iteration_fraction"] == 0.5
    assert (
        got["cpu_budget_root_minimum_fraction"] == 0.5
        and got["iterations"]["total"] == 4
    )
    assert (
        got["evaluator_calls"]["total"] == 6
        and got["operation_process_cpu_ns"]["total"] == 36
    )
    assert len(grouped([one, two], ("scope", "consumer", "horizon"))) == 2
    for invalid in (
        {"iterations": 0},
        {"iterations": -1, "stop_reason": "cpu_budget"},
        {"iterations": True, "stop_reason": "cpu_budget"},
    ):
        try:
            query_row("x", "l", "f", "c", 1, 1, "r", invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid native record accepted")
    expected = {
        (seed, consumer, "r1", horizon)
        for seed in SEEDS
        for consumer in FULL_CONSUMERS
        for horizon in (1, 2, 3)
    }
    check_coverage(expected, {"r1"}, FULL_CONSUMERS)
    for wrong in (
        {
            (seed + 1, consumer, root_id, horizon)
            for seed, consumer, root_id, horizon in expected
        },
        {
            (seed, consumer + "_wrong", root_id, horizon)
            for seed, consumer, root_id, horizon in expected
        },
    ):
        assert len(wrong) == len(expected)
        try:
            check_coverage(wrong, {"r1"}, FULL_CONSUMERS)
        except ValueError:
            pass
        else:
            raise AssertionError("same-count wrong query schedule accepted")
    print(json.dumps(dict(status="passed", source=identity(__file__), checks=9)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path)
    parser.add_argument("--documents", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    if not args.run or not args.documents or not args.output:
        parser.error("--run, --documents and --output are required")
    cpu0, wall0 = time.process_time_ns(), time.perf_counter_ns()
    rows, sources = collect(args.run, args.documents)
    value = result(rows, sources)
    value.update(
        source=identity(__file__),
        analysis_cpu_ns_before_write=time.process_time_ns() - cpu0,
        analysis_wall_ns_before_write=time.perf_counter_ns() - wall0,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    if read(args.output) != value:
        raise ValueError("analysis readback differs")
    print(
        json.dumps(
            dict(
                output=identity(args.output),
                by_scope=value["by_scope"],
                by_consumer=value["by_consumer"],
            ),
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
