#!/usr/bin/env python3
"""Read closed Origin158 JSON summaries and print a compact report; no writes."""

from pathlib import Path
import collections
import base64
import hashlib
import json
import math
import sys
import zlib

RUN, D = map(Path, sys.argv[1:3])
READER_SHA256 = sys.argv[3]


def ident(path):
    path = Path(path)
    data = path.read_bytes()
    return dict(
        path=str(path), sha256=hashlib.sha256(data).hexdigest(), bytes=len(data)
    )


def read(path):
    return json.loads(Path(path).read_text())


def mean(values):
    return math.fsum(values) / len(values)


def macro(rows, value):
    by_lane_seed = collections.defaultdict(list)
    lane_family = {}
    for row in rows:
        lane_family.setdefault(row["lane"], row["family"])
        assert lane_family[row["lane"]] == row["family"]
        by_lane_seed[row["lane"], row["seed"]].append(float(value(row)))
    by_lane = collections.defaultdict(list)
    for (lane, seed), numbers in by_lane_seed.items():
        by_lane[lane].append(mean(numbers))
    lanes = {lane: mean(values) for lane, values in sorted(by_lane.items())}
    by_family = collections.defaultdict(list)
    for lane, value in lanes.items():
        by_family[lane_family[lane]].append(value)
    families = {family: mean(values) for family, values in sorted(by_family.items())}
    return dict(
        value=mean(list(families.values())),
        families=families,
        lanes=lanes,
        lane_count=len(lanes),
        family_count=len(families),
        paired_rows=len(rows),
    )


def wdl(rows):
    return dict(
        attempts=len(rows),
        wins=sum(x["candidate_outcome"] == 1 for x in rows),
        draws=sum(x["candidate_outcome"] == 0 for x in rows),
        losses=sum(x["candidate_outcome"] == -1 for x in rows),
        unknown=sum(x["candidate_outcome"] is None for x in rows),
        statuses=dict(collections.Counter(x["status"] for x in rows)),
        stop_reasons=dict(collections.Counter(x["stop_reason"] for x in rows)),
    )


def completion(rows):
    lower = macro(
        rows,
        lambda row: (
            -1 if row["candidate_outcome"] is None else row["candidate_outcome"]
        ),
    )
    upper = macro(
        rows,
        lambda row: 1 if row["candidate_outcome"] is None else row["candidate_outcome"],
    )
    point = macro(
        rows,
        lambda row: 0 if row["candidate_outcome"] is None else row["candidate_outcome"],
    )
    voids = [
        dict(
            id=x["id"],
            lane=x["lane"],
            family=x["family"],
            seed=x["seed"],
            stop_reason=x["stop_reason"],
            artifact=x["artifact"],
        )
        for x in rows
        if x["status"] == "void"
    ]
    return dict(
        **wdl(rows),
        lower=lower["value"],
        upper=upper["value"],
        zero_imputed_midpoint=point["value"],
        signed_utility_unit="signed_terminal_utility",
        family_bounds={
            family: dict(
                lower=lower["families"][family],
                upper=upper["families"][family],
                zero_imputed_midpoint=point["families"][family],
                **wdl([x for x in rows if x["family"] == family]),
            )
            for family in point["families"]
        },
        lane_count=point["lane_count"],
        family_count=point["family_count"],
        cycle_voids=voids,
        valid_defined_utility_completion_envelope=not voids,
        interpretation="Finite signed-utility completion range, not a confidence interval. "
        "If any cycle void is present the computed endpoints are artificial diagnostics only; "
        "void terminal utility is undefined and no strength bound follows.",
    )


paths = {
    "engine_analysis_inputs": D / "ENGINE_ANALYSIS_INPUTS158.json",
    "engine_observations": RUN / "learning158/ENGINE_OBSERVATIONS158.json",
    "external_observations": RUN / "external158/OBSERVATIONS158.json",
    "roots": RUN / "learning158/ROOT_SUMMARY158.json",
    "native_games": RUN / "learning158/GAME_SUMMARY158.json",
    "external": RUN / "external158/SUMMARY158.json",
    "fits": RUN / "learning158/FIT_SUMMARY158.json",
    "iterations": RUN / "learning158/ROOT_ITERATIONS158.json",
    "engine_plan": D / "ENGINE_PLAN158.json",
    "external_plan": RUN / "external158/PLAN158.json",
    "external_inputs": RUN / "external158/INPUTS158.json",
    "external_calibration": RUN / "external158/CALIBRATION158.json",
}
values = {key: read(path) for key, path in paths.items()}
sources = {key: ident(path) for key, path in paths.items()}
binding = values["engine_analysis_inputs"]
assert not binding["missing_summaries"]
for key in ("roots", "native_games", "external", "fits"):
    assert binding["summaries"][key] == sources[key]
assert (
    values["engine_observations"]["sources"]["native_games"] == sources["native_games"]
)
assert (
    values["engine_observations"]["sources"]["root_iterations"] == sources["iterations"]
)
assert (
    values["external_observations"]["engine_analysis_inputs"]
    == sources["engine_analysis_inputs"]
)
producer_sources = {
    name: ident(D / name)
    for name in (
        "research158.py",
        "fit158.py",
        "engine_io158.py",
        "external158.py",
        "root_iterations158.py",
    )
}
for name in ("research158.py", "fit158.py", "engine_io158.py", "external158.py"):
    assert producer_sources[name]["sha256"] == binding["sources"][str(D / name)]
binary = ident(binding["binary"]["path"])
assert binary == binding["binary"]

games = values["native_games"]["records"]
assert len(games) == 552 and len({x["id"] for x in games}) == 552
search = [x for x in games if x["contrast"] == "search"]
transfer = [x for x in games if x["contrast"] == "transfer"]
nonnull_transfer = [x for x in transfer if not x["nullalias"]]
assert len(search) == len(transfer) == 276 and len(nonnull_transfer) == 252

root_values = values["roots"]
root_index = {
    (x["lane"], x["seed"], x["root_id"], x["consumer"]): x
    for x in root_values["records"]
}
assert len(root_index) == 1656 and root_values["completed_reference_roots"] == 184
root_comparisons = {}
for label in ("J_model/fresh", "F_model/memory"):
    pairs = []
    for row in root_values["records"]:
        if row["consumer"] != label:
            continue
        baseline = root_index[row["lane"], row["seed"], row["root_id"], "F_model/fresh"]
        assert row["primary_horizon"] == baseline["primary_horizon"] == 3
        assert row["paid_horizons"] == baseline["paid_horizons"] == 3
        same = row["model"]["sha256"] == baseline["model"]["sha256"]
        assert label != "F_model/memory" or same
        pairs.append(
            dict(
                lane=row["lane"],
                family=row["family"],
                seed=row["seed"],
                baseline=baseline["primary_proxy_regret"],
                candidate=row["primary_proxy_regret"],
                nullalias=label == "J_model/fresh" and same,
            )
        )
    assert len(pairs) == 552
    nonnull = [x for x in pairs if not x["nullalias"]]
    aliases = [x for x in pairs if x["nullalias"]]

    def panel(selected):
        return dict(
            regret_reduction=macro(selected, lambda x: x["baseline"] - x["candidate"]),
            baseline_regret=macro(selected, lambda x: x["baseline"])["value"],
            candidate_regret=macro(selected, lambda x: x["candidate"])["value"],
        )

    root_comparisons[label + "/F_model/fresh"] = dict(
        all_pairs=panel(pairs),
        nonnull_pairs=panel(nonnull),
        alias_pairs=panel(aliases) if aliases else None,
        pair_count=len(pairs),
        nonnull_pair_count=len(nonnull),
        alias_pair_count=len(aliases),
        primary_horizon=3,
        all_paid_horizons=[1, 2, 3],
        unit="dimensionless_named512_reference_proxy_regret",
        sign="positive means lower candidate proxy regret",
        true_score_error_bound=None,
        selection="J/F primary is nonnull changed-model pairs; all pairs and byte-alias timing variation are retained as diagnostics. Same-model memory/fresh is the intended search diagnostic.",
    )

external = values["external"]
receipts = external["receipts"]
assert (
    external["planned"] == external["executed"] == len(receipts) == 76
    and external["complete"]
)
routes = sorted({x["cell"]["engine"] for x in receipts})
assert (
    len(routes) == 8
    and len({(x["cell"]["lane"], x["cell"]["engine"]) for x in receipts}) == 19
)
route_map = {}
for route in routes:
    selected = [x for x in receipts if x["cell"]["engine"] == route]
    partial = lambda key: [
        x["compute158"][key] for x in selected if x["compute158"].get(key) is not None
    ]
    budgets = [
        x["whole_budget158"] for x in selected if x.get("whole_budget158") is not None
    ]
    route_map[route] = dict(
        lanes=sorted({x["cell"]["lane"] for x in selected}),
        result=external["by_route"][route],
        by_student={
            label: external["by_route_student"][route + "/" + label]
            for label in ("F", "J")
        },
        measured_cost=dict(
            native_answered_searches=sum(
                x["compute158"]["native_answered_searches"] for x in selected
            ),
            opponent_answered_decisions=sum(
                x["compute158"]["external_answered_decisions"] for x in selected
            ),
            native_answered_search_cpu_ns_sum=sum(
                partial("native_total_search_cpu_ns")
            ),
            native_answered_search_cpu_records=len(
                partial("native_total_search_cpu_ns")
            ),
            opponent_answered_decision_cpu_ns_sum=sum(
                partial("external_total_decision_cpu_ns")
            ),
            opponent_answered_decision_cpu_records=len(
                partial("external_total_decision_cpu_ns")
            ),
            game_whole_cpu_ns_sum=sum(x["whole_cpu_ns"] for x in budgets),
            game_whole_cpu_records=len(budgets),
            max_cpu_overrun_ns=max(x["cpu_overrun_ns"] for x in budgets),
            scope="Nested clocks from actual receipts. Do not add native/opponent/whole sums together or add them to complete-command CPU. Unanswered decision cost may only be present in whole cost.",
        ),
    )

fit_records = values["fits"]["records"]
assert len(fit_records) == 207
lane_map = []
for lane in sorted({x["lane"] for x in fit_records}):
    chosen = [x for x in fit_records if x["lane"] == lane]
    assert len(chosen) == 9 and {x["label"] for x in chosen} == {"F", "M", "J"}
    family = chosen[0]["family"]
    compatible = [route for route in routes if lane in route_map[route]["lanes"]]
    lane_map.append(
        dict(
            lane=lane,
            family=family,
            full_network_fits=9,
            initialization_seeds=sorted({x["seed"] for x in chosen}),
            native_game_attempts=sum(x["lane"] == lane for x in games),
            external_routes=compatible,
            external_game_attempts=sum(x["cell"]["lane"] == lane for x in receipts),
            no_external_route_reason=None
            if compatible
            else "No compatible external rule/model route in the frozen runtime inventory; native corrected engine and fullNN experiments still cover this lane.",
        )
    )
assert len(lane_map) == 23 and sum(len(x["external_routes"]) for x in lane_map) == 19

learning = {}
for comparison in ("J/F", "M/F"):
    selected = [
        x for x in values["fits"]["comparisons"] if x["comparison"] == comparison
    ]
    assert len(selected) == 69
    learning[comparison] = dict(
        aggregate=macro(selected, lambda x: x["relative_test_loss_reduction"]),
        alias_pairs=sum(x["nullalias"] for x in selected),
        unit="dimensionless_relative_test_loss_reduction",
        all_declared_lanes_including_exact_F_fallbacks=True,
    )

phase_costs = {}
for phase in ("external_prepare", "external_run", "summarize", "external_observations"):
    matches = list((RUN / "complete_command_costs158").glob("*-" + phase + ".json"))
    assert len(matches) == 1
    record = read(matches[0])
    assert record["exit_code"] == 0
    phase_costs[phase] = dict(
        source=ident(matches[0]),
        complete_cpu_ns=record["complete_cpu_ns"],
        wall_ns=record["observed_wall_ns"],
        scope=record["scope"],
    )

out = dict(
    schema="origin158_final_engine_readback/v1",
    status="read_only_closed_artifacts",
    reader_source_sha256=READER_SHA256,
    sources=sources,
    producer_sources=producer_sources,
    actual_corrected_native_binary=binary,
    new_queries=0,
    remote_files_written=0,
    aggregation="Mean observations within seed, mean seeds within lane, equal lanes within family, equal observed families. Signed utility and proxy regret have different units.",
    full_network_learning=learning,
    native=dict(
        all_attempts=wdl(games),
        search_same_F=completion(search),
        transfer_all=wdl(transfer),
        transfer_nonnull=completion(nonnull_transfer),
        transfer_nullaliases=len(transfer) - len(nonnull_transfer),
        native_whole_cpu_ns_sum=sum(x["final_budget"]["whole_cpu_ns"] for x in games),
        native_max_cpu_overrun_ns=max(
            x["final_budget"]["cpu_overrun_ns"] for x in games
        ),
    ),
    full_network_root_proxy=root_comparisons,
    realized_root_iterations=dict(
        by_scope=values["iterations"]["by_scope"],
        by_family=values["engine_observations"]["root_zero_by_family"],
        interpretation="Zero tree iterations is an initialization/root decision using a fresh or cached root value; it is not necessarily one new evaluator forward. Do not filter these queries after observing results.",
    ),
    external=dict(
        total=external["totals"],
        by_student=external["by_student"],
        route_map=route_map,
        blocked_lanes=external["blocked_lanes"],
        nullaliases=values["external_observations"]["nullaliases"],
        max_cpu_overrun_ns=values["external_observations"]["max_cpu_overrun_ns"],
        max_wall_overrun_seconds=values["external_observations"][
            "max_wall_overrun_seconds"
        ],
        wins_and_unknown_compute_details=values["external_observations"][
            "wins_and_unknown_compute_details"
        ],
        phase_costs=phase_costs,
        interpretation="Eight available adapters/routes, not eight independent algorithm families. Finite external diagnostics; compute-band status is measured and not assumed equal. Censoring stays unknown.",
    ),
    lane_map=lane_map,
)
payload = (
    json.dumps(out, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
).encode()
print("ORIGIN158_REPORT_ZLIB64 " + base64.b64encode(zlib.compress(payload, 9)).decode())
print("ORIGIN158_REPORT_SHA256 " + hashlib.sha256(payload).hexdigest())
