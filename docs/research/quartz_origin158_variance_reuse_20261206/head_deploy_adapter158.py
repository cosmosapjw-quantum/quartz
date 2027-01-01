"""Source-bound secondary native-policy deployment events, scoped to Origin158.

These events consume new root queries but share the existing 184 named reference
roots. They are neither new reference replications nor terminal strength data.
"""

from __future__ import annotations

from pathlib import Path

from harness158 import ContractError, canonical, digest, file_record, finite, read
from analysis_adapter158 import (
    EXPECTED_SEEDS,
    atom,
    family_macro,
    index_unique,
    make_event,
    same_number,
)

CONSUMER = "head158:cv_adaptive1_deployed_root"
UNIT = "dimensionless_named512_reference_proxy_regret"


def named_reference_group(roots):
    identities = sorted({row["artifact"]["sha256"] for row in roots["references"]})
    return "origin158/named512/" + digest(identities)


def check_report(recorded, panel, name):
    if panel is None:
        if recorded != {
            "value": None,
            "families": {},
            "family_coverage": 0,
            "eligible_six_family": False,
        }:
            raise ContractError("empty deployment panel has a fabricated aggregate")
        return
    same_number(recorded["value"], panel["gain"], name)
    if (
        recorded["families"].keys() != panel["family_values"].keys()
        or recorded["family_coverage"] != panel["family_count"]
        or recorded["eligible_six_family"] != (panel["family_count"] == 6)
    ):
        raise ContractError("deployment aggregate family roster changed")
    for family, value in panel["family_values"].items():
        same_number(recorded["families"][family], value, name + "/" + family)


def deployed_root_events(
    summary, reference, head, head_ref, roots, engine, directory, complete_commands
):
    expected = {
        "schema": "origin158_head_deployed_root_summary/v1",
        "expected_consumer_records": 2208,
        "completed_consumer_records": 2208,
        "consumer_queries": 6624,
        "shared_reference_roots": 184,
        "new_reference_queries": 0,
        "derived_models": 276,
        "fixed_window": 0,
        "primary_horizon": 3,
        "all3_horizons_paid": True,
        "true_score_error_bound": None,
        "unit": UNIT,
    }
    if any(summary.get(key) != value for key, value in expected.items()):
        raise ContractError(
            "prospective head-deployment contract is incomplete or changed"
        )
    if (
        summary["head_analysis"] != head_ref
        or summary["engine_inputs"] != engine["engine_inputs"]
    ):
        raise ContractError(
            "deployment summary is not bound to the actual head/engine inputs"
        )
    sources, payloads = {}, {}

    def retain(identity):
        sources[canonical(identity)] = identity
        return identity

    def load(identity):
        retain(identity)
        key = (identity["path"], identity["sha256"])
        if key not in payloads:
            payloads[key] = read(identity["path"])
        return payloads[key]

    retain(reference)
    retain(file_record(Path(__file__)))
    plan, contract, inputs = (
        load(summary[key]) for key in ("plan", "contract", "inputs")
    )
    if (
        plan["schema"] != "origin158_head_deployment_plan/v1"
        or plan["contract"] != summary["contract"]
        or plan["contract_value"] != contract
        or plan["head_plan"] != head["plan"]
        or plan["engine_plan"] != engine["engine_plan"]
    ):
        raise ContractError(
            "deployment plan differs from its prospective source contracts"
        )
    contract_values = {
        "schema": "origin158_prospective_head_deployment/v1",
        "candidate": "cv_adaptive1",
        "baseline": "uniform4",
        "head_resources": ["fixed", "cpu"],
        "timing_window_for_model_export": 0,
        "lanes": 23,
        "initial_seeds": sorted(EXPECTED_SEEDS),
        "derived_models": 276,
        "test_roots_per_lane": 8,
        "queries_per_root_consumer": 3,
        "primary_horizon": 3,
        "consumer_queries": 6624,
        "native_serialization_tolerance": 0.00002,
        "original_P2_promotion": False,
    }
    if any(contract.get(key) != value for key, value in contract_values.items()):
        raise ContractError(
            "deployment adapter does not implement this prospective contract"
        )
    for name, value in plan["sources"].items():
        retain({"path": str(Path(directory) / name), "sha256": value})
    retain(plan["complete_command_launcher"])
    if set(plan["command_argv"]) != {
        "head_deploy_prepare",
        "head_deploy_roots",
        "head_deploy_summary",
    }:
        raise ContractError("deployment whole-command cost roster changed")
    argv = {phase: load(identity) for phase, identity in plan["command_argv"].items()}
    command_costs = {phase: [] for phase in argv}
    cost_contents = set()
    for identity, command in complete_commands:
        phase = command["phase"]
        if phase not in argv:
            continue
        if identity["sha256"] in cost_contents:
            raise ContractError(
                "duplicate deployment command receipt SHA; source alias is not another paid run"
            )
        cost_contents.add(identity["sha256"])
        source = plan["command_argv"][phase]
        if (
            command["schema"] != "origin158_complete_command_cost/v1"
            or command["argv"] != argv[phase]
            or command["argv_file"] != {key: source[key] for key in ("path", "sha256")}
            or command["launcher_sha256"] != plan["complete_command_launcher"]["sha256"]
            or command["launcher_path"] != plan["complete_command_launcher"]["path"]
            or command["scientific_source_sha256"]
            != plan["sources"]["head_deploy158.py"]
            or command["engine_plan_sha256"] != engine["engine_plan"]["sha256"]
        ):
            raise ContractError(
                "deployment complete-command receipt does not match its frozen launcher/argv/source"
            )
        for field in (
            "complete_cpu_ns",
            "command_wait4_cpu_ns",
            "launcher_self_cpu_ns",
        ):
            if type(command[field]) is not int or command[field] < 0:
                raise ContractError(
                    "deployment complete CPU clock must be nonnegative integer nanoseconds"
                )
        if (
            command["complete_cpu_ns"]
            != command["command_wait4_cpu_ns"] + command["launcher_self_cpu_ns"]
        ):
            raise ContractError(
                "deployment whole-command CPU decomposition is inconsistent"
            )
        retain(identity)
        command_costs[phase].append(
            {
                "receipt": identity,
                "exit_code": command["exit_code"],
                "complete_cpu_ns": command["complete_cpu_ns"],
            }
        )
    if any(
        not any(row["exit_code"] == 0 for row in values)
        for values in command_costs.values()
    ):
        raise ContractError(
            "deployment lacks a successful complete-command receipt for every required phase"
        )
    if (
        inputs["schema"] != "origin158_head_deployment_inputs/v1"
        or inputs["plan_sha256"] != summary["plan"]["sha256"]
        or inputs["engine_inputs"] != engine["engine_inputs"]
        or inputs["head_inputs"] != head["input_manifest"]
        or inputs["fixed_timing"] != head["fixed_timing"]
        or inputs["cpu_timing"] != head["cpu_timing"]
        or inputs["inference_queries"] != 276
    ):
        raise ContractError(
            "deployed model inputs are not bound to the actual campaign"
        )
    model_index = index_unique(inputs["models"], ("mode", "lane", "seed", "arm"))
    if len(model_index) != 276:
        raise ContractError("deployment model roster does not contain276 cells")
    head_inputs = {
        key[0]: value
        for key, value in index_unique(
            load(head["input_manifest"])["inputs"], ("key",)
        ).items()
    }
    head_pairs = {}
    for comparison in head["comparisons"]:
        if comparison["candidate"] != "cv_adaptive1":
            continue
        for row in comparison["paired_rows"]:
            if row["window"] == 0:
                key = (comparison["mode"], row["lane"], row["seed"])
                if key in head_pairs:
                    raise ContractError(
                        "deployment source has duplicate prospective window0 head cells"
                    )
                head_pairs[key] = row
    if len(head_pairs) != 138:
        raise ContractError("deployment source needs138 paired window0 head cells")
    reference_index = index_unique(roots["references"], ("lane", "root_id"))
    if len(reference_index) != 184:
        raise ContractError("shared reference root roster changed")
    declared_references = {canonical(row["artifact"]) for row in roots["references"]}
    if {
        canonical(ref) for ref in summary["shared_reference_artifacts"]
    } != declared_references:
        raise ContractError("deployment introduced or omitted a named reference source")
    record_index = index_unique(
        summary["records"], ("mode", "lane", "seed", "root_id", "arm")
    )
    pair_index = index_unique(
        summary["paired_rows"], ("mode", "lane", "seed", "root_id")
    )
    if len(record_index) != 2208 or len(pair_index) != 1104:
        raise ContractError("deployment paired/consumer record roster changed")
    reports = index_unique(summary["summaries"], ("mode",))
    if set(reports) != {("fixed",), ("cpu",)}:
        raise ContractError("both deployment resource summaries are required")
    event_rows, event_components = (
        {mode: [] for mode in ("fixed", "cpu")},
        {mode: [] for mode in ("fixed", "cpu")},
    )
    for (mode, lane, seed, root_id), row in sorted(pair_index.items()):
        if (
            mode not in event_rows
            or row["consumer"] != CONSUMER
            or row["candidate"] != "cv_adaptive1"
            or row["baseline"] != "uniform4"
        ):
            raise ContractError(
                "deployment pair is not the prospective direct consumer"
            )
        head_pair = head_pairs.get((mode, lane, seed))
        if head_pair is None or row["family"] != head_pair["family"]:
            raise ContractError("deployment pair does not match its actual head input")
        input_row = head_inputs[head_pair["input_key"]]
        named = reference_index.get((lane, root_id))
        if named is None or row["shared_reference_artifact"] != named["artifact"]:
            raise ContractError(
                "deployment row does not reuse the exact named reference source"
            )
        same_number(
            row["gain"],
            row["baseline_proxy_regret"] - row["candidate_proxy_regret"],
            "deployed policy proxy regret difference",
        )
        alias = row["candidate_model"]["sha256"] == row["baseline_model"]["sha256"]
        if type(row["nullalias"]) is not bool or row["nullalias"] != alias:
            raise ContractError("deployed-model byte alias classification changed")
        for label, arm in (("candidate", "cv_adaptive1"), ("baseline", "uniform4")):
            record = record_index.get((mode, lane, seed, root_id, arm))
            if record is None or record["family"] != row["family"]:
                raise ContractError(
                    "paired deployment root lacks its source consumer record"
                )
            if (
                record["model"] != row[label + "_model"]
                or record["deployment_receipt"] != row[label + "_deployment"]
                or record["artifact"] != row["artifact"]
                or record["primary_horizon"] != 3
                or record["paid_horizons"] != 3
            ):
                raise ContractError(
                    "deployed root model or paid-horizon source mismatch"
                )
            answers = index_unique(record["answers"], ("horizon",))
            if set(answers) != {(1,), (2,), (3,)}:
                raise ContractError("deployed root is missing a paid query horizon")
            same_number(
                record["primary_proxy_regret"],
                row[label + "_proxy_regret"],
                "paired deployed regret",
            )
            same_number(
                answers[3,]["proxy_regret"],
                record["primary_proxy_regret"],
                "primary deployed horizon",
            )
            deployment = load(row[label + "_deployment"])
            if deployment != model_index[(mode, lane, seed, arm)]:
                raise ContractError(
                    "deployment receipt differs from the bound model manifest"
                )
            if any(
                deployment[field] != value
                for field, value in (
                    ("mode", mode),
                    ("lane", lane),
                    ("seed", seed),
                    ("arm", arm),
                    ("family", row["family"]),
                    ("window", 0),
                )
            ):
                raise ContractError(
                    "deployed model was exported from a different prospective cell"
                )
            for field in ("head_receipt", "head_weights"):
                if (
                    row[label + "_" + field]
                    != head_pair[label + "_" + field.removeprefix("head_")]
                ):
                    raise ContractError(
                        "deployed model does not consume the exact actual window0 head output"
                    )
                if deployment[field] != row[label + "_" + field]:
                    raise ContractError(
                        "paired head source differs from its deployment receipt"
                    )
            if (
                deployment["model"] != row[label + "_model"]
                or deployment["initial_model"] != row[label + "_initial_model"]
                or deployment["initial_model"] != input_row["initial_model"]
                or deployment["head_input_meta"] != input_row["meta"]
            ):
                raise ContractError(
                    "deployed native model lacks its exact initial/head-input identity"
                )
            meta = load(deployment["head_input_meta"])
            if meta["initial_model"] != input_row["initial_model"]:
                raise ContractError("head input metadata changed its initial network")
            original, after = (
                deployment["original_parameters"],
                deployment["deployed_parameters"],
            )
            if (
                set(original) != set(after)
                or not {"policy.weight", "policy.bias"}.issubset(original)
                or not any(not key.startswith("policy.") for key in original)
                or {k: v for k, v in original.items() if not k.startswith("policy.")}
                != {k: v for k, v in after.items() if not k.startswith("policy.")}
                or deployment["unchanged_hidden_and_value"] is not True
                or deployment["cast"] != "single finitefloat64 tofloat32"
            ):
                raise ContractError(
                    "deployment changed a nonpolicy parameter or its cast contract"
                )
            if (
                finite(
                    deployment["policy_max_abs_rounding"], "float32 projection rounding"
                )
                < 0
            ):
                raise ContractError("negative deployed-policy rounding error")
            inference = deployment["inference"]
            if inference["absolute_tolerance"] != 0.00002 or any(
                not 0 <= finite(inference[key], "native inference error") <= 0.00002
                for key in ("policy_max_abs_error", "value_abs_error")
            ):
                raise ContractError(
                    "deployed model lacks the actual native inference tolerance check"
                )
            for field in (
                "model",
                "initial_model",
                "head_receipt",
                "head_weights",
                "head_input_meta",
            ):
                retain(deployment[field])
                event_components[mode].append(
                    atom(
                        deployment[field],
                        "deployed_" + label + "_" + field,
                        f"{mode}/{lane}/{seed}/{arm}/{field}",
                    )
                )
            event_components[mode].append(
                atom(
                    row[label + "_deployment"],
                    "model_deployment_receipt",
                    f"{mode}/{lane}/{seed}/{arm}/deployment",
                )
            )
        retain(row["artifact"])
        retain(row["shared_reference_artifact"])
        event_components[mode].extend(
            [
                atom(
                    row["artifact"],
                    "deployed_root_queries",
                    f"{mode}/{lane}/{seed}/{root_id}/queries",
                ),
                atom(
                    row["shared_reference_artifact"],
                    "named512_reference",
                    f"{lane}/{root_id}/reference",
                ),
            ]
        )
        event_rows[mode].append(row)
    events, diagnostics = [], {}
    group = named_reference_group(roots)
    for mode, rows in sorted(event_rows.items()):
        if len(rows) != 552:
            raise ContractError("each head-deployment resource needs552 paired roots")
        nonnull, nulls = (
            [r for r in rows if not r["nullalias"]],
            [r for r in rows if r["nullalias"]],
        )
        all_panel = family_macro(rows, lambda r: r["gain"])
        panel = (
            family_macro(
                nonnull, lambda r: r["gain"], require_full=False, require_seeds=False
            )
            if nonnull
            else None
        )
        null_panel = (
            family_macro(
                nulls, lambda r: r["gain"], require_full=False, require_seeds=False
            )
            if nulls
            else None
        )
        report = reports[mode,]
        if (report["pairs"], report["nonnull_pairs"], report["null_pairs"]) != (
            552,
            len(nonnull),
            len(nulls),
        ):
            raise ContractError("deployment aggregate pair/alias counts changed")
        for name, value in (
            ("all_pairs", all_panel),
            ("nonnull", panel),
            ("null_control", null_panel),
        ):
            check_report(report[name], value, mode + "/" + name)
        context = (
            "head_deploy_fixed96" if mode == "fixed" else "head_deploy_cpu_limited"
        )
        event = make_event(
            f"head_deploy/{mode}/cv_adaptive1_vs_uniform4/horizon3",
            "root_proxy",
            UNIT,
            context,
            CONSUMER,
            panel,
            event_components[mode],
            reference,
            {
                "head_resource": mode,
                "native_search": contract["native_search"],
                "primary_horizon": 3,
                "all_paid_horizons": 3,
                "reference_logical_limit": 512,
                "prospective_contract_sha256": summary["contract"]["sha256"],
                "deployment_plan_sha256": summary["plan"]["sha256"],
                "head_plan_sha256": head["plan"]["sha256"],
                "engine_plan_sha256": engine["engine_plan"]["sha256"],
                "true_score_error_bound": None,
            },
            {
                "shared_baseline": "head_deploy158/uniform4/" + mode,
                "shared_named512_reference_group": group,
                "new_reference_queries": 0,
                "lanes": 23,
                "families": 6,
                "seeds": sorted(EXPECTED_SEEDS),
                "roots_per_seed": 8,
                "engine_inputs_sha256": engine["engine_inputs"]["sha256"],
                "deployment_inputs_sha256": summary["inputs"]["sha256"],
                "conditioning": "nonnull deployed-model pairs; byte-alias clock variation retained separately",
            },
            diagnostic=panel is None,
            comparison="deployed_cv_adaptive1/deployed_uniform4",
            estimand="secondary_six_family_macro_named512_proxy_regret_reduction_on_nonalias_pairs",
            eligibility={
                "all_required_families": panel is not None
                and panel["family_count"] == 6,
                "nonnull_outcomes": len(nonnull),
            },
        )
        events.append(event)
        diagnostics[mode] = {
            "all_paired_panel": all_panel,
            "nonnull_panel": panel,
            "null_control_panel": null_panel,
            "nullalias_rows": nulls,
            "nonnull_pairs": len(nonnull),
            "null_pairs": len(nulls),
            "candidate_id": "N158-R03",
            "context": context,
            "shared_named512_reference_group": group,
            "new_reference_queries": 0,
            "independent_reference_replications": 0,
            "terminal_strength_claim": False,
            "original_P2_promoted": False,
        }
    diagnostics["complete_command_costs"] = {
        "by_phase": command_costs,
        "complete_cpu_ns": sum(
            row["complete_cpu_ns"]
            for values in command_costs.values()
            for row in values
        ),
        "scope": "all retained complete deployment command attempts; waited process/descendant CPU plus launcher CPU once",
        "subset_of_all_completed_commands": True,
        "nested_preparation_lane_query_costs_not_added": True,
        "shared_reference_acquisition_not_recounted_as_new": True,
    }
    return events, diagnostics, [sources[key] for key in sorted(sources)]
