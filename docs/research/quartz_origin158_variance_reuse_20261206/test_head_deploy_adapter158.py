"""Synthetic source/alias controls for the prospective158 native deployment seam."""

import copy
import unittest
from unittest.mock import patch

import harness158 as h
import head_deploy_adapter158 as d
from test_analysis_adapter158 import (
    LANES,
    SEEDS,
    head_fixture,
    head_source_fixture,
    ref,
    root_fixture,
)


def fixture(alias_go=True):
    head, roots = head_fixture(), root_fixture()
    head["cpu_timing"] = ref("head_cpu_timing")
    payloads = head_source_fixture(head)
    head_ref = ref("head_summary")
    engine = {"engine_inputs": ref("engine_inputs"), "engine_plan": ref("plan")}
    contract = {
        "schema": "origin158_prospective_head_deployment/v1",
        "candidate": "cv_adaptive1",
        "baseline": "uniform4",
        "head_resources": ["fixed", "cpu"],
        "timing_window_for_model_export": 0,
        "lanes": 23,
        "initial_seeds": SEEDS,
        "derived_models": 276,
        "test_roots_per_lane": 8,
        "queries_per_root_consumer": 3,
        "primary_horizon": 3,
        "consumer_queries": 6624,
        "native_serialization_tolerance": 0.00002,
        "original_P2_promotion": False,
        "native_search": "common cpu_fresh156 at frozen nominal16 CPU, physical/logical caps4096",
    }
    summary = {
        "schema": "origin158_head_deployed_root_summary/v1",
        "plan": ref("deployment_plan"),
        "contract": ref("deployment_contract"),
        "inputs": ref("deployment_inputs"),
        "engine_inputs": engine["engine_inputs"],
        "head_analysis": head_ref,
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
        "unit": d.UNIT,
        "records": [],
        "paired_rows": [],
        "summaries": [],
        "shared_reference_artifacts": [ref(lane + "/rootlog") for lane, _ in LANES],
    }
    plan = {
        "schema": "origin158_head_deployment_plan/v1",
        "contract": summary["contract"],
        "contract_value": contract,
        "head_plan": head["plan"],
        "engine_plan": engine["engine_plan"],
        "sources": {"head_deploy158.py": ref("producer")["sha256"]},
        "complete_command_launcher": ref("launcher"),
        "command_argv": {
            "head_deploy_" + phase: ref("argv_" + phase)
            for phase in ("prepare", "roots", "summary")
        },
    }
    commands = []
    for phase, source in plan["command_argv"].items():
        argv = [
            "/synthetic/python",
            "/syntheticdocs/head_deploy158.py",
            phase.removeprefix("head_deploy_"),
        ]
        payloads[source["path"]] = argv
        command = {
            "schema": "origin158_complete_command_cost/v1",
            "phase": phase,
            "argv": argv,
            "launcher_path": plan["complete_command_launcher"]["path"],
            "launcher_sha256": plan["complete_command_launcher"]["sha256"],
            "scientific_source_sha256": plan["sources"]["head_deploy158.py"],
            "argv_file": {key: source[key] for key in ("path", "sha256")},
            "engine_plan_sha256": engine["engine_plan"]["sha256"],
            "exit_code": 0,
            "command_wait4_cpu_ns": 100,
            "launcher_self_cpu_ns": 10,
            "complete_cpu_ns": 110,
        }
        commands.append((ref("cost_" + phase), command))
    inputs = {
        "schema": "origin158_head_deployment_inputs/v1",
        "plan_sha256": summary["plan"]["sha256"],
        "engine_inputs": engine["engine_inputs"],
        "head_inputs": head["input_manifest"],
        "fixed_timing": head["fixed_timing"],
        "cpu_timing": head["cpu_timing"],
        "inference_queries": 276,
        "models": [],
    }
    payloads.update(
        {
            summary["plan"]["path"]: plan,
            summary["contract"]["path"]: contract,
            summary["inputs"]["path"]: inputs,
        }
    )
    head_inputs = payloads[head["input_manifest"]["path"]]["inputs"]
    for row in head_inputs:
        row["initial_model"], row["meta"] = (
            ref(row["key"] + "/initial"),
            ref(row["key"] + "/meta"),
        )
        payloads[row["meta"]["path"]] = {"initial_model": row["initial_model"]}
    head_input_index = {row["key"]: row for row in head_inputs}
    head_pairs = {
        (c["mode"], r["lane"], r["seed"]): r
        for c in head["comparisons"]
        if c["candidate"] == "cv_adaptive1"
        for r in c["paired_rows"]
        if r["window"] == 0
    }
    for mode in ("fixed", "cpu"):
        for lane, family in LANES:
            for seed in SEEDS:
                pair = head_pairs[mode, lane, seed]
                source_input = head_input_index[pair["input_key"]]
                models = {}
                alias = alias_go and family == "go"
                for label, arm in (
                    ("baseline", "uniform4"),
                    ("candidate", "cv_adaptive1"),
                ):
                    name = f"{mode}/{lane}/{seed}/{arm}"
                    model = ref(name + "/native")
                    if alias and label == "candidate":
                        model["sha256"] = models["baseline"]["model"]["sha256"]
                    parameters = {
                        key: {"sha256": ref(name + "/" + key)["sha256"]}
                        for key in (
                            "hidden.weight",
                            "value.weight",
                            "policy.weight",
                            "policy.bias",
                        )
                    }
                    deployment = {
                        "mode": mode,
                        "lane": lane,
                        "family": family,
                        "seed": seed,
                        "arm": arm,
                        "window": 0,
                        "model": model,
                        "initial_model": source_input["initial_model"],
                        "head_receipt": pair[label + "_receipt"],
                        "head_weights": pair[label + "_weights"],
                        "head_input_meta": source_input["meta"],
                        "original_parameters": parameters,
                        "deployed_parameters": copy.deepcopy(parameters),
                        "unchanged_hidden_and_value": True,
                        "cast": "single finitefloat64 tofloat32",
                        "policy_max_abs_rounding": 0.0,
                        "inference": {
                            "policy_max_abs_error": 0.0,
                            "value_abs_error": 0.0,
                            "absolute_tolerance": 0.00002,
                        },
                    }
                    deployment_ref = ref(name + "/deployment")
                    inputs["models"].append(deployment)
                    payloads[deployment_ref["path"]] = deployment
                    models[label] = {**deployment, "deployment_ref": deployment_ref}
                for root in range(8):
                    rid = f"root{root}"
                    gain = 0.4 if alias else (0.1 if mode == "fixed" else -0.1)
                    row = {
                        "mode": mode,
                        "lane": lane,
                        "family": family,
                        "seed": seed,
                        "root_id": rid,
                        "consumer": d.CONSUMER,
                        "candidate": "cv_adaptive1",
                        "baseline": "uniform4",
                        "baseline_proxy_regret": 0.5,
                        "candidate_proxy_regret": 0.5 - gain,
                        "gain": gain,
                        "nullalias": alias,
                        "artifact": ref(lane + "/deployment_roots"),
                        "shared_reference_artifact": ref(lane + "/rootlog"),
                    }
                    for label, arm in (
                        ("baseline", "uniform4"),
                        ("candidate", "cv_adaptive1"),
                    ):
                        model = models[label]
                        for field in (
                            "model",
                            "initial_model",
                            "head_receipt",
                            "head_weights",
                        ):
                            row[label + "_" + field] = model[field]
                        row[label + "_deployment"] = model["deployment_ref"]
                        value = row[label + "_proxy_regret"]
                        summary["records"].append(
                            {
                                "mode": mode,
                                "lane": lane,
                                "family": family,
                                "seed": seed,
                                "root_id": rid,
                                "arm": arm,
                                "model": model["model"],
                                "deployment_receipt": model["deployment_ref"],
                                "artifact": row["artifact"],
                                "primary_horizon": 3,
                                "paid_horizons": 3,
                                "primary_proxy_regret": value,
                                "answers": [
                                    {"horizon": i, "proxy_regret": value}
                                    for i in (1, 2, 3)
                                ],
                            }
                        )
                    summary["paired_rows"].append(row)
        gain = 0.1 if mode == "fixed" else -0.1

        def report(families):
            return {
                "value": sum(families.values()) / len(families) if families else None,
                "families": families,
                "family_coverage": len(families),
                "eligible_six_family": len(families) == 6,
            }

        all_families = {
            "go": 0.4 if alias_go else gain,
            **{f"family{i}": gain for i in range(5)},
        }
        nonnull = {
            family: value
            for family, value in all_families.items()
            if not alias_go or family != "go"
        }
        summary["summaries"].append(
            {
                "mode": mode,
                "pairs": 552,
                "nonnull_pairs": 120 if alias_go else 552,
                "null_pairs": 432 if alias_go else 0,
                "all_pairs": report(all_families),
                "nonnull": report(nonnull),
                "null_control": report({"go": 0.4} if alias_go else {}),
            }
        )
    return summary, head, head_ref, roots, engine, payloads, commands


def run(data):
    summary, head, head_ref, roots, engine, payloads, commands = data
    with patch.object(d, "read", side_effect=payloads.__getitem__):
        return d.deployed_root_events(
            summary,
            ref("deployment_summary"),
            head,
            head_ref,
            roots,
            engine,
            "/syntheticdocs",
            commands,
        )


class DeployedAdapterControls(unittest.TestCase):
    def test_alias_noise_is_not_rewarded_and_references_are_shared(self):
        data = fixture(alias_go=True)
        events, diagnostic, _ = run(data)
        self.assertEqual(len(events), 2)
        self.assertEqual(
            {e["context"] for e in events},
            {"head_deploy_fixed96", "head_deploy_cpu_limited"},
        )
        for event in events:
            self.assertEqual(event["candidate_id"], "N158-R03")
            self.assertEqual(event["panel"]["family_count"], 5)
            self.assertEqual(h.event_score(h.validate_event(event)[0])[0], 0.0)
            self.assertEqual(event["workload_contract"]["new_reference_queries"], 0)
            self.assertEqual(
                event["workload_contract"]["shared_named512_reference_group"],
                d.named_reference_group(data[3]),
            )
        self.assertEqual(diagnostic["fixed"]["null_pairs"], 432)
        self.assertAlmostEqual(diagnostic["fixed"]["null_control_panel"]["gain"], 0.4)
        self.assertAlmostEqual(diagnostic["fixed"]["nonnull_panel"]["gain"], 0.1)

    def test_nonalias_resource_contexts_retain_opposite_scores(self):
        events, _, _ = run(fixture(alias_go=False))
        scores = {
            e["context"]: h.event_score(h.validate_event(e)[0])[0] for e in events
        }
        self.assertAlmostEqual(scores["head_deploy_fixed96"], 0.1)
        self.assertAlmostEqual(scores["head_deploy_cpu_limited"], -0.1)

    def test_actual_head_reference_nonpolicy_and_inference_links_are_required(self):
        for changed in (
            "head",
            "reference",
            "nonpolicy",
            "inference",
            "cost",
            "cost_alias",
        ):
            with self.subTest(changed=changed):
                data = fixture(alias_go=False)
                row = data[0]["paired_rows"][0]
                if changed == "head":
                    row["candidate_head_receipt"] = ref("wrong_actual_head")
                elif changed == "reference":
                    row["shared_reference_artifact"] = ref("new_reference")
                elif changed == "cost":
                    data[-1][0][1]["complete_cpu_ns"] = 999
                elif changed == "cost_alias":
                    original_ref, command = data[-1][0]
                    data[-1].append(
                        ({**original_ref, "path": "/synthetic/copied_receipt"}, command)
                    )
                else:
                    deploy = data[-2][row["candidate_deployment"]["path"]]
                    if changed == "nonpolicy":
                        deploy["deployed_parameters"]["hidden.weight"]["sha256"] = (
                            "0" * 64
                        )
                    else:
                        deploy["inference"]["value_abs_error"] = 0.00003
                with self.assertRaises(h.ContractError):
                    run(data)


if __name__ == "__main__":
    unittest.main(verbosity=2)
