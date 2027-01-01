"""Discriminating accounting controls; synthetic fixtures are not research outcomes."""

import copy
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import harness158 as h


def raw(name):
    return {
        "sha256": hashlib.sha256(name.encode()).hexdigest(),
        "path": "/synthetic/" + name,
        "role": name,
        "component_id": name,
    }


def event(
    key="gain",
    candidate="N158-R03",
    consumer="head158:cv_adaptive1",
    namespace="cost",
    unit="dimensionless_relative_cpu_saving",
    context="head_fixed96",
    gain=0.5,
    lower=None,
    upper=None,
):
    return {
        "key": key,
        "namespace": namespace,
        "unit": unit,
        "context": context,
        "semantic_consumer": consumer,
        "candidate_id": candidate,
        "comparison": "candidate_vs_common_F",
        "estimand": "fixed_six_family_macro",
        "resource_contract": {"mode": context},
        "workload_contract": {"panel": "synthetic"},
        "panel": {
            "gain": gain,
            "lower": gain if lower is None else lower,
            "upper": gain if upper is None else upper,
            "bounds_kind": "finite_completion_range"
            if namespace == "strength"
            else "finite_panel_point",
        },
        "raw_components": [raw("F"), raw(key)],
        "diagnostic": False,
        "evidence_status": "finite_empirical_panel",
        "correlation_group": "shared_F",
    }


def slot(value, prior=0.0):
    return {
        "log_priority": value,
        "initial_log_priority": prior,
        "empirical_score": value - prior,
        "event_ids": ["old157"],
    }


def parent():
    return {
        "candidates": {
            "N157-C01": {
                "name": "variance allocation",
                "log_priority": 9.0,
                "namespace_priorities": {
                    "cost": {"dimensionless_relative_cpu_saving": slot(-0.8, 0.1)},
                    "learning": {"nats_per_root": slot(7.0, 0.1)},
                },
            },
            "N157-C08": {
                "name": "cache",
                "log_priority": 8.0,
                "namespace_priorities": {
                    "cost": {"dimensionless_relative_cpu_saving": slot(0.4, 0.0)}
                },
            },
        },
        "evidence157": {"old157": {"historical": True}},
    }


def registry(ids=("N158-R03", "N158-R05", "N158-R06")):
    return {
        "schema": "origin158_stage_registry/v1",
        "candidates": {
            cid: {
                "stage": cid.split("-")[1],
                "lineage": ["N157-C01"],
                "initial_log_priority": 2.25,
                "log_priority": 2.25,
                "proposal_weight": 1 / len(ids),
                "name": cid,
                "global_prior_scope": "lineage only",
            }
            for cid in ids
        },
    }


def mutations():
    return {
        "entries": [
            {
                "context_id": "old-context",
                "candidate_id": "failed_old",
                "status": "failed_cost",
                "mutation": {"kind": "variance_allocation"},
                "historical_failure_status_upgraded": False,
            }
        ],
        "source_payloads": {"old_prior": -0.2},
        "sources": {"authority": "synthetic"},
    }


def materialize(reg, events, stage="C08"):
    return h.materialize(
        reg,
        parent(),
        mutations(),
        {"schema": "origin158_canonical_analysis/v1", "events": events},
        stage,
        strict_prefix=False,
    )


class AdmissionControls(unittest.TestCase):
    def test_prospective_deployed_root_has_its_declared_direct_consumer(self):
        self.assertEqual(
            h.DIRECT_CONSUMERS.get("head158:cv_adaptive1_deployed_root"), "N158-R03"
        )

    def test_realistic_namespace_prior_does_not_use_global_or_wrong_unit(self):
        p = h.compatible_prior(
            registry()["candidates"]["N158-R03"],
            parent(),
            "cost",
            "dimensionless_relative_cpu_saving",
        )
        self.assertEqual(p["log_prior"], -0.2)
        self.assertNotEqual(p["log_prior"], 2.25)
        fallback = h.compatible_prior(
            registry()["candidates"]["N158-R03"],
            parent(),
            "root_proxy",
            "dimensionless_named512_reference_proxy_regret",
        )
        self.assertEqual(fallback["log_prior"], 0.0)
        self.assertIn("no_compatible", fallback["fallback"])

    def test_replay_and_producer_summary_rewrite_create_no_new_event(self):
        first, _, _ = materialize(registry(), [event()])
        changed = event()
        changed["source_summaries"] = [raw("rewritten_summary")]
        second, _, report = materialize(first, [changed])
        self.assertEqual(len(second["evidence158"]), 1)
        self.assertEqual(report["new_observed_event_ids"], [])
        self.assertEqual(report["newly_admitted_event_ids"], [])
        self.assertEqual(report["newly_admitted_support_components"], 0)
        a = first["candidates"]["N158-R03"]["namespace_priorities"]
        b = second["candidates"]["N158-R03"]["namespace_priorities"]
        self.assertEqual(a, b)

    def test_changed_value_requires_explicit_correction(self):
        first, _, _ = materialize(registry(), [event()])
        with self.assertRaises(h.ContractError):
            materialize(first, [event(gain=-0.7)])
        old_id = next(iter(first["evidence158"]))
        corrected = event(gain=-0.7)
        corrected.update(
            correction_of=old_id, revision_reason="declared sign correction"
        )
        second, _, report = materialize(first, [corrected])
        self.assertEqual(report["superseded_events"], 1)
        self.assertEqual(report["active_admitted_events"], 1)
        self.assertEqual(report["newly_admitted_support_components"], 0)
        score = second["candidates"]["N158-R03"]["namespace_priorities"]["cost"][
            "dimensionless_relative_cpu_saving"
        ]["empirical_score"]
        self.assertEqual(score, -0.25)

    def test_display_key_rename_is_not_a_new_scientific_event(self):
        first, _, _ = materialize(registry(), [event()])
        renamed = event()
        renamed["key"] = "new_producer_display_name"
        second, _, report = materialize(first, [renamed])
        self.assertEqual(len(second["evidence158"]), 1)
        self.assertEqual(report["new_observed_event_ids"], [])

    def test_changed_raw_source_under_same_logical_key_requires_correction(self):
        first, _, _ = materialize(registry(), [event()])
        changed = event()
        changed["raw_components"].append(raw("replaced_raw_run"))
        with self.assertRaises(h.ContractError):
            materialize(first, [changed])

    def test_same_content_new_path_preserves_alias_use_without_new_event(self):
        first, _, _ = materialize(registry(), [event()])
        alias = event()
        alias["raw_components"][0]["path"] = "/synthetic/alternate/F"
        second, _, report = materialize(first, [alias])
        self.assertEqual(report["new_observed_event_ids"], [])
        self.assertEqual(report["newly_admitted_event_ids"], [])
        self.assertEqual(len(second["evidence158"]), 1)
        atom_id = "raw158:" + raw("F")["sha256"]
        self.assertEqual(
            {use["path"] for use in second["components158"][atom_id]["uses"]},
            {"/synthetic/F", "/synthetic/alternate/F"},
        )

    def test_same_content_changed_semantic_binding_requires_correction(self):
        first, _, _ = materialize(registry(), [event()])
        changed = event()
        changed["raw_components"][0]["role"] = "new_scientific_role"
        with self.assertRaises(h.ContractError):
            materialize(first, [changed])
        changed.update(
            correction_of=next(iter(first["evidence158"])),
            revision_reason="explicit semantic role correction",
        )
        second, _, report = materialize(first, [changed])
        self.assertEqual(report["superseded_events"], 1)
        self.assertEqual(report["active_admitted_events"], 1)
        self.assertIn(
            "new_scientific_role",
            {
                use["role"]
                for component in second["components158"].values()
                for use in component["uses"]
            },
        )

    def test_deferred_candidate_claims_no_components_until_admitted(self):
        e = event(
            candidate="N158-R06",
            consumer="engine158:J_vs_F_learning",
            namespace="learning",
            unit="dimensionless_relative_test_loss_reduction",
            context="fullnetwork48_test",
        )
        first, _, report = materialize(registry(("N158-R03",)), [e])
        self.assertEqual(report["deferred_events"], 1)
        self.assertEqual(report["admitted_support_components"], 0)
        first["candidates"]["N158-R06"] = registry()["candidates"]["N158-R06"]
        second, _, report2 = materialize(first, [e], stage="C09")
        self.assertEqual(report2["deferred_events"], 0)
        self.assertEqual(len(report2["newly_admitted_event_ids"]), 1)
        admitted = next(iter(second["evidence158"].values()))
        self.assertTrue(admitted["was_deferred"])
        self.assertEqual(admitted["first_observed_stage"], "C08")
        self.assertEqual(admitted["admission_stage"], "C09")
        _, _, replay = materialize(second, [e], stage="C09")
        self.assertEqual(replay["newly_admitted_event_ids"], [])

    def test_shared_baseline_components_are_visible_not_counted_twice(self):
        a = event("A")
        b = event("B", candidate="N158-R05", consumer="head158:cv_damped1")
        result, _, report = materialize(registry(), [a, b])
        self.assertEqual(report["raw_content_components"], 3)
        shared = [z for z in result["components158"].values() if z["shared_component"]]
        self.assertEqual(len(shared), 1)
        self.assertEqual(len(shared[0]["event_ids"]), 2)
        self.assertIsNone(shared[0]["independent_replication_count"])

    def test_resource_contexts_do_not_pool(self):
        a = event("fixed", gain=0.2)
        b = event("budget", context="head_cpu_limited", gain=-0.2)
        result, _, _ = materialize(registry(), [a, b])
        record = result["candidates"]["N158-R03"]["namespace_priorities"]["cost"][
            "dimensionless_relative_cpu_saving"
        ]
        self.assertEqual(record["empirical_score"], 0.2)
        self.assertEqual(
            record["contexts"]["head_cpu_limited"]["empirical_score"], -0.2
        )
        self.assertEqual(result["candidates"]["N158-R03"]["log_priority"], 2.25)

    def test_context_label_cannot_pool_distinct_resource_or_workload_contracts(self):
        for contract in ("resource_contract", "workload_contract"):
            with self.subTest(contract=contract):
                a = event("fixed96", gain=0.2)
                b = event(
                    "fixed48",
                    candidate="N158-R05",
                    consumer="head158:cv_damped1",
                    gain=-0.2,
                )
                a[contract]["updates"] = 96
                b[contract]["updates"] = 48
                with self.assertRaises(h.ContractError):
                    materialize(registry(), [a, b])

    def test_uncertain_strength_and_byte_alias_get_zero_score(self):
        e = event(
            candidate="N158-R06",
            consumer="engine158:J_vs_F_transfer",
            namespace="strength",
            unit="signed_terminal_utility",
            context="native_transfer",
            gain=0.2,
            lower=-0.2,
            upper=0.6,
        )
        first, _, _ = materialize(registry(), [e])
        z = next(iter(first["evidence158"].values()))
        self.assertEqual(z["score"], 0.0)
        self.assertEqual(z["score_reason"], "completion_interval_contains_zero")
        e["key"] = "alias"
        e["panel"].update(gain=1.0, lower=1.0, upper=1.0)
        e["eligibility"] = {"nonnull_outcomes": 0}
        result, _, _ = materialize(registry(), [e])
        self.assertEqual(next(iter(result["evidence158"].values()))["score"], 0.0)

    def test_invariant_cannot_gain_performance_credit(self):
        e = event(candidate="N158-C01")
        e["evidence_status"] = "implementation_verified"
        with self.assertRaises(h.ContractError):
            materialize(registry(), [e])
        e.update(candidate_id=None, diagnostic=True, semantic_consumer="grid_invariant")
        result, _, report = materialize(registry(), [e])
        self.assertEqual(report["diagnostic_events"], 1)
        self.assertEqual(report["admitted_support_components"], 0)

    def test_ordering_and_history_preservation(self):
        a, b = event("A"), event("B")
        b["estimand"] = "distinct_predeclared_secondary_estimand"
        r1, m1, _ = materialize(registry(), [a, b])
        reversed_registry = registry()
        reversed_registry["candidates"] = dict(
            reversed(list(reversed_registry["candidates"].items()))
        )
        b["raw_components"].reverse()
        r2, m2, _ = materialize(reversed_registry, [b, a])
        self.assertEqual(h.canonical(r1), h.canonical(r2))
        self.assertEqual(h.canonical(m1), h.canonical(m2))
        old = next(z for z in m1["entries"] if z["candidate_id"] == "failed_old")
        self.assertEqual(old["inherited_context"]["status"], "failed_cost")
        self.assertFalse(old["historical_failure_status_upgraded"])
        self.assertEqual(m1["historical_individual_mutations_executed"], 0)

    def test_distribution_floor_and_derived_kl_are_checked(self):
        result, _, _ = materialize(registry(), [event(gain=500.0)])
        for transition in result["scheduling_drift158"].values():
            self.assertLessEqual(
                transition["kl_current_to_prior"],
                transition["derived_bound_nats"] + 2e-13,
            )
        record = result["namespace_weights158"]["cost"][
            "dimensionless_relative_cpu_saving"
        ]
        for context in record["contexts"].values():
            weights = [z["proposal_weight"] for z in context["candidates"].values()]
            self.assertAlmostEqual(sum(weights), 1.0)
            self.assertGreaterEqual(min(weights), 0.2 / 3)

    def test_end_to_end_replay_preserves_original_cost_and_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            d, run, p157 = root / "docs", root / "run", root / "parent"
            p157.mkdir()
            old = parent()
            for i in range(18):
                old["candidates"][f"fixture157-{i}"] = copy.deepcopy(
                    old["candidates"]["N157-C01"]
                )
            h.write(p157 / "MATHHARNESS157.json", old)
            old_mut = mutations()
            old_mut["entries"] = [
                {**old_mut["entries"][0], "context_id": f"fixture{i}"}
                for i in range(1091)
            ]
            h.write(p157 / "MUTATIONS157.json", old_mut)
            current = registry(tuple("N158-" + s for s in h.ORDER[:18]))
            h.write(d / "MATHHARNESS158.json", current)
            raw_path = root / "raw.json"
            raw_path.write_text('{"synthetic_control":true}\n')
            e = event()
            e["raw_components"] = [
                {
                    **h.file_record(raw_path),
                    "role": "synthetic_outcome",
                    "component_id": "synthetic_fixture",
                }
            ]
            analysis = {
                "schema": "origin158_canonical_analysis/v1",
                "events": [e],
                "source_records": [h.file_record(raw_path)],
            }
            api = SimpleNamespace(D=d, RUN=run, P157=p157)
            with (
                patch.object(
                    h, "PARENT_HARNESS_SHA", h.sha(p157 / "MATHHARNESS157.json")
                ),
                patch.object(
                    h, "PARENT_MUTATIONS_SHA", h.sha(p157 / "MUTATIONS157.json")
                ),
            ):
                first = h.run(api, "C08", analysis)
                before = {p.name: p.read_bytes() for p in d.glob("*.json")}
                receipt = h.read(first["receipt"]["path"])
                second = h.run(api, "C08", analysis)
                after = {p.name: p.read_bytes() for p in d.glob("*.json")}
                self.assertEqual(before, after)
                self.assertEqual(second["status"], "exact_replay")
                self.assertEqual(second["new_empirical_credit"], 0)
                self.assertEqual(
                    second["first_materialization_cost"], receipt["creation_cost"]
                )
                self.assertEqual(
                    h.sha(first["receipt"]["path"]), first["receipt"]["sha256"]
                )
                for name, payload in before.items():
                    with self.subTest(canonical_copy=name):
                        (d / name).write_bytes(payload + b" ")
                        try:
                            with self.assertRaises(h.ContractError):
                                h.run(api, "C08", analysis)
                        finally:
                            (d / name).write_bytes(payload)
                raw_path.write_text('{"synthetic_control":"tampered"}\n')
                with self.assertRaises(h.ContractError):
                    h.run(api, "C08", analysis)


if __name__ == "__main__":
    unittest.main(verbosity=2)
