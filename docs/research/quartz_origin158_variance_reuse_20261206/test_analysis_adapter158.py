"""Adapter controls use labelled synthetic finite panels, never campaign evidence."""

import copy
import hashlib
import unittest
from unittest.mock import patch

import analysis_adapter158 as a
import harness158 as h


LANES = [(f"go{i}", "go") for i in range(18)] + [
    (f"lane{i}", f"family{i}") for i in range(5)
]
SEEDS = sorted(a.EXPECTED_SEEDS)


def ref(label):
    return {
        "path": "/synthetic/" + label,
        "sha256": hashlib.sha256(label.encode()).hexdigest(),
        "bytes": 1,
    }


def known_macro(value):
    lane_means = {lane: (0.0 if family == "go" else value) for lane, family in LANES}
    return {
        "value": value * 5 / 6,
        "family_means": {"go": 0.0, **{f"family{i}": value for i in range(5)}},
        "lane_means": lane_means,
    }


def head_fixture():
    comparisons = []
    for mode in ("fixed", "cpu"):
        for arm in sorted(a.HEAD_ARMS):
            rows = []
            for lane, family in LANES:
                for seed in SEEDS:
                    for window in range(3):
                        effect = 0.0 if family == "go" else 0.12
                        baseline_cpu = 0.1 if mode == "fixed" else 0.12
                        candidate_cpu = baseline_cpu * (1 - effect)
                        rows.append(
                            {
                                "lane": lane,
                                "family": family,
                                "seed": seed,
                                "window": window,
                                "input_key": f"{lane}/{seed}",
                                "candidate_cpu_seconds": candidate_cpu,
                                "baseline_cpu_seconds": baseline_cpu,
                                "cpu_ratio": 1 - effect,
                                "cpu_saving": effect,
                                "candidate_test_ce": 2 - effect,
                                "baseline_test_ce": 2.0,
                                "test_ce_gain": effect,
                                "relative_test_ce_gain": effect / 2,
                                "candidate_updates": 96,
                                "baseline_updates": 96,
                                "candidate_receipt": ref(
                                    f"{mode}/{lane}/{seed}/{window}/{arm}"
                                ),
                                "baseline_receipt": ref(
                                    f"{mode}/{lane}/{seed}/{window}/uniform4"
                                ),
                                "candidate_weights": ref(
                                    f"{mode}/{lane}/{seed}/{arm}/weights"
                                ),
                                "baseline_weights": ref(
                                    f"{mode}/{lane}/{seed}/uniform4/weights"
                                ),
                                "actual_cpu_minus_requested": candidate_cpu - 0.1
                                if mode == "cpu"
                                else None,
                            }
                        )
            comparisons.append(
                {
                    "mode": mode,
                    "candidate": arm,
                    "baseline": "uniform4",
                    "paired_rows": rows,
                    "cpu_saving": known_macro(0.12),
                    "test_ce_gain": known_macro(0.12),
                    "cpu_ratio": {"diagnostic": True},
                    "relative_test_ce_gain": {"diagnostic": True},
                }
            )
    return {
        "schema": "origin158_native_head_analysis/v1",
        "comparisons": comparisons,
        "input_manifest": ref("head_inputs"),
        "budgets": ref("head_budgets"),
        "plan": ref("head_plan"),
        "fixed_timing": ref("head_fixed_timing"),
    }


def head_source_fixture(data):
    """Independent fixed-budget authority and the source invocation structure."""
    contract = {
        "fixed_updates": 96,
        "cpu_update_cap": 4096,
        "cpu_budget_rule": "max(0.02,median(three uniform4 fixed-update whole-child CPU observations for the same input))",
        "clock_stop_rule": "pre-draw process CPU clock; finishing atomic operation and serialization overshoot retained",
    }
    inputs = [
        {
            "key": f"{lane}/{seed}",
            "lane": lane,
            "family": family,
            "seed": seed,
            "binary_input": ref(f"input/{lane}/{seed}"),
        }
        for lane, family in LANES
        for seed in SEEDS
    ]
    payloads = {
        data["plan"]["path"]: {"contract": ref("head_contract"), "study": contract},
        ref("head_contract")["path"]: contract,
        data["input_manifest"]["path"]: {"inputs": inputs},
        data["budgets"]["path"]: {
            "schema": "origin158_cpu_calibration/v1",
            "fixed_timing": data["fixed_timing"],
            "observations": {row["key"]: [0.1] * 3 for row in inputs},
            "budgets": {row["key"]: 0.1 for row in inputs},
        },
    }
    for comparison in data["comparisons"]:
        mode = comparison["mode"]
        for row in comparison["paired_rows"]:
            for label, arm in (
                ("candidate", comparison["candidate"]),
                ("baseline", "uniform4"),
            ):
                payloads[row[label + "_receipt"]["path"]] = {
                    "schema": "origin158_head_invocation/v1",
                    "status": "completed",
                    "plan_sha256": data["plan"]["sha256"],
                    "input_sha256": ref("input/" + row["input_key"])["sha256"],
                    "cell": {
                        "mode": mode,
                        "window": row["window"],
                        "input_key": row["input_key"],
                        "arm": arm,
                        "updates": 96 if mode == "fixed" else 4096,
                        "budget": 0.0 if mode == "fixed" else 0.1,
                    },
                    "whole_child_cpu_seconds": row[label + "_cpu_seconds"],
                    "native": {
                        "updates": row[label + "_updates"],
                        "requested_cpu_seconds": 0.0 if mode == "fixed" else 0.1,
                        "stop_reason": "fixed_count"
                        if mode == "fixed"
                        else "cpu_budget",
                    },
                    "actual_cpu_minus_requested": None
                    if mode == "fixed"
                    else row[label + "_cpu_seconds"] - 0.1,
                    "weights": row[label + "_weights"],
                }
    return payloads


def head_call(data, payloads=None):
    with patch.object(
        a, "read", side_effect=(payloads or head_source_fixture(data)).__getitem__
    ):
        return a.head_events(data, ref("head_summary"))


def fit_fixture():
    records, pairs = [], []
    for lane, family in LANES:
        for seed in SEEDS:
            for label, loss in (("F", 1.0), ("M", 1.1), ("J", 0.9)):
                records.append(
                    {
                        "lane": lane,
                        "family": family,
                        "seed": seed,
                        "label": label,
                        "model_sha256": ref(f"{lane}/{seed}/{label}/model")["sha256"],
                        "initial_model_sha256": ref(f"{lane}/{seed}/initial")["sha256"],
                        "fit_receipt": ref(f"{lane}/{seed}/{label}/fit"),
                        "heldout_reference": {"test": {"loss": loss}},
                        "fit_only_cpu_ns": 100,
                    }
                )
            block = {r["label"]: r for r in records[-3:]}
            for label in ("M", "J"):
                pairs.append(
                    {
                        "lane": lane,
                        "family": family,
                        "seed": seed,
                        "comparison": label + "/F",
                        "baseline_component": block["F"]["fit_receipt"],
                        "candidate_component": block[label]["fit_receipt"],
                        "baseline_model_sha256": block["F"]["model_sha256"],
                        "candidate_model_sha256": block[label]["model_sha256"],
                        "baseline_test_loss": 1.0,
                        "candidate_test_loss": block[label]["heldout_reference"][
                            "test"
                        ]["loss"],
                        "relative_test_loss_reduction": 1.0
                        - block[label]["heldout_reference"]["test"]["loss"],
                        "nullalias": False,
                    }
                )
    return {
        "schema": "origin158_fit_summary/v1",
        "completed": 207,
        "records": records,
        "comparisons": pairs,
        "plan_sha256": ref("plan")["sha256"],
    }


def native_fixture(alias_go=False):
    rows = []
    for contrast in ("search", "transfer"):
        for lane, family in LANES:
            for seed in SEEDS:
                for opening in (0, 1):
                    for player in (-1, 1):
                        alias = contrast == "transfer" and alias_go and family == "go"
                        same = contrast == "search" or alias
                        f = ref(f"{lane}/{seed}/F/model")
                        j = f if same else ref(f"{lane}/{seed}/J/model")
                        models = {str(player): j, str(-player): f}
                        name = f"{contrast}/{lane}/{seed}/{opening}/{player}"
                        rows.append(
                            {
                                "id": name,
                                "lane": lane,
                                "family": family,
                                "seed": seed,
                                "opening_index": opening,
                                "candidate_player": player,
                                "contrast": contrast,
                                "candidate_outcome": 1,
                                "status": "terminal",
                                "stop_reason": "terminal",
                                "nullalias": alias,
                                "strength_credit_eligible": not alias,
                                "model_identities": models,
                                "artifact": ref(name),
                            }
                        )
    return {
        "schema": "origin158_native_game_summary/v1",
        "completed": 552,
        "records": rows,
        "plan_sha256": ref("plan")["sha256"],
    }


def root_fixture():
    records, references = [], []
    for lane, family in LANES:
        for root in range(8):
            references.append(
                {
                    "lane": lane,
                    "root_id": f"root{root}",
                    "artifact": ref(lane + "/rootlog"),
                }
            )
        for seed in SEEDS:
            for consumer in ("F_model/fresh", "F_model/memory", "J_model/fresh"):
                alias = family == "go" and consumer == "J_model/fresh"
                model_label = "F" if consumer != "J_model/fresh" or alias else "J"
                model = ref(f"{lane}/{seed}/{model_label}/model")
                for root in range(8):
                    regret = (
                        0.5 if consumer == "F_model/fresh" else (0.2 if alias else 0.4)
                    )
                    records.append(
                        {
                            "lane": lane,
                            "family": family,
                            "seed": seed,
                            "root_id": f"root{root}",
                            "consumer": consumer,
                            "model": model,
                            "fit_receipt": ref(f"{lane}/{seed}/{model_label}/fit"),
                            "primary_horizon": 3,
                            "paid_horizons": 3,
                            "primary_proxy_regret": regret,
                            "answers": [
                                {"horizon": i, "proxy_regret": regret}
                                for i in (1, 2, 3)
                            ],
                            "artifact": ref(lane + "/rootlog"),
                        }
                    )
    return {
        "schema": "origin158_root_summary/v1",
        "completed_reference_roots": 184,
        "completed_consumer_records": 1656,
        "primary_horizon": 3,
        "all3_horizons_paid": True,
        "records": records,
        "references": references,
        "plan_sha256": ref("plan")["sha256"],
    }


class AdapterControls(unittest.TestCase):
    def test_six_family_macro_does_not_overweight_go(self):
        rows = [
            {
                "lane": lane,
                "family": family,
                "seed": seed,
                "value": 0.0 if family == "go" else 1.0,
            }
            for lane, family in LANES
            for seed in SEEDS
        ]
        result = a.family_macro(rows, lambda r: r["value"])
        self.assertAlmostEqual(result["gain"], 5 / 6)
        self.assertNotAlmostEqual(result["gain"], 5 / 23)

    def test_head_adapter_uses_actual_schema_and_direct_consumers(self):
        events, diagnostics = head_call(head_fixture())
        self.assertEqual(len(events), 29)
        primary = [e for e in events if not e["diagnostic"]]
        self.assertEqual(len(primary), 8)
        self.assertEqual({e["candidate_id"] for e in primary}, {"N158-R03", "N158-R05"})
        self.assertTrue(all(abs(e["panel"]["gain"] - 0.1) < 1e-12 for e in primary))
        stop = [e for e in events if e["candidate_id"] == "N158-R07"]
        self.assertEqual(len(stop), 1)
        self.assertTrue(stop[0]["diagnostic"])
        self.assertEqual(len(diagnostics), 14)

    def test_head_duplicate_seed_window_and_wrong_ratio_are_rejected(self):
        data = head_fixture()
        data["comparisons"][0]["paired_rows"][1] = copy.deepcopy(
            data["comparisons"][0]["paired_rows"][0]
        )
        with self.assertRaises(h.ContractError):
            head_call(data)
        data = head_fixture()
        data["comparisons"][0]["paired_rows"][0]["cpu_ratio"] = 9.0
        with self.assertRaises(h.ContractError):
            head_call(data)

    def test_head_budget_is_bound_to_fixed_calibration_and_actual_invocation(self):
        for target in ("calibration", "invocation", "paired_summary"):
            with self.subTest(target=target):
                data = head_fixture()
                payloads = head_source_fixture(data)
                row = next(x for x in data["comparisons"] if x["mode"] == "cpu")[
                    "paired_rows"
                ][0]
                if target == "calibration":
                    payloads[data["budgets"]["path"]]["budgets"][row["input_key"]] = (
                        0.09
                    )
                elif target == "invocation":
                    payloads[row["candidate_receipt"]["path"]]["cell"]["budget"] = 0.09
                else:
                    row["actual_cpu_minus_requested"] = (
                        row["candidate_cpu_seconds"] - 0.09
                    )
                with self.assertRaises(h.ContractError):
                    head_call(data, payloads)

    def test_fit_shared_F_and_only_J_consumer(self):
        events, diagnostics = a.fit_events(fit_fixture(), ref("fits"))
        self.assertEqual(len(events), 2)
        j = next(e for e in events if e["candidate_id"] == "N158-R06")
        m = next(e for e in events if e["candidate_id"] is None)
        self.assertAlmostEqual(j["panel"]["gain"], 0.1)
        self.assertAlmostEqual(m["panel"]["gain"], -0.1)
        self.assertTrue(m["diagnostic"])
        j_f = {
            x["sha256"] for x in j["raw_components"] if x["role"] == "F_fullnetwork_fit"
        }
        m_f = {
            x["sha256"] for x in m["raw_components"] if x["role"] == "F_fullnetwork_fit"
        }
        self.assertEqual(j_f, m_f)
        self.assertEqual(len(j_f), 69)
        self.assertEqual(diagnostics["fit_costs"]["fit_only_cpu_ns"], 20700)

    def test_fit_changed_initialization_is_not_a_paired_experiment(self):
        data = fit_fixture()
        next(r for r in data["records"] if r["label"] == "J")[
            "initial_model_sha256"
        ] = "0" * 64
        with self.assertRaises(h.ContractError):
            a.fit_events(data, ref("fits"))

    def test_native_search_same_model_eligible_transfer_alias_excluded(self):
        events, diagnostics = a.native_events(
            native_fixture(alias_go=True), ref("games")
        )
        search = next(e for e in events if e["context"] == "native_search_diagnostic")
        transfer = next(e for e in events if e["context"] == "native_transfer")
        self.assertEqual(diagnostics["search"]["nonnull_attempts"], 276)
        self.assertEqual(diagnostics["transfer"]["nullalias_attempts"], 216)
        self.assertFalse(transfer["eligibility"]["all_required_families"])
        normalized, _ = h.validate_event(transfer)
        score, reason = h.event_score(normalized)
        self.assertEqual(score, 0.0)
        self.assertEqual(reason, "incomplete_declared_family_coverage")
        self.assertTrue(search["diagnostic"])

    def test_native_unknown_is_an_interval_and_cycle_void_gets_zero_credit(self):
        data = native_fixture()
        row = next(r for r in data["records"] if r["contrast"] == "transfer")
        row.update(
            status="cycle_void",
            stop_reason="Japanese_cycle_void",
            candidate_outcome=None,
        )
        events, diagnostics = a.native_events(data, ref("games"))
        transfer = next(e for e in events if e["context"] == "native_transfer")
        self.assertLess(transfer["panel"]["lower"], transfer["panel"]["upper"])
        self.assertFalse(transfer["panel"]["confidence_interval"])
        self.assertEqual(diagnostics["transfer"]["typed_cycle_voids"], 1)
        normalized, _ = h.validate_event(transfer)
        self.assertEqual(h.event_score(normalized)[0], 0.0)

    def test_root_alias_clock_differences_do_not_become_student_credit(self):
        events, diagnostics = a.root_events(root_fixture(), ref("roots"))
        j = next(e for e in events if e["candidate_id"] == "N158-R06")
        self.assertEqual(diagnostics["J_model/fresh"]["nullalias_roots"], 18 * 3 * 8)
        self.assertEqual(j["panel"]["family_count"], 5)
        self.assertAlmostEqual(j["panel"]["gain"], 0.1)
        normalized, _ = h.validate_event(j)
        self.assertEqual(h.event_score(normalized)[0], 0.0)

    def test_root_evaluator_byte_link_to_actual_fit_is_checked(self):
        fits = fit_fixture()
        row = {
            "lane": LANES[0][0],
            "seed": SEEDS[0],
            "consumer": "J_model/fresh",
            "model": {"sha256": "0" * 64},
            "fit_receipt": ref("wrong"),
        }
        with self.assertRaises(h.ContractError):
            a.check_model_links(
                fits, {"records": [row]}, {"records": []}, {"receipts": []}
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
