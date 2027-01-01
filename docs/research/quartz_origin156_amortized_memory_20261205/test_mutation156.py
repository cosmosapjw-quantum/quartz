"""Small synthetic falsification tests; no scientific experiments or credit."""

import copy, hashlib, importlib.util, json, math, tempfile, unittest
from pathlib import Path
import mutation156 as M


def write(path, value):
    path.write_bytes(M.canonical(value))
    return M.read_input(path)[1]


def fixture(root):
    root = Path(root)
    key = M.digest(M.canonical(7.0))
    library = {"source_payloads": {key: 7.0}}
    lib = write(root / "library.json", library)
    record = {
        "candidate_id": "old-candidate",
        "name": "old failed numerical recipe",
        "status": "failed",
        "failure_guard": {"reason": "no speed benefit", "unknown": [None, False]},
        "source_payload_ref": key,
    }
    wrapper = {"context_id": "old:0", "record": record, "source_sha256": "a" * 64}
    registry = {
        "record_count": 1,
        "records": [wrapper],
        "all_whole_candidates_rerun": False,
    }
    rid = write(root / "registry.json", registry)
    old = {
        "context_id": "old:0",
        "candidate_id": "old-candidate",
        "component_mutation": {
            "route": "learning",
            "operation": "retain useful component",
        },
        "original_status_failure_and_prior_fields": {
            "status": record["status"],
            "failure_guard": record["failure_guard"],
        },
        "source": {
            "registry": rid,
            "json_pointer": "/records/0",
            "wrapper_canonical_sha256": M.digest(M.canonical(wrapper)),
            "record_canonical_sha256": M.digest(M.canonical(record)),
        },
        "payload_resolution": {
            "library": lib,
            "status": "retained_numeric_literals_only_no_algorithm_payload",
            "references": [
                {"payload_sha256": key, "reference_pointer": "/source_payload_ref"}
            ],
            "resolved": [M.payload_identity(key, 7.0)],
        },
        "whole_candidate_rerun": False,
    }
    parent = {
        "all_historical_algorithms_rerun": False,
        "catalog": {
            "contexts": 1,
            "entries": [old],
            "all_whole_candidates_rerun": False,
            "registry": rid,
            "payload_library": lib,
            "payload_library_objects": 1,
        },
    }
    parent_id = write(root / "parent_mutation.json", parent)
    final = {
        "id": "N155-C07",
        "status": "failed",
        "failure_boundary": "keep every original failure",
        "proposal_weight": 0.1,
    }
    ph = {"candidates": {"N155-C07": final}}
    phid = write(root / "parent_harness.json", ph)
    recovered = {
        "context_id": "old:0",
        "candidate_id": "old-candidate",
        "component_mutation": old["component_mutation"],
        "original_status_failure_and_prior_fields": old[
            "original_status_failure_and_prior_fields"
        ],
        "payload_resolution_status": old["payload_resolution"]["status"],
        "source_sha256": parent_id["sha256"],
        "parent_pointer": "/catalog/entries/0",
        "whole_candidate_rerun": False,
        "new_performance_credit": False,
    }
    recovered_final = {
        "context_id": "final155::N155-C07",
        "candidate_id": "N155-C07",
        "component_mutation": {"operation": "preserve"},
        "original_record": final,
        "source_sha256": phid["sha256"],
        "parent_pointer": "/candidates/N155-C07",
        "whole_candidate_rerun": False,
        "new_performance_credit": False,
    }
    recovery = {
        "schema": "origin156_context_component_recovery/v1",
        "history_preserved": True,
        "empirical_credit": False,
        "contexts": 2,
        "entries": [recovered, recovered_final],
        "parent_mutation_sha256": parent_id["sha256"],
        "parent_harness_sha256": phid["sha256"],
        "retained_payload_objects": 1,
    }
    write(root / "recovery.json", recovery)
    harness = {
        "parent": phid,
        "candidates": {
            "N156-R01": {
                "stage": "R01",
                "status": "derived",
                "definition": "immutable binding",
                "log_priority": 0.1,
            }
        },
    }
    write(root / "harness.json", harness)
    return {
        "recovery_path": root / "recovery.json",
        "parent_mutation_path": root / "parent_mutation.json",
        "harness_path": root / "harness.json",
        "expected_historic": 1,
        "expected_parent": 1,
        "expected_current": ("N156-R01", "N156-C10"),
    }


def gate(label):
    dim, h = (12, 8) if label == "G" else (14, 7)
    w = [[0.0] * dim for _ in range(h)]
    w[0][-1] = 1.0
    return {
        "schema": "quartz_gate155_tanh12x8_v1"
        if label == "G"
        else "quartz_gate156_paircorr14x7_v1",
        "input_dimension": dim,
        "hidden_dimension": h,
        "w1": w,
        "b1": [0.0] * h,
        "w2": [1.0] + [0.0] * (h - 1),
        "b2": -0.1,
        "trainable_parameters": 113,
        "routing_threshold_ms": 0,
        "trace_pairs": [[4, 5], [7, 9]],
        "trace_decays": [0.5, 0.9],
        "trace_input_lag": 1,
    }


def cost_fixture(root, kind="main", lanes=("gomoku7",), parity=True):
    """Complete comparison groups with small synthetic raw lifetimes, never a campaign."""
    raw = {}
    cells = {}
    pairs = []
    labels = (
        ("F", "M", "G", "T", "B")
        if kind == "main"
        else ("legacy155", "gate", "model", "model_gate")
    )
    comparisons = M.MAIN_COMPARISONS if kind == "main" else M.BINDING_COMPARISONS
    for lane in lanes:
        bank = {}
        for index, label in enumerate(labels):
            sid = lane + "-" + label
            bank[label] = sid
            arm = label if kind == "main" else "G"
            spec = {
                "id": sid,
                "lane": lane,
                "window": 0,
                "context": "trained_epoch" if kind == "main" else "repeat_root",
                "queries": 1,
                "cap": 16,
                "resource": "fixed_logical",
                "kind": kind,
                "arm": arm,
            }
            if kind == "binding":
                spec["binding_scope"] = label
            cpu = (
                100 + 20 * index
                if kind == "main"
                else {"legacy155": 100, "gate": 90, "model": 85, "model_gate": 80}[
                    label
                ]
            )
            physical = 10 if label in ("F", "legacy155") else 5
            ctl = {
                "memory_admit": arm != "F",
                "revival_due": False,
                "trace_before": [0.0, 0.0],
                "feature_vector_before_blinding": [0.0] * 14,
                "feature_vector_used": [0.0] * 14,
                "trace_event_index": 0,
            }
            q = {
                "evaluator_calls": physical,
                "iterations": 16,
                "stop_reason": "logical_safety_cap",
                "memory": {
                    k: 0
                    for k in (
                        "stale_evaluator_hits",
                        "historical_visits_imported",
                        "initial_live_visits",
                        "initial_live_w",
                        "initial_live_m2",
                    )
                },
                "controller155" if label == "legacy155" else "controller156": ctl,
            }
            cell = {
                "schema": "origin156_cost/v1",
                "cell": spec,
                "plan_sha256": "p" * 64,
                "binary_sha256": "b" * 64,
                "status": "completed",
                "failure": None,
                "native_process": {"exit_code": 0, "cpu_ns": cpu - 10},
                "client_cpu_ns": 10,
                "allin_cpu_ns": cpu,
                "physical_calls": physical,
                "logical_iterations": 16,
                "queries": [q],
                "binding_events": [],
            }
            cells[sid] = cell
            raw[sid] = write(root / (sid + ".cost.json"), cell)
        for candidate, baseline in comparisons:
            a, b = bank[candidate], bank[baseline]
            spec = cells[a]["cell"]
            comparison = candidate + "/" + baseline
            # The source analyzer's explicit ID convention, reproduced independently here.
            semantic = (
                f"{kind}|{lane}|{spec['context']}|n1|16|fixed_logical|{comparison}"
            )
            pid = "w0|" + semantic
            equal = parity.get(lane, True) if isinstance(parity, dict) else parity
            claims = {key: True for key in M.PARITY_FIELDS}
            claims["policy_equal"] = equal
            raw_sha = {"candidate": raw[a]["sha256"], "baseline": raw[b]["sha256"]}
            pairs.append(
                {
                    **{key: spec[key] for key in M.COST_COORDINATES},
                    "id": pid,
                    "measurement_id": pid,
                    "semantic_id": semantic,
                    "family": M.family(lane),
                    "candidate_id": a,
                    "base_id": b,
                    "comparison": comparison,
                    "candidate_raw": raw[a],
                    "baseline_raw": raw[b],
                    "raw_sha256": raw_sha,
                    "pair_sha256": M.digest(M.canonical(raw_sha)),
                    "cpu_ratio": cells[a]["allin_cpu_ns"] / cells[b]["allin_cpu_ns"],
                    "candidate_logical_iterations": 16,
                    "baseline_logical_iterations": 16,
                    "fixed_logical": True,
                    "fixed_logical_parity": equal,
                    "query_equality": claims,
                    "binding_scopes": {
                        "candidate": cells[a]["cell"].get("binding_scope"),
                        "baseline": cells[b]["cell"].get("binding_scope"),
                    },
                }
            )
    pair_paths = {
        name: root / (name + "_WINDOW0.json")
        for name in ("COST_PAIRS156", "BINDING_PAIRS156")
    }
    for name, path in pair_paths.items():
        write(path, pairs if (name == "COST_PAIRS156") == (kind == "main") else [])
    results = {
        "windows": 1,
        "raw_cost": raw,
        "plan_sha256": "p" * 64,
        "binary_sha256": "b" * 64,
        "cost_cells": len(cells),
        "paired_contrasts": len(pairs),
        "fixed_logical_equal_contrasts": sum(p["fixed_logical_parity"] for p in pairs),
        "fixed_logical_parity_violations": [
            p["id"] for p in pairs if not p["fixed_logical_parity"]
        ],
    }
    path = root / "RESULTS156_WINDOW0.json"
    rid = write(path, results)
    return {
        "results": results,
        "identity": rid,
        "path": path,
        "cells": cells,
        "pairs": pairs,
        "pair_paths": pair_paths,
        "population": len(cells),
    }


def diagnose_cost(fixture):
    return M.cost_diagnostics(
        fixture["results"],
        fixture["identity"],
        fixture["path"],
        expected_cells_per_window=fixture["population"],
    )


class MutationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_exact_status_payload_source_preservation(self):
        kw = fixture(self.root)
        result = M.build_catalog(**kw)
        original, _ = M.read_input(kw["recovery_path"])
        parent, _ = M.read_input(kw["parent_mutation_path"])
        self.assertEqual(
            result["recovered_entries"][0]["original_recovery_entry"],
            original["entries"][0],
        )
        self.assertEqual(
            result["recovered_entries"][0]["resolved_parent"][
                "original_parent_catalog_entry"
            ],
            parent["catalog"]["entries"][0],
        )
        self.assertEqual(
            result["recovered_entries"][1]["resolved_parent"]["original_record"][
                "status"
            ],
            "failed",
        )
        self.assertEqual(
            result["payload_kind_counts"], {"registry_numeric_literal_only": 1}
        )
        self.assertFalse(result["all_whole_candidates_rerun"])
        self.assertFalse(result["population_is_independent_trials"])

    def test_pending_stages_never_fabricated_and_final_requires_complete(self):
        kw = fixture(self.root)
        r = M.build_catalog(**kw)
        self.assertEqual(r["current_stage_candidates"], 1)
        self.assertEqual(r["missing_current_candidates"], ["N156-C10"])
        with self.assertRaisesRegex(ValueError, "all current"):
            M.build_catalog(**kw, final=True)
        h, _ = M.read_input(kw["harness_path"])
        h["candidates"]["N156-C10"] = {
            "status": "numerically_checked_reserve",
            "definition": "future recipe",
        }
        write(kw["harness_path"], h)
        r = M.build_catalog(**kw, final=True)
        self.assertTrue(r["final_context_coverage_complete"])
        self.assertEqual(
            r["current_entries"][0]["mutation_recipe"]["selected_component_consumers"],
            [],
        )

    def test_duplicate_context_rejected(self):
        kw = fixture(self.root)
        r, _ = M.read_input(kw["recovery_path"])
        r["entries"][1] = r["entries"][0]
        write(kw["recovery_path"], r)
        with self.assertRaisesRegex(ValueError, "duplicate recovered"):
            M.build_catalog(**kw)

    def test_failure_upgrade_rejected(self):
        kw = fixture(self.root)
        r, _ = M.read_input(kw["recovery_path"])
        r["entries"][0]["original_status_failure_and_prior_fields"]["status"] = (
            "success"
        )
        write(kw["recovery_path"], r)
        with self.assertRaisesRegex(ValueError, "status changed"):
            M.build_catalog(**kw)

    def test_source_change_rejected(self):
        kw = fixture(self.root)
        p = self.root / "library.json"
        obj, _ = M.read_input(p)
        obj["added"] = "unapproved"
        write(p, obj)
        with self.assertRaisesRegex(ValueError, "source bytes changed"):
            M.build_catalog(**kw)

    def test_payload_identity_does_not_treat_numeric_literal_as_algorithm(self):
        key = M.digest(M.canonical(1.0))
        row = M.payload_identity(key, 1.0)
        self.assertEqual(row["kind"], "registry_numeric_literal_only")
        self.assertFalse(row["complete_executable_original_algorithm_verified"])
        with self.assertRaisesRegex(ValueError, "payload identity"):
            M.payload_identity(key, 2.0)

    def test_actual_ast_segment_hash_convention_preserved(self):
        text = "return x + 1\n"
        row = M.payload_identity(
            M.digest(M.canonical(text)),
            {"source_segment": text, "source": "original.py"},
        )
        self.assertEqual(
            row["identity_convention"], "canonical_json_exact_AST_source_segment"
        )

    def test_projection_geometry_and_nonsmooth_boundary(self):
        r = M.geometry(1.0, 2.0, -1.0, 0.05)
        self.assertAlmostEqual(r["beta"], 1.05)
        self.assertAlmostEqual(r["base_selected_derivative"], -0.05)
        self.assertTrue(r["selected_hinge_descent"])
        self.assertTrue(r["true_hinge_derivative_requires_independent_envelopes"])
        self.assertFalse(M.geometry(0.0, 1.0, 0.0, 0.05)["available"])
        with self.assertRaisesRegex(ValueError, "Cauchy"):
            M.geometry(1.0, 1.0, 2.0, 0.05)

    def test_trace_blind_only_lagged_pair_inputs(self):
        x = [0.0] * 14
        y = x.copy()
        y[-1] = 1.0
        self.assertGreater(
            M.pair_sensitivity(gate("T"), x, y, "T")["abs_score_change_ms"], 0.0
        )
        self.assertEqual(
            M.pair_sensitivity(gate("B"), x, y, "B")["abs_score_change_ms"], 0.0
        )
        self.assertEqual(
            M.pair_sensitivity(gate("G"), x, y, "G")["abs_score_change_ms"], 0.0
        )

    def test_actual_gate_parameter_shape_required(self):
        a = gate("T")
        a["w1"][0].pop()
        with self.assertRaisesRegex(ValueError, "shape"):
            M.pair_sensitivity(a, [0.0] * 14, [0.0] * 14, "T")

    def test_rounding_boundary_route_flip_is_not_strict_stability(self):
        a = gate("T")
        a["w1"] = [[0.0] * 14 for _ in range(7)]
        a["w1"][0][:3] = [0.1, 0.2, -0.3]
        a["b2"] = 0.0
        x = [1.0] * 3 + [0.0] * 11
        y = [math.nextafter(1.0, math.inf)] * 3 + [0.0] * 11
        a["b2"] = -(M.gate_predict(a, x) + M.gate_predict(a, y)) / 2
        r = M.pair_sensitivity(a, x, y, "T")
        self.assertTrue(r["raw_route_flip"])
        self.assertTrue(r["nominal_real_margin_condition"])
        self.assertFalse(r["strict_stability_condition"])
        self.assertTrue(r["floating_boundary_unresolved"])
        self.assertFalse(r["directed_rounding_enclosure"])

    def test_complete_cpu_and_physical_benefit_remain_distinct(self):
        r = M.cost_tradeoff(110, 100, 5, 10)
        self.assertTrue(r["fewer_evaluations"])
        self.assertFalse(r["lower_complete_cpu"])
        self.assertEqual(
            r["classification"], "fewer_evaluations_without_complete_cpu_gain"
        )
        self.assertEqual(r["whole_cpu_saving_ns"], -10)

    def test_missing_family_macro_is_unknown_not_renormalized(self):
        r = M.macro([{"lane": "gomoku7", "value": 1.0}], "value")
        self.assertIsNone(r["macro"])
        self.assertIn("hex", r["missing_families"])
        lanes = ["tictactoe", "chess", "go9_cn", "gomoku7", "gravity_connect4", "hex5"]
        rows = [{"lane": lane, "value": i} for i, lane in enumerate(lanes)] + [
            {"lane": "go13_cn", "value": 2}
        ] * 50
        self.assertEqual(M.macro(rows, "value")["macro"], 2.5)

    def test_prospective_grid_uses_mechanisms_without_heldout_selection(self):
        cost = {
            "status": "observed_complete_session_diagnostics",
            "observed_positive_saving_lengths": [],
            "binding_horizon_eligibility": {"all_declared_lengths_eligible": True},
            "tradeoff_counts": {
                "fixed_logical|fewer_evaluations_without_complete_cpu_gain": 3
            },
            "group_statistics": {},
        }
        gate_info = {"statistics_by_gate": {"T": {"raw_route_flips": 2}}}
        head = {
            "counts": {"Q": {"accepted": 0, "selected_vs_true_descent_disagree": 1}},
            "reasons": {"Q": {"hinge_not_descent": 48}},
            "Q_over_P_train_cpu_log2": {"macro": 0.2},
        }
        before = M.prospective_parameters(cost, gate_info, head)
        head["heldout_reference"] = {"test": {"loss": -1e99, "proxy": -1e99}}
        after = M.prospective_parameters(cost, gate_info, head)
        self.assertEqual(before, after)
        self.assertTrue(
            all(
                not r["new_performance_credit"]
                and not r["heldout_used_to_select_parameters"]
                for r in before["rows"]
            )
        )
        self.assertEqual(
            before["rows"][0]["followup_triage"], "prioritize_mechanism_test"
        )
        probes = M.expand_executable_probes(before, ["gomoku7"])
        self.assertEqual(len(probes["rows"]), 140)
        self.assertTrue(all(not r["executed"] for r in probes["rows"]))
        self.assertEqual(
            {r["proposal_id"] for r in probes["rows"]},
            {"M156-P01", "M156-P02", "M156-P03"},
        )

    def test_prepare_artifacts_have_no_fabricated_empirical_outcomes(self):
        kw = fixture(self.root)
        r = M.build_report(
            kw["recovery_path"],
            kw["parent_mutation_path"],
            kw["harness_path"],
            "prepare",
            expected_historic=1,
            expected_parent=1,
            expected_current=kw["expected_current"],
        )
        self.assertEqual(
            r["cost_mechanisms"]["status"], "pending_actual_complete_cost_results"
        )
        self.assertEqual(r["future_probe_arguments"]["rows"], [])
        paths = M.write_reports(self.root / "out", r)
        self.assertEqual(len(paths), 4)
        self.assertFalse(r["new_performance_credit"])

    def test_actual_gate_report_fields_and_terminal_unknown_preserved(self):
        models = {
            label: {"artifact": write(self.root / (label + ".json"), gate(label))}
            for label in ("G", "T", "B")
        }
        x = [0.0] * 14
        y = x.copy()
        y[-1] = 1.0

        def arm(features, cpu):
            return {
                "state_keys": {"full": "same"},
                "allin_cpu_ns": cpu + 10,
                "final_search": {
                    "controller156": {
                        "controller_query_index": 1,
                        "feature_vector_used": features,
                    },
                    "stop_reason": "logical_safety_cap",
                    "operation_process_cpu_ns": cpu,
                },
            }

        pair = {
            "spec": {"id": "active", "lane": "gomoku7"},
            "status": "completed",
            "failure": None,
            "active_training_row": True,
            "features": x,
            "memory_arm_features": y,
            "feature_max_abs_pair_difference": 1.0,
            "target_ms": 0.00001,
            "full_pair_cpu_difference_ms": 0.00001,
            "arms": {"F": arm(x, 30), "M": arm(y, 20)},
        }
        terminal = copy.deepcopy(pair)
        terminal.update(
            spec={"id": "terminal", "lane": "gomoku7"},
            active_training_row=False,
            features=None,
            memory_arm_features=None,
            target_ms=None,
            exclusion_reason="terminal_no_admission",
        )
        for a in terminal["arms"].values():
            a["final_search"]["stop_reason"] = "native_terminal"
        pairs = {
            "active": write(self.root / "active.json", pair),
            "terminal": write(self.root / "terminal.json", terminal),
        }
        r = M.gate_diagnostics(
            {"gates": {"models": models, "acquisition_pairs": pairs}}, expected_pairs=2
        )
        self.assertEqual(r["active_pairs"], 1)
        self.assertEqual(r["terminal_pairs"], 1)
        self.assertEqual(r["statistics_by_gate"]["B"]["raw_route_flips"], 0)
        self.assertEqual(r["statistics_by_gate"]["T"]["raw_route_flips"], 1)
        pair["target_ms"] = 1.0
        pairs["active"] = write(self.root / "active.json", pair)
        with self.assertRaisesRegex(ValueError, "target scope"):
            M.gate_diagnostics(
                {"gates": {"models": models, "acquisition_pairs": pairs}},
                expected_pairs=2,
            )

    def test_P_Q_report_uses_original_ledgers_and_ignores_heldout(self):
        import sys

        analysis = Path(__file__).resolve().parents[1] / "analysis_agent"
        sys.path.insert(0, str(analysis))
        import synthetic156 as S
        import reconcile_fit156 as RF

        checks = []
        for label in ("P", "Q"):
            x, gm, ledger, mode, k, *_ = S.case(self.root / label, label)
            check = RF.reconcile_fit(x, gm, ledger, mode, **k)
            rawcheck = RF.reconcile_arrays(
                x["gradient_archive"]["path"],
                x,
                gm,
                ledger,
                expected_sha256=x["gradient_archive"]["sha256"],
            )
            x.update(
                train_cpu_ns=200 if label == "P" else 100,
                heldout_reference={
                    "test": {"loss": "DO NOT USE", "proxy": "DO NOT USE"}
                },
            )
            fitid = write(self.root / (label + ".fit.json"), x)
            ledgerid = M.read_input(x["acceptance_ledger"]["path"])[1]
            checks.append(
                {
                    "arm": label,
                    "lane": "gomoku7",
                    "seed": 1565101,
                    "context_reconciliation": check,
                    "raw_array_reconciliation": rawcheck,
                    "raw": {
                        "fit": fitid,
                        "acceptance": ledgerid,
                        "gradient_archive": x["gradient_archive"],
                    },
                }
            )
        r = M.head_diagnostics(
            {"training": {"original_gradient_verification": {"checks": checks}}},
            expected_fits_per_arm=1,
            n_rows=2,
        )
        self.assertEqual(r["counts"]["P"]["accepted"], 48)
        self.assertEqual(r["counts"]["Q"]["accepted"], 48)
        self.assertEqual(r["matched_fit_pairs"][0]["train_cpu_ratio"], 0.5)
        self.assertIsNone(r["Q_over_P_train_cpu_log2"]["macro"])
        self.assertFalse(r["heldout_used_for_proposals"])
        x, _ = M.read_input(checks[1]["raw"]["fit"]["path"])
        x["execution_counts"]["cached_hidden_rows"] -= 2
        checks[1]["raw"]["fit"] = write(Path(checks[1]["raw"]["fit"]["path"]), x)
        with self.assertRaisesRegex(ValueError, "snapshot cadence"):
            M.head_diagnostics(
                {"training": {"original_gradient_verification": {"checks": checks}}},
                expected_fits_per_arm=1,
                n_rows=2,
            )

    def test_cost_report_crosschecks_raw_counts_and_epoch_staleness(self):
        f = cost_fixture(self.root)
        r = diagnose_cost(f)
        self.assertEqual(
            r["tradeoff_counts"][
                "fixed_logical|fewer_evaluations_without_complete_cpu_gain"
            ],
            2,
        )
        self.assertEqual(r["paired_contrasts"], 6)
        self.assertEqual(r["pair_population"]["unique_pairs"], 6)
        self.assertEqual(
            r["group_statistics"]["main|M/F|fixed_logical|trained_epoch|1"][
                "whole_cpu_saving_ns"
            ]["lanes"]["gomoku7"],
            -20,
        )
        self.assertEqual(
            r["memory_staleness_observations"]["stale_evaluator_hits"]["max"], 0
        )
        self.assertIsNone(r["observed_positive_saving_lengths"])
        proposal = M.prospective_parameters(r, {}, {})["rows"][0]
        self.assertEqual(proposal["followup_triage"], "pending_measurements")
        self.assertEqual(
            proposal["evidence_status"], "pending_actual_mechanism_evidence"
        )
        f["cells"]["gomoku7-M"]["queries"][0]["memory"]["stale_evaluator_hits"] = 1
        f["results"]["raw_cost"]["gomoku7-M"] = write(
            self.root / "gomoku7-M.cost.json", f["cells"]["gomoku7-M"]
        )
        with self.assertRaisesRegex(ValueError, "stale/historical"):
            diagnose_cost(f)

    def test_missing_and_duplicate_pairs_cannot_claim_complete_observations(self):
        f = cost_fixture(self.root)
        path = f["pair_paths"]["COST_PAIRS156"]
        for rows, error in [
            ([], "file population"),
            (f["pairs"][:-1], "file population"),
            (f["pairs"][:-1] + [f["pairs"][0]], "duplicate cost pair"),
        ]:
            with self.subTest(error=error, rows=len(rows)):
                write(path, rows)
                with self.assertRaisesRegex(ValueError, error):
                    diagnose_cost(f)
        write(path, f["pairs"])
        f["results"]["paired_contrasts"] += 1
        with self.assertRaisesRegex(ValueError, "expected pair count"):
            diagnose_cost(f)

    def test_pair_labels_and_source_direction_cannot_be_reassigned(self):
        f = cost_fixture(self.root)
        path = f["pair_paths"]["COST_PAIRS156"]
        for field, value in [
            ("comparison", "G/F"),
            ("candidate_id", "gomoku7-G"),
            ("base_id", "gomoku7-M"),
            ("measurement_id", "fabricated"),
        ]:
            with self.subTest(field=field):
                pairs = copy.deepcopy(f["pairs"])
                pairs[0][field] = value
                write(path, pairs)
                with self.assertRaisesRegex(ValueError, "semantic labels"):
                    diagnose_cost(f)
        write(path, [])
        write(f["pair_paths"]["BINDING_PAIRS156"], f["pairs"])
        with self.assertRaisesRegex(ValueError, "file population"):
            diagnose_cost(f)

    def test_pair_parity_claims_must_match_results_summary(self):
        f = cost_fixture(self.root)
        pairs = copy.deepcopy(f["pairs"])
        pairs[0]["fixed_logical_parity"] = False
        write(f["pair_paths"]["COST_PAIRS156"], pairs)
        with self.assertRaisesRegex(ValueError, "parity claim inconsistency"):
            diagnose_cost(f)
        pairs[0]["query_equality"]["policy_equal"] = False
        write(f["pair_paths"]["COST_PAIRS156"], pairs)
        with self.assertRaisesRegex(ValueError, "parity aggregate"):
            diagnose_cost(f)

    def test_raw_paired_label_population_cannot_be_replaced(self):
        f = cost_fixture(self.root)
        cell = f["cells"]["gomoku7-T"]
        cell["cell"]["arm"] = "G"
        f["results"]["raw_cost"]["gomoku7-T"] = write(
            self.root / "gomoku7-T.cost.json", cell
        )
        with self.assertRaisesRegex(ValueError, "duplicate raw paired label"):
            diagnose_cost(f)

    def test_binding_horizon_requires_complete_parity_without_selective_drop(self):
        lanes = ("tictactoe", "chess", "go9_cn", "gomoku7", "gravity_connect4", "hex5")
        for name, parity, eligible in [
            ("valid", True, True),
            ("all_bad", False, False),
            ("one_bad", {"hex5": False}, False),
        ]:
            with self.subTest(case=name):
                root = self.root / name
                root.mkdir()
                f = cost_fixture(root, "binding", lanes, parity)
                r = diagnose_cost(f)
                h = r["binding_horizon"]["1"]
                self.assertEqual(h["whole_cpu_saving_ns"]["macro"], 20)
                self.assertEqual(len(h["raw_measurement_ids"]), 6)
                self.assertTrue(h["population_complete"])
                self.assertEqual(h["conditional_fixed_logical_eligible"], eligible)
                self.assertEqual(
                    r["observed_positive_saving_lengths"], [1] if eligible else None
                )
                self.assertEqual(
                    r["binding_horizon_eligibility"]["all_declared_lengths_eligible"],
                    eligible,
                )
                if not eligible:
                    self.assertIsNone(h["conditional_whole_cpu_saving_ns"])
                    self.assertTrue(h["fixed_logical_parity_violations"])
                    p = M.prospective_parameters(r, {}, {})["rows"][0]
                    self.assertEqual(p["followup_triage"], "pending_measurements")
                    self.assertEqual(
                        p["evidence_status"], "pending_actual_mechanism_evidence"
                    )
        root = self.root / "missing_family"
        root.mkdir()
        r = diagnose_cost(cost_fixture(root, "binding", lanes[:-1]))
        self.assertIsNone(r["observed_positive_saving_lengths"])
        self.assertFalse(r["binding_horizon"]["1"]["population_complete"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
