#!/usr/bin/env python3
"""Finite mathematical checks and explicit diagnostic input failure cases.

No fixture below is an Origin155 experimental observation.
"""

from fractions import Fraction as Q
import itertools
import json
import math
from pathlib import Path
import random
import tempfile
import unittest

import mutation155 as M


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    )
    return M.digest(path.read_bytes())


def gate():
    return {
        "schema": "quartz_gate155_tanh12x8_v1",
        "feature_schema": "quartz_memory_header155_v1",
        "input_dimension": 12,
        "hidden_dimension": 8,
        "routing_threshold_ms": 0,
        "w1": [[0.0] * 12 for _ in range(8)],
        "b1": [0.0] * 8,
        "w2": [0.0] * 8,
        "b2": 0.0,
    }


class MathematicalChecks(unittest.TestCase):
    def test_exact_geometry_grid(self):
        count = 0
        vectors = list(itertools.product(map(Q, (-2, -1, 0, 1, 2)), repeat=2))
        for gb, gh, gamma in itertools.product(
            vectors, vectors, (Q(0), Q(1, 20), Q(1, 2))
        ):
            a, b = sum(v * v for v in gb), sum(v * v for v in gh)
            c = sum(v * w for v, w in zip(gb, gh))
            got = M.geometry(float(a), float(b), float(c), float(gamma))
            if a == 0:
                self.assertFalse(got["available"])
                self.assertEqual(c, 0)
            else:
                beta = max(Q(0), gamma - c / a)
                direction = tuple(-h - beta * g for g, h in zip(gb, gh))
                base_slope = sum(g * d for g, d in zip(gb, direction))
                hinge_slope = sum(h * d for h, d in zip(gh, direction))
                self.assertEqual(base_slope, -c - beta * a)
                self.assertLessEqual(base_slope, -gamma * a)
                self.assertEqual(hinge_slope, -(b + beta * c))
                if c < 0:
                    self.assertEqual(hinge_slope < 0, b - c * c / a > gamma * abs(c))
                self.assertAlmostEqual(got["beta"], float(beta), places=13)
                self.assertAlmostEqual(
                    got["hinge_selected_directional_derivative"],
                    float(hinge_slope),
                    places=12,
                )
                self.assertGreaterEqual(b - c * c / a, 0)
            count += 1
        self.assertEqual(count, 1875)

    def test_tied_hinge_selected_gradient_is_insufficient(self):
        # Three legal logits, best reference class2. All upper branches tie.
        # The first-max subgradient selects class0, matching ordinary max AD.
        z, gap = (Q(-1), Q(-1), Q(0)), (Q(1), Q(1), Q(0))
        gh, gb, gamma = (Q(1), Q(0), Q(-1)), (Q(0), Q(-1, 4), Q(1, 4)), Q(1, 20)
        a, b = sum(g * g for g in gb), sum(h * h for h in gh)
        c = sum(g * h for g, h in zip(gb, gh))
        beta = max(Q(0), gamma - c / a)
        d = tuple(-h - beta * g for g, h in zip(gb, gh))
        selected = sum(h * v for h, v in zip(gh, d))
        right = max(d) - d[2]
        self.assertEqual(d, (Q(-1), Q(41, 80), Q(39, 80)))
        self.assertEqual(selected, Q(-119, 80))
        self.assertEqual(right, Q(1, 40))
        h0 = max(q + x for q, x in zip(gap, z)) - z[2]
        step = Q(1, 100)
        ht = max(q + x + step * v for q, x, v in zip(gap, z, d)) - (z[2] + step * d[2])
        self.assertEqual((ht - h0) / step, right)
        # gb is a possible normalized CE logit gradient: target=softmax(z)-gb.
        unnormalized = [math.exp(float(v)) for v in z]
        probabilities = [x / sum(unnormalized) for x in unnormalized]
        target = [p - float(g) for p, g in zip(probabilities, gb)]
        self.assertTrue(all(p > 0 for p in target))
        self.assertAlmostEqual(sum(target), 1.0)

    def test_invalid_geometry(self):
        for scalars in (
            (-1, 1, 0, 0.05),
            (1, 1, 2, 0.05),
            (0, 1, 0.1, 0.05),
            (1, 1, 0, -0.1),
        ):
            with self.assertRaises(ValueError):
                M.geometry(*scalars)

    def test_gate_bounds_and_blind_mask(self):
        rng = random.Random(1550708)
        for _ in range(256):
            a = gate()
            a["w1"] = [[rng.uniform(-2, 2) for _ in range(12)] for _ in range(8)]
            a["w2"], a["b1"], a["b2"] = (
                [rng.uniform(-2, 2) for _ in range(8)],
                [rng.uniform(-2, 2) for _ in range(8)],
                rng.uniform(-1, 1),
            )
            x, y = (
                [rng.uniform(-2, 2) for _ in range(12)],
                [rng.uniform(-2, 2) for _ in range(12)],
            )
            for blind in (False, True):
                r = M.pair_sensitivity(a, x, y, blind)
                eps = r["floating_bound_check_tolerance_ms"]
                self.assertLessEqual(
                    r["abs_score_change_ms"],
                    r["signed_hidden_saturation_bound_ms"] + eps,
                )
                self.assertLessEqual(
                    r["signed_hidden_saturation_bound_ms"],
                    r["coordinate_bound_ms"] + eps,
                )
                self.assertLessEqual(
                    r["coordinate_bound_ms"], r["global_linf_bound_ms"] + eps
                )
                if r["strict_pair_margin_ms"] > eps:
                    self.assertFalse(r["raw_positive_route_flip"])
        a = gate()
        a["w1"][0][9], a["w2"][0] = 1.0, 1.0
        x, y = [0.0] * 12, [0.0] * 12
        x[9], y[9] = -1.0, 1.0
        self.assertTrue(M.pair_sensitivity(a, x, y)["raw_positive_route_flip"])
        self.assertFalse(M.pair_sensitivity(a, x, y, True)["raw_positive_route_flip"])
        self.assertEqual(M.pair_sensitivity(a, x, y, True)["abs_score_change_ms"], 0)

    def test_constant_and_invalid_gate(self):
        a = gate()
        a["b2"] = 0.1
        result = M.pair_sensitivity(a, [0.0] * 12, [1.0] * 12)
        self.assertEqual(result["abs_score_change_ms"], 0)
        self.assertTrue(result["exact_real_strict_pair_stability_condition"])
        self.assertIsNone(result["F_linf_raw_route_radius"])
        for x in ([0.0] * 11, [math.inf] * 12, [17.0] * 12):
            with self.assertRaises(ValueError):
                M.pair_sensitivity(a, x, [0.0] * 12)


class ProvenanceChecks(unittest.TestCase):
    def test_typed_payloads_missing_refs_and_repeated_ids(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            scalar, source, structured = (
                0.015,
                "AxisSpec('retained')",
                {"name": "candidate"},
            )
            ks, ka, kd = [
                M.digest(M.canonical(v)) for v in (scalar, source, structured)
            ]
            payloads = {
                ks: scalar,
                ka: {
                    "extraction": "exact_AST_source_segment_not_registry_payload_reconstruction",
                    "source_segment": source,
                },
                kd: structured,
            }
            library = {
                "source_payloads": payloads,
                "route_catalog": {"learning": {}},
                "historical_registry_sources": [],
            }
            records = []
            for index, key in enumerate((ks, ka, kd, "missing-digest")):
                records.append(
                    {
                        "context_id": f"old:{index}",
                        "source_sha256": "retained-source",
                        "record": {
                            "candidate_id": "same-id",
                            "canonical_context_id": f"namespace{index}::same-id",
                            "component_reuse": {
                                "route_id": "learning",
                                "component": "gradient",
                                "failure_guard": "keep failure",
                            },
                            "source_payload_ref": key,
                            "whole_candidate": {
                                "negative_context_evidence": ["actual old failure"]
                            },
                        },
                    }
                )
            registry = {
                "record_count": 4,
                "records": records,
                "all_whole_candidates_rerun": False,
            }
            save(root / "registry.json", registry)
            save(root / "library.json", library)
            r = M.build_context_catalog(
                root / "registry.json", root / "library.json", 4
            )
            self.assertEqual(r["contexts"], 4)
            self.assertEqual(r["payload_objects_referenced"], 3)
            self.assertEqual(
                r["payload_identity_counts"]["canonical_json_exact_AST_source_segment"],
                1,
            )
            self.assertEqual(
                r["entries"][0]["payload_resolution"]["status"],
                "retained_numeric_literals_only_no_algorithm_payload",
            )
            self.assertEqual(
                r["entries"][3]["payload_resolution"]["status"],
                "declared_payload_reference_missing",
            )
            self.assertEqual(
                r["entries"][0]["original_status_failure_and_prior_fields"][
                    "whole_candidate"
                ]["negative_context_evidence"],
                ["actual old failure"],
            )
            registry["records"][1]["context_id"] = "old:0"
            save(root / "registry.json", registry)
            with self.assertRaises(ValueError):
                M.build_context_catalog(
                    root / "registry.json", root / "library.json", 4
                )
            with self.assertRaises(ValueError):
                M.payload_identity("wrong-digest", scalar)

    def test_actual_ledger_contract_fixture(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            dest = run / "learning155/gradients/lane/1555101/P"
            base = {"base": 1.0, "hinge": 0.8, "mse": 0.2}
            row = {
                "step": 1,
                "accepted": True,
                "reason": "accepted",
                "analytic_accepted": True,
                "a": -0.05,
                "b": -1.0,
                "gamma": 0.05,
                "base_gradient_l2": 1.0,
                "hinge_gradient_l2": 1.0,
                "gradient_inner_product": 0.0,
                "beta": 0.05,
                "before": base,
                "after": {"base": 0.9, "hinge": 0.7, "mse": 0.2},
                "nonpolicy_bytes_equal": True,
                "serialization_bytes_equal": True,
                "effective_changed_parameters": 1,
                "candidate_bytes_equal_baseline": False,
            }
            rejected = {
                **row,
                "step": 2,
                "accepted": False,
                "reason": "nonnegative_hinge_right_derivative",
                "analytic_accepted": False,
                "b": 0.1,
                "fallback_bytes_equal": True,
                "after": None,
                "candidate_bytes_equal_baseline": None,
                "effective_changed_parameters": 0,
            }
            ledger = {
                "schema": "origin155_P_acceptance/v1",
                "mode": "P",
                "heldout_used": False,
                "comparator": "current_P_post_base_SGD_theta_B",
                "attempts": [row, rejected],
            }
            sha = save(dest / "acceptance.json", ledger)
            save(
                dest / "receipt.json",
                {
                    "status": "completed",
                    "updates": 2,
                    "acceptance_ledger": {"sha256": sha},
                },
            )
            r = M.analyze_geometry(run, 1, 2)
            self.assertEqual(r["counts"]["accepted"], 1)
            self.assertEqual(r["counts"]["selected_descent_true_not_descent"], 1)
            self.assertEqual(r["by_lane"]["lane"]["accepted"], 1)
            rejected["fallback_bytes_equal"] = False
            sha = save(dest / "acceptance.json", ledger)
            save(
                dest / "receipt.json",
                {
                    "status": "completed",
                    "updates": 2,
                    "acceptance_ledger": {"sha256": sha},
                },
            )
            with self.assertRaises(ValueError):
                M.analyze_geometry(run, 1, 2)
            with self.assertRaises(ValueError):
                M.analyze_geometry(run, 2, 2)

    def test_completed_pair_manifest_terminal_and_blind_fixture(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            gdir = run / "gate155"
            pairs = {}
            for index in range(3):
                terminal = index == 2
                x, y = [0.0] * 12, [0.0] * 12
                x[9], y[9] = -1.0, 1.0
                arms = {}
                for label, values in (("F", x), ("M", y)):
                    arms[label] = {
                        "state_keys": {"full": "same"},
                        "final_search": {
                            "stop_reason": "native_terminal"
                            if terminal
                            else "logical_limit",
                            "controller155": {
                                "controller_query_index": 0,
                                "memory_admit": None if terminal else label == "M",
                                "feature_vector_used": None if terminal else values,
                            },
                        },
                    }
                ident = "pair" + str(index)
                pair = {
                    "spec": {
                        "id": ident,
                        "lane": "lane",
                        "context": "cold",
                        "resource": "cpu",
                        "cap": 16,
                    },
                    "status": "completed",
                    "failure": None,
                    "arms": arms,
                    "active_training_row": not terminal,
                    "features": None if terminal else x,
                    "memory_arm_features": None if terminal else y,
                    "target_ms": None if terminal else -0.2,
                    "feature_max_abs_pair_difference": None if terminal else 2.0,
                    "full_pair_cpu_difference_ms": -0.3,
                    "exclusion_reason": "terminal_no_admission" if terminal else None,
                }
                rel = "gate155/pairs/" + ident + ".json"
                sha = save(run / rel, pair)
                pairs[ident] = {"path": rel, "sha256": sha}
            acquisition_sha = save(
                gdir / "ACQUISITIONS155.json", {"pair_count": 3, "pairs": pairs}
            )
            model = gate()
            model["w1"][0][9], model["w2"][0] = 1.0, 1.0
            for label, name in (("G", "GATE155.json"), ("C", "BLIND155.json")):
                sha = save(gdir / name, model)
                save(
                    gdir / (label + ".fit.json"),
                    {
                        "status": "completed",
                        "arm": label,
                        "artifact_sha256": sha,
                        "acquisitions_sha256": acquisition_sha,
                    },
                )
            r = M.analyze_gate_pairs(run, 3)
            self.assertEqual(r["active_pairs"], 2)
            self.assertEqual(r["terminal_control_pairs"], 1)
            self.assertEqual(
                r["by_gate_group"]["G"]["all_active"]["raw_positive_route_flips"], 2
            )
            self.assertEqual(
                r["by_gate_group"]["C"]["all_active"]["raw_positive_route_flips"], 0
            )
            save(gdir / "GATE155.json", gate())
            with self.assertRaises(ValueError):
                M.analyze_gate_pairs(run, 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
