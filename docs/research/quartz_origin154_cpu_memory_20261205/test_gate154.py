#!/usr/bin/env python3
"""Focused gate contracts plus the completed source-fit artifact, when present."""

from pathlib import Path
from fractions import Fraction
import copy
import json
import math
import tempfile
import unittest
import gate154 as G


def window(rep, y, lane="tictactoe", cap=16, context="repeat_root"):
    return {
        "lane": lane,
        "family": G.family(lane),
        "cap": cap,
        "context": context,
        "replication": rep,
        "n_actions": 9,
        "n_queries": 2,
        "saving_cpu_ns_per_query": y,
        "F": {"raw_id": f"f{rep}", "sha256": "f" * 64},
        "L": {"raw_id": f"l{rep}", "sha256": "a" * 64},
    }


def receipt(arm="F", cpu=100, queries=2):
    return {
        "schema": "origin153_cost/v1",
        "status": "completed",
        "failure": None,
        "cell": {
            "id": f"tictactoe-repeat_root-16-{arm}",
            "lane": "tictactoe",
            "context": "repeat_root",
            "cap": 16,
            "arm": arm,
        },
        "allin_cpu_ns": cpu,
        "client_cpu_ns": cpu - 10,
        "native_process": {"cpu_ns": 10, "exit_code": 0, "unanswered_request": None},
        "plan_sha256": "p",
        "binary_sha256": "b",
        "queries": [
            {
                "arm": {"F": "fresh153", "L": "lazy153"}[arm],
                "requested_iters": 16,
                "n_actions": 9,
                "seed": 123,
                "model_digest": "digest",
                "client_model_identity": {"n_actions": 9, "sha256": "model"},
            }
            for _ in range(queries)
        ],
    }


class GateContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "GATE154.json"
        G._CACHE.clear()

    def tearDown(self):
        G._CACHE.clear()
        self.temp.cleanup()

    def constant_artifact(self, bias):
        model = {
            "schema": "origin154_query_gate/v1",
            "architecture": [8, 8, 1],
            "hidden": "tanh",
            "output": "linear",
            "feature_schema": G.FEATURE_SCHEMA,
            "gate_code_sha256": G.sha(G.__file__),
            "normalization": {"scale_cpu_ns": 100.0},
            "lane_n_actions": {"tictactoe": 9},
            "parameters": {
                "0.weight": [[0.0] * 8 for _ in range(8)],
                "0.bias": [0.0] * 8,
                "2.weight": [[0.0] * 8],
                "2.bias": [bias],
            },
        }
        self.path.write_bytes(G.json_bytes(model))
        return G.sha(self.path)

    def extract(self, doc):
        pair = {
            "lane": "tictactoe",
            "context": "repeat_root",
            "cap": 16,
            "replication": 0,
        }
        return G.extract_receipt(
            doc, doc["cell"]["id"], pair, doc["cell"]["arm"], "p", "r", "b"
        )

    def test_family_distinguishes_gomoku_go_and_rapfi(self):
        self.assertEqual(G.family("gomoku15_renju"), "gomoku")
        self.assertEqual(G.family("go9_jp"), "go")
        self.assertEqual(G.family("rapfi15"), "gomoku")
        self.assertEqual(len(G.LANE_FAMILY), 23)
        with self.assertRaises(G.GateError):
            G.family("gopher")

    def test_features_have_actual_prequery_dimension_and_nominal_cap(self):
        v = G.feature_vector({"lane": "chess", "n_actions": 4096}, 64)
        self.assertEqual(v, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0])

    def test_features_do_not_read_current_outcomes(self):
        class Poison(dict):
            def __getitem__(self, key):
                if key not in ("lane", "n_actions"):
                    raise AssertionError("outcome leakage")
                return super().__getitem__(key)

        a = Poison(
            lane="gomoku7",
            n_actions=49,
            target=object(),
            winner=object(),
            history=object(),
        )
        self.assertEqual(
            G.feature_vector(a, 32),
            G.feature_vector({"lane": "gomoku7", "n_actions": 49}, 32),
        )

    def test_invalid_caps_and_dimensions_rejected(self):
        for cap in (0, -1, True, 16.0, float("nan")):
            with self.assertRaises(G.GateError):
                G.feature_vector({"lane": "tictactoe", "n_actions": 9}, cap)
        with self.assertRaises(G.GateError):
            G.feature_vector({"lane": "tictactoe", "n_actions": 9}, 16, n_actions=10)

    def test_positive_score_admits_and_forced_off_is_paid(self):
        digest = self.constant_artifact(1.0)
        a = G.decide(
            {"lane": "tictactoe", "n_actions": 9},
            16,
            artifact_path=self.path,
            expected_gate_sha256=digest,
        )
        z = G.decide(
            {"lane": "tictactoe", "n_actions": 9},
            16,
            True,
            artifact_path=self.path,
            expected_gate_sha256=digest,
        )
        self.assertTrue(a["memory_admit"])
        self.assertFalse(z["memory_admit"])
        self.assertEqual(a["score_cpu_ns"], 100.0)
        self.assertEqual(a["score_cpu_ns"], z["score_cpu_ns"])
        self.assertTrue(a["model_loaded_this_call"])
        self.assertFalse(z["model_loaded_this_call"])
        self.assertGreater(a["load_cpu_ns"], 0)
        self.assertEqual(z["load_cpu_ns"], 0)
        self.assertGreater(z["client_cpu_ns"], 0)
        self.assertEqual(a["gate_sha256"], z["gate_sha256"])

    def test_zero_and_negative_score_do_not_admit(self):
        for bias in (0.0, -1.0):
            self.constant_artifact(bias)
            G._CACHE.clear()
            self.assertFalse(
                G.decide(
                    {"lane": "tictactoe", "n_actions": 9}, 16, artifact_path=self.path
                )["memory_admit"]
            )

    def test_expected_artifact_sha_checked_on_cold_and_cached_paths(self):
        digest = self.constant_artifact(1.0)
        with self.assertRaises(G.GateError):
            G.load_gate(self.path, "0" * 64)
        G.load_gate(self.path, digest)
        with self.assertRaises(G.GateError):
            G.load_gate(self.path, "0" * 64)

    def test_loaded_parameters_are_immutable(self):
        self.constant_artifact(1.0)
        model = G.load_gate(self.path)
        with self.assertRaises(ValueError):
            model.arrays["0.bias"][0] = 1.0

    def test_mismatched_native_dimension_rejected(self):
        self.constant_artifact(1.0)
        with self.assertRaises(G.GateError):
            G.decide(
                {"lane": "tictactoe", "n_actions": 10}, 16, artifact_path=self.path
            )

    def test_three_windows_collapse_without_clipping(self):
        rows = [window(2, 10**12), window(0, -(10**12)), window(1, 12.0)]
        result = G.collapse_windows(rows)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["target_cpu_ns_per_query"], 4.0)
        self.assertEqual(result[0]["window_targets_cpu_ns"], [-(10**12), 12.0, 10**12])

    def test_missing_duplicate_or_dimension_changed_windows_fail(self):
        for rows in (
            [window(0, 1), window(1, 2)],
            [window(0, 1), window(0, 1), window(1, 2), window(2, 3)],
        ):
            with self.assertRaises(G.GateError):
                G.collapse_windows(rows)
        rows = [window(r, 1) for r in range(3)]
        rows[2]["n_actions"] = 10
        with self.assertRaises(G.GateError):
            G.collapse_windows(rows)

    def test_raw_cpu_decomposition_and_sign(self):
        fresh = self.extract(receipt("F", 100))
        lazy = self.extract(receipt("L", 60))
        self.assertEqual(
            (fresh["allin_cpu_ns"] - lazy["allin_cpu_ns"]) / fresh["n_queries"], 20.0
        )
        bad = receipt()
        bad["allin_cpu_ns"] += 1
        with self.assertRaises(G.GateError):
            self.extract(bad)

    def test_failed_process_and_missing_query_rejected(self):
        bad = receipt()
        bad["native_process"]["exit_code"] = 1
        with self.assertRaises(G.GateError):
            self.extract(bad)
        with self.assertRaises(G.GateError):
            self.extract(receipt(queries=1))
        bad = receipt()
        bad["status"] = "failed"
        with self.assertRaises(G.GateError):
            self.extract(bad)

    def test_equal_family_weight_not_equal_row_weight(self):
        rows = [
            {"family": f} for f in G.FAMILIES for _ in range(1 if f == "chess" else 3)
        ]
        weights = G.equal_family_weights(rows)
        self.assertAlmostEqual(sum(weights), 1.0)
        for f in G.FAMILIES:
            self.assertAlmostEqual(
                sum(w for r, w in zip(rows, weights) if r["family"] == f), 1 / 6
            )

    def test_window_mean_mse_decomposition_exact(self):
        ys = [Fraction(-5), Fraction(2), Fraction(8)]
        mean = sum(ys) / 3
        for prediction in (Fraction(-9), Fraction(7, 3), Fraction(100)):
            raw = sum((prediction - y) ** 2 for y in ys) / 3
            reduced = (prediction - mean) ** 2 + sum((y - mean) ** 2 for y in ys) / 3
            self.assertEqual(raw, reduced)


class CompletedActualFit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            d, run, _, _ = G.default_paths()
        except ImportError:
            raise unittest.SkipTest("actual remote source fit unavailable locally")
        cls.directory = run / "gate154"
        if not cls.directory.exists():
            raise unittest.SkipTest("actual source fit not yet executed")
        cls.manifest = G.verify_completed(cls.directory, d)
        cls.model = json.loads((cls.directory / "GATE154.json").read_text())
        cls.fit = json.loads((cls.directory / "GATE_FIT154.json").read_text())
        cls.dataset = json.loads((cls.directory / "GATE_DATASET154.json").read_text())

    def test_actual_updates_and_byte_level_parameter_change(self):
        import numpy as np

        initial = json.loads((self.directory / "GATE_INITIAL154.json").read_text())[
            "parameters"
        ]
        final = self.model["parameters"]
        changed = sum(
            np.count_nonzero(
                np.asarray(initial[k], dtype=np.float32)
                != np.asarray(final[k], dtype=np.float32)
            )
            for k in initial
        )
        self.assertEqual(self.fit["updates"], 512)
        self.assertEqual(self.fit["optimizer_parameter_steps"], [512] * 4)
        self.assertEqual(len(self.fit["curve"]), 512)
        self.assertGreater(changed, 0)
        self.assertEqual(changed, self.fit["parameters_changed"])

    def test_training_only_normalization_and_source_coverage(self):
        rows = self.dataset["rows"]
        training = [r for r in rows if r["cap"] in (16, 32)]
        self.assertEqual(len(training), 184)
        self.assertEqual(len(rows) - len(training), 92)
        weights = G.equal_family_weights(training)
        rms = math.sqrt(
            math.fsum(
                w * r["target_cpu_ns_per_query"] ** 2 for w, r in zip(weights, training)
            )
        )
        self.assertAlmostEqual(rms, self.model["normalization"]["rms_cpu_ns"], places=6)
        self.assertFalse(self.fit["validation_used_for_fit"])
        sources = json.loads((self.directory / "GATE_SOURCES154.json").read_text())[
            "projections"
        ]
        self.assertEqual(len(sources), 1656)
        self.assertEqual(len({r["raw_id"] for r in sources}), 1656)

    def test_serialized_artifact_numpy_torch_agreement(self):
        import numpy as np
        import torch

        model = torch.nn.Sequential(
            torch.nn.Linear(8, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1)
        ).float()
        model.load_state_dict(
            {
                k: torch.tensor(v, dtype=torch.float32)
                for k, v in self.model["parameters"].items()
            }
        )
        rows = self.dataset["rows"]
        x = np.asarray([r["features"] for r in rows], dtype=np.float32)
        with torch.no_grad():
            expected = model(torch.from_numpy(x)).squeeze(-1).numpy()
        G._CACHE.clear()
        digest = G.sha(self.directory / "GATE154.json")
        actual = [
            G.decide(
                {"lane": r["lane"], "n_actions": r["n_actions"]},
                r["cap"],
                artifact_path=self.directory / "GATE154.json",
                expected_gate_sha256=digest,
            )["score_normalized"]
            for r in rows
        ]
        self.assertTrue(np.allclose(actual, expected, atol=1e-5, rtol=1e-5))
        self.assertEqual(self.fit["gate_sha256"], digest)


if __name__ == "__main__":
    unittest.main(verbosity=2)
