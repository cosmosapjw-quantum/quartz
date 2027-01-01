"""Local finite controls of the analysis contract; no remote experiment work."""

import importlib.util
import math
from pathlib import Path
import tempfile
import types
import unittest

spec = importlib.util.spec_from_file_location(
    "analyze157", Path(__file__).with_name("analyze157.py")
)
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)


class AnalysisContractTests(unittest.TestCase):
    def test_complete_window_freezes_and_checks_actual_input_bytes(self):
        lanes = [
            "tictactoe",
            "chess",
            "chess960",
            "go5_cn",
            *[f"go{n}_{r}" for n in (9, 13, 19) for r in ("cn", "jp", "kr")],
            "gomoku7",
            "gomoku9",
            *[f"gomoku15_{r}" for r in ("free", "std", "renju", "omok", "caro")],
            "rapfi15",
            "gravity_connect4",
            "hex5",
        ]
        self.assertEqual(len(lanes), 23)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            api = types.SimpleNamespace(
                ROOT=root / "repo", RUN=root / "run", DATA=root / "data"
            )
            docs = api.ROOT / "docs"
            docs.mkdir(parents=True)
            api.PLAN = docs / "PLAN157.json"
            api.CONTRACT = docs / "EXECUTION_CONTRACT157.json"
            A.save_new(api.PLAN, {"fixed": True})
            A.save_new(api.CONTRACT, {"fixed": True})
            api.lanes = lambda: lanes

            def specs(window):
                return [
                    {
                        "id": f"b{window}-{lane}-n{h}-{resource}-{scope}",
                        "lane": lane,
                        "queries": h,
                        "resource": resource,
                        "scope": scope,
                        "window": window,
                    }
                    for lane in lanes
                    for h in A.HORIZONS
                    for resource in A.RESOURCES
                    for scope in A.SCOPES
                ]

            api.binding_specs = specs
            oldd, oldcontext = A.D, A.context
            A.D = docs
            A.context = lambda: api
            try:
                A.protocol(api, True)
                for cell in specs(0):
                    scope = cell["scope"]
                    h = cell["queries"]
                    costs = {
                        "legacy155": 100,
                        "gate": 20,
                        "model": 50 if h == 2 else 90,
                        "model_gate": 80,
                    }
                    # Gate is cheapest but changes a logical output, so is ineligible.
                    q = {
                        "policy": [1.0],
                        "chosen": 0,
                        "root_value": 0.3 if scope == "gate" else 0.2,
                        "iterations": 16,
                        "root_visits": 16,
                    }
                    row = {
                        "cell": cell,
                        "status": "completed",
                        "failure": None,
                        "plan_sha256": A.sha(api.PLAN),
                        "native_process": {"exit_code": 0},
                        "queries": [q] * h,
                        "allin_cpu_ns": costs[scope],
                    }
                    A.save_new(api.RUN / "binding157" / (cell["id"] + ".json"), row)
                selector = A.freeze_binding(api)
                self.assertEqual(len(selector["inputs"]), 736)
                self.assertEqual(A.scope_for("gomoku7", "cpu", 2)["scope"], "model")
                self.assertEqual(
                    A.scope_for("gomoku7", "cpu", 8)["scope"], "model_gate"
                )
                self.assertEqual(A.scope_for("gomoku7", "cpu", 3)["scope"], "legacy155")
                chosen = selector["mapping"]["gomoku7"]["cpu"]["2"]
                key = next(iter(chosen["inputs"]))
                path = A.resolve_key(api, key)
                raw = path.read_bytes()
                path.write_bytes(raw + b" ")
                with self.assertRaises(ValueError):
                    A.scope_for("gomoku7", "cpu", 2)
                path.write_bytes(raw)
                # An existing frozen selector remains usable after validation starts.
                A.save_new(api.RUN / "binding157/b1-started.json", {"started": True})
                A.freeze_binding(api)
                (api.RUN / "analysis157/BINDING_SELECTION157.json").unlink()
                with self.assertRaises(ValueError):
                    A.freeze_binding(api)
            finally:
                A.D = oldd
                A.context = oldcontext

    def test_completion_interval_is_exact_for_all_unknown_completions(self):
        from itertools import product

        known = [1, -1, 0, None, None]
        result = A.finite_interval(known)
        completions = [sum([1, -1, 0, *v]) / 5 for v in product((-1, 0, 1), repeat=2)]
        self.assertEqual(result["lower"], min(completions))
        self.assertEqual(result["upper"], max(completions))
        self.assertEqual(result["D"], 1)
        self.assertEqual(result["U"], 2)

    def test_empty_does_not_invent_zero_effect(self):
        row = A.finite_interval([])
        self.assertIsNone(row["gain"])
        self.assertEqual(row["N"], 0)

    def test_unknown_and_draw_are_distinct(self):
        self.assertEqual(A.finite_interval([None])["lower"], -1)
        self.assertEqual(A.finite_interval([0])["lower"], 0)
        with self.assertRaises(ValueError):
            A.finite_interval([True])
        with self.assertRaises(ValueError):
            A.finite_interval([float("nan")])

    def test_family_weights_are_not_lane_counts(self):
        lanes = [
            "tictactoe",
            "chess",
            "chess960",
            "go5_cn",
            "go9_cn",
            "gomoku7",
            "gravity_connect4",
            "hex5",
        ]
        obs = {lane: A.point(1 if A.family(lane) == "go" else 0) for lane in lanes}
        families, macro = A.family_macro(lanes, obs)
        self.assertAlmostEqual(macro["gain"], 1 / 6)
        self.assertNotEqual(
            macro["gain"], sum(x["gain"] for x in obs.values()) / len(lanes)
        )
        self.assertEqual(families["go"]["lanes"], 2)

    def test_missing_family_not_renormalized(self):
        lanes = ["tictactoe", "chess", "go5_cn", "gomoku7", "gravity_connect4", "hex5"]
        obs = {lane: A.point(0.4) for lane in lanes if lane != "hex5"}
        families, macro = A.family_macro(lanes, obs)
        self.assertIsNone(macro["gain"])
        self.assertEqual(macro["status"], "blocked_missing_families")
        self.assertEqual(families["hex"]["status"], "missing")

    def test_known_horizon_rule_ignores_other_horizons(self):
        costs = {"legacy155": 100, "gate": 91, "model": 75, "model_gate": 30}
        self.assertEqual(
            A.choose_scope(
                costs,
                {"legacy155": True, "gate": True, "model": True, "model_gate": False},
            ),
            "model",
        )
        self.assertEqual(
            A.choose_scope({k: 100 for k in costs}, {k: True for k in costs}),
            "legacy155",
        )
        # A negative validation effect does not trigger re-selection.
        selected = "model"
        validation = {"legacy155": 100, "gate": 70, "model": 125, "model_gate": 50}
        self.assertEqual(1 - validation[selected] / validation["legacy155"], -0.25)

    def test_unknown_horizon_uses_fallback_without_runtime(self):
        self.assertEqual(A.scope_for("gomoku7", "cpu", 7)["scope"], "legacy155")
        self.assertEqual(
            A.scope_for("gomoku7", "cpu", 1.0)["reason"], "unknown_horizon"
        )

    def test_logical_signature_excludes_cost_but_detects_value_change(self):
        query = {
            "policy": [1.0],
            "chosen": 0,
            "root_value": 0.2,
            "iterations": 16,
            "root_visits": 16,
            "evaluator_calls": 2,
        }
        a = {"queries": [query]}
        b = {"queries": [{**query, "evaluator_calls": 9}]}
        self.assertEqual(A.exact_output_signature(a), A.exact_output_signature(b))
        b["queries"][0]["root_value"] = 0.3
        self.assertNotEqual(A.exact_output_signature(a), A.exact_output_signature(b))

    def test_path_binding_does_not_accept_parent_escape(self):
        api = types.SimpleNamespace(RUN=Path("/r"), ROOT=Path("/p"), DATA=Path("/d"))
        with self.assertRaises(ValueError):
            A.resolve_key(api, "RUN/../secrets")

    def test_immutable_writer_rejects_replacement(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "a.json"
            A.save_new(path, {"a": 1})
            A.save_new(path, {"a": 1})
            with self.assertRaises(ValueError):
                A.save_new(path, {"a": 2})


if __name__ == "__main__":
    unittest.main(verbosity=2)
