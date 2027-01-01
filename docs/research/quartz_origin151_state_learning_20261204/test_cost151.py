"""Cost151 contract tests: whole-pipeline accounting and frozen-route admission."""

import copy
import importlib.util
import pathlib
import unittest

P = pathlib.Path(__file__).with_name("cost151.py")
spec = importlib.util.spec_from_file_location("cost151_under_test", P)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def rows(cpu_b=1000, cpu_c=800, call_b=17, call_c=12):
    out = []
    for root in range(4):
        for rep in range(3):
            for arm, cpu, calls in [
                ("baseline", cpu_b, call_b),
                ("candidate", cpu_c, call_c),
            ]:
                out.append(
                    dict(
                        status="OK",
                        root_id=f"r{root}",
                        rep=rep,
                        arm=arm,
                        model_sha="M",
                        pipeline_cpu_ns=cpu,
                        evaluator_calls=calls,
                        chosen_move_id=9,
                        history_digest=f"h{root}",
                    )
                )
    return out


class Contract(unittest.TestCase):
    def test_whole_cost_never_double_counts_native_subset(self):
        z = m.cost_summary(
            native_cpu_ns=100,
            wrapper_cpu_ns=20,
            wall_ns=200,
            operation_cpu_ns=70,
            search_cpu_ns=50,
        )
        self.assertEqual(z["pipeline_cpu_ns"], 120)
        self.assertEqual(z["native_unattributed_cpu_ns"], 30)
        self.assertEqual(z["pipeline_wall_ns"], 200)

    def test_valid_economy_can_admit_candidate(self):
        r = m.select_lane_route(rows(), [f"r{i}" for i in range(4)], "M", 3, 0.05, 10)
        self.assertEqual(r["selected_arm"], "candidate")
        self.assertFalse(r["certified_conditional_lcb"])

    def test_decision_disagreement_forces_baseline(self):
        x = rows()
        x[1]["chosen_move_id"] = 8
        self.assertEqual(
            m.select_lane_route(x, [f"r{i}" for i in range(4)], "M", 3, 0.05, 10)[
                "selected_arm"
            ],
            "baseline",
        )

    def test_pipeline_overhead_can_reverse_branch_saving(self):
        r = m.select_lane_route(rows(), [f"r{i}" for i in range(4)], "M", 3, 0.05, 250)
        self.assertEqual(r["selected_arm"], "baseline")

    def test_missing_and_failed_cells_are_not_silently_ignored(self):
        x = rows()
        x.pop()
        self.assertEqual(
            m.select_lane_route(x, [f"r{i}" for i in range(4)], "M", 3, 0.05, 10)[
                "selected_arm"
            ],
            "baseline",
        )
        x = rows()
        x[0]["status"] = "TIMEOUT"
        self.assertEqual(
            m.select_lane_route(x, [f"r{i}" for i in range(4)], "M", 3, 0.05, 10)[
                "selected_arm"
            ],
            "baseline",
        )

    def test_more_nn_work_blocks_call_only_optimism(self):
        r = m.select_lane_route(
            rows(call_c=18), [f"r{i}" for i in range(4)], "M", 3, 0.05, 10
        )
        self.assertEqual(r["selected_arm"], "baseline")

    def test_model_identity_fallback(self):
        routes = {"lane": {"model_sha": "M", "selected_arm": "candidate"}}
        self.assertEqual(m.route_action(routes, "lane", "M"), "candidate")
        self.assertEqual(m.route_action(routes, "lane", "NEW"), "baseline")
        self.assertEqual(m.route_action(routes, "unknown", "M"), "baseline")

    def test_archived_history_is_typed_with_display(self):
        x = {"history": [585, 3824], "history_debug": ["a2a4", "e7e6"]}
        self.assertEqual(
            m.archived_history(x),
            [
                {"policy_idx": 585, "display": "a2a4"},
                {"policy_idx": 3824, "display": "e7e6"},
            ],
        )


if __name__ == "__main__":
    unittest.main()
