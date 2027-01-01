"""Focused synthetic contract tests; no native teacher/game collection."""

import importlib.util
import json
import math
from pathlib import Path
import time
import unittest

SPEC = importlib.util.spec_from_file_location(
    "learning152_tested", Path(__file__).with_name("learning152.py")
)
L = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(L)


def synthetic_state(i, lane="gomoku7"):
    return dict(
        lane=lane,
        config={"lane": lane},
        history=[i],
        current_player=-1,
        terminal=False,
        legal=[dict(move_id=0, policy_idx=0)],
        encoder_revision=1,
        x256=[float(i)] + [0.0] * 255,
    )


class LearningContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = L.OUT / "unit_tests" / str(time.time_ns())
        cls.folder.mkdir(parents=True, exist_ok=False)

    def test_standard_fnv_vectors(self):
        self.assertEqual(L.fnv1a64(b""), "cbf29ce484222325")
        self.assertEqual(L.fnv1a64(b"hello"), "a430d84680aabd0b")

    def test_ttt_full_history_and_board_aliases_are_distinct_relations(self):
        a = synthetic_state(0, "tictactoe")
        a.update(history=[0, 1, 2, 3], current_player=1)
        b = dict(a, history=[2, 1, 0, 3])
        ka, kb = L.root_keys(a), L.root_keys(b)
        self.assertNotEqual(ka["full"], kb["full"])
        self.assertEqual(ka["feature"], kb["feature"])
        self.assertEqual(ka["semantic"], kb["semantic"])

    def test_actual_input_overlap_rejected(self):
        splits = {}
        cursor = 0
        for split, n in [("train", 32), ("calibration", 8), ("test", 8), ("play", 2)]:
            roots = []
            for i in range(n):
                state = synthetic_state(cursor + 1)
                roots.append(
                    dict(
                        state=state,
                        keys=L.root_keys(state),
                        family_id=f"{split}:{i // 4}",
                    )
                )
                cursor += 1
            splits[split] = roots
        panel = {"lanes": {"gomoku7": {"splits": splits}}}
        self.assertTrue(L.validate_panel(panel))
        root = splits["test"][0]
        root["state"]["x256"] = splits["train"][0]["state"]["x256"]
        root["keys"] = L.root_keys(root["state"])
        with self.assertRaisesRegex(L.ContractError, "panel alias"):
            L.validate_panel(panel)

    def test_typed_alias_mass_and_bootstrap_provenance(self):
        state = synthetic_state(1)
        state["legal"] = [
            dict(move_id=10, policy_idx=0),
            dict(move_id=11, policy_idx=0),
            dict(move_id=12, policy_idx=1),
        ]
        search = dict(
            policy=[
                dict(move_id=10, policy_idx=0, prob=0.25, visits=1),
                dict(move_id=11, policy_idx=0, prob=0.5, visits=2),
                dict(move_id=12, policy_idx=1, prob=0.25, visits=1),
            ],
            root_value=0.2,
            value_target_type="fresh_backup_mean",
            policy_target_type="fresh_visits",
            fallback_type=None,
        )
        target = L.teacher_target(state, search)
        data = L.tensors([target], 2)
        self.assertAlmostEqual(float(data[2][0, 0]), 0.75)
        self.assertAlmostEqual(float(data[2][0, 1]), 0.25)
        self.assertEqual(target["fresh_visits_total"], 4)
        self.assertEqual(target["value_target_type"], "fresh_backup_mean")
        search["value_target_type"] = "native_terminal_exact"
        with self.assertRaisesRegex(L.ContractError, "terminal outcome"):
            L.teacher_target(state, search)

    def test_zero_visit_fallback_must_be_explicit(self):
        state = synthetic_state(1)
        search = dict(
            policy=[dict(move_id=0, policy_idx=0, prob=1.0, visits=0)],
            root_value=0.0,
            value_target_type="current_epoch_leaf_value",
            policy_target_type="prior",
        )
        with self.assertRaisesRegex(L.ContractError, "declared fallback"):
            L.teacher_target(state, search)
        search["fallback_type"] = "current_epoch_legal_prior"
        self.assertEqual(L.teacher_target(state, search)["fresh_visits_total"], 0)

    def test_one_actual_sgd_step_has_independently_known_bias_update(self):
        torch = L.torch_runtime()
        net = L.Net(1)
        with torch.no_grad():
            for parameter in net.parameters():
                parameter.zero_()
        row = dict(x=[0.0] * 256, legal=[0], policy=[1.0], value=1.0)
        data = L.tensors([row], 1)
        receipt = L.actual_fit(net, data, updates=1, lr=0.08)
        self.assertAlmostEqual(float(net.value.bias[0].detach()), 0.16, places=7)
        self.assertEqual(receipt["backward_passes"], 1)
        self.assertEqual(receipt["changed_parameters"], 1)
        self.assertAlmostEqual(receipt["parameter_delta_l2"], 0.16, places=7)
        self.assertLess(receipt["curve"][-1]["loss"], 1.0)

    def test_binary_roundtrip_and_model_mutation_identity(self):
        torch = L.torch_runtime()
        torch.manual_seed(17)
        net = L.Net(3)
        path = self.folder / "roundtrip.bin"
        original = L.write_model(path, net, 3)
        restored = L.load_net(path, 3)
        self.assertEqual(L.bytes_net(net, 3), L.bytes_net(restored, 3))
        with torch.no_grad():
            net.value.bias.add_(0.125)
        other = self.folder / "changed.bin"
        changed = L.write_model(other, net, 3)
        self.assertNotEqual(original["sha256"], changed["sha256"])
        self.assertNotEqual(original["native_digest"], changed["native_digest"])
        bad = self.folder / "trailing.bin"
        bad.write_bytes(path.read_bytes() + b"x")
        with self.assertRaisesRegex(L.ContractError, "shape or byte count"):
            L.model_identity(bad)

    def test_inference_check_uses_typed_alias_division(self):
        torch = L.torch_runtime()
        net = L.Net(2)
        with torch.no_grad():
            for parameter in net.parameters():
                parameter.zero_()
        state = synthetic_state(0)
        state["legal"] = [
            dict(move_id=10, policy_idx=0),
            dict(move_id=11, policy_idx=0),
            dict(move_id=12, policy_idx=1),
        ]
        native = dict(
            root_evaluation=dict(
                value=0.0,
                source="physical_root_forward",
                policy=[
                    dict(move_id=10, policy_idx=0, prob=0.25),
                    dict(move_id=11, policy_idx=0, prob=0.25),
                    dict(move_id=12, policy_idx=1, prob=0.5),
                ],
            )
        )
        self.assertEqual(
            L.check_inference(net, state, native)["policy_max_abs_error"], 0.0
        )

    def test_nonzero_exit_invalidates_scoring_but_preserves_raw_terminal(self):
        record = dict(
            status="completed",
            terminal=True,
            candidate_outcome=1,
            outcome_first=1,
            stop_reason="native_terminal",
        )
        L.invalidate_failed_exit(record, 7)
        self.assertIsNone(record["candidate_outcome"])
        self.assertEqual(record["status"], "error")
        self.assertEqual(
            record["raw_terminal_before_failed_exit"]["candidate_outcome"], 1
        )

    def test_answered_search_cost_includes_unselected_and_unknown_pending(self):
        ops = [
            dict(
                request={"cmd": "search"}, response={"search": {"evaluator_calls": 7}}
            ),
            dict(request={"cmd": "step"}, response={}),
        ]
        known = L.count_answered_evaluations(ops, None)
        self.assertEqual(known["complete_physical_evaluator_calls"], 7)
        pending = L.count_answered_evaluations(ops, {"cmd": "search"})
        self.assertEqual(pending["answered_physical_evaluator_calls"], 7)
        self.assertIsNone(pending["complete_physical_evaluator_calls"])
        self.assertIsNone(pending["inflight_evaluator_calls"])

    def test_model_alias_weight_pair_is_null_control_but_search_intervention_remains(
        self,
    ):
        ids = {"1": {"sha256": "same"}, "-1": {"sha256": "same"}}
        weight = L.model_pair_scope("weight", ids)
        self.assertTrue(weight["alias_null_control"])
        self.assertFalse(weight["strength_credit_eligible"])
        self.assertTrue(L.model_pair_scope("search", ids)["strength_credit_eligible"])
        ids["-1"]["sha256"] = "different"
        self.assertFalse(L.model_pair_scope("weight", ids)["alias_null_control"])

    def test_japanese_cycle_void_is_unscored_with_raw_native_zero(self):
        state = dict(
            lane="go9_jp",
            terminal=True,
            outcome_first=0,
            metadata={"japanese_cycle_void": True},
        )
        result = L.outcome_record(state, 1, "ignored")
        self.assertEqual(result["status"], "void")
        self.assertIsNone(result["candidate_outcome"])
        self.assertIsNone(result["outcome_first"])
        self.assertEqual(result["raw_native_outcome_first"], 0)

    def test_ordinary_and_korean_draws_keep_native_draw_semantics(self):
        for lane in ("tictactoe", "go9_kr", "go9_jp"):
            state = dict(
                lane=lane,
                terminal=True,
                outcome_first=0,
                metadata={"japanese_cycle_void": False},
            )
            result = L.outcome_record(state, -1, "ignored")
            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["candidate_outcome"], 0)

    def test_cutoff_is_null_and_terminal_perspective_is_explicit(self):
        cutoff = L.outcome_record({"terminal": False}, 1, "ply_limit")
        self.assertIsNone(cutoff["candidate_outcome"])
        self.assertEqual(cutoff["status"], "censored")
        loss = L.outcome_record({"terminal": True, "outcome_first": 1}, -1, "ignored")
        self.assertEqual(loss["candidate_outcome"], -1)
        draw = L.outcome_record({"terminal": True, "outcome_first": 0}, 1, "ignored")
        self.assertEqual(draw["candidate_outcome"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
