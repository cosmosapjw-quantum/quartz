"""Auditor-only falsification fixtures; no Quartz experiment or inference."""

import copy
import importlib.util
from pathlib import Path
import struct
import tempfile
import unittest

spec = importlib.util.spec_from_file_location(
    "audit153", Path(__file__).with_name("audit153.py")
)
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)


class AuditContractFixtures(unittest.TestCase):
    def fixture(self, n=15, paid=16, terminal=False):
        arm = "reinvest153"
        move = dict(move_id=0, policy_idx=0, wire="0")
        model = dict(
            path="/fixture.bin", n_actions=9, bytes=20, native_digest="fixture"
        )
        state = dict(terminal=terminal, legal=[] if terminal else [move])
        root = 0 if terminal else 1
        row = dict(
            arm=arm,
            arm_semantics=a.SEMANTICS[arm],
            requested_iters=16,
            iterations=n,
            evaluator_calls=paid,
            root_evaluator_calls=root,
            iteration_evaluator_calls=paid - root,
            physical_budget_used=paid,
            work_tokens_used=n,
            root_visits=n,
            root_visits_delta=n,
            revalidation_forwards=0,
            physical_cap=16,
            logical_limit=32,
            n_actions=9,
            stop_reason="native_terminal"
            if terminal
            else "physical_evaluator_cap"
            if paid == 16
            else "logical_safety_cap",
            chosen=None if terminal else move,
            policy=[]
            if terminal
            else [dict(move_id=0, policy_idx=0, visits=n, prob=1.0)],
            model_bytes=20,
            model_digest="fixture",
            model_digest_kind="fnv1a64_noncryptographic_bytes_index",
            root_value=0.0,
            memory={
                k: 0
                for k in (
                    "initial_live_visits",
                    "initial_live_w",
                    "initial_live_m2",
                    "historical_visits_imported",
                    "stale_evaluator_hits",
                )
            },
        )
        return row, arm, model, state

    def test_root_inclusive_and_safety_cap_reject_underfill(self):
        for n, p in ((15, 16), (32, 3)):
            row, arm, model, state = self.fixture(n, p)
            a.validate_search(row, arm, 16, model, state)
        row, arm, model, state = self.fixture(31, 3)
        with self.assertRaises(a.EvidenceError):
            a.validate_search(row, arm, 16, model, state)

    def test_invalid_counts_boolean_and_stale_import_are_rejected(self):
        original, arm, model, state = self.fixture()
        for key, value in (
            ("physical_budget_used", 15),
            ("iterations", True),
            ("evaluator_calls", 17),
        ):
            row = copy.deepcopy(original)
            row[key] = value
            with self.assertRaises(a.EvidenceError):
                a.validate_search(row, arm, 16, model, state)
        row = copy.deepcopy(original)
        row["memory"]["historical_visits_imported"] = 1
        with self.assertRaises(a.EvidenceError):
            a.validate_search(row, arm, 16, model, state)

    def test_terminal_root_requires_zero_work_and_no_policy(self):
        row, arm, model, state = self.fixture(0, 0, terminal=True)
        a.validate_search(row, arm, 16, model, state)
        row["chosen"] = dict(move_id=0)
        with self.assertRaises(a.EvidenceError):
            a.validate_search(row, arm, 16, model, state)

    def test_unknown_outcome_is_not_a_draw_or_zero_width_interval(self):
        self.assertEqual(a.bounds([])["bounds"], [-1.0, 1.0])
        result = a.bounds([dict(candidate_outcome=1), dict(candidate_outcome=None)])
        self.assertEqual(
            (result["W"], result["D"], result["unknown"], result["bounds"]),
            (1, 0, 1, [0.0, 1.0]),
        )
        with self.assertRaises(a.EvidenceError):
            a.bounds([dict(candidate_outcome=True)])

    def test_missing_evidence_never_passes_even_native_scope(self):
        with tempfile.TemporaryDirectory() as temp:
            docs = Path(temp) / "repo/docs/research/fixture"
            docs.mkdir(parents=True)
            report = a.Audit(docs, Path(temp) / "run").run_audit("native")
            self.assertEqual(report["status"], "BLOCKED")
            self.assertTrue(report["missing"])

    def test_actual_model_bytes_and_same_path_mutation_are_bound(self):
        with tempfile.TemporaryDirectory() as temp:
            docs = Path(temp) / "repo/docs/research/fixture"
            docs.mkdir(parents=True)
            path = Path(temp) / "model.bin"
            count = 256 * 32 + 32 + 32 * 9 + 9 + 32 + 1
            raw = b"QZ139MLP" + struct.pack("<III", 256, 32, 9) + b"\0" * (4 * count)
            path.write_bytes(raw)
            audit = a.Audit(docs, Path(temp) / "run")
            identity = audit.model(path)
            self.assertEqual(identity["bytes"], len(raw))
            path.write_bytes(raw[:-4] + struct.pack("<f", 1.0))
            with self.assertRaises(a.EvidenceError):
                audit.model(path)


if __name__ == "__main__":
    unittest.main()
